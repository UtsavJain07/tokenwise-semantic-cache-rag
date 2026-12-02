"""Hugo markdown → clean text + heading sections.

Shortcodes are resolved with a small tokenizer + pairing pass (no Hugo needed). See `_render_shortcode`
for the per-shortcode rules. All character offsets in `Section` refer to `ParsedDoc.text` (the cleaned text).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import frontmatter

from tokenwise.core.hashing import doc_id_for
from tokenwise.ingest.loader import RawDoc

PARSER_VERSION = "p1"
CODE_SAMPLE_MAX_LINES = 60
_MAX_INCLUDE_DEPTH = 4

EXAMPLES_DIR = "content/en/examples"
INCLUDES_DIR = "content/en/includes"
GLOSSARY_DIR = "content/en/docs/reference/glossary"
FEATURE_GATES_DIR = "content/en/docs/reference/command-line-tools-reference/feature-gates"
DOCS_PREFIX = "content/en/docs/"


@dataclass(frozen=True)
class Section:
    heading_path: list[str]  # ["H2", "H3"]; excludes the page title; [] for the preamble
    char_start: int  # offsets into ParsedDoc.text; the heading line (if any) is included
    char_end: int
    anchor: str = ""


@dataclass(frozen=True)
class ParsedDoc:
    doc_id: str
    source_path: str
    url: str
    title: str
    text: str
    sections: list[Section] = field(default_factory=list)
    front_matter: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- hugo params
@dataclass(frozen=True)
class HugoParams:
    version: str | None = None  # "v1.37"
    latest: str | None = None  # "v1.37"
    patch_version: str | None = None  # "1.37.0"

    @property
    def minor(self) -> tuple[int, int] | None:
        v = (self.version or "").lstrip("v").split(".")
        try:
            return int(v[0]), int(v[1])
        except (IndexError, ValueError):
            return None


@lru_cache(maxsize=8)
def load_hugo_params(raw_root: str) -> HugoParams:
    path = Path(raw_root) / "hugo.toml"
    if not path.exists():
        return HugoParams()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return HugoParams()
    params = data.get("params", {}) or {}
    version = params.get("version")
    patch = None
    for v in params.get("versions", []) or []:
        if v.get("version") == version and v.get("githubbranch"):
            patch = str(v["githubbranch"]).lstrip("v")
            break
    if patch is None and params.get("fullversion"):
        patch = str(params["fullversion"]).lstrip("v")
    return HugoParams(version=version, latest=params.get("latest"), patch_version=patch)


# --------------------------------------------------------------------------- shortcode tokenizer
_SC = re.compile(
    r"\{\{(?P<d>[<%])\s*(?P<close>/)?\s*(?P<name>[A-Za-z0-9_-]+)(?P<args>.*?)(?P<self>/)?\s*[>%]\}\}",
    re.DOTALL,
)
_ARG = re.compile(
    r"""(?P<k>[A-Za-z_][\w-]*)\s*=\s*(?:"(?P<v1>[^"]*)"|'(?P<v2>[^']*)'|(?P<v3>[^\s"']+))"""
    r"""|"(?P<p1>[^"]*)"|'(?P<p2>[^']*)'|(?P<p3>[^\s"'=]+)"""
)


@dataclass
class _Tok:
    start: int
    end: int
    name: str
    close: bool
    self_closing: bool
    args: list[str]
    kwargs: dict[str, str]


def _parse_args(s: str) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kw: dict[str, str] = {}
    for m in _ARG.finditer(s):
        if m.group("k"):
            v = next((g for g in (m.group("v1"), m.group("v2"), m.group("v3")) if g is not None), "")
            kw[m.group("k")] = v
        else:
            v = next((g for g in (m.group("p1"), m.group("p2"), m.group("p3")) if g is not None), "")
            pos.append(v)
    return pos, kw


def _tokenize(text: str) -> list[_Tok]:
    toks = []
    for m in _SC.finditer(text):
        pos, kw = _parse_args(m.group("args") or "")
        toks.append(
            _Tok(
                start=m.start(),
                end=m.end(),
                name=m.group("name").lower(),
                close=bool(m.group("close")),
                self_closing=bool(m.group("self")),
                args=pos,
                kwargs=kw,
            )
        )
    return toks


def _pair(toks: list[_Tok]) -> dict[int, int]:
    """open index → close index. Unmatched opens are leaves; unmatched closes are dropped."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for i, t in enumerate(toks):
        if t.close:
            for j in range(len(stack) - 1, -1, -1):
                if toks[stack[j]].name == t.name:
                    pairs[stack[j]] = i
                    del stack[j:]
                    break
        elif not t.self_closing:
            stack.append(i)
    return pairs


# --------------------------------------------------------------------------- rendering helpers
_LANG_BY_EXT = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".sh": "shell",
    ".py": "python",
    ".go": "go",
    ".conf": "conf",
    ".toml": "toml",
    ".txt": "text",
    ".ps1": "powershell",
    ".cfg": "conf",
    ".xml": "xml",
}

HEADING_LABELS = {
    "whatsnext": "What's next",
    "prerequisites": "Before you begin",
    "objectives": "Objectives",
    "cleanup": "Cleaning up",
    "synopsis": "Synopsis",
    "options": "Options",
    "seealso": "See also",
}

_ADMONITIONS = {"note": "Note", "caution": "Caution", "warning": "Warning"}
_DROP_ALL = {"mermaid", "comment", "thirdparty-content", "legacy-repos-deprecation", "toc"}


def _fence(code: str, lang: str = "") -> str:
    code = code.strip("\n")
    return f"\n```{lang}\n{code}\n```\n"


def _dedent_block(s: str) -> str:
    lines = s.strip("\n").splitlines()
    ind = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    cut = min(ind) if ind else 0
    return "\n".join(ln[cut:] for ln in lines)


def _strip_front_matter(text: str) -> str:
    if text.lstrip().startswith("---"):
        try:
            return frontmatter.loads(text).content
        except Exception:  # malformed yaml → keep body after the second ---
            parts = text.split("---", 2)
            return parts[2] if len(parts) == 3 else text
    return text


def _version_add_minor(params: HugoParams, delta: int, sep: str) -> str | None:
    mm = params.minor
    if mm is None:
        return None
    return f"{mm[0]}{sep}{mm[1] + delta}"


class _Renderer:
    def __init__(self, raw_root: Path, source_path: str, front_matter: dict[str, Any]):
        self.raw_root = raw_root
        self.source_path = source_path
        self.page_dir = PurePosixPath(source_path).parent
        self.fm = front_matter
        self.params = load_hugo_params(str(raw_root))

    # ---- driver
    def render(self, text: str, depth: int = 0) -> str:
        text = _HTML_COMMENT.sub("", text)
        toks = _tokenize(text)
        if not toks:
            return text
        pairs = _pair(toks)
        return self._render_range(text, toks, pairs, 0, len(toks), 0, len(text), depth)

    def _render_range(
        self,
        text: str,
        toks: list[_Tok],
        pairs: dict[int, int],
        ti: int,
        tj: int,
        cstart: int,
        cend: int,
        depth: int,
    ) -> str:
        out: list[str] = []
        pos = cstart
        i = ti
        while i < tj:
            t = toks[i]
            out.append(text[pos : t.start])
            if t.close:  # unmatched close tag
                pos = t.end
                i += 1
                continue
            if i in pairs:
                k = pairs[i]
                inner_raw = text[t.end : toks[k].start]
                inner = self._render_range(text, toks, pairs, i + 1, k, t.end, toks[k].start, depth)
                out.append(self._shortcode(t, inner, inner_raw, depth))
                pos = toks[k].end
                i = k + 1
            else:
                out.append(self._shortcode(t, None, None, depth))
                pos = t.end
                i += 1
        out.append(text[pos:cend])
        return "".join(out)

    # ---- per-shortcode rules
    def _shortcode(self, t: _Tok, inner: str | None, inner_raw: str | None, depth: int) -> str:
        n, a, kw = t.name, t.args, t.kwargs
        body = inner or ""
        if n == "glossary_tooltip":
            return kw.get("text") or kw.get("term_id", "")
        if n == "glossary_definition":
            return self._glossary_definition(kw, depth)
        if n in _ADMONITIONS:
            return f"{_ADMONITIONS[n]}: {body.strip()}"
        if n == "alert":
            title = kw.get("title")
            return f"{title}: {body.strip()}" if title else body.strip()
        if n == "heading":
            key = (a[0] if a else "").strip()
            return HEADING_LABELS.get(key, key.replace("_", " ").replace("-", " ").title())
        if n == "feature-state":
            return self._feature_state(kw)
        if n in ("code_sample", "codenew", "code"):
            return self._code_sample(kw.get("file") or (a[0] if a else ""), kw.get("language"))
        if n == "example":
            label = body.strip()
            sample = self._code_sample(kw.get("file", ""), kw.get("language"))
            return f"{label}\n{sample}" if label else sample
        if n == "include":
            return self._include(a[0] if a else kw.get("file", ""), depth)
        if n == "tabs":
            return body
        if n == "tab":
            return self._tab(kw, body, depth)
        if n == "skew":
            return self._skew(a)
        if n == "param":
            return self._param(a[0] if a else kw.get("name", ""))
        if n == "version-check":
            return self._version_check()
        if n in _DROP_ALL:
            return ""
        if n == "figure":
            cap = kw.get("caption") or kw.get("title") or kw.get("alt")
            return f"Figure: {cap}" if cap else ""
        if n == "highlight":
            return _fence(_dedent_block(inner_raw or ""), a[0] if a else "")
        if n == "table":
            cap = kw.get("caption")
            return f"Table: {cap}\n{body}" if cap else body
        if n == "details":
            summary = kw.get("summary")
            return f"{summary}\n{body.strip()}" if summary else body
        if n == "api-reference":
            return kw.get("text") or PurePosixPath(kw.get("page", "")).name.replace("-", " ")
        if n == "link":
            return kw.get("text", "")
        if n in ("relref", "ref"):
            return a[0] if a else ""
        # unknown: strip the tags, keep inner content
        return body

    def _glossary_definition(self, kw: dict[str, str], depth: int) -> str:
        term = kw.get("term_id", "")
        path = self.raw_root / GLOSSARY_DIR / f"{term}.md"
        if not term or not path.exists() or depth >= _MAX_INCLUDE_DEPTH:
            return ""
        body = _strip_front_matter(path.read_text(encoding="utf-8"))
        short, _, long = body.partition("<!--more-->")
        length = kw.get("length", "short")
        part = {"all": body.replace("<!--more-->", ""), "long": long}.get(length, short)
        part = self.render(part, depth + 1).strip()
        prepend = kw.get("prepend")
        if prepend and part:
            part = f"{prepend} {part[0].lower()}{part[1:]}"
        return part

    def _feature_state(self, kw: dict[str, str]) -> str:
        ver = kw.get("for_k8s_version")
        state = kw.get("state")
        gate = kw.get("feature_gate_name")
        if gate and (not ver or not state):
            gv, gs = self._feature_gate_stage(gate)
            ver, state = ver or gv, state or gs
        parts = ["FEATURE STATE:"]
        if ver:
            parts.append(f"Kubernetes v{ver.lstrip('v')}")
        if state:
            parts.append(f"[{state}]")
        if gate:
            parts.append(f"(feature gate: {gate})")
        return " ".join(parts) if len(parts) > 1 else ""

    def _feature_gate_stage(self, gate: str) -> tuple[str | None, str | None]:
        path = self.raw_root / FEATURE_GATES_DIR / f"{gate}.md"
        if not path.exists():
            return None, None
        try:
            stages = frontmatter.loads(path.read_text(encoding="utf-8")).metadata.get("stages") or []
        except Exception:
            return None, None
        if not stages:
            return None, None
        last = stages[-1]
        ver = last.get("fromVersion")
        return (str(ver) if ver is not None else None), last.get("stage")

    def _code_sample(self, file: str, language: str | None) -> str:
        file = file.strip().lstrip("/")
        if not file:
            return ""
        path = self.raw_root / EXAMPLES_DIR / file
        if not path.is_file():
            return f"(example file: {file})"
        lines = path.read_text(encoding="utf-8", errors="replace").rstrip("\n").splitlines()
        lang = language or _LANG_BY_EXT.get(path.suffix.lower(), "")
        if len(lines) > CODE_SAMPLE_MAX_LINES:
            extra = len(lines) - CODE_SAMPLE_MAX_LINES
            lines = [*lines[:CODE_SAMPLE_MAX_LINES], f"# ... truncated: {extra} more lines in {file}"]
        return f"\n`{file}`:\n" + _fence("\n".join(lines), lang)

    def _resolve_include(self, name: str) -> Path | None:
        name = name.strip().lstrip("/")
        if not name:
            return None
        candidates = [
            self.raw_root / INCLUDES_DIR / name,
            self.raw_root / self.page_dir / name,
            self.raw_root / "content/en" / name,
        ]
        if not name.endswith(".md"):
            candidates += [c.with_name(c.name + ".md") for c in candidates]
        return next((c for c in candidates if c.is_file()), None)

    def _include(self, name: str, depth: int) -> str:
        if depth >= _MAX_INCLUDE_DEPTH:
            return ""
        path = self._resolve_include(name)
        if path is None:
            return ""
        body = _strip_front_matter(path.read_text(encoding="utf-8"))
        return demote_headings(self.render(body, depth + 1)).strip("\n")

    def _tab(self, kw: dict[str, str], body: str, depth: int) -> str:
        name = kw.get("name", "")
        if kw.get("include"):
            content = self._include(kw["include"], depth)
        elif kw.get("codelang"):
            content = _fence(_dedent_block(body), kw["codelang"])
        else:
            content = body.strip("\n")
        return f"\nTab: {name}\n{content}\n"

    def _skew(self, a: list[str]) -> str:
        p = self.params
        if not a:
            return ""
        key = a[0]
        if key == "currentVersion":
            return (p.version or "").lstrip("v")
        if key == "latestVersion":
            return (p.latest or p.version or "").lstrip("v")
        if key == "currentPatchVersion":
            return p.patch_version or ""
        if key == "currentVersionAddMinor":
            try:
                delta = int(a[1]) if len(a) > 1 else 0
            except ValueError:
                return ""
            sep = a[2] if len(a) > 2 else "."
            return _version_add_minor(p, delta, sep) or ""
        return ""

    def _param(self, name: str) -> str:
        if name == "version":
            return self.params.version or ""
        if name == "latest":
            return self.params.latest or ""
        if name in ("fullversion", "patchVersion"):
            return f"v{self.params.patch_version}" if self.params.patch_version else ""
        val = self.fm.get(name)
        return str(val) if isinstance(val, str | int | float) else ""

    def _version_check(self) -> str:
        minv = self.fm.get("min-kubernetes-server-version")
        msg = "To check the version, enter `kubectl version`."
        if minv:
            return f"Your Kubernetes server must be at or later than version {minv}. {msg}"
        return msg


# --------------------------------------------------------------------------- markdown cleanup
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE_LINE = re.compile(r"^ {0,8}(```|~~~)")
_IMAGE = re.compile(r"!\[([^\]\n]*)\]\([^)\n]*\)")
_LINK = re.compile(r"\[([^\]\n]+)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"\n]*\")?\)")
_REF_LINK = re.compile(r"\[([^\]\n]+)\]\[[^\]\n]*\]")
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_ANCHOR = re.compile(r"\s*\{#([^}]+)\}\s*$")
_BLANKS = re.compile(r"\n{3,}")


def _split_fences(text: str) -> list[tuple[bool, str]]:
    """Split into (is_code, segment) runs on fenced-code boundaries."""
    out: list[tuple[bool, str]] = []
    buf: list[str] = []
    in_code = False
    marker = ""
    for line in text.splitlines(keepends=True):
        m = _FENCE_LINE.match(line)
        if not in_code and m:
            if buf:
                out.append((False, "".join(buf)))
            buf, in_code, marker = [line], True, m.group(1)
        elif in_code and m and m.group(1) == marker and line.strip() == marker:
            buf.append(line)
            out.append((True, "".join(buf)))
            buf, in_code = [], False
        else:
            buf.append(line)
    if buf:
        out.append((in_code, "".join(buf)))
    return out


def _clean_prose(seg: str) -> str:
    seg = _IMAGE.sub(lambda m: m.group(1), seg)
    seg = _LINK.sub(lambda m: m.group(1), seg)
    seg = _REF_LINK.sub(lambda m: m.group(1), seg)
    return seg


def demote_headings(text: str) -> str:
    """Turn markdown headings into bold lines (outside code) so included snippets don't create sections."""

    def demote(seg: str) -> str:
        return re.sub(r"(?m)^#{1,6}[ \t]+(.+?)[ \t]*$", r"**\1**", seg)

    return "".join(seg if code else demote(seg) for code, seg in _split_fences(text))


def clean_markdown(text: str) -> str:
    parts = [seg if code else _clean_prose(seg) for code, seg in _split_fences(text)]
    out = "".join(parts)
    out = "\n".join(line.rstrip() for line in out.splitlines())
    out = _BLANKS.sub("\n\n", out)
    return out.strip() + "\n"


def slugify(heading: str) -> str:
    s = re.sub(r"[`*_~]", "", heading.lower())
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"\s+", "-", s.strip())


def _strip_heading_anchors(text: str) -> tuple[str, dict[int, str]]:
    """Remove `{#id}` from heading lines; returns new text and {line_no: anchor}."""
    anchors: dict[int, str] = {}
    lines = text.split("\n")
    in_code, marker = False, ""
    for i, line in enumerate(lines):
        m = _FENCE_LINE.match(line)
        if m and not in_code:
            in_code, marker = True, m.group(1)
            continue
        if in_code:
            if m and m.group(1) == marker and line.strip() == marker:
                in_code = False
            continue
        if _HEADING.match(line):
            am = _ANCHOR.search(line)
            if am:
                anchors[i] = am.group(1).strip()
                lines[i] = line[: am.start()].rstrip()
    return "\n".join(lines), anchors


def extract_sections(text: str, anchors: dict[int, str] | None = None) -> list[Section]:
    """Sections split at level-1..3 headings (level 1 is treated like level 2). Contiguous, cover `text`."""
    anchors = anchors or {}
    bounds: list[tuple[int, list[str], str]] = []  # (char_start, heading_path, anchor)
    h2: str | None = None
    offset = 0
    in_code, marker = False, ""
    for i, line in enumerate(text.split("\n")):
        m = _FENCE_LINE.match(line)
        if m and not in_code:
            in_code, marker = True, m.group(1)
        elif in_code:
            if m and m.group(1) == marker and line.strip() == marker:
                in_code = False
        else:
            hm = _HEADING.match(line)
            if hm and len(hm.group(1)) <= 3:
                title = hm.group(2).strip()
                if len(hm.group(1)) <= 2:
                    h2 = title
                    path = [title]
                else:
                    path = [h2, title] if h2 else [title]
                bounds.append((offset, path, anchors.get(i, slugify(title))))
        offset += len(line) + 1
    if not bounds:
        return [Section(heading_path=[], char_start=0, char_end=len(text), anchor="")]
    sections: list[Section] = []
    if bounds[0][0] > 0:
        if text[: bounds[0][0]].strip():
            sections.append(Section(heading_path=[], char_start=0, char_end=bounds[0][0], anchor=""))
        else:  # whitespace-only preamble is folded into the first section
            bounds[0] = (0, bounds[0][1], bounds[0][2])
    for k, (start, path, anchor) in enumerate(bounds):
        end = bounds[k + 1][0] if k + 1 < len(bounds) else len(text)
        sections.append(Section(heading_path=path, char_start=start, char_end=end, anchor=anchor))
    return sections


# --------------------------------------------------------------------------- public API
def url_for(source_path: str, url_base: str) -> str:
    rel = source_path
    if rel.startswith(DOCS_PREFIX):
        rel = rel[len(DOCS_PREFIX) :]
    p = PurePosixPath(rel)
    parts = list(p.parent.parts) if p.name in ("_index.md", "index.md") else [*p.parent.parts, p.stem]
    base = url_base if url_base.endswith("/") else url_base + "/"
    path = "/".join(x for x in parts if x and x != ".")
    return base + (path + "/" if path else "")


def _title_for(doc: RawDoc) -> str:
    t = doc.front_matter.get("title")
    if isinstance(t, str) and t.strip():
        return t.strip()
    stem = PurePosixPath(doc.source_path).stem
    if stem in ("_index", "index"):
        stem = PurePosixPath(doc.source_path).parent.name
    return stem.replace("-", " ").replace("_", " ").title()


def clean_text(doc: RawDoc, raw_root: Path | str) -> tuple[str, dict[int, str]]:
    r = _Renderer(Path(raw_root), doc.source_path, doc.front_matter)
    rendered = r.render(doc.text)
    cleaned = clean_markdown(rendered)
    text, anchors = _strip_heading_anchors(cleaned)
    return text, anchors


def parse(doc: RawDoc, url_base: str, raw_root: Path | str) -> ParsedDoc:
    text, anchors = clean_text(doc, raw_root)
    return ParsedDoc(
        doc_id=doc_id_for(doc.source_path),
        source_path=doc.source_path,
        url=url_for(doc.source_path, url_base),
        title=_title_for(doc),
        text=text,
        sections=extract_sections(text, anchors),
        front_matter=doc.front_matter,
    )
