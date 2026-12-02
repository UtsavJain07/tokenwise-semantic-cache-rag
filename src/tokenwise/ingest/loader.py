"""Load raw Hugo markdown documents from the kubernetes/website checkout."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import frontmatter


@dataclass(frozen=True)
class RawDoc:
    source_path: str  # relative to the repo root, posix separators
    text: str  # markdown body (front matter removed)
    front_matter: dict[str, Any] = field(default_factory=dict)


# Directories that hold snippets meant to be included into other pages, never rendered alone.
_SNIPPET_DIRS = {"included", "includes"}


def is_doc_page(path: Path, fm: dict[str, Any]) -> bool:
    """True for pages Hugo renders on their own (skips headless snippets and draft/unrendered pages)."""
    if any(part in _SNIPPET_DIRS for part in path.parts):
        return False
    if fm.get("headless") is True or fm.get("draft") is True:
        return False
    build = fm.get("_build")
    return not (isinstance(build, dict) and build.get("render") in (False, "never"))


def load_raw(raw_dir: Path, path: Path) -> RawDoc:
    post = frontmatter.loads(path.read_text(encoding="utf-8"))
    rel = path.relative_to(raw_dir).as_posix()
    return RawDoc(source_path=rel, text=post.content, front_matter=dict(post.metadata))


def iter_markdown(raw_dir: Path | str, subdirs: Sequence[str]) -> Iterator[RawDoc]:
    """Yield every renderable .md page under `raw_dir/<subdir>`, sorted by path (deterministic)."""
    raw_dir = Path(raw_dir)
    paths: set[Path] = set()
    for sub in subdirs:
        base = raw_dir / sub
        if base.is_dir():
            paths.update(p for p in base.rglob("*.md") if p.is_file())
    for path in sorted(paths):
        doc = load_raw(raw_dir, path)
        if is_doc_page(path.relative_to(raw_dir), doc.front_matter):
            yield doc
