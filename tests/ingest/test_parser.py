from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.ingest.conftest import URL_BASE
from tokenwise.core.hashing import doc_id_for
from tokenwise.ingest.loader import RawDoc, load_raw
from tokenwise.ingest.parser import (
    CODE_SAMPLE_MAX_LINES,
    ParsedDoc,
    clean_text,
    load_hugo_params,
    parse,
    url_for,
)


def _clean(
    body: str, repo: Path, fm: dict | None = None, path: str = "content/en/docs/concepts/demo/x.md"
) -> str:
    return clean_text(RawDoc(source_path=path, text=body, front_matter=fm or {}), repo)[0]


def test_no_shortcodes_or_comments_left(demo_doc: ParsedDoc) -> None:
    assert "{{" not in demo_doc.text
    assert "<!--" not in demo_doc.text


def test_glossary_tooltip_uses_text_or_term_id(demo_doc: ParsedDoc) -> None:
    assert demo_doc.text.startswith("A Pod runs on a node.")


def test_links_and_images_reduced_to_text(demo_doc: ParsedDoc) -> None:
    assert "See the Pod docs and diagram." in demo_doc.text
    assert "](" not in demo_doc.text


def test_feature_state_explicit_and_feature_gate(demo_doc: ParsedDoc) -> None:
    assert "FEATURE STATE: Kubernetes v1.25 [stable]" in demo_doc.text
    # resolved from the feature-gate page's last stage
    assert "FEATURE STATE: Kubernetes v1.32 [beta] (feature gate: MyGate)" in demo_doc.text


def test_feature_state_unknown_gate(repo: Path) -> None:
    out = _clean('{{< feature-state feature_gate_name="Nope" >}}', repo)
    assert out.strip() == "FEATURE STATE: (feature gate: Nope)"


@pytest.mark.parametrize("kind,label", [("note", "Note"), ("caution", "Caution"), ("warning", "Warning")])
def test_admonitions_keep_content_with_prefix(repo: Path, kind: str, label: str) -> None:
    out = _clean(f"{{{{< {kind} >}}}}\nBody **text**.\n{{{{< /{kind} >}}}}", repo)
    assert out.strip() == f"{label}: Body **text**."


def test_percent_style_admonition(repo: Path) -> None:
    assert _clean("{{% note %}}Hi{{% /note %}}", repo).strip() == "Note: Hi"


def test_demo_admonitions(demo_doc: ParsedDoc) -> None:
    for s in ("Note: Notes keep their content.", "Caution: Careful here.", "Warning: Danger zone."):
        assert s in demo_doc.text


def test_glossary_definition_short_with_prepend(demo_doc: ParsedDoc) -> None:
    assert "A Pod is the smallest and simplest Kubernetes object. Runs on a node." in demo_doc.text
    assert "single container" not in demo_doc.text  # length=short stops at <!--more-->


def test_glossary_definition_all(repo: Path) -> None:
    out = _clean('{{< glossary_definition term_id="pod" length="all" >}}', repo)
    assert "smallest and simplest" in out and "single container" in out


def test_heading_shortcodes(demo_doc: ParsedDoc, repo: Path) -> None:
    assert "## What's next" in demo_doc.text
    assert _clean('## {{% heading "prerequisites" %}}', repo).strip() == "## Before you begin"
    assert _clean('## {{% heading "cleanup" %}}', repo).strip() == "## Cleaning up"
    assert _clean('## {{% heading "some_new_key" %}}', repo).strip() == "## Some New Key"


def test_code_sample_inlined_as_fenced_block(demo_doc: ParsedDoc) -> None:
    assert "`pods/simple.yaml`:\n\n```yaml\napiVersion: v1\nkind: Pod" in demo_doc.text


def test_code_sample_truncated_over_limit(demo_doc: ParsedDoc) -> None:
    assert f"line{CODE_SAMPLE_MAX_LINES}: v" in demo_doc.text
    assert f"line{CODE_SAMPLE_MAX_LINES + 1}: v" not in demo_doc.text
    assert "# ... truncated: 10 more lines in pods/long.yaml" in demo_doc.text


def test_code_sample_missing_file(repo: Path) -> None:
    assert "(example file: nope/x.yaml)" in _clean('{{% code_sample file="nope/x.yaml" %}}', repo)


def test_example_shortcode_keeps_label(repo: Path) -> None:
    out = _clean('- {{< example file="pods/simple.yaml" >}}Simple pod{{< /example >}}', repo)
    assert "Simple pod" in out and "kind: Pod" in out


def test_include_inlined_without_front_matter(demo_doc: ParsedDoc) -> None:
    assert "You need to have a Kubernetes cluster." in demo_doc.text
    assert "headless" not in demo_doc.text


def test_version_check_uses_min_server_version(demo_doc: ParsedDoc, repo: Path) -> None:
    assert "at or later than version v1.30. To check the version, enter `kubectl version`." in demo_doc.text
    assert _clean("{{< version-check >}}", repo).strip() == "To check the version, enter `kubectl version`."


def test_tabs(demo_doc: ParsedDoc) -> None:
    t = demo_doc.text
    assert "Tab: Linux\nUse bash on Linux." in t
    assert "Tab: macOS\n\n```bash\nbrew install kubectl\n```" in t
    # tab include (page-relative), headings inside included snippets are demoted
    assert "Tab: Zsh\n**Introduction**\n\nZsh completion text." in t
    assert "Introduction" not in [h for s in demo_doc.sections for h in s.heading_path]


def test_skew_and_param_from_hugo_toml(demo_doc: ParsedDoc) -> None:
    assert "Current 1.37, latest 1.37, patch 1.37.2," in demo_doc.text
    assert "previous 1.36 or 1-36, param v1.37." in demo_doc.text


def test_skew_without_hugo_toml_is_dropped(tmp_path: Path) -> None:
    out = clean_text(RawDoc("content/en/docs/a.md", "v{{< skew currentVersion >}}!", {}), tmp_path)[0]
    assert out.strip() == "v!"


def test_dropped_shortcodes(demo_doc: ParsedDoc) -> None:
    t = demo_doc.text
    for gone in ("graph TD", "secret comment", "thirdparty", "/y.png", "/x.png"):
        assert gone not in t
    assert "Figure: A caption" in t


def test_highlight_becomes_fence(demo_doc: ParsedDoc) -> None:
    assert "```yaml\nkey: value\n```" in demo_doc.text


def test_unknown_shortcode_keeps_inner(demo_doc: ParsedDoc, repo: Path) -> None:
    assert "kept inner" in demo_doc.text
    assert _clean('a {{< whatever x="1" >}} b', repo).strip() == "a  b"


def test_shortcodes_inside_code_fences_of_go_templates_untouched(repo: Path) -> None:
    body = "```yaml\nvalue: {{ .Values.x }}\n```"
    assert "{{ .Values.x }}" in _clean(body, repo)


def test_hugo_params(repo: Path) -> None:
    p = load_hugo_params(str(repo))
    assert (p.version, p.latest, p.patch_version, p.minor) == ("v1.37", "v1.37", "1.37.2", (1, 37))


@pytest.mark.parametrize(
    "src,url",
    [
        ("content/en/docs/concepts/a/b.md", "https://kubernetes.io/docs/concepts/a/b/"),
        ("content/en/docs/concepts/a/_index.md", "https://kubernetes.io/docs/concepts/a/"),
        ("content/en/docs/tasks/x.md", "https://kubernetes.io/docs/tasks/x/"),
        ("content/en/docs/_index.md", "https://kubernetes.io/docs/"),
    ],
)
def test_url_mapping(src: str, url: str) -> None:
    assert url_for(src, URL_BASE) == url
    assert url_for(src, URL_BASE.rstrip("/")) == url


def test_parse_metadata(demo_doc: ParsedDoc) -> None:
    assert demo_doc.title == "Shortcode Demo"
    assert demo_doc.url == "https://kubernetes.io/docs/concepts/demo/shortcodes/"
    assert demo_doc.doc_id == doc_id_for("content/en/docs/concepts/demo/shortcodes.md")


def test_index_page_title_and_url(repo: Path) -> None:
    pd = parse(load_raw(repo, repo / "content/en/docs/concepts/demo/_index.md"), URL_BASE, repo)
    assert pd.title == "Demo Section"
    assert pd.url == "https://kubernetes.io/docs/concepts/demo/"


def test_title_fallback_from_filename(repo: Path) -> None:
    pd = parse(RawDoc("content/en/docs/tasks/my-cool-task.md", "Hello", {}), URL_BASE, repo)
    assert pd.title == "My Cool Task"


def test_sections_heading_paths_and_anchors(demo_doc: ParsedDoc) -> None:
    secs = [(s.heading_path, s.anchor) for s in demo_doc.sections]
    assert secs == [
        ([], ""),
        (["Examples"], "my-examples"),
        (["Examples", "Tabs"], "tabs"),
        (["Examples", "Versions"], "versions"),
        (["Dropped things"], "dropped-things"),
        (["What's next"], "whats-next"),
    ]
    assert "{#my-examples}" not in demo_doc.text


def test_sections_are_contiguous_and_start_at_headings(demo_doc: ParsedDoc) -> None:
    secs = demo_doc.sections
    assert secs[0].char_start == 0 and secs[-1].char_end == len(demo_doc.text)
    for a, b in zip(secs, secs[1:], strict=False):
        assert a.char_end == b.char_start
    for s in secs[1:]:
        line = demo_doc.text[s.char_start :].split("\n", 1)[0]
        assert re.match(r"#{2,3} ", line) and line.endswith(s.heading_path[-1])


def test_headings_inside_code_blocks_ignored(repo: Path) -> None:
    pd = parse(
        RawDoc("content/en/docs/a.md", "Intro\n\n```bash\n## not a heading\n```\n\n## Real\n\nx", {}),
        URL_BASE,
        repo,
    )
    assert [s.heading_path for s in pd.sections] == [[], ["Real"]]


def test_h3_before_any_h2(repo: Path) -> None:
    pd = parse(
        RawDoc("content/en/docs/a.md", "### Only h3\n\ntext\n\n## Two\n\n### Three\n\ny", {}), URL_BASE, repo
    )
    assert [s.heading_path for s in pd.sections] == [["Only h3"], ["Two"], ["Two", "Three"]]
    assert pd.sections[0].char_start == 0


def test_parse_is_deterministic(repo: Path) -> None:
    path = repo / "content/en/docs/concepts/demo/shortcodes.md"
    a = parse(load_raw(repo, path), URL_BASE, repo)
    b = parse(load_raw(repo, path), URL_BASE, repo)
    assert a == b
