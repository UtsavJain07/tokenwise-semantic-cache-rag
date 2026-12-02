from __future__ import annotations

from pathlib import Path

from tests.ingest.conftest import SUBDIRS
from tokenwise.ingest.loader import is_doc_page, iter_markdown


def test_iter_markdown_only_renderable_docs_sorted(repo: Path) -> None:
    paths = [d.source_path for d in iter_markdown(repo, SUBDIRS)]
    assert paths == [
        "content/en/docs/concepts/demo/_index.md",
        "content/en/docs/concepts/demo/shortcodes.md",
        "content/en/docs/tasks/demo-task.md",
    ]
    # headless snippets, examples, includes and glossary are not documents
    assert not any("included" in p or "glossary" in p for p in paths)


def test_front_matter_split(repo: Path) -> None:
    doc = next(d for d in iter_markdown(repo, SUBDIRS) if d.source_path.endswith("shortcodes.md"))
    assert doc.front_matter["title"] == "Shortcode Demo"
    assert not doc.text.lstrip().startswith("---")


def test_missing_subdir_is_ignored(repo: Path) -> None:
    assert list(iter_markdown(repo, ["content/en/docs/nope"])) == []


def test_is_doc_page_rules() -> None:
    assert is_doc_page(Path("content/en/docs/a.md"), {})
    assert not is_doc_page(Path("content/en/docs/a.md"), {"headless": True})
    assert not is_doc_page(Path("content/en/docs/a.md"), {"_build": {"render": "never"}})
    assert not is_doc_page(Path("content/en/docs/tasks/included/x.md"), {})
