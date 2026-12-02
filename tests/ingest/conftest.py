from __future__ import annotations

from pathlib import Path

import pytest

from tokenwise.ingest.loader import load_raw
from tokenwise.ingest.parser import ParsedDoc, parse

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "repo"
URL_BASE = "https://kubernetes.io/docs/"
SUBDIRS = ["content/en/docs/concepts", "content/en/docs/tasks"]


@pytest.fixture
def repo() -> Path:
    return FIXTURE_REPO


@pytest.fixture
def demo_doc() -> ParsedDoc:
    path = FIXTURE_REPO / "content/en/docs/concepts/demo/shortcodes.md"
    return parse(load_raw(FIXTURE_REPO, path), URL_BASE, FIXTURE_REPO)
