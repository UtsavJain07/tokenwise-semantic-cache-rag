"""Index manifest: which collection / corpus_version the serving pipeline should use."""

from __future__ import annotations

import os
from pathlib import Path

from tokenwise.core.errors import RetrievalError
from tokenwise.core.models import IndexManifest


def read_manifest(path: Path | str) -> IndexManifest:
    path = Path(path)
    if not path.exists():
        raise RetrievalError(f"no index manifest at {path}; run `uv run python -m tokenwise.ingest`")
    return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_manifest(path: Path | str, m: IndexManifest) -> None:
    """Atomic write (tmp file + rename) so readers never see a partial manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(m.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
