"""Fetch the pinned kubernetes/website corpus: sparse (cone) + shallow + blob-filtered git checkout."""

from __future__ import annotations

import subprocess
from pathlib import Path

from tokenwise.core.config import CorpusCfg


def _git(raw_dir: Path, *args: str, capture: bool = False) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=raw_dir,
        check=True,
        text=True,
        capture_output=capture,
    )
    return (res.stdout or "").strip() if capture else ""


def current_commit(raw_dir: Path) -> str | None:
    if not (raw_dir / ".git").exists():
        return None
    try:
        return _git(raw_dir, "rev-parse", "HEAD", capture=True)
    except subprocess.CalledProcessError:
        return None


def sparse_paths(corpus: CorpusCfg) -> list[str]:
    return [*corpus.subdirs, *corpus.extra_subdirs]


def is_complete(corpus: CorpusCfg) -> bool:
    raw = Path(corpus.raw_dir)
    if current_commit(raw) != corpus.commit:
        return False
    return all((raw / d).is_dir() for d in sparse_paths(corpus)) and (raw / "hugo.toml").exists()


def download_corpus(corpus: CorpusCfg, quiet: bool = False) -> Path:
    """Fetch `corpus.repo` at `corpus.commit` into `corpus.raw_dir`. Returns the raw dir."""
    raw = Path(corpus.raw_dir)
    if is_complete(corpus):
        if not quiet:
            print(f"corpus already at {corpus.commit[:12]} in {raw}")
        return raw
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / ".git").exists():
        _git(raw, "init", "-q")
        _git(raw, "remote", "add", "origin", corpus.repo)
    # cone mode always includes files at the repo root (hugo.toml lives there).
    _git(raw, "sparse-checkout", "init", "--cone")
    _git(raw, "sparse-checkout", "set", *sparse_paths(corpus))
    if not quiet:
        print(f"fetching {corpus.repo} @ {corpus.commit[:12]} ...")
    _git(raw, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", corpus.commit)
    _git(raw, "checkout", "-q", "FETCH_HEAD")
    head = current_commit(raw)
    if head != corpus.commit:
        raise RuntimeError(f"checkout ended at {head}, expected {corpus.commit}")
    if not quiet:
        n_md = sum(1 for d in corpus.subdirs for _ in (raw / d).rglob("*.md"))
        print(f"done: {n_md} markdown files under {corpus.subdirs}")
    return raw
