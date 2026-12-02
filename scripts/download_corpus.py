"""Download the pinned kubernetes/website corpus (sparse, shallow, blob-filtered).

Usage: uv run python scripts/download_corpus.py [--profile full]

Idempotent: if `corpus.raw_dir` is already a complete checkout of `corpus.commit`, nothing happens.
Only `corpus.subdirs + corpus.extra_subdirs` (plus repo-root files such as hugo.toml) are checked out.
"""

from __future__ import annotations

import argparse
import sys

import tokenwise  # noqa: F401  (sets cache env vars)
from tokenwise.core.config import load_settings
from tokenwise.ingest.corpus import download_corpus


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download the pinned Kubernetes docs corpus")
    ap.add_argument("--profile", default="full")
    args = ap.parse_args(argv)
    settings = load_settings(args.profile)
    download_corpus(settings.corpus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
