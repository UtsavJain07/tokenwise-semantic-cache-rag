"""Quora Question Pairs (GLUE validation split, ~9 MB parquet) as public cache-threshold tuning data.

uv run python -m eval.qqp --n 4000      # downloads once into .cache/huggingface, caches data/eval/qqp_pairs.jsonl
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.datasets import CachePair, read_jsonl, write_jsonl

QQP_PARQUET = "hf://datasets/nyu-mll/glue/qqp/validation-00000-of-00001.parquet"
DEFAULT_CACHE = Path("data/eval/qqp_pairs.jsonl")


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    """Indirection so tests can monkeypatch `eval.qqp.load_dataset` and `datasets` imports lazily."""
    from datasets import load_dataset as _load_dataset

    return _load_dataset(*args, **kwargs)


def _to_frame(ds: Any) -> pd.DataFrame:
    if isinstance(ds, pd.DataFrame):
        return ds
    if hasattr(ds, "to_pandas"):
        return ds.to_pandas()
    return pd.DataFrame(list(ds))


def load_qqp(
    n: int = 4000,
    seed: int = 0,
    cache_path: Path | str | None = DEFAULT_CACHE,
    refresh: bool = False,
) -> list[CachePair]:
    """Balanced sample (n/2 duplicates, n/2 non-duplicates); half `qqp_tune`, half `qqp_test`
    (stratified by label). Cached as JSONL; the cache is reused when it holds exactly `n` pairs."""
    if cache_path is not None and not refresh:
        cached = read_jsonl(cache_path, CachePair)
        if len(cached) == n:
            return cached

    ds = load_dataset("parquet", data_files={"validation": QQP_PARQUET}, split="validation")
    df = _to_frame(ds)
    df = df[(df["question1"].astype(str).str.strip() != "") & (df["question2"].astype(str).str.strip() != "")]
    if "idx" not in df.columns:
        df = df.assign(idx=np.arange(len(df)))
    rng = np.random.default_rng(seed)
    per_label = n // 2
    out: list[CachePair] = []
    for label in (1, 0):
        sub = df[df["label"] == label]
        k = min(per_label, len(sub))
        take = sub.iloc[np.sort(rng.choice(len(sub), size=k, replace=False))]
        order = rng.permutation(k)
        n_tune = k // 2
        for rank, row_i in enumerate(order):
            row = take.iloc[int(row_i)]
            out.append(
                CachePair(
                    pair_id=f"qqp_{int(row['idx'])}",
                    a=str(row["question1"]).strip(),
                    b=str(row["question2"]).strip(),
                    label=int(label),  # type: ignore[arg-type]
                    kind="qqp",
                    qid=None,
                    split="qqp_tune" if rank < n_tune else "qqp_test",
                    status="accepted",
                )
            )
    out.sort(key=lambda p: (p.split, p.pair_id))
    if cache_path is not None:
        write_jsonl(cache_path, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.qqp")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    pairs = load_qqp(args.n, args.seed, args.out, refresh=args.refresh)
    pos = sum(p.label for p in pairs)
    print(f"{len(pairs)} QQP pairs ({pos} duplicates) → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
