"""Resumable background recording jobs.

A job is a named list of `JobItem`s (one LLM request each). `JobRunner.run` records each item once
through `RecordingLLMClient`, writes `progress_dir/{name}.json` after every item, and:
  * skips items whose fingerprint is already recorded (so re-running resumes for free);
  * on `QuotaExhausted` pauses (status `paused`, `paused_until = resets_at`) and returns, so the
    job can be resumed after the daily reset;
  * on `RateLimited` / `AllModelsFailed` / `ProviderUnavailable` backs off and retries the item;
  * on other LLM errors marks the item failed and moves on.
Pass the *bare* provider client for the job's model — the runner never fails over across models.

CLI:  uv run python -m eval.jobs status [--dir results/jobs]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from eval.recording import RecordingLLMClient, RecordingStore, current_intent
from tokenwise.core.clock import SystemClock
from tokenwise.core.errors import (
    AllModelsFailed,
    LLMError,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
)
from tokenwise.core.models import LLMRequest
from tokenwise.core.protocols import Clock, LLMClient

log = logging.getLogger(__name__)

DEFAULT_PROGRESS_DIR = Path("results/jobs")


class JobItem(BaseModel):
    key: str
    request: LLMRequest
    intent_id: str | None = None


class JobStatus(BaseModel):
    name: str
    state: Literal["pending", "running", "paused", "done", "failed"] = "pending"
    total: int = 0
    done: int = 0  # recorded (now or before)
    recorded_now: int = 0
    skipped_existing: int = 0
    failed: int = 0
    failed_keys: list[str] = []
    retries: int = 0
    tokens_used: int = 0
    eta_s: float | None = None
    last_error: str | None = None
    paused_until: datetime | None = None
    started_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.done - self.failed)


class JobRunner:
    def __init__(
        self,
        llm: LLMClient,
        store: RecordingStore,
        progress_dir: Path | str = DEFAULT_PROGRESS_DIR,
        clock: Clock | None = None,
        *,
        max_retries_per_item: int = 5,
        base_backoff_s: float = 5.0,
        max_backoff_s: float = 120.0,
    ):
        self.recorder = RecordingLLMClient(llm, store)
        self.store = store
        self.progress_dir = Path(progress_dir)
        self.clock = clock or SystemClock()
        self.max_retries_per_item = max_retries_per_item
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s

    def progress_path(self, name: str) -> Path:
        return self.progress_dir / f"{name}.json"

    def _write(self, st: JobStatus) -> None:
        st.updated_at = self.clock.wall()
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        p = self.progress_path(st.name)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(st.model_dump_json(indent=2))
        tmp.replace(p)

    def _backoff(self, err: LLMError, attempt: int) -> float:
        hint = getattr(err, "retry_after_s", None)
        if hint:
            return min(self.max_backoff_s, float(hint))
        return min(self.max_backoff_s, self.base_backoff_s * (2**attempt))

    @staticmethod
    def _quota_from_all_failed(err: AllModelsFailed) -> bool:
        return bool(err.attempts) and all(a.outcome == "quota_exhausted" for a in err.attempts)

    async def run(
        self,
        name: str,
        items: Sequence[JobItem],
        concurrency: int = 1,
        stop_on_exhausted: bool = True,
    ) -> JobStatus:
        # de-duplicate by fingerprint (two keys with the same request need one call)
        uniq: dict[str, JobItem] = {}
        for it in items:
            uniq.setdefault(it.request.fingerprint(), it)
        st = JobStatus(name=name, state="running", total=len(uniq), started_at=self.clock.wall())
        pending: list[JobItem] = []
        for fp, it in uniq.items():
            if self.store.has(fp):
                st.done += 1
                st.skipped_existing += 1
            else:
                pending.append(it)
        self._write(st)
        if not pending:
            st.state = "done"
            st.eta_s = 0.0
            self._write(st)
            return st

        queue: asyncio.Queue[JobItem] = asyncio.Queue()
        for it in pending:
            queue.put_nowait(it)
        stop = asyncio.Event()
        t0 = self.clock.now()

        async def process(it: JobItem) -> None:
            attempt = 0
            while not stop.is_set():
                token = current_intent.set(it.intent_id)
                try:
                    resp = await self.recorder.complete(it.request)
                except QuotaExhausted as e:
                    await self._on_exhausted(st, e, e.resets_at, stop, stop_on_exhausted)
                    if stop.is_set():
                        queue.put_nowait(it)
                        return
                    continue
                except (RateLimited, AllModelsFailed, ProviderUnavailable) as e:
                    if isinstance(e, AllModelsFailed) and self._quota_from_all_failed(e):
                        await self._on_exhausted(st, e, None, stop, stop_on_exhausted)
                        if stop.is_set():
                            queue.put_nowait(it)
                            return
                        continue
                    st.last_error = f"{type(e).__name__}: {e}"
                    if attempt >= self.max_retries_per_item:
                        self._fail(st, it)
                        return
                    st.retries += 1
                    delay = self._backoff(e, attempt)
                    attempt += 1
                    self._write(st)
                    log.warning("job %s: %s on %s, backing off %.1fs", name, type(e).__name__, it.key, delay)
                    await self.clock.sleep(delay)
                    continue
                except LLMError as e:
                    st.last_error = f"{type(e).__name__}: {e}"
                    self._fail(st, it)
                    return
                finally:
                    current_intent.reset(token)
                st.done += 1
                st.recorded_now += 1
                st.tokens_used += resp.usage.total_tokens
                elapsed = self.clock.now() - t0
                left = st.total - st.done - st.failed
                st.eta_s = (elapsed / st.recorded_now) * left if st.recorded_now else None
                self._write(st)
                return

        async def worker() -> None:
            while not stop.is_set():
                try:
                    it = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                await process(it)

        await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
        # "failed" = finished but some items errored; re-running retries exactly those.
        st.state = "paused" if stop.is_set() else ("failed" if st.failed else "done")
        if st.state == "done":
            st.paused_until = None
            st.eta_s = 0.0
        self._write(st)
        return st

    def _fail(self, st: JobStatus, it: JobItem) -> None:
        st.failed += 1
        st.failed_keys.append(it.key)
        self._write(st)

    async def _on_exhausted(
        self,
        st: JobStatus,
        err: LLMError,
        resets_at: datetime | None,
        stop: asyncio.Event,
        stop_on_exhausted: bool,
    ) -> None:
        st.last_error = f"{type(err).__name__}: {err}"
        st.paused_until = resets_at
        if stop_on_exhausted or resets_at is None:
            stop.set()
            st.state = "paused"
            self._write(st)
            return
        wait = max(1.0, (resets_at - self.clock.wall()).total_seconds())
        self._write(st)
        log.warning("job %s: quota exhausted, sleeping %.0fs until %s", st.name, wait, resets_at)
        await self.clock.sleep(wait)
        st.paused_until = None


def load_status(path: Path) -> JobStatus:
    return JobStatus.model_validate_json(path.read_text())


def format_status(statuses: Sequence[JobStatus]) -> str:
    rows = ["name | state | done/total | failed | eta | paused_until | last_error", "-" * 72]
    for s in statuses:
        eta = f"{s.eta_s / 60:.0f}m" if s.eta_s else "-"
        err = (s.last_error or "")[:60]
        rows.append(
            f"{s.name} | {s.state} | {s.done}/{s.total} | {s.failed} | {eta} | {s.paused_until or '-'} | {err}"
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.jobs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_status = sub.add_parser("status", help="print all job progress files")
    p_status.add_argument("--dir", type=Path, default=DEFAULT_PROGRESS_DIR)
    p_status.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        files = sorted(Path(args.dir).glob("*.json"))
        if not files:
            print(f"no job progress files in {args.dir}")
            return 0
        statuses = [load_status(f) for f in files]
        if args.json:
            print(json.dumps([s.model_dump(mode="json") for s in statuses], indent=2))
        else:
            print(format_status(statuses))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
