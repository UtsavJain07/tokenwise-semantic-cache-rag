"""LIVE model benchmark (real API calls — free tier, uses quota). Writes results/bench_models.md.

    uv run python scripts/bench_models.py --runs 1                 # 5 bench calls + 4 TPM-experiment calls
    uv run python scripts/bench_models.py --runs 3 --include-gemma

Per (model, effort, max_tokens): streamed RAG-shaped prompt (~1.3k tokens of context) → TTFT, total latency,
completion / reasoning tokens, tokens/s, our prompt estimate vs the provider's prompt_tokens, and a suggested
`prompt_overhead_tokens`. TPM-reservation experiment (Groq): does `x-ratelimit-remaining-tokens` drop by
prompt+max_tokens (reservation) or by actual usage? Compares max_tokens 256 vs 2048, streamed and not.
Never calls gemini-3.5-flash (tiny daily quota).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smoke_test import BudgetExceeded, CountingClient  # noqa: E402

import tokenwise  # noqa: E402,F401
from tokenwise.core.clock import SystemClock  # noqa: E402
from tokenwise.core.config import Settings, load_settings  # noqa: E402
from tokenwise.core.errors import LLMError  # noqa: E402
from tokenwise.core.models import ChatMessage, LLMRequest, LLMResponse  # noqa: E402
from tokenwise.llm.headers import parse_duration  # noqa: E402
from tokenwise.llm.openai_compat import OpenAICompatClient  # noqa: E402
from tokenwise.llm.provider_client import ProviderRouterClient  # noqa: E402
from tokenwise.llm.tokens import TokenEstimator, count_tokens, effective_message_count  # noqa: E402

FORBIDDEN = {"gemini-3.5-flash"}
DEFAULT_CASES = [  # (label, model, effort, max_tokens) — mirrors router tiers t0/t1/t2 + failover models
    ("t0", "gpt-oss-20b", "low", 768),
    ("t1", "gpt-oss-120b", "low", 768),
    ("t2", "gpt-oss-120b", "medium", 1536),
    ("fallback", "qwen3.8-27b", None, 768),
    ("fallback", "gemini-3.5-flash-lite", None, 768),
]
GEMMA_CASE = ("judge", "gemma-4-31b-it", None, 2048)

SYSTEM = (
    "You are a Kubernetes documentation assistant. Answer ONLY from the provided documents. Cite sources as [n]. "
    "If the answer is not in the documents, reply exactly: I don't know based on the provided documentation."
)
_OBJS = [
    "Pod",
    "Deployment",
    "Service",
    "ConfigMap",
    "StatefulSet",
    "DaemonSet",
    "Ingress",
    "PersistentVolumeClaim",
    "HorizontalPodAutoscaler",
    "NetworkPolicy",
]
_VERBS = ["schedules", "reconciles", "exposes", "mounts", "scales", "restricts", "replicates", "routes"]


def rag_prompt(seed: int = 7, target_tokens: int = 1300) -> str:
    rnd = random.Random(seed)
    docs, n = "", 1
    while count_tokens(docs) < target_tokens:
        o, o2 = rnd.sample(_OBJS, 2)
        text = (
            f"The {o} controller {rnd.choice(_VERBS)} workloads by watching the API server for changes to {o2} "
            f"resources. When desired state diverges from observed state, the kubelet on node-{rnd.randint(1, 40)} "
            f"reports status back, and the controller-manager retries with exponential backoff up to "
            f"{rnd.randint(3, 12)} times before emitting a Warning event. Operators commonly set requests of "
            f"{rnd.randint(100, 900)}m CPU and {rnd.randint(128, 2048)}Mi memory for such workloads."
        )
        docs += f'<doc n="{n}" title="{o} controller" url="https://kubernetes.io/docs/{o.lower()}/">\n{text}\n</doc>\n'
        n += 1
    return f"Documents:\n{docs}\nQuestion: Which controller retries the most times before emitting a Warning event, and how many times?"


@dataclass
class Row:
    label: str
    model: str
    effort: str | None
    max_tokens: int
    ttft_ms: list[float] = field(default_factory=list)
    total_ms: list[float] = field(default_factory=list)
    completion: list[int] = field(default_factory=list)
    reasoning: list[int] = field(default_factory=list)
    output: list[int] = field(default_factory=list)
    est_prompt: list[int] = field(default_factory=list)
    actual_prompt: list[int] = field(default_factory=list)
    content_tokens: int = 0
    n_messages: int = 2
    per_msg: int = 0
    finishes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    sample: str = ""


def _med(xs: list[float] | list[int]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def _p90(xs: list[int]) -> int | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]


def _fmt(v: float | None, nd: int = 0) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


async def bench_case(
    client: CountingClient, est: TokenEstimator, settings: Settings, case: tuple, runs: int
) -> Row:
    label, model, effort, max_tokens = case
    cfg = settings.model(model)
    req = LLMRequest(
        model=model,
        messages=(ChatMessage(role="system", content=SYSTEM), ChatMessage(role="user", content=rag_prompt())),
        reasoning_effort=effort,
        max_tokens=max_tokens,
        purpose="bench",
    )
    row = Row(label, model, effort, max_tokens)
    row.content_tokens = sum(est.count(m.content) for m in req.messages)
    row.n_messages = effective_message_count(req, cfg)
    row.per_msg = cfg.per_message_overhead_tokens
    for _ in range(runs):
        t0 = time.perf_counter()
        final: LLMResponse | None = None
        try:
            async for c in client.stream(req):
                if c.final is not None:
                    final = c.final
        except LLMError as e:
            row.errors.append(f"{type(e).__name__}: {str(e)[:120]}")
            continue
        total = (time.perf_counter() - t0) * 1000
        assert final is not None
        row.total_ms.append(total)
        if final.ttft_ms is not None:
            row.ttft_ms.append(final.ttft_ms)
        row.completion.append(final.usage.completion_tokens)
        row.reasoning.append(final.usage.reasoning_tokens)
        row.output.append(final.usage.output_tokens)
        row.est_prompt.append(est.estimate_prompt_raw(req))
        row.actual_prompt.append(final.usage.prompt_tokens)
        row.finishes.append(final.finish_reason)
        row.sample = final.text[:160].replace("\n", " ")
    return row


@dataclass
class TpmObs:
    mode: str
    max_tokens: int
    prompt_tokens: int
    completion_tokens: int
    limit: float | None
    remaining: float | None
    reset_tokens_s: float | None

    @property
    def used(self) -> float | None:
        return None if self.limit is None or self.remaining is None else self.limit - self.remaining


async def tpm_experiment(settings: Settings, budget: CountingClient) -> list[TpmObs]:
    """Same tiny prompt; max_tokens 256 vs 2048; wait for the TPM window to refill between calls."""
    clock = SystemClock()
    groq = OpenAICompatClient(settings, "groq", clock)
    obs: list[TpmObs] = []
    wait_s = 0.0
    try:
        for mode in ("stream", "complete"):
            for mt in (256, 2048):
                if wait_s > 0:
                    print(f"  waiting {wait_s:.1f}s for the TPM window to refill …")
                    await asyncio.sleep(wait_s)
                req = LLMRequest(
                    model="gpt-oss-20b",
                    messages=(ChatMessage(role="user", content="Say ok."),),
                    reasoning_effort="low",
                    max_tokens=mt,
                    purpose="bench",
                )
                budget._bump(req)
                params = groq.build_params(req, settings.model("gpt-oss-20b"))
                if mode == "stream":
                    params.update(stream=True, stream_options={"include_usage": True})
                raw = await groq._client.chat.completions.with_raw_response.create(**params)
                headers = raw.headers
                parsed = raw.parse()
                usage = None
                if mode == "stream":
                    async for ch in parsed:
                        if ch.usage is not None:
                            usage = ch.usage
                else:
                    usage = parsed.usage
                lim = headers.get("x-ratelimit-limit-tokens")
                rem = headers.get("x-ratelimit-remaining-tokens")
                reset = headers.get("x-ratelimit-reset-tokens")
                o = TpmObs(
                    mode,
                    mt,
                    usage.prompt_tokens if usage else 0,
                    usage.completion_tokens if usage else 0,
                    float(lim) if lim else None,
                    float(rem) if rem else None,
                    parse_duration(reset) if reset else None,
                )
                obs.append(o)
                print(
                    f"  {mode:8s} max_tokens={mt:5d} prompt={o.prompt_tokens} completion={o.completion_tokens} "
                    f"remaining={o.remaining} used_in_window={o.used} reset={o.reset_tokens_s}"
                )
                wait_s = (o.reset_tokens_s or 0.0) + 1.5
    finally:
        await groq.aclose()
    return obs


def render(rows: list[Row], tpm: list[TpmObs], runs: int, calls: int) -> str:
    out = [
        "# Model benchmark (live)",
        "",
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} by `scripts/bench_models.py --runs {runs}`; "
        f"{calls} live calls. Prompt: system + ~1.3k-token RAG context (o200k content tokens shown). Streaming.",
        "",
        "| tier | model | effort | max_tokens | runs | TTFT ms | total ms | completion tok | reasoning tok | output tok | tok/s | est prompt | actual prompt | content tok | est err | suggested prompt_overhead | finish |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        tot, comp = _med(r.total_ms), _med(r.completion)
        tps = comp / (tot / 1000) if tot and comp else None
        est, act = _med(r.est_prompt), _med(r.actual_prompt)
        err = f"{(est - act) / act * 100:+.1f}%" if est and act else "-"
        overhead = act - r.content_tokens - r.per_msg * max(0, r.n_messages - 1) if act else None
        out.append(
            f"| {r.label} | {r.model} | {r.effort or '-'} | {r.max_tokens} | {len(r.total_ms)}/{len(r.total_ms) + len(r.errors)} "
            f"| {_fmt(_med(r.ttft_ms))} | {_fmt(tot)} | {_fmt(comp)} | {_fmt(_med(r.reasoning))} | {_fmt(_med(r.output))} "
            f"| {_fmt(tps, 1)} | {_fmt(est)} | {_fmt(act)} | {r.content_tokens} | {err} | {_fmt(overhead)} | {','.join(r.finishes) or '-'} |"
        )
    out += ["", "p90 completion tokens per case (from these runs; use the request log for real traffic):", ""]
    for r in rows:
        out.append(f"- {r.label} {r.model}/{r.effort or '-'}: p90 completion = {_p90(r.completion)}")
    errs = [(r.model, e) for r in rows for e in r.errors]
    if errs:
        out += ["", "Errors:", ""] + [f"- {m}: {e}" for m, e in errs]
    out += ["", "Sample answers:", ""] + [f"- {r.model}: {r.sample!r}" for r in rows if r.sample]
    if tpm:
        out += [
            "",
            "## TPM reservation experiment (Groq gpt-oss-20b, prompt 'Say ok.')",
            "",
            "Each call waits for the token window to refill first; `used` = limit − remaining as reported in that "
            "call's response headers (for streams, headers arrive before generation).",
            "",
            "| mode | max_tokens | prompt | completion | remaining | used in window | prompt+max_tokens |",
            "|---|---|---|---|---|---|---|",
        ]
        for o in tpm:
            out.append(
                f"| {o.mode} | {o.max_tokens} | {o.prompt_tokens} | {o.completion_tokens} | {_fmt(o.remaining)} "
                f"| {_fmt(o.used)} | {o.prompt_tokens + o.max_tokens} |"
            )
        by = {(o.mode, o.max_tokens): o for o in tpm}
        lines = []
        for mode in ("stream", "complete"):
            a, b = by.get((mode, 256)), by.get((mode, 2048))
            if a and b and a.used is not None and b.used is not None:
                d = b.used - a.used
                verdict = (
                    "reservation counts max_tokens"
                    if d > 1000
                    else "max_tokens NOT reserved (actual usage counted)"
                )
                lines.append(f"- {mode}: used(2048) − used(256) = {d:.0f} tokens → {verdict}.")
        out += [""] + lines
    return "\n".join(out) + "\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--models", nargs="*", help="restrict to these model aliases")
    ap.add_argument("--include-gemma", action="store_true")
    ap.add_argument("--skip-tpm-experiment", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_models.md"))
    args = ap.parse_args()

    settings = load_settings("full", config_dir=ROOT / "config")
    cases = [c for c in DEFAULT_CASES if not args.models or c[1] in args.models]
    if args.include_gemma:
        cases.append(GEMMA_CASE)
    cases = [c for c in cases if c[1] not in FORBIDDEN]
    need = len(cases) * args.runs + (0 if args.skip_tpm_experiment else 4)
    if need > args.budget:
        print(f"planned {need} live calls > budget {args.budget}; lower --runs or raise --budget")
        return 2
    clock = SystemClock()
    client = CountingClient(ProviderRouterClient(settings, clock), args.budget)
    est = TokenEstimator(settings)
    rows: list[Row] = []
    tpm: list[TpmObs] = []
    try:
        for case in cases:
            print(f"bench {case} …")
            rows.append(await bench_case(client, est, settings, case, args.runs))
        if not args.skip_tpm_experiment:
            print("TPM reservation experiment …")
            await asyncio.sleep(5)
            tpm = await tpm_experiment(settings, client)
    except BudgetExceeded as e:
        print(f"!! {e}")
    finally:
        await client.aclose()
    md = render(rows, tpm, args.runs, client.calls)
    _write(Path(args.out), md)
    print(md)
    print(f"wrote {args.out}; live calls used: {client.calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
