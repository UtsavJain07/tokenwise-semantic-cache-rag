# TokenWise interfaces and invariants

The internal contracts between TokenWise's modules: shared vocabulary, and the embedding, prompt, cache, LLM, router,
observability, API and eval contracts. Code comments cite these sections (for example `CONTRACTS §5`).

Project root: the repository root. Python 3.12, `uv`. Run everything from the project root.
**Deployment is out of scope.** Only the local `full` profile (docker compose) and the `test` profile (fakes) matter.

## 0. Conventions
1. **Shared core:** `src/tokenwise/core/*`, `src/tokenwise/observability/context.py`, `src/tokenwise/testing/fakes.py`,
   `tests/conftest.py`, `tests/contracts/*`, `config/*`, `pyproject.toml`, `Makefile`, `docker-compose.yml`. Every
   package depends on them and `tests/contracts` pins their semantics, so change them deliberately.
2. **Module boundaries:** §1 maps each module to its paths.
3. Never print or log API keys. `.env` holds `GROQ_API_KEY`, `GEMINI_API_KEY`.
4. **Dependencies** are pinned in `pyproject.toml` / `uv.lock`. Gotchas: qdrant-client: use `query_points` (`search()`
   is gone); redis-py's search module is at `redis.commands.search.index_definition`; fastapi has `fastapi.sse`;
   tiktoken has `o200k_base` and `o200k_harmony`; pytest-asyncio runs with `asyncio_mode=auto`.
5. **Lint/format:** `make lint` (ruff). **Tests:** `make test-unit`, or `uv run pytest -q tests/<pkg>` for one package.
6. Unit tests use fakes (`tokenwise.testing.fakes`) and the `settings` fixture (test profile). Tests needing docker are
   marked `@pytest.mark.integration` (auto-skipped if qdrant:6333/redis:6379 are down).
   Tests calling real LLM APIs are marked `@pytest.mark.live` and excluded by default.
7. **Live API calls are budgeted** (free tiers only): `tests/eval/test_live_eval.py` and
   `scripts/{smoke_test,bench_models}.py` cap their own call counts.
8. **openai SDK + respx:** construct `AsyncOpenAI(api_key=..., base_url=..., max_retries=0, http_client=httpx.AsyncClient(...))`
   — without `http_client`, respx cannot intercept (openai 3.x uses httpx2 internally).
9. **Never import `locust` from tests or from `src/`** (it monkeypatches ssl → RecursionError). Run it as a CLI only.
10. Model/tokenizer caches stay in `.cache/` (set in `tokenwise/__init__.py`): always `import tokenwise` first.
11. Python style: type hints everywhere, async for I/O, CPU-bound work (embedding, cross-encoder) via
    `asyncio.get_running_loop().run_in_executor(executor, ...)` with a dedicated single-thread executor per model.

## 1. Module map
| Module | Paths |
|-------|------|
| L core + wiring | core, config, fakes, contracts, `src/tokenwise/pipeline.py`, `src/tokenwise/container.py`, `src/tokenwise/__main__.py` |
| A ingest/retrieval/generation | `src/tokenwise/ingest/**`, `src/tokenwise/retrieval/**`, `src/tokenwise/generation/**`, `scripts/download_corpus.py`, `tests/{ingest,retrieval,generation}/**` |
| B LLM layer | `src/tokenwise/llm/**`, `scripts/{smoke_test,bench_models,burst}.py`, `tests/llm/**` |
| C cache | `src/tokenwise/cache/**`, `tests/cache/**` |
| D router | `src/tokenwise/router/**`, `eval/train_router.py`, `eval/pareto.py`, `tests/router/**` |
| E observability/API/web | `src/tokenwise/observability/{metrics,request_log,logging,stats}.py`, `src/tokenwise/api/**`, `web/**`, `tests/{api,observability}/**` |
| F eval | `eval/**` except D's two files, `tests/eval/**` |
| G load test + dashboards | `loadtest/**`, `dashboards/grafana/json/**`, `tests/loadtest/**` |

## 2. Vocabulary
- `ServePath` = `cache_exact | cache_semantic | llm | llm_escalated | llm_fallback | error`.
- Tiers (config `router.tiers`): **t0 = gpt-oss-20b/low (max_tokens 768), t1 = gpt-oss-120b/low (768),
  t2 = gpt-oss-120b/medium (1536)**. Baselines: **B1 = always t2, B2 = always t0, B3 = always t1**.
- Model aliases (config `models`): `gpt-oss-20b`, `gpt-oss-120b`, `qwen3.8-27b` (Groq), `gemini-3.5-flash-lite`,
  `gemini-3.5-flash` (Gemini OpenAI-compat), `gemma-4-31b-it` (Gemini **native** API — the OpenAI-compat endpoint 500s).
- Failover chains: `gpt-oss-120b → qwen3.8-27b → gemini-3.5-flash-lite`; `gpt-oss-20b → qwen3.8-27b → gemini-3.5-flash-lite`.
  20b must never fail over to 120b.
- `corpus_version` = `sha256_hex(commit, parser_version, canonical_json(chunking), embed_model)[:16]`.
  Qdrant collection = `f"{collection_prefix}_{corpus_version}"`. Manifest JSON at `retrieval.manifest_path`.

## 3. Embeddings (module A implements; every module relies on it)
- `FastEmbedEmbedder.embed(texts, kind)` → `(n, 384) float32`, L2-normalized.
  - `kind="query"`: prepend `retrieval.query_prefix` (fastembed does NOT add it) — used for **retrieval**.
  - `kind="similarity"`: raw text — used for **query↔query cache similarity** and τ tuning.
  - `kind="passage"`: raw `Chunk.embed_text()` — used at ingestion.
- Pipeline calls `embed([q, q], ...)` twice-in-one is not possible with different kinds, so it calls
  `embed([q], "query")` and `embed([q], "similarity")` (each ~10 ms).

## 4. Prompt & citation contract (module A: `generation/`)
- Context block per chunk: `<doc n="{n}" title="{title}" url="{url}">\n{text}\n</doc>` (n is 1-based).
- The model must cite as `[n]`; parser also accepts `【n】`, `[doc-n]`, `【doc-n】`, `[n, m]`.
- Refusal sentinel (exact): `REFUSAL_SENTINEL = "I don't know based on the provided documentation."`
- `sources` returned to users = cited chunks (`cited=True`); if none cited, all retrieved chunks with `cited=False`.
- `fit_context()` trims chunks (lowest rank first) so the context fits `retrieval.context_token_budget` tokens.
- `prompt_version` (config) is part of cache keys and recording fingerprints. Bump it whenever the prompt changes.

## 5. Cache contract (module C)
- L1 key: `tw:{ns}:l1:{cv}:{pv}:{sha256_hex(normalized)[:32]}` → JSON `CacheEntry`, `EX ttl_s`.
- L2 hash: `tw:{ns}:l2:{entry_id}`, `entry_id = sha256_hex(normalized, cv, pv)[:32]`; fields `vec` (FLOAT32 LE bytes),
  `cv` TAG, `pv` TAG, `created_at` NUMERIC, `entry` (JSON); `EXPIRE ttl_s`.
- Index `tw:{ns}:l2idx` ON HASH PREFIX `tw:{ns}:l2:` HNSW COSINE DIM 384 (M, EF_CONSTRUCTION from config).
  Query: `(@cv:{$cv} @pv:{$pv})=>[KNN $k @vec $B AS dist]` DIALECT 2, `.paging(0,k)`; **similarity = 1 − dist**.
- Lookup: L1 exact → L2 KNN(k=knn_k) → keep sim ≥ τ → (if verifier enabled) score pairs (query, candidate.query) after
  abbreviation expansion; accept first with score ≥ verifier_threshold. Return all rejected candidates with reasons.
- Write policy (all must hold): path in `cache.write_paths`; finish_reason == "stop"; not refusal; ≥ min_citations
  cited sources; len(answer) ≥ min_answer_chars; not options.no_cache_write; no `no_cache_patterns` match.
- Cache errors never break a request: the pipeline catches `CacheError` → miss (+ metric).
- Verifier: fastembed `TextCrossEncoder.add_custom_model(model=..., sources=ModelSource(hf="cross-encoder/quora-distilroberta-base"),
  model_file="onnx/model_qint8_arm64.onnx")`, score = sigmoid(logit). It does not know "PVC" → expand K8s abbreviations
  (pvc→persistentvolumeclaim, pv→persistentvolume, hpa→horizontalpodautoscaler, ns→namespace, svc→service, cm→configmap,
  sa→serviceaccount, ds→daemonset, sts→statefulset, deploy→deployment, rs→replicaset, crd→customresourcedefinition,
  k8s→kubernetes, …) before scoring.

## 6. LLM layer contract (module B)
- Everything above the provider is `LLMClient` (`complete`, `stream`, `aclose`).
- Stack used by the pipeline: `ResilientLLMClient(inner=ProviderRouterClient(...))` — limiter + retries + failover.
- Groq: read `x-ratelimit-*` via `with_raw_response` (works for streams). `*-requests` = per DAY, `*-tokens` = per MINUTE,
  resets are Go durations (`"1m26.4s"`, `"457ms"`). Groq reserves `prompt + max_tokens` against TPM.
- Usage: `completion_tokens_details.reasoning_tokens` (Groq); streaming usage arrives twice (finish chunk +
  final `choices=[]` chunk, also in `x_groq.usage`) → keep last non-null. Gemini compat: no reasoning count, no headers,
  cumulative usage per chunk. Gemma native: `usageMetadata.{promptTokenCount,candidatesTokenCount,thoughtsTokenCount}`;
  drop parts with `"thought": true`.
- Groq gpt-oss: `reasoning_effort` is a top-level param; reasoning text in `message.reasoning` / `delta.model_extra["reasoning"]`.
- Token estimate: tiktoken `o200k_base` over message contents + `prompt_overhead_tokens` + `per_message_overhead_tokens`
  × (n_messages − 1), × `token_estimate_ratio`, × `limiter.safety_factor`.
- Errors → typed (`core/errors.py`). Groq error body is a dict; Gemini error body is a **list** `[{"error": {...}}]`.
  Daily exhaustion (body mentions "per day"/"TPD"/"RPD"/`PerDay`) → `QuotaExhausted`; other 429 → `RateLimited`;
  413 → `RequestTooLarge`; 5xx/timeout/connection → `ProviderUnavailable`; other 4xx → `ProviderBadRequest`.
- Fail over on: QuotaExhausted, RateLimited (when wait > `limiter.max_queue_wait_s`), ProviderUnavailable after retries,
  EmptyCompletion, RequestTooLarge (if next model fits). Never on ProviderBadRequest. No failover after the first
  streamed token has been yielded.
- Retries: ≤ `retry.max_attempts` per model, full jitter `U(0, min(max_delay, base·2^i))`, honour `retry-after`,
  cap total wait at `retry.max_total_wait_s`. SDK `max_retries=0`.

## 7. Router contract (module D)
- `Router.route(ctx) -> RouteDecision` with `tier`, `model`, `reasoning_effort` filled from the tier config.
- `build_router(settings, quota, count_tokens) -> Router` honours `router.mode` and wraps with `QuotaAwareRouter`
  when `router.quota_aware`. `QueryOptions.force_tier` → router="forced". `QueryOptions.router` overrides mode per request.
- Cascade: `RouteDecision(router="cascade", tier=small, escalate_to=large_tier)`; pipeline uses an `Escalator`.

## 8. Observability contract (module E)
Metric names (Prometheus, labels in braces — never put query text or request ids in labels):
`tw_requests_total{path,tier}`, `tw_request_latency_seconds{path}` (histogram), `tw_stage_latency_seconds{stage}`
(histogram), `tw_llm_tokens_total{model,kind}` (kind=prompt|reasoning|output), `tw_estimated_usd_total{model}`,
`tw_counterfactual_usd_total`, `tw_cache_lookups_total{layer,outcome}`, `tw_cache_writes_total{written,reason}`,
`tw_llm_attempts_total{model,outcome}`, `tw_ratelimit_wait_seconds{model}` (histogram),
`tw_quota_remaining{model,kind}` (gauge, kind=tpm|rpd|tpd), `tw_failovers_total{from_model,to_model}`,
`tw_route_decisions_total{router,tier}`, `tw_token_estimate_error_ratio{model}` (histogram), `tw_errors_total{type}`.

## 9. API contract (module E)
- `POST /v1/query` body `{"query": str(1..max_query_chars), "options": QueryOptions}` → `QueryResult` JSON.
- `POST /v1/query/stream` same body → `text/event-stream`, frames `event: <name>\ndata: <json>\n\n` with events
  `start{request_id}`, `route{path,tier,model,cache}`, `token{delta}`, `final{QueryResult}`, `error{type,message,request_id,retry_after_s}`.
  (Browser uses `fetch` + ReadableStream because EventSource cannot POST.)
- Errors: JSON `{"error": {"type","message","request_id","retry_after_s"}}`; AllModelsFailed → 503 + `Retry-After`;
  validation → 422; other → 500.
- `GET /healthz` → `{"status": "ok"|"degraded", "checks": {...}}` (200/503). `GET /metrics`. `GET /v1/stats` → `LiveStats`.
  `GET /` → `web/index.html`; `GET /stats` → `web/stats.html`; static files under `/static`.
- `create_app(settings, service: QueryService, *, metrics, request_log, quota) -> FastAPI`.

## 10. Eval contract (module F)
- Recording store (SQLite, PK = `LLMRequest.fingerprint()`), `RecordingLLMClient` (record), `ReplayLLMClient` (strict
  replay; optional proxy replay by `(model, effort, intent_id)` via ContextVar `current_intent`).
- Datasets in `data/eval/`: `questions.jsonl` (EvalQuestion), `pairs.jsonl` (CachePair), `traffic_{seed}.jsonl`.
- Judge = `gemma-4-31b-it` (native API, slow ~30 s/call → batch with concurrency ≤ 4), cross-check `qwen3.8-27b`.
- Benchmark replay must make **0 live API calls**; uses `FakeClock`, cache namespace `bench-{run_id}`.

## Change log
- 2026-10-23 v1: initial contracts.
- 2026-10-23 v2: `RouteDecision.threshold` added; `core.textutil.REFUSAL_SENTINEL` added (import it instead of redefining). `CASCADE_JSON_SCHEMA` (router.cascade) is a bare JSON Schema: the LLM client wraps it as `{"type":"json_schema","json_schema":{"name":...,"schema":...,"strict":true}}`.
- 2026-10-23 v3: the PIPELINE records metrics + request log (API `record_requests=False`); pipeline reuses the API's X-Request-ID; `RequestLogRow.ts` = unix wall seconds; `tw_token_estimate_error_ratio` = estimated/actual; cache similarity vectors embed `expand_abbreviations(q)` (`cache.expand_for_similarity`).
- 2026-10-23 v4: judge = gemini-3.5-flash-lite (Gemma native 500s); qwen/flash token_estimate_ratio 1.09; Groq headers track ACTUAL usage while admission checks prompt+max_tokens (keep reserving max_tokens); CacheMeta.matched_{intent_id,model,tier}.
