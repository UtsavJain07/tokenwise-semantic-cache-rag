# Model benchmark (live)

Generated 2026-10-23T13:18:05+00:00 by `scripts/bench_models.py --runs 1`; 9 live calls. Prompt: system + ~1.3k-token RAG context (o200k content tokens shown). Streaming.

| tier | model | effort | max_tokens | runs | TTFT ms | total ms | completion tok | reasoning tok | output tok | tok/s | est prompt | actual prompt | content tok | est err | suggested prompt_overhead | finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t0 | gpt-oss-20b | low | 768 | 1/1 | 475 | 647 | 130 | 92 | 38 | 200.8 | 1482 | 1482 | 1408 | +0.0% | 71 | stop |
| t1 | gpt-oss-120b | low | 768 | 1/1 | 729 | 870 | 172 | 89 | 83 | 197.8 | 1482 | 1482 | 1408 | +0.0% | 71 | stop |
| t2 | gpt-oss-120b | medium | 1536 | 1/1 | 1237 | 1410 | 413 | 321 | 92 | 292.8 | 1482 | 1482 | 1408 | +0.0% | 71 | stop |
| fallback | qwen3.8-27b | - | 768 | 1/1 | 229 | 1224 | 498 | 0 | 498 | 406.8 | 1421 | 1549 | 1408 | -8.3% | 141 | stop |
| fallback | gemini-3.5-flash-lite | - | 768 | 1/1 | 1302 | 1464 | 47 | 0 | 47 | 32.1 | 1482 | 1532 | 1408 | -3.3% | 124 | stop |

p90 completion tokens per case (from these runs; use the request log for real traffic):

- t0 gpt-oss-20b/low: p90 completion = 130
- t1 gpt-oss-120b/low: p90 completion = 172
- t2 gpt-oss-120b/medium: p90 completion = 413
- fallback qwen3.8-27b/-: p90 completion = 498
- fallback gemini-3.5-flash-lite/-: p90 completion = 47

Sample answers:

- gpt-oss-20b: 'The controller that retries the most times before emitting a Warning event is the **Ingress controller**, which retries **11 times** [5][8].'
- gpt-oss-120b: 'The highest retry count mentioned is **11 retries**. This occurs for:  * the **Ingress controller** (watching Pod resources) – 11 retries before a Warning event'
- gpt-oss-120b: 'The highest retry count mentioned is **11 retries**. This occurs for both:  * the **Ingress controller** – it retries up to 11 times before emitting a Warning e'
- qwen3.8-27b: 'Based on the provided documents, the **Ingress controller** retries the most times before emitting a Warning event, with a maximum of **11** retries.  This is s'
- gemini-3.5-flash-lite: 'Based on the provided documents, both the Deployment controller (watching changes to Pod resources) and the Ingress controller (watching changes to Pod resource'

## TPM reservation experiment (Groq gpt-oss-20b, prompt 'Say ok.')

Each call waits for the token window to refill first; `used` = limit − remaining as reported in that call's response headers (for streams, headers arrive before generation).

| mode | max_tokens | prompt | completion | remaining | used in window | prompt+max_tokens |
|---|---|---|---|---|---|---|
| stream | 256 | 74 | 22 | 7588 | 412 | 330 |
| stream | 2048 | 74 | 22 | 7796 | 204 | 2122 |
| complete | 256 | 74 | 22 | 7691 | 309 | 330 |
| complete | 2048 | 74 | 22 | 7796 | 204 | 2122 |

- stream: used(2048) − used(256) = -208 tokens → max_tokens NOT reserved (actual usage counted).
- complete: used(2048) − used(256) = -105 tokens → max_tokens NOT reserved (actual usage counted).
