# Running it in production

## Deployment shape

```
             ┌──────────────┐
 clients ──► │ load balancer│──► api replicas (stateless, 1 uvicorn worker each)
             └──────────────┘          │  models loaded in memory (~200 MB)
                                       ▼
                              Postgres + pgvector (primary)
                                       ▲
 scheduler / queue ──► ingestion worker(s)  (same image, `rag ingest ...`)
```

- **API replicas are stateless.** Scale them horizontally. Each worker process loads its own copy of the embedding and reranker models, so run one worker per container and scale the number of replicas.
- **Separate ingestion from serving.** Run ingestion as a cron job or queue worker that uses the same image. A large re-index then can't take CPU away from queries.
- **Readiness vs liveness.** Point the load balancer at `/readyz`, which checks the database. Point container restarts at `/healthz`, which only checks the process. If you swap them, a database blip restarts every API pod at once.
- **Bake models into the image** (see the `Dockerfile`). Start-up then never depends on reaching the model hub, and every replica runs identical weights.

## Sizing rules of thumb

| Resource | Estimate |
|---|---|
| Vector storage | `chunks × dim × 4 bytes`. One million 384-d chunks ≈ 1.5 GB, plus about the same again for the HNSW graph |
| Postgres RAM | Keep the HNSW index in memory. If it doesn't fit, latency jumps by orders of magnitude |
| Retrieval latency (CPU) | embed ≈ 5–15 ms, vector search ≈ 2–10 ms, keyword search ≈ 1–5 ms, rerank of 20 ≈ 30–80 ms |
| End-to-end latency | Dominated by generation, typically 1–4 s. Stream the response if users are waiting |

Build HNSW faster on big tables by raising `maintenance_work_mem`. After the first large
load, run `ANALYZE chunks;`.

## Re-indexing and keeping the index fresh

```bash
rag ingest /srv/docs --prune     # nightly or on change: idempotent and incremental
```

- **Unchanged files are skipped** by content hash, so a nightly run over the full corpus is cheap.
- **Changed files reuse vectors** for chunks whose text didn't change.
- **Deleted files** are removed only with `--prune`, and pruning is skipped automatically if any file failed to load. This stops an unmounted volume from wiping your index.

## Changing the embedding model

Vectors from different models are **not comparable**. Never mix them in one index.

**Same dimension, new model:** run `rag ingest <path> --force`. Each document is replaced
atomically, but while the run is in progress the index holds a mix of old and new vectors.
For small corpora, run it during a quiet period.

**Zero-downtime migration (recommended):**

1. Create a new database, or a new schema with its own `chunks` table, using the new dimension.
2. Point an ingestion job at it with the new `RAG_EMBEDDING_*` settings and `RAG_DATABASE_URL`, and index everything.
3. Run `eval/run_eval.py` against the new index and compare it with the old report.
4. Switch the API's `RAG_DATABASE_URL`, then drop the old index once traffic is healthy.

`init_schema` refuses to start if the stored dimension differs from the configured one.
This check is deliberate.

## Monitoring

The pipeline logs one JSON line per answer, containing `request_id`, `answered`,
`prompt_version`, the retrieved chunk ids with their scores, the cited numbers,
`timings_ms` and `usage`. Build dashboards and alerts from these fields:

| Signal | Derived from | Why it matters |
|---|---|---|
| p50 / p95 latency per stage | `timings_ms` | Shows *which* stage regressed |
| Abstention rate | `answered=false` | A spike suggests broken ingestion or a missing document. A drop to near zero suggests the floor is too loose |
| Answers without citations | warning `answer has no citations` | Grounding is degrading |
| Invalid citations removed | warning `invalid citations removed` | A model or prompt regression |
| Top rerank score distribution | `contexts[0]` score | A slow drift means users are asking about things your corpus doesn't cover. That's a content gap to fill |
| Tokens per request × price | `usage` | Cost per answer |
| Thumbs up / down (if your UI collects it) | joined on `request_id` | The best single source of new golden-set questions |

Sample real questions every week, especially ones that abstained or were rated badly. Add
them to `eval/golden.jsonl`. A golden set that grows with real usage is the most valuable
long-term asset in a RAG system.

## Security checklist

- [ ] `RAG_API_KEY` is set, or the API sits behind your gateway's authentication
- [ ] `/ingest` is not exposed publicly. It is already confined to `RAG_INGEST_ROOT` and guarded against path traversal
- [ ] Per-user document permissions are enforced with **retrieval filters**, never by instructions in the prompt
- [ ] Secrets come from a secret manager, not a committed `.env`. `SecretStr` keeps them out of logs and eval reports
- [ ] You have decided whether question text may appear in logs (it may contain personal data), and your log retention matches that decision
- [ ] Anyone who can write to the corpus can attempt prompt injection. Only ingest trusted sources, and keep the "sources are untrusted" rule in the system prompt
- [ ] Rate limiting at the gateway: each `/query` call costs real money

## Cost control

1. **Abstain before generation.** No relevant context means no LLM call.
2. **Tune `final_top_k`.** Input tokens scale linearly with it. Find the smallest value that keeps your evaluation scores.
3. **Use a smaller model for easy traffic.** Route by question type, or start with a small model and escalate on low confidence.
4. **Use prompt caching** if you add a long static system prompt or few-shot examples.
5. **Embedding cache and content hashing** (already built in) keep re-indexing nearly free.

## Troubleshooting

| Symptom | First check | Likely fix |
|---|---|---|
| Wrong answer | `rag search "<question>"`: is the right chunk in the results? | If not, it's a retrieval problem (chunking, candidates, filters). If it is, it's a generation problem (prompt, model) |
| "I couldn't find anything" for a question with an answer | Rerank scores from `rag search` | Lower `RAG_MIN_RERANK_SCORE`; check that the document was ingested (`rag stats`) |
| Answers confidently about things not in the docs | The citations and the cited text | Raise `RAG_MIN_RERANK_SCORE`; check that `NO_ANSWER` is still in the prompt |
| Slow queries | `timings_ms` in the logs | Rerank on CPU: reduce `rerank_pool` or use a GPU. Vector search: check that the HNSW index is in RAM |
| `chunks.embedding is vector(384) but…` at start-up | Model or dimension config | See "Changing the embedding model" above |
| Filtered queries return too few results | pgvector version | Upgrade to 0.8 or later for iterative scans, or raise `RAG_HNSW_EF_SEARCH` |
