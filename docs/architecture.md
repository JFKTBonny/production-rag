# Architecture and design decisions

This guide walks through every stage of the pipeline. For each one it covers what the
code does, why it was built that way, what the alternatives are, and how it typically fails.

> **The one idea to keep in mind:** a RAG system's answer quality is bounded by its
> retrieval quality. If the right passage never reaches the model, no prompt can fix the
> answer. Most of the engineering effort below goes into retrieval for that reason.

---

## 1. Ingestion: loading

**Code:** `src/rag/ingestion/loaders.py`

The loader turns files into clean text and keeps their *structure*. HTML headings become
Markdown `#` headings, so the chunker can work out which section every chunk belongs to.
Boilerplate such as navigation, footers, scripts and forms is removed before anything is
embedded.

| Decision | Why | Alternative |
|---|---|---|
| Source id = path relative to CWD | Stable across runs, so incremental ingestion and the golden set's `expected_sources` keep working | A URL or CMS id for web and wiki content; never a random UUID |
| One bad file never aborts the batch | A 10,000-file nightly job shouldn't fail because of one corrupt PDF | — |
| Scanned PDFs are logged, not silently skipped | An empty text layer otherwise produces an "indexed" document with zero chunks | Add OCR (Tesseract, a cloud OCR API, or a vision model) |

**Failure modes to watch:** two-column PDFs whose lines are read across the columns;
tables flattened into word soup; repeated headers and footers appearing on every page.
For document-heavy corpora, a layout-aware parser (for example `unstructured`, `docling`
or a cloud document AI service) is usually worth the dependency.

## 2. Ingestion: chunking

**Code:** `src/rag/ingestion/chunking.py`

The algorithm works in four steps:

1. **Split into sections at headings.** A chunk never spans two sections, so it never mixes two topics.
2. **Split recursively.** An over-long section is split on the strongest separator available: paragraph, then line, then sentence, then word.
3. **Split into sentences.** Sentences become the units for packing chunks and for overlap.
4. **Pack greedily with overlap.** Each new chunk begins with the last few whole sentences of the previous chunk.

### Contextual chunk headers

Every chunk is embedded and keyword-indexed **together with its location**:

```
Refund Policy > Annual plans

Annual plans can be refunded in full within 14 days of purchase or renewal. ...
```

The sentence "can be refunded in full within 14 days" says nothing about *what* can be
refunded. With the header attached, the chunk matches a question about "annual plan refunds".
This is one of the cheapest and most reliable improvements in RAG. Postgres also gives the header
a higher full-text weight (`A`) than the body (`B`).

### Choosing chunk size

| Smaller chunks (150–250 tokens) | Larger chunks (400–800 tokens) |
|---|---|
| Precise retrieval; embeddings aren't diluted | More context per hit; fewer chunks needed |
| Better for FAQs, policies, reference docs | Better for narrative docs, tutorials, legal text |
| Risk: an answer's context is split across chunks | Risk: one relevant sentence buried in an irrelevant chunk |

The default of 350 tokens with 50 of overlap is a sensible middle ground. Choose the value
by running the evaluation, not by intuition. Keep chunk size plus header **below the embedding
model's maximum sequence length** (512 word pieces for `bge-small`). Text past that limit is
silently truncated, so it never contributes to the vector.

### Alternatives worth knowing

- **Semantic chunking:** start a new chunk where the embedding similarity between consecutive sentences drops. It costs more at ingest time, and the gains are inconsistent in published comparisons.
- **Parent–child (small-to-big) retrieval:** search small chunks, but send the larger parent section to the LLM. This is a strong option when answers need surrounding context.
- **Late chunking / contextual retrieval:** add document-level context to each chunk, for example an LLM-written one-sentence summary of where the chunk fits. This is more expensive at ingest, and effective.

## 3. Embeddings

**Code:** `src/rag/embeddings.py`

Every vector is L2-normalised, so cosine similarity equals the dot product, and scores stay
comparable across providers.

| Rule | Incident it prevents |
|---|---|
| Validate the vector dimension at start-up | Inserts failing in production after someone changes the model in config |
| Store `embedding_model` with every chunk | Mixing vectors from two models in one index. They live in different spaces, and similarity between them is meaningless |
| Separate `embed_query` / `embed_documents` | Forgetting the query instruction prefix that asymmetric models (BGE, E5) need; this costs several points of recall |
| Embedding cache keyed by `hash(embedding_text)` | Paying to re-embed a 200-chunk document because one paragraph changed |

**Choosing a model:** start with a small, fast model. Change only if evaluation shows that
retrieval, not generation, is the bottleneck. Check the MTEB *retrieval* leaderboard,
focusing on models of a size you can afford to run. For non-English corpora, pick a
multilingual model. This matters more than model size.

## 4. Storage

**Code:** `src/rag/store/postgres.py`, schema in `_schema_sql`

A single Postgres instance provides both indexes:

- **HNSW** (`vector_cosine_ops`) for approximate nearest neighbours. `ef_search` is set *per transaction* using `set_config(..., true)` and must be at least the number of candidates requested.
- **GIN on a generated `tsvector`** for keyword search. Because the column is *generated*, it cannot drift out of sync with the text.

**Atomic re-indexing.** `replace_document` upserts the document row, deletes the old chunks
and inserts the new ones in **one transaction**. A concurrent query sees either the old
version or the new one, never a mix of both.

**OR-ed keyword queries.** `websearch_to_tsquery` combines every term with AND, so a single
unmatched word in a natural-language question returns nothing. `build_or_tsquery` combines
the terms with OR instead, and `ts_rank_cd` ranks chunks that match more terms higher. This
suits a recall-oriented first stage, which is the job of this retriever.

**Filtered vector search.** HNSW finds the nearest neighbours *first* and applies the
`WHERE` filter *afterwards*. A selective filter can therefore return fewer rows than
requested. pgvector 0.8 added `hnsw.iterative_scan`, which keeps searching until it has
enough rows; the store enables it automatically when it is available. For very selective
filters, such as multi-tenant data, consider partial indexes or partitioning by tenant.

**When to move off Postgres:** at tens of millions of vectors, very high query rates, or
when you need features such as built-in sparse vectors, quantisation or distributed
sharding. The `VectorStore` protocol is the seam for that change. Qdrant, OpenSearch,
Elasticsearch, Vespa and Weaviate can all implement it.

## 5. Retrieval: hybrid search and fusion

**Code:** `src/rag/retrieval/retriever.py`, `fusion.py`

| Query type | Vector search | Keyword search |
|---|---|---|
| "how do I get my money back" | ✅ finds "refund" by meaning | ❌ no shared words |
| "error E-4012" | ❌ an identifier has little semantic meaning | ✅ exact match |
| "INV-2024-00123" | ❌ | ✅ |
| "what to do when storage is degraded" | ✅ | partly |

Users ask both kinds of question, so we run both retrievers and combine the results with
**Reciprocal Rank Fusion**: `score = Σ 1 / (60 + rank)`. RRF uses only ranks. Vector scores
and keyword scores are on unrelated scales, so adding them together would be meaningless.

`tests/test_pipeline.py::test_retrieval_finds_exact_identifier` shows this behaviour.
Keyword search ranks the E-4012 chunk first, and fusion keeps it in the top three even
though the embedder barely notices it.

## 6. Retrieval: reranking and selection

**Code:** `src/rag/retrieval/rerank.py`

```
~60 candidates  ──fusion──►  20  ──cross-encoder──►  scored  ──floor + diversity──►  6
  cheap per item                    expensive per item
```

A cross-encoder reads the question and the chunk *together*, so it can tell "refunds for
monthly plans" apart from "refunds for annual plans". This is usually the largest quality gain
after adding hybrid search. On CPU it costs about 30–80 ms for 20 pairs with MiniLM.

After reranking, the retriever applies two guards:

- **Relevance floor** (`min_rerank_score`): chunks scoring below it are dropped. If *none*
  pass, the pipeline abstains **without calling the LLM**. This is the cheapest and most
  honest answer the system can give.
- **Per-document cap** (`max_chunks_per_source`): this prevents one long document from
  filling every context slot, when a second document might hold the other half of the answer.

**Alternatives:** hosted rerankers (Cohere, Voyage, Jina) avoid running a model yourself.
An LLM can also rerank, with better quality but 10–100× the cost and latency.

## 7. Generation

**Code:** `src/rag/generation/`

Every rule in the system prompt maps to a failure it prevents (listed at the top of
`prompts.py`). The key mechanisms are:

- **Numbered sources in XML-style tags**, with the question placed *after* the sources. Models attend best to the end of a long prompt.
- **A `NO_ANSWER` sentinel.** A fixed token is far easier to detect reliably than hedging prose such as "I'm not entirely sure, but…".
- **Sources marked as untrusted data.** Anyone who can write into your corpus can attempt a prompt injection. Tag contents are escaped, so a document can't close `</source>` early.
- **Citation validation.** `extract_citations` strips citations that point to sources which don't exist, such as `[7]` when six sources were given, and logs them. A rising rate of invalid citations is an early warning sign.

**Prompt versioning.** `PROMPT_VERSION` is logged with every answer. When you change a
prompt, bump the version and run the evaluation again.

## 8. Things deliberately left out (and when to add them)

| Technique | Add it when… |
|---|---|
| **Query rewriting** (an LLM reformulates the question) | Users ask vague questions or rely on conversation history ("what about for annual?") |
| **HyDE** (embed a hypothetical answer) | Questions and documents are phrased very differently |
| **Multi-query / decomposition** | Questions often combine two topics (see `multi-outage-refund` in the golden set) |
| **Streaming responses** | Users wait for answers in a UI. Use `client.messages.stream` and server-sent events |
| **Semantic caching** | Many users ask near-identical questions. Key the cache on the query embedding plus the index version |
| **Access control on chunks** | Users may only see some documents. Store ACL groups in metadata and *always* filter at query time. Never rely on the LLM to withhold information |
| **Agentic retrieval** (the model calls search as a tool, possibly several times) | Questions need multi-step research. Costs more, but handles complex questions better |
