# Evaluation: measuring instead of guessing

Every change to a RAG system improves some questions and harms others. Evaluation turns
"it seems better" into a number you can compare across commits.

## The golden set

`eval/golden.jsonl` holds one JSON object per line:

```json
{"id": "refund-annual-window",
 "question": "How long do I have to get a full refund on an annual plan?",
 "expected_sources": ["data/sample/refund-policy.md"],
 "reference_answer": "Within 14 days of purchase or renewal."}
```

An **empty `expected_sources`** marks a question that the corpus *cannot* answer. For these,
the correct behaviour is to abstain. Include plenty of them: a system that never says
"I don't know" will look great on answerable questions and fail badly in production.

### How to build a good one

1. **Start with 30–50 real questions** from support tickets, search logs or chat history. Questions you invent yourself are too easy, because you already know the vocabulary of the documents.
2. **Cover different shapes:** exact identifiers (E-4012), paraphrases ("get my money back"), multi-document questions, questions with negation ("can I…?" when the answer is no), and unanswerable questions.
3. **Label at the document level**, not the chunk level. Chunk ids change every time you tune the chunker; document paths don't.
4. **Grow it from production.** Every bad answer a user reports becomes a test case.

## Metrics

| Metric | Question it answers | Healthy range* |
|---|---|---|
| **hit@k** | Did at least one right document reach the model? | ≥ 0.90 |
| **recall@k** | For multi-document questions, did *all* the needed documents arrive? | ≥ 0.80 |
| **MRR** | Is the right document ranked near the top? | ≥ 0.70 |
| **unanswerable_retrieved_nothing** | For unanswerable questions, did the relevance floor filter out every chunk? | Higher is better. A low value is fine if the model abstains instead |
| **abstention_accuracy** | Answered when it should, and declined when it should | ≥ 0.90 |
| **citation_precision** | Of the documents cited, how many were actually relevant? | ≥ 0.85 |
| **faithfulness** (LLM judge) | Is every claim supported by the retrieved text? | ≥ 0.95 |

\* These are starting targets, not universal truths. Track the trend over time.

**Read them in order.** If hit@k is low, nothing downstream can be good, so fix retrieval first.
If hit@k is high but faithfulness or citation precision is low, the problem is in generation.

### About the LLM judge

`--judge` asks Claude whether every claim in the answer is supported by the retrieved
sources. It measures *faithfulness* (no invented facts), not *correctness* (agreement with
`reference_answer`).

- Before trusting the judge, spot-check about 20 of its verdicts by hand.
- Keep the judge model fixed while you compare runs. Changing the judge changes the scale.
- For correctness, compare answers with `reference_answer`, either by hand on a sample or with a second judge prompt.

## Running

```bash
python eval/run_eval.py                       # retrieval only: fast and free
python eval/run_eval.py --generate            # + abstention and citation metrics
python eval/run_eval.py --generate --judge    # + faithfulness
python eval/run_eval.py --min-hit-rate 0.9    # CI gate: exits 1 below the threshold
```

Every run writes `eval/reports/eval-<timestamp>.json` with the summary, **the exact
settings used** (secrets excluded) and per-question rows, including retrieved sources,
answers and judge verdicts. To find regressions, compare two reports question by question,
not just their averages.

## Tuning playbook

Change **one** setting at a time and re-run the evaluation after each change.

| Observation | Try, in this order |
|---|---|
| Low hit@k, and the right document appears in `rag search` at rank 10–30 | Increase `final_top_k`; check that reranking is on |
| Low hit@k, and the right document is missing entirely | Increase `retrieval_candidates`; review chunking (is the fact split across chunks?); add query rewriting |
| Exact identifiers are missed | Check the keyword branch: `rag search` shows `keyword_rank` per chunk |
| Paraphrased questions are missed | A better or multilingual embedding model; check the query prefix |
| Multi-document recall is low | Lower `max_chunks_per_source`; try query decomposition |
| Answers questions it shouldn't | Raise `min_rerank_score` |
| Declines questions it could answer | Lower `min_rerank_score` |
| High hit@k but low faithfulness | Tighten the prompt; use a stronger model; reduce `final_top_k` to cut distracting context |

## A worked example of the loop

1. Suppose a baseline run reports `hit@6 = 0.83`. The report shows that `multi-outage-refund` retrieved only the refund policy.
2. **Hypothesis:** the runbook chunk about SEV1 is crowded out because the refund policy takes three context slots.
3. **Change:** `RAG_MAX_CHUNKS_PER_SOURCE=2`.
4. **Re-run:** that question now hits, and no other question regressed. Commit the change together with both reports.

This loop of observing, forming a hypothesis, changing one thing and measuring is the whole
method. The tooling exists to make each loop take minutes instead of days.
