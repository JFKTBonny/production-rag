"""Evaluate the RAG system against a golden set.

    python eval/run_eval.py                       # retrieval metrics only (no LLM cost)
    python eval/run_eval.py --generate            # + abstention and citation metrics
    python eval/run_eval.py --generate --judge    # + LLM-judged faithfulness
    python eval/run_eval.py --min-hit-rate 0.9    # exit 1 if below: use as a CI gate

Why evaluate at all?
--------------------
Every change in a RAG system - chunk size, embedding model, prompt, top_k -
trades some questions getting better for others getting worse. Without a
fixed question set and numbers, "it seems better" is the only signal, and it
is usually wrong. Start with 30-50 real user questions; grow the set every time
a user reports a bad answer.

Each run writes a JSON report (including the exact settings used) to
eval/reports/ so runs can be compared over time.

Golden-set format (JSON lines):
    {"id": "...", "question": "...", "expected_sources": ["path", ...],
     "reference_answer": "..." | null}
An empty ``expected_sources`` means the corpus does NOT contain the answer and
the correct behaviour is to abstain.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rag.config import get_settings
from rag.evaluation import citation_precision, hit_at_k, mean, recall_at_k, reciprocal_rank
from rag.observability import configure_logging
from rag.pipeline import RAGPipeline

JUDGE_PROMPT = """\
You are grading whether an ANSWER is faithful to the SOURCES it was generated from.
An answer is faithful if every factual claim in it is supported by the sources.
It does not matter whether the answer is complete; only whether it invents or
distorts anything.

<sources>
{sources}
</sources>

<answer>
{answer}
</answer>

Reply with a JSON object and nothing else:
{{"faithful": true or false, "unsupported_claims": ["..."]}}"""


def load_golden(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def judge_faithfulness(client, model: str, answer: str, contexts) -> dict:
    sources = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(contexts, start=1))
    response = client.messages.create(
        model=model,
        max_tokens=400,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(sources=sources, answer=answer)}],
    )
    raw = "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()
    start, end = raw.find("{"), raw.rfind("}")
    try:
        return json.loads(raw[start : end + 1])
    except (ValueError, json.JSONDecodeError):
        return {"faithful": None, "error": f"unparseable judge output: {raw[:200]}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    ap.add_argument("--k", type=int, default=None, help="cut-off for retrieval metrics")
    ap.add_argument("--generate", action="store_true", help="also generate answers")
    ap.add_argument(
        "--judge", action="store_true", help="LLM-judge faithfulness (needs --generate)"
    )
    ap.add_argument("--judge-model", default=None, help="defaults to RAG_LLM_MODEL")
    ap.add_argument("--min-hit-rate", type=float, default=None, help="fail below this hit@k")
    ap.add_argument("--out", type=Path, default=Path("eval/reports"))
    args = ap.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    k = args.k or settings.final_top_k
    golden = load_golden(args.golden)
    pipeline = RAGPipeline.from_settings(settings, with_generator=args.generate)

    judge_client = None
    if args.judge:
        if not args.generate:
            raise SystemExit("--judge requires --generate")
        import anthropic

        judge_client = anthropic.Anthropic()

    rows = []
    started = time.perf_counter()
    try:
        for item in golden:
            expected = item.get("expected_sources", [])
            answerable = bool(expected)
            row: dict = {"id": item["id"], "question": item["question"], "answerable": answerable}

            if args.generate:
                result = pipeline.answer(item["question"], top_k=k)
                contexts = result.contexts
                row["answer"] = result.text
                row["answered"] = result.answered
                row["abstention_correct"] = result.answered == answerable
                cited = [c.source for c in result.citations]
                row["cited_sources"] = sorted(set(cited))
                row["citation_precision"] = (
                    citation_precision(cited, expected) if answerable and result.answered else None
                )
                row["latency_ms"] = result.timings_ms.get("total")
                if judge_client and result.answered:
                    row["judge"] = judge_faithfulness(
                        judge_client, args.judge_model or settings.llm_model, result.text, contexts
                    )
            else:
                contexts = pipeline.retrieve(item["question"], top_k=k)

            retrieved = [c.document_source for c in contexts]
            row["retrieved_sources"] = list(dict.fromkeys(retrieved))
            if answerable:
                row["hit"] = hit_at_k(retrieved, expected, k)
                row["recall"] = recall_at_k(retrieved, expected, k)
                row["rr"] = reciprocal_rank(retrieved, expected)
            else:
                # For unanswerable questions, retrieving nothing is the ideal.
                row["retrieved_nothing"] = not contexts
            rows.append(row)
            if not answerable:  # noqa: SIM108 - clearer than a nested ternary
                status = "n/a "  # judged by abstention, not by retrieval hits
            else:
                status = "ok  " if row["hit"] else "MISS"
            print(f"  {status} {item['id']:<28} -> {row['retrieved_sources'][:3]}")
    finally:
        pipeline.close()

    answerable_rows = [r for r in rows if r["answerable"]]
    summary = {
        "questions": len(rows),
        f"hit@{k}": mean([r["hit"] for r in answerable_rows]),
        f"recall@{k}": mean([r["recall"] for r in answerable_rows]),
        "mrr": mean([r["rr"] for r in answerable_rows]),
        "unanswerable_retrieved_nothing": mean(
            [float(r["retrieved_nothing"]) for r in rows if not r["answerable"]]
        ),
        "seconds": round(time.perf_counter() - started, 1),
    }
    if args.generate:
        summary["abstention_accuracy"] = mean([float(r["abstention_correct"]) for r in rows])
        summary["citation_precision"] = mean([r["citation_precision"] for r in rows])
        summary["p50_latency_ms"] = sorted(r["latency_ms"] for r in rows)[len(rows) // 2]
    if judge_client:
        verdicts = [r["judge"].get("faithful") for r in rows if "judge" in r]
        summary["faithfulness"] = mean([float(v) for v in verdicts if v is not None])

    print("\nSummary")
    for key, value in summary.items():
        print(f"  {key:<32} {value:.3f}" if isinstance(value, float) else f"  {key:<32} {value}")

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.out / f"eval-{stamp}.json"
    safe_settings = settings.model_dump(exclude={"anthropic_api_key", "openai_api_key", "api_key"})
    report_path.write_text(
        json.dumps(
            {"summary": summary, "settings": safe_settings, "rows": rows}, indent=2, default=str
        )
    )
    print(f"\nreport: {report_path}")

    hit_rate = summary[f"hit@{k}"]
    if args.min_hit_rate is not None and (hit_rate is None or hit_rate < args.min_hit_rate):
        print(f"FAIL: hit@{k} {hit_rate} < {args.min_hit_rate}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
