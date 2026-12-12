"""Command-line interface.

    rag init-db                         create tables and indexes
    rag ingest data/sample [--force] [--prune]
    rag search "how long do refunds take"      retrieval only, shows scores
    rag ask "how long do refunds take" [--show-context]
    rag stats
    rag serve [--port 8000]

``search`` is the most useful debugging tool in RAG: when an answer is wrong,
first check whether the right chunk was retrieved at all. If it wasn't, no
prompt change will help - fix chunking or retrieval instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from rag.config import get_settings
from rag.observability import configure_logging


def _pipeline(with_generator: bool):
    from rag.pipeline import RAGPipeline

    return RAGPipeline.from_settings(get_settings(), with_generator=with_generator)


def cmd_init_db(_: argparse.Namespace) -> int:
    from rag.store.postgres import PostgresStore

    s = get_settings()
    PostgresStore(s.database_url, s.embedding_dim).init_schema()
    print("schema ready")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    p = _pipeline(with_generator=False)
    try:
        report = p.ingest_path(args.path, force=args.force, prune=args.prune)
    finally:
        p.close()
    print(json.dumps(report.summary(), indent=2))
    for err in report.errors:
        print(f"  error: {err}", file=sys.stderr)
    return 1 if report.errors else 0


def _print_chunks(chunks) -> None:
    for i, c in enumerate(chunks, start=1):
        scores = ", ".join(f"{k}={v:.3f}" for k, v in sorted(c.scores.items()))
        print(f"\n[{i}] {c.document_source}  ::  {c.header}")
        print(f"    {scores}")
        print(textwrap.indent(textwrap.shorten(c.text, 400, placeholder=" …"), "    "))


def cmd_search(args: argparse.Namespace) -> int:
    p = _pipeline(with_generator=False)
    try:
        _print_chunks(p.retrieve(args.query, top_k=args.top_k))
    finally:
        p.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    p = _pipeline(with_generator=True)
    try:
        result = p.answer(args.question, top_k=args.top_k)
    finally:
        p.close()
    print("\n" + result.text + "\n")
    for c in result.citations:
        print(f"  [{c.number}] {c.source} :: {c.header}")
    if args.show_context:
        print("\n--- retrieved context ---")
        _print_chunks(result.contexts)
    print(f"\n(request {result.request_id}, {result.timings_ms.get('total', 0):.0f} ms)")
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    from rag.store.postgres import PostgresStore

    s = get_settings()
    store = PostgresStore(s.database_url, s.embedding_dim)
    try:
        print(json.dumps(store.stats(), indent=2))
    finally:
        store.close()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag.api:app", host=args.host, port=args.port, workers=args.workers)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create tables and indexes").set_defaults(fn=cmd_init_db)

    p = sub.add_parser("ingest", help="index a file or directory")
    p.add_argument("path")
    p.add_argument("--force", action="store_true", help="re-embed even if unchanged")
    p.add_argument("--prune", action="store_true", help="delete documents whose files are gone")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("search", help="retrieval only, with scores")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=None)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--show-context", action="store_true")
    p.set_defaults(fn=cmd_ask)

    sub.add_parser("stats", help="document and chunk counts").set_defaults(fn=cmd_stats)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level if args.command != "search" else "WARNING")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
