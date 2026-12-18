"""Command line entry point.

    kb build-index          # unzip dataset, build SQLite + Chroma
    kb ask "question"       # one question from the terminal
    kb stats                # record counts in the knowledge base
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kb", description="KnowledgeBridge AI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-index", help="Build SQLite + vector index from the dataset zip")
    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--retrieval-only", action="store_true", help="Show retrieved sources without calling the LLM")
    sub.add_parser("stats", help="Show knowledge base record counts")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    if args.command == "build-index":
        from .embeddings import SentenceTransformerEmbedder
        from .ingest.pipeline import build_index

        summary = build_index(settings, SentenceTransformerEmbedder(settings.embedding_model))
        print(json.dumps(summary, indent=2))
        return 0 if summary["validation_passed"] else 1

    if args.command == "stats":
        from .storage.sqlite_store import SQLiteStore

        print(json.dumps(SQLiteStore(settings.db_path).stats(), indent=2))
        return 0

    from .rag import KnowledgeBridge

    kb = KnowledgeBridge(settings)
    if args.retrieval_only:
        from .retrieval.context import build_context

        knowledge = kb.retriever.retrieve(args.question)
        print(json.dumps(knowledge["query_analysis"], indent=2))
        print(build_context(knowledge)[0] or "(no context retrieved)")
        return 0

    result = kb.ask(args.question)
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  {s['source_id']}: {s['source']}")
    print(f"\n{result['response_time']}s | llm_used={result['llm_used']} | citations={result.get('citation_check', 'n/a')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
