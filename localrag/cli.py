from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .app import run_server
from .index import KnowledgeBase
from .local_llm import LocalLLM


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local-only RAG and test-case generation tool")
    parser.add_argument("--store", default=".localrag", help="Knowledge-base storage directory")
    subcommands = parser.add_subparsers(dest="command", required=True)

    ingest = subcommands.add_parser("ingest", help="Ingest files or folders into the local knowledge base")
    ingest.add_argument("paths", nargs="+", help="Files or folders to ingest")

    ask = subcommands.add_parser("ask", help="Ask a question against the local knowledge base")
    ask.add_argument("question", help="Question to answer")
    ask.add_argument("--limit", type=int, default=8, help="Number of retrieved chunks")

    generate = subcommands.add_parser("generate", help="Generate test cases from local knowledge-base content")
    generate.add_argument("prompt", help="Generation prompt")
    generate.add_argument("--limit", type=int, default=30, help="Number of retrieved chunks")
    generate.add_argument("--max-cases", type=int, default=12, help="Maximum test cases")
    generate.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    generate.add_argument("--output", help="Optional output file")

    serve = subcommands.add_parser("serve", help="Start the local browser UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8501)

    subcommands.add_parser("stats", help="Show knowledge-base statistics")
    subcommands.add_parser("reset", help="Delete the local knowledge-base index")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kb = KnowledgeBase(Path(args.store)).load()
    llm = LocalLLM()

    if args.command == "ingest":
        documents = kb.ingest_paths([Path(path) for path in args.paths])
        print(f"Ingested {len(documents)} document(s).")
        for document in documents:
            print(f"- {document.title} ({document.characters} chars)")
        return 0

    if args.command == "ask":
        answer = llm.answer(args.question, kb.search(llm.answer_search_query(args.question), limit=args.limit))
        print(answer.answer)
        if answer.sources:
            print("\nSources:")
            for source in answer.sources:
                print(f"- {source}")
        return 0

    if args.command == "generate":
        results = kb.search(llm.generation_search_query(args.prompt), limit=args.limit)
        cases = llm.generate_test_cases(args.prompt, results, max_cases=args.max_cases)
        rendered = llm.render_csv(cases) if args.format == "csv" else llm.render_markdown(cases)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
            print(f"Wrote {len(cases)} test case(s) to {args.output}")
        else:
            print(rendered)
        return 0

    if args.command == "serve":
        run_server(host=args.host, port=args.port, store_dir=Path(args.store))
        return 0

    if args.command == "stats":
        for key, value in kb.stats().items():
            print(f"{key}: {value}")
        return 0

    if args.command == "reset":
        kb.reset()
        print("Local knowledge base reset.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
