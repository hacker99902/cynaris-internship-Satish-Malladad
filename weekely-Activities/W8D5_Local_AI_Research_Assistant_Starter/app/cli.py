
import argparse
import json

from app.rag import answer_question, ingest_documents


def main():
    parser = argparse.ArgumentParser(description="Local AI Research Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Index files in the research data folder")
    ask_parser = subparsers.add_parser("ask", help="Ask a question about indexed research")
    ask_parser.add_argument("question", help="Research question")
    ask_parser.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    if args.command == "ingest":
        print(json.dumps(ingest_documents(), indent=2))
    elif args.command == "ask":
        print(json.dumps(answer_question(args.question, args.top_k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
