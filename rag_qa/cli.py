"""Command line for the RAG project.

    python -m rag_qa.cli ask "How many days do I have to request a refund?"
    python -m rag_qa.cli eval
"""
import argparse
import json

from rag_qa.evaluate import evaluate
from rag_qa.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag_qa")
    parser.add_argument("command", choices=["ask", "eval"])
    parser.add_argument("question", nargs="?", help="question text (for 'ask')")
    parser.add_argument("--docs", default="data/docs")
    parser.add_argument("--eval-set", default="data/eval_set.json")
    parser.add_argument("--embedder", default="tfidf", choices=["tfidf", "sbert"])
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    pipeline = RAGPipeline.build(args.docs, embedder_name=args.embedder)

    if args.command == "ask":
        if not args.question:
            parser.error("'ask' needs a question")
        answer = pipeline.ask(args.question, top_k=args.top_k)
        print(answer.text)
        print("\nSources:")
        for s in answer.sources:
            print(f"  - {s['chunk_id']} (score {s['score']})")
        print(f"\n(answer written by {'Claude' if answer.used_llm else 'offline extractive fallback'})")
    else:
        print(json.dumps(evaluate(pipeline, args.eval_set, top_k=args.top_k), indent=2))


if __name__ == "__main__":
    main()
