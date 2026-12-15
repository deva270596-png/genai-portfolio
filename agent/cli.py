"""Run the agent from the terminal (needs ANTHROPIC_API_KEY).

    export ANTHROPIC_API_KEY=...
    python -m agent.cli "If I paid for the Pro plan 12 days ago, can I still get a refund?"
"""
import argparse
import logging
import os
import sys

from agent.agent import Agent
from agent.tools import ToolRegistry
from rag_qa.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent")
    parser.add_argument("task")
    parser.add_argument("--docs", default="data/docs")
    args = parser.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first (the agent calls the Claude API).")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pipeline = RAGPipeline.build(args.docs)
    result = Agent(ToolRegistry(pipeline)).run(args.task)

    print(result.answer)
    print(f"\n[{len(result.steps)} tool call(s); stopped: {result.stopped_reason}]")


if __name__ == "__main__":
    main()
