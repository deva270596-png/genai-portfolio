"""A small tool-using agent built directly on the Claude Messages API.

The loop:
  1. send the task + tool descriptions to Claude
  2. if Claude answers with tool_use blocks, run those tools
  3. send the tool results back and repeat
  4. stop when Claude answers in plain text (or after `max_steps`)
"""
import logging
import os
from dataclasses import dataclass, field

from agent.tools import ToolRegistry

logger = logging.getLogger("agent")

DEFAULT_MODEL = "claude-sonnet-5-5"
SYSTEM_PROMPT = (
    "You are a support assistant for Acme Cloud. Use the tools when they help: "
    "search_knowledge_base for policy questions and calculator for any arithmetic. "
    "Base policy answers on the search results and say so if they do not contain the answer."
)


@dataclass
class AgentResult:
    answer: str
    steps: list[dict] = field(default_factory=list)  # every tool call made
    stopped_reason: str = "completed"                # "completed" or "max_steps"


class Agent:
    def __init__(self, tools: ToolRegistry, client=None, model: str | None = None,
                 max_steps: int = 6, max_tokens: int = 1024) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.tools = tools
        self.client = client
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.max_steps = max_steps
        self.max_tokens = max_tokens

    def run(self, task: str) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": task}]
        steps: list[dict] = []

        for step_number in range(1, self.max_steps + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                tools=self.tools.specs,
                messages=messages,
            )

            if response.stop_reason != "tool_use":
                text = "".join(b.text for b in response.content if b.type == "text").strip()
                logger.info("finished after %d step(s)", step_number)
                return AgentResult(answer=text, steps=steps)

            # Claude asked for one or more tools: keep its message, then answer each request.
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    output, is_error = self.tools.call(block.name, block.input), False
                except Exception as exc:  # report the error to Claude so it can recover
                    output, is_error = f"Tool error: {exc}", True
                    logger.warning("tool %s failed: %s", block.name, exc)
                logger.info("step %d: %s(%s) -> %s", step_number, block.name, block.input, output[:80])
                steps.append({"tool": block.name, "input": block.input,
                              "output": output, "is_error": is_error})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": output, "is_error": is_error})
            messages.append({"role": "user", "content": results})

        logger.warning("stopped after reaching max_steps=%d", self.max_steps)
        return AgentResult(answer="I could not finish within the step limit.",
                           steps=steps, stopped_reason="max_steps")
