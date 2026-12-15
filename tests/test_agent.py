from types import SimpleNamespace

import pytest

from agent.agent import Agent
from agent.tools import ToolRegistry, safe_calculate
from rag_qa.generator import ExtractiveGenerator
from rag_qa.pipeline import RAGPipeline


def tool_use(name, arguments, tool_id="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=arguments, id=tool_id)


def text(value):
    return SimpleNamespace(type="text", text=value)


class ScriptedClient:
    """Fake Claude: returns pre-written responses in order and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


@pytest.fixture(scope="module")
def pipeline():
    return RAGPipeline.build("data/docs", generator=ExtractiveGenerator())


def test_calculator_is_correct_and_safe():
    assert safe_calculate("600 * 1.15") == pytest.approx(690)
    assert safe_calculate("-(2 + 3) ** 2") == -25
    for bad in ["__import__('os').system('ls')", "open('x')", "2 ** 1000", "abs(1)"]:
        with pytest.raises(Exception):
            safe_calculate(bad)


def test_agent_runs_tool_then_answers():
    client = ScriptedClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("calculator", {"expression": "12 * 7"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text("12 x 7 is 84.")]),
    ])
    result = Agent(ToolRegistry(), client=client, model="test").run("What is 12 times 7?")

    assert result.answer == "12 x 7 is 84."
    assert result.stopped_reason == "completed"
    assert result.steps == [{"tool": "calculator", "input": {"expression": "12 * 7"},
                             "output": "84", "is_error": False}]
    # The tool result must be sent back to Claude in the second request.
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["content"] == "84"


def test_agent_uses_knowledge_base(pipeline):
    client = ScriptedClient([
        SimpleNamespace(stop_reason="tool_use",
                        content=[tool_use("search_knowledge_base", {"query": "refund window"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text("Refunds are available for 30 days.")]),
    ])
    result = Agent(ToolRegistry(pipeline), client=client, model="test").run("Can I get a refund?")
    assert "refund_policy" in result.steps[0]["output"]


def test_tool_errors_are_reported_back_not_raised():
    client = ScriptedClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("calculator", {"expression": "1/0"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text("That cannot be calculated.")]),
    ])
    result = Agent(ToolRegistry(), client=client, model="test").run("What is 1/0?")
    assert result.steps[0]["is_error"] is True
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert result.answer == "That cannot be calculated."


def test_agent_stops_at_max_steps():
    looping = SimpleNamespace(stop_reason="tool_use", content=[tool_use("get_today", {})])
    client = ScriptedClient([looping] * 3)
    result = Agent(ToolRegistry(), client=client, model="test", max_steps=3).run("loop")
    assert result.stopped_reason == "max_steps"
    assert len(result.steps) == 3
