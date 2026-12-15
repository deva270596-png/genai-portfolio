"""Tools the agent can call.

Each tool has (1) a JSON-schema description Claude reads to decide when to use
it, and (2) a normal Python function that actually runs it.
"""
import ast
import operator
from datetime import date

# ---- safe calculator ----------------------------------------------------
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic only. Never uses eval(), so it cannot run arbitrary code."""

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / % ** ( ) are allowed")

    return walk(ast.parse(expression.strip(), mode="eval"))


# ---- tool descriptions sent to Claude -----------------------------------
TOOL_SPECS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '600 * 1.15'. Use it for any calculation instead of doing maths yourself.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Arithmetic expression"}},
            "required": ["expression"],
        },
    },
    {
        "name": "search_knowledge_base",
        "description": "Search the Acme Cloud support documents (refunds, billing, API limits, uptime, data retention, security). Returns the most relevant passages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up"},
                "top_k": {"type": "integer", "description": "Number of passages (1-5)", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_today",
        "description": "Return today's date in YYYY-MM-DD format.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


class ToolRegistry:
    """Maps a tool name from Claude to the Python function that runs it."""

    def __init__(self, pipeline=None) -> None:
        self.pipeline = pipeline  # a RAGPipeline, needed for search_knowledge_base

    @property
    def specs(self) -> list[dict]:
        if self.pipeline is None:
            return [s for s in TOOL_SPECS if s["name"] != "search_knowledge_base"]
        return TOOL_SPECS

    def call(self, name: str, arguments: dict) -> str:
        if name == "calculator":
            return str(safe_calculate(arguments["expression"]))
        if name == "get_today":
            return date.today().isoformat()
        if name == "search_knowledge_base":
            if self.pipeline is None:
                raise RuntimeError("knowledge base is not configured")
            top_k = max(1, min(int(arguments.get("top_k", 3)), 5))
            hits = self.pipeline.retrieve(arguments["query"], top_k=top_k)
            return "\n\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits) or "No results."
        raise KeyError(f"unknown tool: {name}")
