"""Step 5: write the final answer from the retrieved passages.

* ``ClaudeGenerator``     - sends the question + numbered passages to Claude and
  asks for an answer with [1], [2] style citations.
* ``ExtractiveGenerator`` - no LLM. Returns the best-matching sentences from the
  top passage. Used automatically when ANTHROPIC_API_KEY is not set, and in tests.
"""
import os
import re

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you use like [1] or [2]. "
    "If the answer is not in the passages, say you do not know. Be concise."
)

DEFAULT_MODEL = "claude-sonnet-5-5"


def build_context(hits) -> str:
    return "\n\n".join(f"[{i}] {hit.chunk.text}" for i, hit in enumerate(hits, start=1))


class ClaudeGenerator:
    used_llm = True

    def __init__(self, client=None, model: str | None = None, max_tokens: int = 500) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client = client
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens

    def generate(self, question: str, hits) -> str:
        if not hits:
            return "I do not know: no relevant passages were found."
        user_message = f"Context passages:\n{build_context(hits)}\n\nQuestion: {question}"
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()


class ExtractiveGenerator:
    used_llm = False

    def generate(self, question: str, hits) -> str:
        if not hits:
            return "I do not know: no relevant passages were found."
        question_words = set(re.findall(r"[a-z0-9]+", question.lower()))
        body = re.sub(r"^#+\s.*$", "", hits[0].chunk.text, flags=re.MULTILINE)  # drop markdown headings
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")) if s.strip()]

        def overlap(sentence: str) -> int:
            return len(question_words & set(re.findall(r"[a-z0-9]+", sentence.lower())))

        best = sorted(sentences, key=overlap, reverse=True)[:2]
        ordered = [s for s in sentences if s in best]  # keep original order
        return " ".join(ordered).strip() + " [1]"


def default_generator():
    """Claude when an API key is available, otherwise the offline fallback."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeGenerator()
    return ExtractiveGenerator()
