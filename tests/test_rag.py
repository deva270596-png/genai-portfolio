from types import SimpleNamespace

import pytest

from rag_qa.chunking import chunk_document
from rag_qa.evaluate import evaluate
from rag_qa.generator import ClaudeGenerator, ExtractiveGenerator
from rag_qa.loader import Document, load_documents
from rag_qa.pipeline import RAGPipeline


@pytest.fixture(scope="module")
def pipeline():
    return RAGPipeline.build("data/docs", generator=ExtractiveGenerator())


def test_loader_reads_all_sample_docs():
    docs = load_documents("data/docs")
    assert len(docs) == 8
    assert {d.doc_id for d in docs} >= {"refund_policy", "api_rate_limits"}


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(6))
    chunks = chunk_document(Document("d", text, "d.md"), max_chars=400)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)
    assert chunks[0].chunk_id == "d#0"


def test_retrieval_finds_the_right_document(pipeline):
    hits = pipeline.retrieve("How many API requests per minute can I make?", top_k=3)
    assert hits[0].chunk.doc_id == "api_rate_limits"
    assert hits[0].score >= hits[-1].score


def test_extractive_answer_cites_a_source(pipeline):
    answer = pipeline.ask("How many days do I have to request a refund?")
    assert "30 days" in answer.text
    assert answer.text.endswith("[1]")
    assert answer.sources[0]["doc_id"] == "refund_policy"
    assert answer.used_llm is False


def test_evaluation_meets_quality_bar(pipeline):
    report = evaluate(pipeline, "data/eval_set.json", top_k=3)
    assert report["hit@3"] >= 0.9
    assert report["mrr"] >= 0.8


def test_save_and_load_roundtrip(pipeline, tmp_path):
    pipeline.save(tmp_path / "index")
    loaded = RAGPipeline.load(tmp_path / "index", generator=ExtractiveGenerator())
    question = "How long are my deleted files kept?"
    assert [h.chunk.chunk_id for h in loaded.retrieve(question)] == \
           [h.chunk.chunk_id for h in pipeline.retrieve(question)]


def test_claude_generator_builds_a_cited_prompt(pipeline):
    """Uses a fake client, so no API key or network is needed."""
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="30 days [1]")])

    client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    generator = ClaudeGenerator(client=client, model="test-model")
    hits = pipeline.retrieve("refund window", top_k=2)

    assert generator.generate("refund window", hits) == "30 days [1]"
    assert captured["model"] == "test-model"
    assert "[1]" in captured["messages"][0]["content"]
    assert "ONLY" in captured["system"]


def test_generators_handle_no_hits():
    assert "do not know" in ExtractiveGenerator().generate("anything", [])
