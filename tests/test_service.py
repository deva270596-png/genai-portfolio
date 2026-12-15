from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag_qa.generator import ExtractiveGenerator
from rag_qa.pipeline import RAGPipeline
from service.app import create_app


@pytest.fixture(scope="module")
def pipeline():
    return RAGPipeline.build("data/docs", generator=ExtractiveGenerator())


def test_health(pipeline):
    client = TestClient(create_app(pipeline=pipeline))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["chunks_indexed"] > 0


def test_ask_returns_answer_and_sources(pipeline):
    client = TestClient(create_app(pipeline=pipeline))
    response = client.post("/ask", json={"question": "How long is the password reset link valid?"})
    assert response.status_code == 200
    body = response.json()
    assert "60 minutes" in body["answer"]
    assert body["sources"][0]["doc_id"] == "password_reset"


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "ok", "top_k": 0}, {"question": "ok", "top_k": 99}])
def test_ask_validates_input(pipeline, payload):
    client = TestClient(create_app(pipeline=pipeline))
    assert client.post("/ask", json=payload).status_code == 422


def test_agent_endpoint_disabled_without_key(pipeline, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(create_app(pipeline=pipeline))
    assert client.post("/agent", json={"task": "hi"}).status_code == 503


def test_agent_endpoint_with_injected_agent(pipeline):
    fake_agent = SimpleNamespace(run=lambda task: SimpleNamespace(
        answer=f"done: {task}", steps=[], stopped_reason="completed"))
    client = TestClient(create_app(pipeline=pipeline, agent_factory=lambda: fake_agent))
    response = client.post("/agent", json={"task": "say hi"})
    assert response.status_code == 200
    assert response.json()["answer"] == "done: say hi"
