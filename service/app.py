"""FastAPI service that exposes the RAG pipeline and the agent over HTTP."""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from agent.agent import Agent
from agent.tools import ToolRegistry
from rag_qa.pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    used_llm: bool


class AgentRequest(BaseModel):
    task: str = Field(min_length=1, max_length=2000)


class AgentResponse(BaseModel):
    answer: str
    steps: list[dict]
    stopped_reason: str


def create_app(pipeline: RAGPipeline | None = None, agent_factory=None) -> FastAPI:
    """`pipeline` and `agent_factory` can be injected, which is how the tests
    run the service without any API key."""
    app = FastAPI(title="Acme Support GenAI Service", version="1.0.0")
    rag = pipeline or RAGPipeline.build(os.getenv
