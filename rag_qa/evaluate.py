"""Measure retrieval quality on a small labelled question set.

Metrics (computed on retrieval only, no LLM involved):
* hit@k - share of questions where the expected document appears in the top-k chunks
* MRR   - mean reciprocal rank of the first chunk from the expected document
"""
import json
from pathlib import Path

from rag_qa.pipeline import RAGPipeline


def evaluate(pipeline: RAGPipeline, eval_path: str | Path, top_k: int = 3) -> dict:
    items = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    misses: list[dict] = []

    for item in items:
        retrieved = pipeline.retrieve(item["question"], top_k=top_k)
        rank = next(
            (i for i, h in enumerate(retrieved, start=1) if h.chunk.doc_id == item["expected_doc"]),
            None,
        )
        if rank is not None:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append({
                "question": item["question"],
                "expected": item["expected_doc"],
                "got": [h.chunk.doc_id for h in retrieved],
            })

    n = len(items)
    return {
        "questions": n,
        "top_k": top_k,
        f"hit@{top_k}": round(hits_at_k / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "misses": misses,
    }
