"""The full RAG pipeline: load -> chunk -> embed -> FAISS index -> retrieve -> answer."""
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss

from rag_qa.chunking import Chunk, chunk_documents
from rag_qa.embeddings import get_embedder
from rag_qa.generator import default_generator
from rag_qa.loader import load_documents


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


@dataclass
class Answer:
    text: str
    sources: list[dict]
    used_llm: bool


class RAGPipeline:
    def __init__(self, embedder, index: faiss.Index, chunks: list[Chunk], generator=None) -> None:
        self.embedder = embedder
        self.index = index
        self.chunks = chunks
        self.generator = generator or default_generator()

    # ---- building -------------------------------------------------------
    @classmethod
    def build(cls, docs_dir: str | Path, embedder_name: str = "tfidf",
              max_chars: int = 600, generator=None) -> "RAGPipeline":
        docs = load_documents(docs_dir)
        if not docs:
            raise ValueError(f"No .md/.txt/.pdf documents found in {docs_dir}")
        chunks = chunk_documents(docs, max_chars=max_chars)
        embedder = get_embedder(embedder_name).fit([c.text for c in chunks])
        vectors = embedder.encode([c.text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])  # exact inner-product search
        index.add(vectors)
        return cls(embedder, index, chunks, generator)

    # ---- searching ------------------------------------------------------
    def retrieve(self, question: str, top_k: int = 3) -> list[Hit]:
        top_k = max(1, min(top_k, len(self.chunks)))
        query_vector = self.embedder.encode([question])
        scores, ids = self.index.search(query_vector, top_k)
        return [
            Hit(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]

    def ask(self, question: str, top_k: int = 3) -> Answer:
        hits = self.retrieve(question, top_k)
        text = self.generator.generate(question, hits)
        sources = [
            {"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "score": round(h.score, 4)}
            for h in hits
        ]
        return Answer(text=text, sources=sources, used_llm=getattr(self.generator, "used_llm", False))

    # ---- persistence ----------------------------------------------------
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2), encoding="utf-8"
        )
        with open(folder / "embedder.pkl", "wb") as f:
            pickle.dump(self.embedder, f)

    @classmethod
    def load(cls, folder: str | Path, generator=None) -> "RAGPipeline":
        """Only load folders you created yourself: embedder.pkl is a pickle file."""
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text("utf-8"))]
        with open(folder / "embedder.pkl", "rb") as f:
            embedder = pickle.load(f)
        return cls(embedder, index, chunks, generator)

