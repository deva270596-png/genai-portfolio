"""Step 2: split documents into small passages ("chunks").

Why: an LLM prompt has limited room, and retrieval works better on focused
passages than on whole files. We split on paragraphs first and only split
inside a paragraph (by sentence) when it is longer than `max_chars`.
"""
import re
from dataclasses import dataclass

from rag_qa.loader import Document


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>#<n>"
    doc_id: str
    text: str
    source: str


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: Document, max_chars: int = 600) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            pieces.extend(_split_long_paragraph(paragraph, max_chars))
        else:
            pieces.append(paragraph)

    # Pack neighbouring pieces together until the size limit is reached.
    texts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            texts.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}".strip()
    if current:
        texts.append(current)

    return [
        Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, text=text, source=doc.source)
        for i, text in enumerate(texts)
    ]


def chunk_documents(docs: list[Document], max_chars: int = 600) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, max_chars))
    return chunks
