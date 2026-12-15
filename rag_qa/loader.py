"""Step 1 of the RAG pipeline: read documents from a folder."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Document:
    doc_id: str   # file name without extension, e.g. "refund_policy"
    text: str
    source: str   # path the text came from


def load_documents(folder: str | Path) -> list[Document]:
    """Load every .md, .txt and .pdf file under `folder`."""
    docs: list[Document] = []
    for path in sorted(Path(folder).rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        else:
            continue
        if text.strip():
            docs.append(Document(doc_id=path.stem, text=text, source=str(path)))
    return docs
