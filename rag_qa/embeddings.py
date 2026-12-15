"""Step 3: turn text into vectors.

Two interchangeable embedders:

* ``tfidf``  - default. Dense TF-IDF vectors (word + bigram). Runs fully offline,
  needs no model download and no API key, so tests and CI are fast and
  reproducible. It matches on shared words, not on meaning.
* ``sbert``  - optional. Sentence-Transformers neural embeddings, which capture
  meaning ("refund" ~ "money back"). Needs ``pip install sentence-transformers``
  and a model download on first use. Not exercised by the automated tests.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 so inner product == cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.vectorizer.transform(texts).toarray())


class SbertEmbedder:
    name = "sbert"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SbertEmbedder":
        return self  # pre-trained: nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(texts), dtype="float32"))


def get_embedder(name: str = "tfidf"):
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "sbert":
        return SbertEmbedder()
    raise ValueError(f"Unknown embedder '{name}'. Use 'tfidf' or 'sbert'.")
