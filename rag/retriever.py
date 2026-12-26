from pathlib import Path
import re
from typing import Any


def _load_embedding_model() -> Any:
    """Load the production embedding model only when the retriever is used."""
    # Keep imports lazy so keyless/offline checks can inject a deterministic
    # model without requiring model packages or downloading model weights.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LEXICAL_BOOST = 0.1

class RAGRetriever:
    def __init__(self, corpus_dir: str = "rag/corpus", *, model: Any = None):
        self.model = model if model is not None else _load_embedding_model()
        self.chunks, self.sources, self.chunk_ids = [], [], []
        for f in Path(corpus_dir).glob("**/*.md"):
            text = f.read_text()
            for offset, i in enumerate(range(0, len(text), 1500)):
                chunk = text[i:i + 1800].strip()
                if chunk:
                    self.chunks.append(chunk)
                    self.sources.append(f.name)
                    self.chunk_ids.append(f"{f.name}#chunk-{offset}")
        if self.chunks:
            self.embeddings = self.model.encode(self.chunks, normalize_embeddings=True)
        else:
            self.embeddings = []

    @staticmethod
    def _dot(left: Any, right: Any) -> float:
        """Dot product for numpy arrays and dependency-free test vectors."""
        return float(sum(a * b for a, b in zip(left, right)))

    def retrieve(self, query: str, top_k: int = 4):
        if len(self.chunks) == 0:
            return []
        q = self.model.encode([query], normalize_embeddings=True)[0]
        query_terms = set(_TOKEN_RE.findall(query.lower()))
        scores = []
        for vector, chunk in zip(self.embeddings, self.chunks):
            semantic_score = self._dot(vector, q)
            # Preserve semantic ranking while resolving close scores in favor
            # of chunks that contain the user's actual terms. This is useful
            # for short policy queries where embedding models can over-weight
            # generic travel language. The normalized overlap is deliberately
            # small so it cannot swamp semantic similarity.
            chunk_terms = set(_TOKEN_RE.findall(chunk.lower()))
            overlap = len(query_terms & chunk_terms) / max(len(query_terms), 1)
            scores.append(semantic_score + _LEXICAL_BOOST * overlap)
        top = sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunk_ids[i]))[:top_k]
        return [
            {
                "text": self.chunks[i],
                "source": self.sources[i],
                "chunk_id": self.chunk_ids[i],
                "score": scores[i],
            }
            for i in top
        ]
