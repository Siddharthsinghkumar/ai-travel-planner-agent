from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from rag.retriever import RAGRetriever

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).with_name("dataset_v1.json")
TOKEN_RE = re.compile(r"[a-z0-9]+")
EMBEDDING_DIM = 384

def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())

class DeterministicEmbeddingModel:
    """Offline test encoder; RAGRetriever still performs production ranking."""

    def encode(self, texts: list[str], *, normalize_embeddings: bool = True) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIM
            for term in tokens(text):
                digest = hashlib.sha256(term.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
                # Positive hashed term counts approximate a sparse lexical
                # embedding while keeping the vector deterministic and cheap.
                vector[index] += 1.0
            if normalize_embeddings:
                norm = math.sqrt(sum(value * value for value in vector)) or 1.0
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class CorpusRetriever:
    """Production RAGRetriever with a deterministic, dependency-free encoder."""

    engine = "production-rag-retriever-deterministic-embeddings"

    def __init__(self, corpus_dir: Path | str = ROOT / "rag" / "corpus") -> None:
        self._retriever = RAGRetriever(str(corpus_dir), model=DeterministicEmbeddingModel())
        self.chunks = self._retriever.chunks
        self._doc_tokens = [tokens(chunk) for chunk in self.chunks]

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        return self._retriever.retrieve(query, top_k=top_k)

def evaluate_dataset(dataset_path=DATASET_PATH, report_path=None):
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    retriever = CorpusRetriever(ROOT / "rag" / "corpus")
    rows, positive_ids = [], {c["id"] for c in dataset["cases"] if not c.get("unanswerable")}
    for case in dataset["cases"]:
        results = retriever.retrieve(case["query"], case.get("top_k", 4))
        relevant = set(case.get("relevant_sources", []))
        rank = next((1 / i for i, r in enumerate(results, 1) if r["source"] in relevant), 0.0) if relevant else None
        row = {"id": case["id"], "query": case["query"], "retrieved_chunk_ids": [r["chunk_id"] for r in results], "retrieved_sources": [r["source"] for r in results], "recall_at_4": float(any(r["source"] in relevant for r in results[:4])) if relevant else None, "mrr": rank}
        if case.get("unanswerable"):
            # A negative is accepted only when retrieval has no corpus support
            # for at least one distinctive query term; raw BM25 score alone is
            # not a calibrated confidence value.
            corpus_terms = set(term for chunk in retriever._doc_tokens for term in chunk)
            unknown_terms = set(tokens(case["query"])) - corpus_terms
            row["no_answer_score"] = float(bool(unknown_terms) or not results or results[0]["score"] < case["max_retrieval_score"])
        rows.append(row)
    pos, neg = [r for r in rows if r["id"] in positive_ids], [r for r in rows if r["id"].startswith("negative-")]
    report = {"dataset": dataset["dataset"], "dataset_version": dataset["version"], "corpus_path": "rag/corpus", "corpus_file_count": len(set(retriever._retriever.sources)), "corpus_chunk_count": len(retriever.chunks), "retriever_engine": retriever.engine, "metrics": {"recall_at_4": sum(r["recall_at_4"] for r in pos) / len(pos), "mrr": sum(r["mrr"] for r in pos) / len(pos), "no_answer_accuracy": sum(r["no_answer_score"] for r in neg) / max(len(neg), 1)}, "cases": rows, "thresholds": dataset["thresholds"], "limitations": ["No paid or remote model calls.", "Ranking exercises the production RAGRetriever chunking and cosine-ranking implementation with a deterministic, dependency-free encoder; it is a CI regression signal, not a quality claim about unavailable all-MiniLM-L6-v2 weights.", "Answer quality/groundedness is intentionally not scored here: doing so without an independent judge would be self-scoring."]}
    if report_path is not None:
        Path(report_path).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report
