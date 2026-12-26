# Offline RAG evaluation

`dataset_v1.json` is a versioned, hand-reviewed set of eight answerable travel
questions and one unanswerable negative. Tests call the real `rag/corpus` files
and reproduce the chunking contract in `rag/retriever.py`.

Run: `venv/bin/pytest -q tests/eval`

`sentence-transformers` is not a declared CI dependency here, so the evaluator
injects a deterministic, dependency-free test encoder into the production
`RAGRetriever`. The production cosine-ranking implementation and chunking
contract therefore run in CI without downloading model weights. It makes no
provider, network, paid, or LLM calls. The report includes per-case chunk IDs,
sources, thresholds, corpus counts, and limitations.

Measured: Recall@4 and MRR from the shipped retriever ranking, plus
negative/no-answer accuracy from the shipped corpus. Answer groundedness is
deliberately not scored: a lexical comparison against hand-written reference
answers would be self-scoring rather than an independent judge. Deterministic
test embeddings do not establish quality for the production all-MiniLM-L6-v2
model or live LLM answers. Source provenance is limited to the checked-in
Markdown corpus. Empty/degraded retrieval is regression-tested.
