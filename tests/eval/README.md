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

## Answer quality (separate from retrieval)

`answer_quality_v1.json` is a hand-reviewed contract of atomic claims, exact
evidence passages, citation sources, and abstention/unsupported-claim cases.
`answer_quality.py` scores an approved JSON capture with deterministic checks:
claim correctness, evidence groundedness, citation recall/precision,
abstention accuracy, and an explicit unsupported-claim rate. It is not an LLM
judge and does not infer semantic equivalence beyond the declared phrase
alternatives. The report is machine-readable and records provenance and
limitations.

### Recovery-safe collection

For an authorized offline transport, use `collect_answers()` from
`tests.eval.answer_quality`. Pass a transport callable and a private directory;
the collector validates unique case IDs, writes each complete response to a
mode-600 JSON file using a temporary file plus `fsync`/`replace`, and only then
requests the next case. Existing case files are reused, so a formatter crash or
transport failure resumes without reissuing successful cases. The collector
never logs response bodies, credentials, or URLs. Keep the directory outside
the repository with mode 0700.

Scoring remains offline and separate from collection. With `--allow-incomplete`,
the report records `missing_cases`, uses `null` for metrics with no observations,
and always keeps `thresholds_met: false` until every case is present. Without
that flag, an incomplete capture fails closed. Duplicate or unknown case IDs
are rejected.

No model-answer capture is bundled, so answer quality is unmeasured until a
reviewed capture is supplied. Score one with:

```text
venv/bin/python -m tests.eval.answer_quality --answers captured_answers.json --report answer_quality_report.json
```

Application `/ask` collection is intentionally disabled: that route may fan out
to paid flight/search providers. The evaluator sends no provider request and
supplies no credentials. Use the injected offline transport described above.
Synthetic golden/degraded answers in `test_answer_quality.py` test the scorer's
contract only; they are not model-quality evidence.

There is no general provider client in this evaluator. Any future provider-only
experiment must inject a transport explicitly, use only public built-in
evaluation examples, and persist responses through `collect_answers()` before
scoring. It must not call the application `/ask` route or any flight/search
provider.
