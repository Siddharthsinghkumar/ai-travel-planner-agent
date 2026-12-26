from pathlib import Path
from tests.eval.eval_harness import CorpusRetriever, evaluate_dataset

def test_real_corpus_evaluation_meets_versioned_thresholds(tmp_path: Path):
    report = evaluate_dataset(report_path=tmp_path / "report.json")
    assert report["corpus_file_count"] >= 20
    assert report["corpus_chunk_count"] > report["corpus_file_count"]
    assert report["retriever_engine"] == "production-rag-retriever-deterministic-embeddings"
    assert "groundedness" not in report["metrics"]
    for metric, threshold in report["thresholds"].items():
        assert report["metrics"][metric] >= threshold, (metric, report["metrics"][metric])
    assert (tmp_path / "report.json").exists()

def test_empty_retriever_fails_recall_gate():
    retriever = CorpusRetriever()
    retriever.chunks = []
    retriever._doc_tokens = []
    assert retriever.retrieve("What is the DOT 24 hour cancellation rule?") == []

def test_unanswerable_case_is_not_counted_as_relevant_hit():
    report = evaluate_dataset(report_path=None)
    negative = next(row for row in report["cases"] if row["id"] == "negative-mars-hotel-pet-policy")
    assert negative["no_answer_score"] == 1.0
    assert negative["recall_at_4"] is None

def test_eval_has_no_self_scoring_answer_judge():
    report = evaluate_dataset(report_path=None)
    assert "groundedness" not in report["metrics"]
    assert all("groundedness" not in row for row in report["cases"])
