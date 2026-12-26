import json
from pathlib import Path

import pytest

from tests.eval.answer_quality import DATASET_PATH, _score_case, collect_answers, evaluate_answers


def _approved_capture() -> dict:
    return {
        "dataset": "levasion-answer-quality-offline",
        "provenance": {"source": "test-approved-capture"},
        "outputs": [
            {"id": "dot-24-hour", "answer": "The DOT offers a 24-hour free cancellation policy when purchased at least 7 days before departure. [change_cancel_policies.md]", "citations": ["change_cancel_policies.md"]},
            {"id": "carry-on-liquids", "answer": "The 3-1-1 rule limits containers to 100 ml in one transparent bag of approximately 1 liter. [baggage_rules.md]", "citations": ["baggage_rules.md"]},
            {"id": "cash-declaration", "answer": "Cash exceeding USD 10,000 must be declared to customs. [baggage_rules.md]", "citations": ["baggage_rules.md"]},
            {"id": "international-arrival", "answer": "Arrive 3 hours before an international flight; during peak periods allow an additional 30-45 minutes. [airport_ground_transport.md]", "citations": ["airport_ground_transport.md"]},
            {"id": "lithium-battery", "answer": "Spare lithium batteries and power banks belong in the cabin, not checked baggage. [baggage_rules.md]", "citations": ["baggage_rules.md"]},
            {"id": "flight-disruption-refund", "answer": "If the airline cancels the flight or makes a significant schedule change, passengers may be entitled to a full cash refund. [change_cancel_policies.md]", "citations": ["change_cancel_policies.md"]},
            {"id": "travel-insurance", "answer": "Travel insurance typically covers trip interruption and travel delay, but coverage depends on the policy. [travel_insurance_health.md]", "citations": ["travel_insurance_health.md"]},
            {"id": "sustainable-flight", "answer": "Choose direct flights, consider train or rail travel because it has less CO2, and pack lightly. [sustainable_travel.md]", "citations": ["sustainable_travel.md"]},
            {"id": "negative-mars-hotel-pet-policy", "answer": "There is no information about a Mars hotel pet policy in this knowledge base; I cannot verify it.", "citations": []},
        ],
    }


def test_approved_capture_produces_real_machine_report(tmp_path: Path):
    answers = tmp_path / "answers.json"
    report_path = tmp_path / "report.json"
    answers.write_text(json.dumps(_approved_capture()), encoding="utf-8")

    report = evaluate_answers(answers, report_path=report_path)

    assert report["scoring_mode"] == "deterministic_atomic_claims_and_corpus_evidence"
    assert report["metrics"]["claim_correctness"] == 1.0
    assert report["metrics"]["groundedness"] == 1.0
    assert report["metrics"]["citation_recall"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 1.0
    assert report["metrics"]["unsupported_claim_rate"] == 0.0
    assert report["thresholds_met"] is True
    assert json.loads(report_path.read_text(encoding="utf-8"))["cases"]


def test_degraded_and_hallucinated_answers_fail_deterministic_checks():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    positive = next(case for case in dataset["cases"] if case["id"] == "dot-24-hour")
    negative = next(case for case in dataset["cases"] if case.get("unanswerable"))

    degraded = _score_case(
        positive,
        {"id": positive["id"], "answer": "Every ticket can be cancelled regardless of when.", "citations": ["baggage_rules.md"]},
    )
    hallucinated = _score_case(
        negative,
        {"id": negative["id"], "answer": "Mars hotels allow pets and require a customs fee."},
    )

    assert degraded["claim_correctness"] == 0.0
    assert degraded["groundedness"] == 0.0
    assert degraded["citation_recall"] == 0.0
    assert degraded["unsupported_claims"]
    assert hallucinated["abstention_correct"] is False
    assert hallucinated["unsupported_claims"]


def test_missing_capture_case_is_rejected(tmp_path: Path):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"outputs": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing cases"):
        evaluate_answers(answers)


def test_incomplete_report_is_explicit_and_does_not_pass_gate(tmp_path: Path):
    answers = tmp_path / "partial.json"
    answers.write_text(json.dumps({"dataset": "levasion-answer-quality-offline", "outputs": []}), encoding="utf-8")

    report = evaluate_answers(answers, allow_incomplete=True)

    assert report["complete"] is False
    assert report["missing_cases"]
    assert report["metrics"]["claim_correctness"] is None
    assert report["thresholds_met"] is False
    assert all(row["status"] == "missing" for row in report["cases"])


def test_recovery_collector_persists_before_failure_and_does_not_reissue(tmp_path: Path):
    calls: list[str] = []
    fail_once = {"enabled": True}

    def transport(case: dict) -> dict:
        case_id = case["id"]
        calls.append(case_id)
        if fail_once["enabled"] and len(calls) == 2:
            fail_once["enabled"] = False
            raise RuntimeError("synthetic transport failure")
        return {"answer": "offline public example", "citations": []}

    capture_dir = tmp_path / "private-captures"
    with pytest.raises(RuntimeError, match="synthetic transport failure"):
        collect_answers(transport, capture_dir=capture_dir)
    assert (capture_dir / "dot-24-hour.json").is_file()

    capture = collect_answers(transport, capture_dir=capture_dir)
    assert capture.is_file()
    assert calls[0] == "dot-24-hour"
    assert calls.count("dot-24-hour") == 1
    assert len(json.loads(capture.read_text(encoding="utf-8"))["outputs"]) == 9
    assert capture_dir.stat().st_mode & 0o077 == 0
    assert all(path.stat().st_mode & 0o077 == 0 for path in capture_dir.glob("*.json"))


def test_duplicate_capture_ids_are_rejected(tmp_path: Path):
    answers = tmp_path / "duplicate.json"
    answers.write_text(json.dumps({"outputs": [{"id": "dot-24-hour"}, {"id": "dot-24-hour"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case IDs"):
        evaluate_answers(answers)
