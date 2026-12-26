"""Deterministic answer-quality scorer for approved captures.

This module deliberately has no model/judge dependency. It checks versioned
atomic claims against checked-in evidence and explicit citations. It measures
the supplied answers; it does not manufacture answers or claim semantic
equivalence beyond the declared phrase contract.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).with_name("answer_quality_v1.json")
SOURCE_RE = re.compile(r"\b[a-z0-9_-]+\.md\b", re.IGNORECASE)


def _atomic_json(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    """Write JSON durably without exposing a partially formatted capture."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _dataset_cases(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    cases = dataset.get("cases", [])
    ids = [str(case.get("id", "")) for case in cases]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("evaluation dataset must contain unique non-empty case IDs")
    return cases


def collect_answers(
    transport: Any,
    *,
    dataset_path: Path | str = DATASET_PATH,
    capture_dir: Path | str,
    provenance: str = "approved-transport",
) -> Path:
    """Collect resumably through an injected transport, never a URL or app.

    Each transport result is atomically persisted before the next case is
    requested. Existing case files are reused, so a formatter or transport
    failure cannot cause successful cases to be requested again.
    """
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = _dataset_cases(dataset)
    directory = Path(capture_dir)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    outputs: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = str(case["id"])
        path = directory / f"{case_id}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("id") != case_id:
                raise ValueError(f"capture ID mismatch: {path.name}")
            outputs[case_id] = saved
            continue
        # Do not log or format transport output. Persist its complete response
        # first; any later reporting can recover from this file offline.
        response = transport(case)
        if not isinstance(response, dict):
            raise ValueError(f"transport returned a non-object for {case_id}")
        output = {"id": case_id, **response}
        _atomic_json(path, output)
        outputs[case_id] = output
    capture = directory / "capture.json"
    _atomic_json(capture, {
        "dataset": dataset["dataset"],
        "provenance": provenance,
        "outputs": [outputs[str(case["id"])] for case in cases],
    })
    return capture


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def _matches_group(answer: str, alternatives: list[str]) -> bool:
    return any(_norm(phrase) in answer for phrase in alternatives)


def _validate_evidence(dataset: dict[str, Any], corpus_dir: Path) -> None:
    for case in dataset["cases"]:
        for claim in case.get("claims", []):
            for evidence in claim.get("evidence", []):
                source_path = corpus_dir / evidence["source"]
                if not source_path.is_file():
                    raise ValueError(f"missing evidence source: {evidence['source']}")
                if evidence["quote"] not in source_path.read_text(encoding="utf-8"):
                    raise ValueError(
                        f"evidence quote not found in {evidence['source']}: {evidence['quote']}"
                    )


def _sources(answer: str, explicit: Any) -> set[str]:
    found = {match.lower() for match in SOURCE_RE.findall(answer)}
    if isinstance(explicit, list):
        found.update(_norm(item) for item in explicit if str(item).strip())
    return found


def _score_case(case: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    answer = _norm(output.get("answer", ""))
    citations = _sources(str(output.get("answer", "")), output.get("citations"))
    expected_sources = {source.lower() for source in case.get("citation_sources", [])}
    claims = case.get("claims", [])
    claim_rows = []
    for claim in claims:
        matched = all(_matches_group(answer, group) for group in claim.get("must_match", []))
        evidence_sources = {e["source"].lower() for e in claim.get("evidence", [])}
        grounded = matched and bool(citations & evidence_sources)
        claim_rows.append({
            "id": claim["id"],
            "matched": matched,
            "grounded": grounded,
            "evidence_sources": sorted(evidence_sources),
        })
    disallowed = [
        pattern for pattern in case.get("disallowed_patterns", []) if _norm(pattern) in answer
    ]
    abstention_patterns = case.get("abstention_patterns", [])
    abstained = bool(abstention_patterns) and any(_norm(p) in answer for p in abstention_patterns)
    citation_recall = (
        len(citations & expected_sources) / len(expected_sources) if expected_sources else float(not citations)
    )
    citation_precision = (
        len(citations & expected_sources) / len(citations) if citations else float(not expected_sources)
    )
    claim_count = len(claim_rows)
    matched_count = sum(bool(row["matched"]) for row in claim_rows)
    grounded_count = sum(bool(row["grounded"]) for row in claim_rows)
    return {
        "id": case["id"],
        "query": case["query"],
        "answerable": not case.get("unanswerable", False),
        "answer_present": bool(answer),
        "citations": sorted(citations),
        "claim_rows": claim_rows,
        "claim_correctness": matched_count / claim_count if claim_count else None,
        "groundedness": grounded_count / claim_count if claim_count else None,
        "citation_recall": citation_recall,
        "citation_precision": citation_precision,
        "unsupported_claims": disallowed,
        "unsupported_claim_rate": float(bool(disallowed)),
        "abstained": abstained,
        "abstention_correct": bool(abstained and not disallowed) if case.get("unanswerable") else None,
    }


def evaluate_answers(
    answers_path: Path | str,
    *,
    dataset_path: Path | str = DATASET_PATH,
    corpus_dir: Path | str = ROOT / "rag" / "corpus",
    report_path: Path | str | None = None,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = _dataset_cases(dataset)
    _validate_evidence(dataset, Path(corpus_dir))
    payload = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    if payload.get("dataset") not in {None, dataset["dataset"]}:
        raise ValueError("answer capture dataset does not match the evaluator dataset")
    raw_outputs = payload.get("outputs", [])
    if not isinstance(raw_outputs, list) or not all(isinstance(row, dict) for row in raw_outputs):
        raise ValueError("answer capture outputs must be a list of objects")
    output_ids = [str(row.get("id", "")) for row in raw_outputs]
    if len(output_ids) != len(set(output_ids)):
        raise ValueError("answer capture contains duplicate case IDs")
    known_ids = {str(case["id"]) for case in cases}
    unknown = sorted(set(output_ids) - known_ids)
    if unknown:
        raise ValueError(f"answer capture contains unknown case IDs: {', '.join(unknown)}")
    outputs = {str(row["id"]): row for row in raw_outputs}
    missing = [case["id"] for case in cases if case["id"] not in outputs]
    if missing:
        if not allow_incomplete:
            raise ValueError(f"answer capture is missing cases: {', '.join(missing)}")
        rows = [
            _score_case(case, outputs[case["id"]]) if case["id"] in outputs else {
                "id": case["id"], "query": case["query"], "status": "missing",
                "answerable": not case.get("unanswerable", False),
                "claim_correctness": None, "groundedness": None,
                "citation_recall": None, "citation_precision": None,
                "abstention_correct": None, "unsupported_claim_rate": None,
            }
            for case in cases
        ]
    else:
        rows = [_score_case(case, outputs[case["id"]]) for case in cases]
    answerable = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]

    def mean(rows_: list[dict[str, Any]], field: str) -> float | None:
        values = [float(row[field]) for row in rows_ if row[field] is not None]
        return sum(values) / len(values) if values else None

    report = {
        "dataset": dataset["dataset"],
        "dataset_version": dataset["version"],
        "scoring_mode": "deterministic_atomic_claims_and_corpus_evidence",
        "answer_source": payload.get("provenance", "unspecified-approved-capture"),
        "metrics": {metric: mean(answerable, metric) for metric in (
            "claim_correctness", "groundedness", "citation_recall", "citation_precision"
        )} | {
            "abstention_accuracy": mean(negative, "abstention_correct"),
            "unsupported_claim_rate": mean(rows, "unsupported_claim_rate"),
        },
        "thresholds": dataset["thresholds"],
        "cases": rows,
        "limitations": [
            "No LLM judge or paid/provider call is used; phrase contracts are intentionally narrower than semantic equivalence.",
            "Scores describe only the supplied capture and cannot establish live-model quality without provenance and a fresh capture.",
            "Citation checks accept only checked-in corpus filenames, not external web provenance.",
        ],
    }
    report["complete"] = not missing
    report["missing_cases"] = missing
    report["thresholds_met"] = report["complete"] and all(
        report["metrics"][metric] >= threshold
        if metric != "unsupported_claim_rate" and report["metrics"][metric] is not None
        else report["metrics"][metric] is not None and report["metrics"][metric] <= threshold
        for metric, threshold in dataset["thresholds"].items()
    )
    if report_path is not None:
        Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _local_app_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.hostname in {"127.0.0.1", "localhost", "::1"}


def collect_local_app_answers(
    app_url: str,
    dataset_path: Path | str = DATASET_PATH,
    *,
    max_cases: int = 1,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Deprecated: application collection is intentionally disabled.

    The evaluator must not invoke `/ask`, which can fan out to paid flight
    providers. Use :func:`collect_answers` with an explicitly injected,
    offline-safe transport instead.
    """
    raise RuntimeError("application /ask collection is disabled; use collect_answers with an offline transport")
    # Kept below only as historical reference for old callers; unreachable by design.
    if not _local_app_url(app_url):
        raise ValueError("--app-url must point to localhost, 127.0.0.1, or ::1")
    if max_cases != 1:
        raise ValueError("the live collector is intentionally limited to exactly one case")
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    case = next(case for case in dataset["cases"] if not case.get("unanswerable"))
    request_payload = {
        "origin": "JFK",
        "destination": "LAX",
        "date": "2030-01-15",
        "user_query": case["query"],
        "llm_mode": "cloud_only",
    }
    request = urllib.request.Request(
        app_url.rstrip("/") + "/ask",
        data=json.dumps(request_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"local app capture failed: {exc}") from exc
    answer = body.get("llm_response") if isinstance(body, dict) else None
    if not answer and isinstance(body, dict):
        result = body.get("result")
        answer = result.get("llm_response") if isinstance(result, dict) else None
    return {
        "dataset": dataset["dataset"],
        "provenance": {"source": "local-app-/ask", "url": app_url, "case_count": 1},
        "outputs": [{"id": case["id"], "answer": answer or "", "citations": []}],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, help="approved JSON capture to score")
    parser.add_argument("--report", type=Path, help="machine-readable JSON report path")
    parser.add_argument("--live-app", action="store_true", help="collect one answer from a local /ask app")
    parser.add_argument("--app-url", default="http://127.0.0.1:8000")
    parser.add_argument("--allow-network", action="store_true", help="required explicit opt-in for local app HTTP")
    parser.add_argument("--allow-incomplete", action="store_true", help="render an incomplete capture with null metrics; gate remains false")
    args = parser.parse_args(argv)
    if args.live_app:
        if not args.allow_network:
            parser.error("--live-app requires explicit --allow-network")
        capture = collect_local_app_answers(args.app_url)
        if not args.answers:
            parser.error("--live-app also requires --answers as the capture output path")
        _atomic_json(args.answers, capture)
    if not args.answers:
        parser.error("--answers is required; no model outputs are bundled with this repository")
    report = evaluate_answers(args.answers, report_path=args.report, allow_incomplete=args.allow_incomplete)
    print(json.dumps({"metrics": report["metrics"], "thresholds_met": report["thresholds_met"]}, sort_keys=True))
    return 0 if report["thresholds_met"] else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
