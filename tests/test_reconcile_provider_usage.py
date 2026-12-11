from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "reconcile_provider_usage.py"
FIXTURES = ROOT / "tests" / "fixtures"


def run(report: str, end: str = "provider_attempt_metrics.prom"):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--report",
            str(FIXTURES / report),
            "--metrics-start",
            str(FIXTURES / "provider_attempt_metrics_start.prom"),
            "--metrics-end",
            str(FIXTURES / end),
        ],
        capture_output=True,
        text=True,
    )


def test_reconcile_uses_paired_window_delta():
    result = run("provider_usage_report.json")
    assert result.returncode == 0, result.stderr
    assert "window=2026-12-10T00:00:00Z/2026-12-10T01:00:00Z" in result.stdout
    assert "metric_attempts=3" in result.stdout


def test_reconcile_mismatch_fails():
    result = run("provider_usage_report_mismatch.json")
    assert result.returncode == 1
    assert "delta=-1" in result.stdout


def test_reconcile_rejects_counter_reset(tmp_path):
    start = tmp_path / "start.prom"
    start.write_text(
        "airline_attempts_per_request_sum 3\nbooking_options_outbound_attempts_total 0\nairline_health_outbound_attempts_total 0\n",
        encoding="utf-8",
    )
    reset = tmp_path / "reset.prom"
    reset.write_text(
        "airline_attempts_per_request_sum 0\nbooking_options_outbound_attempts_total 0\nairline_health_outbound_attempts_total 0\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--report",
            str(FIXTURES / "provider_usage_report.json"),
            "--metrics-start",
            str(start),
            "--metrics-end",
            str(reset),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "counter reset" in result.stderr


def test_reconcile_rejects_one_metric_reset_hidden_by_another_rise(tmp_path):
    start = tmp_path / "start.prom"
    start.write_text(
        "airline_attempts_per_request_sum 5\n"
        "booking_options_outbound_attempts_total 5\n"
        "airline_health_outbound_attempts_total 0\n",
        encoding="utf-8",
    )
    end = tmp_path / "end.prom"
    end.write_text(
        "airline_attempts_per_request_sum 4\n"
        "booking_options_outbound_attempts_total 8\n"
        "airline_health_outbound_attempts_total 0\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--report", str(FIXTURES / "provider_usage_report.json"), "--metrics-start", str(start), "--metrics-end", str(end)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "airline_attempts_per_request_sum" in result.stderr
