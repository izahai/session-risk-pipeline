"""Unit and integration tests for the streaming risk pipeline and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from risk_pipeline.cli import main as cli_main
from risk_pipeline.pipeline import PipelineConfig, StreamingRiskPipeline
from risk_pipeline.schema import REQUIRED_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED_MODEL = REPO_ROOT / "artifacts" / "model.joblib"


def _valid_row(idx: int, account_id: str = "acct_1") -> dict[str, str]:
    return {
        "session_id": f"s_{idx:03d}",
        "account_id": account_id,
        "event_ts": f"2026-10-01T12:{idx % 60:02d}:00.000000Z",
        "sensor_payload": (
            '{"gyro":{"mean":0.1,"var":0.9,"n":25},"accel":{"mean":-0.2,"var":1.1,"n":30}}'
        ),
        "granted_permissions": "camera;loc.fine;wifi.state",
        "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
        "handshake_ms": "55.4",
        "retry_count": "1",
        "sensor_consistency": "0.88",
        "session_duration_s": "210.5",
        "scan_duration_ms": "500.0",
        "visible_network_count": "7",
        "battery_level": "0.62",
        "storage_free_ratio": "0.45",
        "ram_used_ratio": "0.55",
        "process_count": "110",
        "step_ratio": "0.0003",
        "hour_of_day": "12",
        "connection_type": "wifi",
        "os_family": "os_a",
        "app_build_channel": "stable",
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_pipeline_scores_valid_and_quarantines_malformed(tmp_path: Path) -> None:
    bad_ts = {**_valid_row(1), "event_ts": ""}
    bad_json = {**_valid_row(2), "sensor_payload": '{"gyro":'}
    bad_num = {**_valid_row(3), "handshake_ms": "N/A"}

    rows = [_valid_row(0), bad_ts, bad_json, bad_num, _valid_row(4, account_id="acct_2")]
    in_csv = _write_csv(tmp_path / "mini_stream.csv", rows)
    out_dir = tmp_path / "out"

    cfg = PipelineConfig(input_csv=in_csv, model_path=COMMITTED_MODEL, output_dir=out_dir)
    summary = StreamingRiskPipeline(cfg).run()

    assert summary["records_received"] == 5
    assert summary["records_scored"] == 2
    assert summary["records_dead_lettered"] == 3
    assert summary["dead_letter_by_code"] == {
        "MISSING_TIMESTAMP": 1,
        "MALFORMED_SENSOR_JSON": 1,
        "INVALID_NUMERIC_FIELD": 1,
    }
    assert summary["unique_accounts_tracked"] == 2

    with (out_dir / "scored_sessions.csv").open("r", encoding="utf-8") as fh:
        scored_rows = list(csv.DictReader(fh))
    assert [r["session_id"] for r in scored_rows] == ["s_000", "s_004"]
    for r in scored_rows:
        score = float(r["risk_score"])
        assert 0.0 <= score <= 1.0
        assert r["risk_tier"] in ("low", "medium", "high")

    dlq_lines = (out_dir / "dead_letter.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(dlq_lines) == 3
    assert json.loads(dlq_lines[0])["error_code"] == "MISSING_TIMESTAMP"


def test_backpressure_block_policy_is_lossless(tmp_path: Path) -> None:
    rows = [_valid_row(i, account_id=f"acct_{i % 3}") for i in range(12)]
    in_csv = _write_csv(tmp_path / "burst.csv", rows)

    cfg = PipelineConfig(
        input_csv=in_csv,
        model_path=COMMITTED_MODEL,
        output_dir=tmp_path / "out_block",
        queue_maxsize=2,
        overflow_policy="block",
        enqueue_timeout_s=0.005,
        consumer_delay_ms=5.0,
    )
    summary = StreamingRiskPipeline(cfg).run()

    assert summary["records_received"] == 12
    assert summary["records_scored"] == 12
    assert summary["records_dead_lettered"] == 0
    assert summary["backpressure"]["backpressure_events"] > 0


def test_backpressure_shed_policy_routes_overflow_to_dlq(tmp_path: Path) -> None:
    rows = [_valid_row(i) for i in range(12)]
    in_csv = _write_csv(tmp_path / "burst_shed.csv", rows)

    cfg = PipelineConfig(
        input_csv=in_csv,
        model_path=COMMITTED_MODEL,
        output_dir=tmp_path / "out_shed",
        queue_maxsize=1,
        overflow_policy="shed",
        enqueue_timeout_s=0.002,
        consumer_delay_ms=15.0,
    )
    summary = StreamingRiskPipeline(cfg).run()

    assert summary["records_received"] == 12
    assert summary["records_scored"] + summary["records_dead_lettered"] == 12
    assert summary["dead_letter_by_code"].get("BACKPRESSURE_SHED", 0) > 0


def test_cli_stream_exits_with_code_2_on_missing_model(tmp_path: Path) -> None:
    in_csv = _write_csv(tmp_path / "mini.csv", [_valid_row(0)])
    rc = cli_main(
        [
            "stream",
            "--input-csv",
            str(in_csv),
            "--model-path",
            str(tmp_path / "nonexistent.joblib"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2
