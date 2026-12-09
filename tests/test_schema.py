"""Unit tests for strict session schema validation."""

from __future__ import annotations

import pytest

from risk_pipeline.schema import ValidationError, validate_record


def _sample_raw_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "session_id": "s_test_001",
        "account_id": "acct_test",
        "event_ts": "2026-10-01T12:30:00.000000Z",
        "sensor_payload": '{"gyro":{"mean":0.1,"var":0.9,"n":25},"accel":{"mean":-0.2,"var":1.1,"n":30}}',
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
    row.update(overrides)
    return row


def test_valid_record_parses_cleanly() -> None:
    rec = validate_record(_sample_raw_row())
    assert rec.session_id == "s_test_001"
    assert rec.handshake_ms == 55.4
    assert rec.sensor_consistency == 0.88
    assert rec.battery_level == 0.62
    assert set(rec.sensor_payload.keys()) == {"gyro", "accel"}


def test_legitimate_nullable_columns_allowed() -> None:
    rec = validate_record(_sample_raw_row(battery_level="", sensor_consistency=""))
    assert rec.battery_level is None
    assert rec.sensor_consistency is None


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"event_ts": ""}, "MISSING_TIMESTAMP"),
        ({"event_ts": "not-a-timestamp"}, "INVALID_TIMESTAMP"),
        ({"sensor_payload": '{"gyro":{"mean":0.1,"var":'}, "MALFORMED_SENSOR_JSON"),
        ({"sensor_payload": "[1, 2, 3]"}, "MALFORMED_SENSOR_JSON"),
        ({"handshake_ms": "N/A"}, "INVALID_NUMERIC_FIELD"),
        ({"retry_count": "-"}, "INVALID_NUMERIC_FIELD"),
        ({"handshake_ms": "nan"}, "INVALID_NUMERIC_FIELD"),
        ({"session_id": ""}, "MISSING_SESSION_ID"),
        ({None: ["extra_col"]}, "MALFORMED_CSV_ROW"),
    ],
)
def test_malformed_records_raise_structured_validation_error(
    overrides: dict[object, object], expected_code: str
) -> None:
    raw = _sample_raw_row()
    raw.update(overrides)
    with pytest.raises(ValidationError) as exc_info:
        validate_record(raw)  # type: ignore[arg-type]
    assert exc_info.value.error_code == expected_code
