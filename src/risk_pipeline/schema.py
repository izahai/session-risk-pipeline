"""Strict input validation for incoming session records.

Distinguishes legitimate nullable telemetry (battery_level, sensor_consistency,
which are ~7% and ~4% missing in training data) from schema-corrupt records
(missing IDs, missing/invalid ISO-8601 timestamps, truncated JSON sensor
payloads, or non-numeric strings like 'N/A'/'-' in numeric columns).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

REQUIRED_COLUMNS: tuple[str, ...] = (
    "session_id",
    "account_id",
    "event_ts",
    "sensor_payload",
    "granted_permissions",
    "client_ua",
    "handshake_ms",
    "retry_count",
    "sensor_consistency",
    "session_duration_s",
    "scan_duration_ms",
    "visible_network_count",
    "battery_level",
    "storage_free_ratio",
    "ram_used_ratio",
    "process_count",
    "step_ratio",
    "hour_of_day",
    "connection_type",
    "os_family",
    "app_build_channel",
)

# Columns observed as legitimately nullable in sessions_train.csv.
NULLABLE_NUMERIC_COLUMNS: frozenset[str] = frozenset(
    {"sensor_consistency", "battery_level"}
)

REQUIRED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "handshake_ms",
    "retry_count",
    "session_duration_s",
    "scan_duration_ms",
    "visible_network_count",
    "storage_free_ratio",
    "ram_used_ratio",
    "process_count",
    "step_ratio",
    "hour_of_day",
)

ALL_NUMERIC_COLUMNS: tuple[str, ...] = (
    *REQUIRED_NUMERIC_COLUMNS,
    "sensor_consistency",
    "battery_level",
)


class ValidationError(ValueError):
    """Structured validation error used for Dead-Letter Queue routing."""

    def __init__(self, error_code: str, detail: str) -> None:
        super().__init__(f"{error_code}: {detail}")
        self.error_code = error_code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """Validated, strongly-typed session event ready for feature extraction."""

    session_id: str
    account_id: str
    event_ts_raw: str
    event_dt: datetime
    sensor_payload: dict[str, dict[str, float]]
    granted_permissions: str
    client_ua: str
    handshake_ms: float
    retry_count: float
    sensor_consistency: float | None
    session_duration_s: float
    scan_duration_ms: float
    visible_network_count: float
    battery_level: float | None
    storage_free_ratio: float
    ram_used_ratio: float
    process_count: float
    step_ratio: float
    hour_of_day: float
    connection_type: str
    os_family: str
    app_build_channel: str
    label: int | None = None


def _parse_float(raw: Any, field: str, *, allow_null: bool) -> float | None:
    if raw is None:
        if allow_null:
            return None
        raise ValidationError("MISSING_NUMERIC_FIELD", f"Field '{field}' is missing")

    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isnan(val):
            if allow_null:
                return None
            raise ValidationError("INVALID_NUMERIC_FIELD", f"Field '{field}' is NaN")
        if math.isinf(val):
            raise ValidationError("INVALID_NUMERIC_FIELD", f"Field '{field}' is infinite")
        return val

    text = str(raw).strip()
    if text == "":
        if allow_null:
            return None
        raise ValidationError("MISSING_NUMERIC_FIELD", f"Field '{field}' is empty")

    try:
        val = float(text)
    except ValueError as exc:
        raise ValidationError(
            "INVALID_NUMERIC_FIELD",
            f"Field '{field}' has non-numeric value {raw!r}",
        ) from exc

    if math.isnan(val) or math.isinf(val):
        raise ValidationError(
            "INVALID_NUMERIC_FIELD",
            f"Field '{field}' has non-finite value {raw!r}",
        )
    return val


def _parse_timestamp(raw: Any) -> tuple[str, datetime]:
    if raw is None or str(raw).strip() == "":
        raise ValidationError("MISSING_TIMESTAMP", "Field 'event_ts' is empty or missing")
    ts_str = str(raw).strip()
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(
            "INVALID_TIMESTAMP", f"Cannot parse ISO-8601 timestamp {ts_str!r}"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return ts_str, dt


def _parse_sensor_json(raw: Any) -> dict[str, dict[str, float]]:
    if raw is None or str(raw).strip() == "":
        raise ValidationError("MALFORMED_SENSOR_JSON", "Field 'sensor_payload' is empty")
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ValidationError(
            "MALFORMED_SENSOR_JSON", f"Invalid JSON in sensor_payload: {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ValidationError(
            "MALFORMED_SENSOR_JSON",
            f"sensor_payload must be a JSON object, got {type(parsed).__name__}",
        )

    cleaned: dict[str, dict[str, float]] = {}
    for sensor_name, stats in parsed.items():
        if not isinstance(stats, dict):
            raise ValidationError(
                "MALFORMED_SENSOR_JSON",
                f"Sensor '{sensor_name}' entry must be an object",
            )
        try:
            mean_v = float(stats["mean"])
            var_v = float(stats["var"])
            n_v = float(stats["n"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(
                "MALFORMED_SENSOR_JSON",
                f"Sensor '{sensor_name}' missing numeric mean/var/n",
            ) from exc
        if any(math.isnan(x) or math.isinf(x) for x in (mean_v, var_v, n_v)):
            raise ValidationError(
                "MALFORMED_SENSOR_JSON",
                f"Sensor '{sensor_name}' contains non-finite values",
            )
        cleaned[str(sensor_name)] = {"mean": mean_v, "var": var_v, "n": n_v}
    return cleaned


def validate_record(raw: dict[str, Any]) -> SessionRecord:
    """Validate a raw dict (e.g., from csv.DictReader) into a SessionRecord."""
    if not isinstance(raw, dict):
        raise ValidationError("INVALID_RECORD_TYPE", "Record must be a mapping")

    # csv.DictReader stores unaligned extra columns under key None.
    if None in raw:
        raise ValidationError(
            "MALFORMED_CSV_ROW", f"Row contains unexpected extra columns: {raw[None]!r}"
        )

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw]
    if missing_cols:
        raise ValidationError(
            "MISSING_COLUMNS", f"Missing required columns: {', '.join(missing_cols)}"
        )

    session_id = str(raw["session_id"]).strip() if raw["session_id"] is not None else ""
    account_id = str(raw["account_id"]).strip() if raw["account_id"] is not None else ""
    if not session_id:
        raise ValidationError("MISSING_SESSION_ID", "Field 'session_id' is empty")
    if not account_id:
        raise ValidationError("MISSING_ACCOUNT_ID", "Field 'account_id' is empty")

    event_ts_raw, event_dt = _parse_timestamp(raw["event_ts"])
    sensor_payload = _parse_sensor_json(raw["sensor_payload"])

    numerics: dict[str, float | None] = {}
    for col in ALL_NUMERIC_COLUMNS:
        numerics[col] = _parse_float(
            raw[col], col, allow_null=(col in NULLABLE_NUMERIC_COLUMNS)
        )

    label: int | None = None
    if "label" in raw and raw["label"] is not None and str(raw["label"]).strip() != "":
        try:
            label_int = int(raw["label"])
        except ValueError as exc:
            raise ValidationError(
                "INVALID_LABEL", f"Non-integer label {raw['label']!r}"
            ) from exc
        if label_int not in (0, 1):
            raise ValidationError("INVALID_LABEL", f"Label must be 0 or 1, got {label_int}")
        label = label_int

    return SessionRecord(
        session_id=session_id,
        account_id=account_id,
        event_ts_raw=event_ts_raw,
        event_dt=event_dt,
        sensor_payload=sensor_payload,
        granted_permissions=str(raw["granted_permissions"] or "").strip(),
        client_ua=str(raw["client_ua"] or "").strip(),
        handshake_ms=numerics["handshake_ms"],  # type: ignore[arg-type]
        retry_count=numerics["retry_count"],  # type: ignore[arg-type]
        sensor_consistency=numerics["sensor_consistency"],
        session_duration_s=numerics["session_duration_s"],  # type: ignore[arg-type]
        scan_duration_ms=numerics["scan_duration_ms"],  # type: ignore[arg-type]
        visible_network_count=numerics["visible_network_count"],  # type: ignore[arg-type]
        battery_level=numerics["battery_level"],
        storage_free_ratio=numerics["storage_free_ratio"],  # type: ignore[arg-type]
        ram_used_ratio=numerics["ram_used_ratio"],  # type: ignore[arg-type]
        process_count=numerics["process_count"],  # type: ignore[arg-type]
        step_ratio=numerics["step_ratio"],  # type: ignore[arg-type]
        hour_of_day=numerics["hour_of_day"],  # type: ignore[arg-type]
        connection_type=str(raw["connection_type"] or "unknown").strip().lower(),
        os_family=str(raw["os_family"] or "unknown").strip().lower(),
        app_build_channel=str(raw["app_build_channel"] or "unknown").strip().lower(),
        label=label,
    )
