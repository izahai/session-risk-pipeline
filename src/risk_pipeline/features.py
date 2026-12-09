"""Shared feature engineering used identically in training and online serving.

Extracts structured features from the four raw columns:
  1. sensor_payload      -> sensor count, variance stats, sample counts, mean magnitude
  2. granted_permissions -> total count, sensitive count, location combo, per-perm flags
  3. client_ua           -> normalized format, OS/channel cross-field consistency checks
  4. event_ts            -> cyclical UTC hour/dow + strictly causal per-account history

Design notes:
- `noise_a`, `noise_b`, `noise_c` are intentionally excluded: EDA & Grouped CV show
  `noise_a` is an account-level confounder that hurts out-of-account generalization.
- `client_ua` version numbers are parsed and exposed by `parse_client_ua`, but excluded
  from the model feature vector because version is constant per account in training
  (only 6 heavily suspicious accounts; 5/35 overlap on the stream) and including it
  degrades StratifiedGroupKFold PR-AUC.
- Per-account history features are computed strictly causally (using only prior
  sessions of that account) via `AccountStateStore`, guaranteeing train/serve parity.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from risk_pipeline.schema import SessionRecord

KNOWN_PERMISSIONS: tuple[str, ...] = (
    "accounts",
    "camera",
    "contacts",
    "loc.coarse",
    "loc.fine",
    "net.state",
    "phone.state",
    "sms",
    "storage.read",
    "wifi.state",
)

SENSITIVE_PERMISSIONS: frozenset[str] = frozenset(
    {"loc.fine", "camera", "sms", "contacts", "accounts", "phone.state"}
)

UA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "slash",
        re.compile(
            r"^GCApp/(\d+)\.(\d+)\.(\d+)\s+\((os_[a-z0-9_]+);\s+build=([a-z0-9_]+)\)$",
            re.IGNORECASE,
        ),
    ),
    (
        "os_prefix",
        re.compile(
            r"^(os_[a-z0-9_]+)\s+GCApp\s+v(\d+)\.(\d+)\.(\d+)\s+\[([a-z0-9_]+)\]$",
            re.IGNORECASE,
        ),
    ),
    (
        "dash",
        re.compile(
            r"^gcapp-(\d+)\.(\d+)\.(\d+)-([a-z0-9_]+)\s+(os_[a-z0-9_]+)$",
            re.IGNORECASE,
        ),
    ),
)

WARMUP_SESSION_CAP = 10

NUMERIC_FEATURES: tuple[str, ...] = (
    # Core telemetry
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
    "sensor_consistency_missing",
    "battery_level_missing",
    # Parsed sensor_payload
    "sensor_count",
    "sensor_mean_var",
    "sensor_min_var",
    "sensor_max_var",
    "sensor_std_var",
    "sensor_low_var_count",
    "sensor_mean_n",
    "sensor_sum_n",
    "sensor_mean_abs_mean",
    # Parsed granted_permissions
    "perm_count",
    "perm_sensitive_count",
    "perm_has_both_loc",
    "perm_unknown_count",
    *(f"perm_{p}" for p in KNOWN_PERMISSIONS),
    # Parsed client_ua consistency checks
    "ua_parse_ok",
    "ua_os_mismatch",
    "ua_channel_mismatch",
    # Parsed event_ts (stateless)
    "utc_hour_sin",
    "utc_hour_cos",
    "utc_dow_sin",
    "utc_dow_cos",
    "is_weekend",
    "is_utc_night",
    # Strictly causal per-account history (from event_ts order)
    "acct_warmup_ratio",
    "acct_sessions_1h",
    "acct_sessions_24h",
    "log_time_since_prev_s",
    "acct_circ_hour_dev_h",
    "acct_prior_mean_hs",
    "acct_hs_delta",
    "acct_prior_mean_rc",
    "acct_rc_delta",
    "acct_prior_mean_sc",
    "acct_sc_delta",
    "acct_prior_mean_svar",
    "acct_svar_delta",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "connection_type",
    "os_family",
    "app_build_channel",
    "ua_format",
)

ALL_FEATURES: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)


@dataclass(frozen=True, slots=True)
class ParsedUA:
    """Normalized representation of the inconsistent client_ua string."""

    ua_format: str
    version_major: int | None
    version_minor: int | None
    version_patch: int | None
    os_family: str
    build_channel: str
    parse_ok: bool


def parse_client_ua(ua: str) -> ParsedUA:
    """Parse the three known client_ua formats with graceful unknown fallback."""
    cleaned = ua.strip()
    for fmt, pattern in UA_PATTERNS:
        match = pattern.match(cleaned)
        if not match:
            continue
        if fmt == "slash":
            major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
            os_fam, channel = match.group(4).lower(), match.group(5).lower()
        elif fmt == "os_prefix":
            os_fam = match.group(1).lower()
            major, minor, patch = int(match.group(2)), int(match.group(3)), int(match.group(4))
            channel = match.group(5).lower()
        else:  # dash
            major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
            channel, os_fam = match.group(4).lower(), match.group(5).lower()
        return ParsedUA(
            ua_format=fmt,
            version_major=major,
            version_minor=minor,
            version_patch=patch,
            os_family=os_fam,
            build_channel=channel,
            parse_ok=True,
        )
    return ParsedUA(
        ua_format="unknown",
        version_major=None,
        version_minor=None,
        version_patch=None,
        os_family="unknown",
        build_channel="unknown",
        parse_ok=False,
    )


def extract_sensor_features(payload: dict[str, dict[str, float]]) -> dict[str, float]:
    """Summarize sensor_payload JSON into numeric features."""
    if not payload:
        return {
            "sensor_count": 0.0,
            "sensor_mean_var": math.nan,
            "sensor_min_var": math.nan,
            "sensor_max_var": math.nan,
            "sensor_std_var": math.nan,
            "sensor_low_var_count": 0.0,
            "sensor_mean_n": math.nan,
            "sensor_sum_n": 0.0,
            "sensor_mean_abs_mean": math.nan,
        }

    variances = [s["var"] for s in payload.values()]
    counts = [s["n"] for s in payload.values()]
    abs_means = [abs(s["mean"]) for s in payload.values()]
    n_sensors = len(variances)
    mean_var = sum(variances) / n_sensors
    std_var = math.sqrt(sum((v - mean_var) ** 2 for v in variances) / n_sensors)

    return {
        "sensor_count": float(n_sensors),
        "sensor_mean_var": mean_var,
        "sensor_min_var": min(variances),
        "sensor_max_var": max(variances),
        "sensor_std_var": std_var,
        "sensor_low_var_count": float(sum(1 for v in variances if v <= 0.1)),
        "sensor_mean_n": sum(counts) / n_sensors,
        "sensor_sum_n": float(sum(counts)),
        "sensor_mean_abs_mean": sum(abs_means) / n_sensors,
    }


def extract_permission_features(raw_perms: str) -> dict[str, float]:
    """Summarize semicolon-separated granted_permissions."""
    tokens = {p.strip().lower() for p in raw_perms.split(";") if p.strip()}
    known_set = set(KNOWN_PERMISSIONS)
    feats: dict[str, float] = {
        "perm_count": float(len(tokens)),
        "perm_sensitive_count": float(len(tokens & SENSITIVE_PERMISSIONS)),
        "perm_has_both_loc": float("loc.fine" in tokens and "loc.coarse" in tokens),
        "perm_unknown_count": float(len(tokens - known_set)),
    }
    for perm in KNOWN_PERMISSIONS:
        feats[f"perm_{perm}"] = float(perm in tokens)
    return feats


@dataclass(slots=True)
class _AccountHistory:
    count: int = 0
    last_ts: float | None = None
    ts_1h: deque[float] = field(default_factory=deque)
    ts_24h: deque[float] = field(default_factory=deque)
    hour_cos_sum: float = 0.0
    hour_sin_sum: float = 0.0
    hs_sum: float = 0.0
    rc_sum: float = 0.0
    sc_sum: float = 0.0
    sc_count: int = 0
    svar_sum: float = 0.0
    svar_count: int = 0


class AccountStateStore:
    """Bounded LRU store of strictly causal per-account session statistics."""

    def __init__(self, max_accounts: int = 100_000) -> None:
        if max_accounts <= 0:
            raise ValueError("max_accounts must be positive")
        self._max_accounts = max_accounts
        self._states: OrderedDict[str, _AccountHistory] = OrderedDict()

    def __len__(self) -> int:
        return len(self._states)

    def _get_or_create(self, account_id: str) -> _AccountHistory:
        state = self._states.get(account_id)
        if state is None:
            state = _AccountHistory()
            self._states[account_id] = state
            if len(self._states) > self._max_accounts:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(account_id)
        return state

    def peek_features(
        self,
        record: SessionRecord,
        *,
        utc_angle: float,
        sensor_mean_var: float,
    ) -> dict[str, float]:
        """Compute strictly causal features from prior history (does NOT mutate)."""
        state = self._states.get(record.account_id)
        if state is None or state.count == 0:
            return {
                "acct_warmup_ratio": 0.0,
                "acct_sessions_1h": 0.0,
                "acct_sessions_24h": 0.0,
                "log_time_since_prev_s": math.nan,
                "acct_circ_hour_dev_h": math.nan,
                "acct_prior_mean_hs": math.nan,
                "acct_hs_delta": math.nan,
                "acct_prior_mean_rc": math.nan,
                "acct_rc_delta": math.nan,
                "acct_prior_mean_sc": math.nan,
                "acct_sc_delta": math.nan,
                "acct_prior_mean_svar": math.nan,
                "acct_svar_delta": math.nan,
            }

        ts_s = record.event_dt.timestamp()
        # Count prior events within 1h / 24h without mutating deques on peek
        sessions_1h = sum(1 for t in state.ts_1h if 0.0 <= ts_s - t <= 3600.0)
        sessions_24h = sum(1 for t in state.ts_24h if 0.0 <= ts_s - t <= 86400.0)
        dt_prev = (
            math.log1p(max(0.0, ts_s - state.last_ts))
            if state.last_ts is not None
            else math.nan
        )

        mean_angle = math.atan2(state.hour_sin_sum, state.hour_cos_sum)
        circ_dev_h = (
            abs(math.atan2(math.sin(utc_angle - mean_angle), math.cos(utc_angle - mean_angle)))
            * 12.0
            / math.pi
        )

        prior_hs = state.hs_sum / state.count
        prior_rc = state.rc_sum / state.count

        if state.sc_count > 0:
            prior_sc = state.sc_sum / state.sc_count
            sc_delta = (
                record.sensor_consistency - prior_sc
                if record.sensor_consistency is not None
                else math.nan
            )
        else:
            prior_sc = math.nan
            sc_delta = math.nan

        if state.svar_count > 0:
            prior_svar = state.svar_sum / state.svar_count
            svar_delta = (
                sensor_mean_var - prior_svar
                if not math.isnan(sensor_mean_var)
                else math.nan
            )
        else:
            prior_svar = math.nan
            svar_delta = math.nan

        return {
            "acct_warmup_ratio": min(state.count, WARMUP_SESSION_CAP) / float(WARMUP_SESSION_CAP),
            "acct_sessions_1h": float(sessions_1h),
            "acct_sessions_24h": float(sessions_24h),
            "log_time_since_prev_s": dt_prev,
            "acct_circ_hour_dev_h": circ_dev_h,
            "acct_prior_mean_hs": prior_hs,
            "acct_hs_delta": record.handshake_ms - prior_hs,
            "acct_prior_mean_rc": prior_rc,
            "acct_rc_delta": record.retry_count - prior_rc,
            "acct_prior_mean_sc": prior_sc,
            "acct_sc_delta": sc_delta,
            "acct_prior_mean_svar": prior_svar,
            "acct_svar_delta": svar_delta,
        }

    def update(
        self,
        record: SessionRecord,
        *,
        utc_angle: float,
        sensor_mean_var: float,
    ) -> None:
        """Record a validated session into per-account causal history."""
        state = self._get_or_create(record.account_id)
        ts_s = record.event_dt.timestamp()

        while state.ts_1h and ts_s - state.ts_1h[0] > 3600.0:
            state.ts_1h.popleft()
        while state.ts_24h and ts_s - state.ts_24h[0] > 86400.0:
            state.ts_24h.popleft()

        state.count += 1
        if state.last_ts is None or ts_s >= state.last_ts:
            state.last_ts = ts_s
        state.ts_1h.append(ts_s)
        state.ts_24h.append(ts_s)
        state.hour_cos_sum += math.cos(utc_angle)
        state.hour_sin_sum += math.sin(utc_angle)
        state.hs_sum += record.handshake_ms
        state.rc_sum += record.retry_count
        if record.sensor_consistency is not None:
            state.sc_sum += record.sensor_consistency
            state.sc_count += 1
        if not math.isnan(sensor_mean_var):
            state.svar_sum += sensor_mean_var
            state.svar_count += 1


class FeatureExtractor:
    """Transforms validated SessionRecords into model-ready feature rows."""

    def __init__(self, state_store: AccountStateStore | None = None) -> None:
        self.state_store = state_store if state_store is not None else AccountStateStore()

    def extract_one(self, record: SessionRecord, *, update_state: bool = True) -> dict[str, object]:
        """Extract features for a single session, then optionally update account state."""
        feats: dict[str, object] = {
            "handshake_ms": record.handshake_ms,
            "retry_count": record.retry_count,
            "sensor_consistency": (
                record.sensor_consistency if record.sensor_consistency is not None else math.nan
            ),
            "session_duration_s": record.session_duration_s,
            "scan_duration_ms": record.scan_duration_ms,
            "visible_network_count": record.visible_network_count,
            "battery_level": (
                record.battery_level if record.battery_level is not None else math.nan
            ),
            "storage_free_ratio": record.storage_free_ratio,
            "ram_used_ratio": record.ram_used_ratio,
            "process_count": record.process_count,
            "step_ratio": record.step_ratio,
            "hour_of_day": record.hour_of_day,
            "sensor_consistency_missing": float(record.sensor_consistency is None),
            "battery_level_missing": float(record.battery_level is None),
            "connection_type": record.connection_type,
            "os_family": record.os_family,
            "app_build_channel": record.app_build_channel,
        }

        sensor_feats = extract_sensor_features(record.sensor_payload)
        feats.update(sensor_feats)
        feats.update(extract_permission_features(record.granted_permissions))

        ua = parse_client_ua(record.client_ua)
        feats["ua_format"] = ua.ua_format
        feats["ua_parse_ok"] = float(ua.parse_ok)
        feats["ua_os_mismatch"] = float(ua.os_family != record.os_family) if ua.parse_ok else 1.0
        feats["ua_channel_mismatch"] = (
            float(ua.build_channel != record.app_build_channel) if ua.parse_ok else 1.0
        )

        dt = record.event_dt
        utc_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        utc_angle = 2.0 * math.pi * utc_hour / 24.0
        dow_angle = 2.0 * math.pi * dt.weekday() / 7.0
        feats["utc_hour_sin"] = math.sin(utc_angle)
        feats["utc_hour_cos"] = math.cos(utc_angle)
        feats["utc_dow_sin"] = math.sin(dow_angle)
        feats["utc_dow_cos"] = math.cos(dow_angle)
        feats["is_weekend"] = float(dt.weekday() >= 5)
        feats["is_utc_night"] = float(dt.hour >= 20 or dt.hour <= 6)

        causal_feats = self.state_store.peek_features(
            record,
            utc_angle=utc_angle,
            sensor_mean_var=sensor_feats["sensor_mean_var"],
        )
        feats.update(causal_feats)

        if update_state:
            self.state_store.update(
                record,
                utc_angle=utc_angle,
                sensor_mean_var=sensor_feats["sensor_mean_var"],
            )

        return feats

    def transform_batch(self, records: Iterable[SessionRecord]) -> pd.DataFrame:
        """Extract features across an iterable of records in arrival order."""
        rows = [self.extract_one(rec, update_state=True) for rec in records]
        return pd.DataFrame(rows, columns=list(ALL_FEATURES))

    @staticmethod
    def to_dataframe(feature_dict: dict[str, object]) -> pd.DataFrame:
        """Convert a single extracted feature dict into a 1-row DataFrame."""
        return pd.DataFrame([feature_dict], columns=list(ALL_FEATURES))

    @staticmethod
    def empty_frame_for_smoke_test() -> pd.DataFrame:
        """Create a deterministic synthetic 1-row DataFrame for startup model verification."""
        row: dict[str, object] = {col: 0.0 for col in NUMERIC_FEATURES}
        row.update(
            {
                "handshake_ms": 65.0,
                "retry_count": 1.0,
                "sensor_consistency": 0.85,
                "sensor_count": 5.0,
                "sensor_mean_var": 1.0,
                "perm_count": 4.0,
                "ua_parse_ok": 1.0,
                "connection_type": "wifi",
                "os_family": "os_a",
                "app_build_channel": "stable",
                "ua_format": "slash",
            }
        )
        return pd.DataFrame([row], columns=list(ALL_FEATURES))
