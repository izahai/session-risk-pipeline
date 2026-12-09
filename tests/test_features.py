"""Unit tests for feature engineering, causal account state, and train/serve parity."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from risk_pipeline.features import (
    ALL_FEATURES,
    AccountStateStore,
    FeatureExtractor,
    extract_permission_features,
    extract_sensor_features,
    parse_client_ua,
)
from risk_pipeline.schema import SessionRecord, validate_record


def _make_record(**overrides: object) -> SessionRecord:
    raw: dict[str, object] = {
        "session_id": "s_001",
        "account_id": "acct_1",
        "event_ts": "2026-10-01T12:00:00.000000Z",
        "sensor_payload": (
            '{"gyro":{"mean":0.1,"var":0.05,"n":20},'
            '"accel":{"mean":-0.3,"var":1.05,"n":30}}'
        ),
        "granted_permissions": "camera;loc.fine;loc.coarse;wifi.state",
        "client_ua": "GCApp/4.2.1 (os_a; build=stable)",
        "handshake_ms": "60.0",
        "retry_count": "1",
        "sensor_consistency": "0.90",
        "session_duration_s": "180.0",
        "scan_duration_ms": "400.0",
        "visible_network_count": "6",
        "battery_level": "0.75",
        "storage_free_ratio": "0.50",
        "ram_used_ratio": "0.45",
        "process_count": "100",
        "step_ratio": "0.0002",
        "hour_of_day": "12",
        "connection_type": "wifi",
        "os_family": "os_a",
        "app_build_channel": "stable",
    }
    raw.update(overrides)
    return validate_record(raw)


@pytest.mark.parametrize(
    ("ua_str", "expected_fmt", "expected_os", "expected_ch", "expected_ver"),
    [
        ("GCApp/4.2.1 (os_a; build=stable)", "slash", "os_a", "stable", (4, 2, 1)),
        ("os_b GCApp v3.10.2 [beta]", "os_prefix", "os_b", "beta", (3, 10, 2)),
        ("gcapp-5.0.0-canary os_a", "dash", "os_a", "canary", (5, 0, 0)),
    ],
)
def test_parse_client_ua_all_known_formats(
    ua_str: str,
    expected_fmt: str,
    expected_os: str,
    expected_ch: str,
    expected_ver: tuple[int, int, int],
) -> None:
    parsed = parse_client_ua(ua_str)
    assert parsed.parse_ok is True
    assert parsed.ua_format == expected_fmt
    assert parsed.os_family == expected_os
    assert parsed.build_channel == expected_ch
    assert (parsed.version_major, parsed.version_minor, parsed.version_patch) == expected_ver


def test_parse_client_ua_unknown_fallback() -> None:
    parsed = parse_client_ua("CustomScraper/1.0")
    assert parsed.parse_ok is False
    assert parsed.ua_format == "unknown"
    assert parsed.version_major is None


def test_ua_cross_field_mismatch_detection() -> None:
    rec = _make_record(
        client_ua="GCApp/4.2.1 (os_b; build=beta)",
        os_family="os_a",
        app_build_channel="stable",
    )
    feats = FeatureExtractor().extract_one(rec)
    assert feats["ua_parse_ok"] == 1.0
    assert feats["ua_os_mismatch"] == 1.0
    assert feats["ua_channel_mismatch"] == 1.0


def test_extract_sensor_features_normal_and_empty() -> None:
    payload = {
        "gyro": {"mean": 0.1, "var": 0.05, "n": 20.0},
        "accel": {"mean": -0.3, "var": 1.05, "n": 30.0},
    }
    feats = extract_sensor_features(payload)
    assert feats["sensor_count"] == 2.0
    assert feats["sensor_low_var_count"] == 1.0
    assert feats["sensor_mean_var"] == pytest.approx(0.55)
    assert feats["sensor_min_var"] == pytest.approx(0.05)
    assert feats["sensor_max_var"] == pytest.approx(1.05)
    assert feats["sensor_sum_n"] == 50.0
    assert feats["sensor_mean_abs_mean"] == pytest.approx(0.2)

    empty = extract_sensor_features({})
    assert empty["sensor_count"] == 0.0
    assert math.isnan(empty["sensor_mean_var"])


def test_extract_permission_features_known_and_unknown() -> None:
    feats = extract_permission_features("camera;loc.fine;loc.coarse;custom.weird")
    assert feats["perm_count"] == 4.0
    assert feats["perm_sensitive_count"] == 2.0
    assert feats["perm_has_both_loc"] == 1.0
    assert feats["perm_unknown_count"] == 1.0
    assert feats["perm_camera"] == 1.0
    assert feats["perm_sms"] == 0.0


def test_missingness_indicators_emitted() -> None:
    rec = _make_record(battery_level="", sensor_consistency="")
    feats = FeatureExtractor().extract_one(rec)
    assert feats["battery_level_missing"] == 1.0
    assert feats["sensor_consistency_missing"] == 1.0
    assert math.isnan(float(feats["battery_level"]))
    assert math.isnan(float(feats["sensor_consistency"]))


def test_strict_causality_no_future_leakage() -> None:
    r1 = _make_record(
        session_id="s_1",
        event_ts="2026-10-01T10:00:00Z",
        handshake_ms="50.0",
        retry_count="0",
    )
    r2 = _make_record(
        session_id="s_2",
        event_ts="2026-10-01T10:30:00Z",
        handshake_ms="110.0",
        retry_count="2",
    )
    r3 = _make_record(
        session_id="s_3",
        event_ts="2026-10-01T13:00:00Z",
        handshake_ms="200.0",
        retry_count="4",
    )

    extractor = FeatureExtractor()
    f1 = extractor.extract_one(r1)
    f2 = extractor.extract_one(r2)
    f3 = extractor.extract_one(r3)

    # First session: cold start (no prior history)
    assert f1["acct_warmup_ratio"] == 0.0
    assert f1["acct_sessions_1h"] == 0.0
    assert math.isnan(float(f1["acct_prior_mean_hs"]))

    # Second session: sees ONLY r1 (never r2 or r3)
    assert f2["acct_warmup_ratio"] == pytest.approx(0.1)
    assert f2["acct_sessions_1h"] == 1.0
    assert f2["acct_sessions_24h"] == 1.0
    assert f2["acct_prior_mean_hs"] == pytest.approx(50.0)
    assert f2["acct_hs_delta"] == pytest.approx(60.0)

    # Third session: 2.5h after r2 -> 0 sessions in 1h, 2 sessions in 24h; prior mean = (50+110)/2
    assert f3["acct_sessions_1h"] == 0.0
    assert f3["acct_sessions_24h"] == 2.0
    assert f3["acct_prior_mean_hs"] == pytest.approx(80.0)
    assert f3["acct_hs_delta"] == pytest.approx(120.0)


def test_circular_hour_deviation_across_midnight() -> None:
    r1 = _make_record(session_id="s_1", event_ts="2026-10-01T23:30:00Z")
    r2 = _make_record(session_id="s_2", event_ts="2026-10-02T00:30:00Z")
    extractor = FeatureExtractor()
    extractor.extract_one(r1)
    f2 = extractor.extract_one(r2)
    # 23:30 to 00:30 is 1 hour apart on the clock, not 23 hours
    assert f2["acct_circ_hour_dev_h"] == pytest.approx(1.0, abs=1e-6)


def test_train_serve_parity() -> None:
    records = [
        _make_record(session_id="s_1", account_id="a1", event_ts="2026-10-01T08:00:00Z", handshake_ms="40"),
        _make_record(session_id="s_2", account_id="a2", event_ts="2026-10-01T08:05:00Z", handshake_ms="80"),
        _make_record(session_id="s_3", account_id="a1", event_ts="2026-10-01T08:20:00Z", handshake_ms="100"),
    ]
    batch_df = FeatureExtractor().transform_batch(records)

    stream_extractor = FeatureExtractor()
    stream_dfs = [
        FeatureExtractor.to_dataframe(stream_extractor.extract_one(r, update_state=True))
        for r in records
    ]
    stream_df = pd.concat(stream_dfs, ignore_index=True)

    assert list(batch_df.columns) == list(ALL_FEATURES)
    pd.testing.assert_frame_equal(batch_df, stream_df)


def test_account_state_store_lru_eviction() -> None:
    store = AccountStateStore(max_accounts=2)
    extractor = FeatureExtractor(state_store=store)

    extractor.extract_one(_make_record(session_id="s_1", account_id="a1", event_ts="2026-10-01T10:00:00Z"))
    extractor.extract_one(_make_record(session_id="s_2", account_id="a2", event_ts="2026-10-01T10:01:00Z"))
    # Touch a1 so a2 becomes least-recently-used
    extractor.extract_one(_make_record(session_id="s_3", account_id="a1", event_ts="2026-10-01T10:02:00Z"))
    # Adding a3 should evict a2, keeping a1 and a3
    extractor.extract_one(_make_record(session_id="s_4", account_id="a3", event_ts="2026-10-01T10:03:00Z"))

    assert len(store) == 2
    f_a2 = extractor.extract_one(
        _make_record(session_id="s_5", account_id="a2", event_ts="2026-10-01T10:04:00Z"),
        update_state=False,
    )
    assert f_a2["acct_warmup_ratio"] == 0.0  # evicted -> cold start


def test_smoke_test_frame_matches_feature_contract() -> None:
    df = FeatureExtractor.empty_frame_for_smoke_test()
    assert df.shape == (1, len(ALL_FEATURES))
    assert list(df.columns) == list(ALL_FEATURES)
