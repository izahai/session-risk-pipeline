"""Unit tests for fail-fast model artifact loading and verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from risk_pipeline.model_loader import ModelLoadError, load_verified_model

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED_MODEL = REPO_ROOT / "artifacts" / "model.joblib"
COMMITTED_META = REPO_ROOT / "artifacts" / "model_meta.json"


def _copy_valid_bundle(tmp_path: Path) -> tuple[Path, Path]:
    model_dst = tmp_path / "model.joblib"
    meta_dst = tmp_path / "model_meta.json"
    shutil.copy2(COMMITTED_MODEL, model_dst)
    shutil.copy2(COMMITTED_META, meta_dst)
    return model_dst, meta_dst


def test_load_committed_model_succeeds() -> None:
    loaded = load_verified_model(COMMITTED_MODEL, COMMITTED_META)
    assert loaded.sha256 == loaded.metadata["artifact_sha256"]
    assert 0.0 < loaded.threshold_medium < loaded.threshold_high < 1.0
    assert loaded.classify_tier(0.01) == "low"
    assert loaded.classify_tier(loaded.threshold_medium) == "medium"
    assert loaded.classify_tier(loaded.threshold_high) == "high"


def test_missing_model_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="Model artifact not found"):
        load_verified_model(tmp_path / "missing.joblib")


def test_missing_metadata_file_raises(tmp_path: Path) -> None:
    model_dst = tmp_path / "model.joblib"
    shutil.copy2(COMMITTED_MODEL, model_dst)
    with pytest.raises(ModelLoadError, match="Model metadata not found"):
        load_verified_model(model_dst)


def test_checksum_mismatch_raises(tmp_path: Path) -> None:
    model_dst, meta_dst = _copy_valid_bundle(tmp_path)
    meta = json.loads(meta_dst.read_text(encoding="utf-8"))
    meta["artifact_sha256"] = "0" * 64
    meta_dst.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        load_verified_model(model_dst, meta_dst)


def test_feature_contract_mismatch_raises(tmp_path: Path) -> None:
    model_dst, meta_dst = _copy_valid_bundle(tmp_path)
    meta = json.loads(meta_dst.read_text(encoding="utf-8"))
    meta["feature_names"] = meta["feature_names"][:-1]
    meta_dst.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="Feature contract mismatch"):
        load_verified_model(model_dst, meta_dst)


def test_corrupt_model_binary_raises(tmp_path: Path) -> None:
    model_dst, meta_dst = _copy_valid_bundle(tmp_path)
    model_dst.write_bytes(b"not-a-valid-joblib-file")
    meta = json.loads(meta_dst.read_text(encoding="utf-8"))
    meta.pop("artifact_sha256", None)  # bypass checksum to exercise deserialization gate
    meta_dst.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="Failed to deserialize"):
        load_verified_model(model_dst, meta_dst)
