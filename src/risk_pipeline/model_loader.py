"""Fail-fast model artifact loader with checksum, contract, and smoke-test checks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from risk_pipeline.features import ALL_FEATURES, FeatureExtractor


class ModelLoadError(RuntimeError):
    """Raised when the model artifact fails integrity, contract, or smoke checks."""


@dataclass(frozen=True)
class LoadedModel:
    """Verified model bundle ready for streaming inference."""

    pipeline: Pipeline
    metadata: dict[str, Any]
    artifact_path: Path
    sha256: str
    threshold_high: float
    threshold_medium: float

    def classify_tier(self, risk_score: float) -> str:
        if risk_score >= self.threshold_high:
            return "high"
        if risk_score >= self.threshold_medium:
            return "medium"
        return "low"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_model(
    model_path: Path,
    meta_path: Path | None = None,
) -> LoadedModel:
    """Load and verify a trained model artifact before starting stream consumption.

    Fail-fast checks:
      1. Model file and metadata JSON exist.
      2. SHA-256 checksum matches metadata (detects corrupt/truncated artifacts).
      3. Feature schema matches `risk_pipeline.features.ALL_FEATURES`.
      4. Artifact deserializes cleanly and implements `predict_proba`.
      5. Live smoke-test inference returns a valid finite probability in [0, 1].
    """
    resolved_meta = meta_path if meta_path is not None else model_path.parent / "model_meta.json"

    if not model_path.is_file():
        raise ModelLoadError(f"Model artifact not found: {model_path}")
    if not resolved_meta.is_file():
        raise ModelLoadError(f"Model metadata not found: {resolved_meta}")

    try:
        metadata = json.loads(resolved_meta.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"Failed to parse model metadata {resolved_meta}: {exc}") from exc

    expected_sha = metadata.get("artifact_sha256")
    actual_sha = _sha256_file(model_path)
    if expected_sha and actual_sha != expected_sha:
        raise ModelLoadError(
            f"Model checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}"
        )

    expected_features = metadata.get("feature_names")
    if expected_features != list(ALL_FEATURES):
        raise ModelLoadError(
            "Feature contract mismatch between model_meta.json and risk_pipeline.features.ALL_FEATURES"
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError(f"Failed to deserialize model artifact {model_path}: {exc}") from exc

    if not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError(f"Loaded artifact {model_path} does not implement predict_proba")

    try:
        probe_df = FeatureExtractor.empty_frame_for_smoke_test()
        probs = pipeline.predict_proba(probe_df)
        score = float(probs[0, 1])
    except Exception as exc:
        raise ModelLoadError(f"Model startup smoke test failed: {exc}") from exc

    if math.isnan(score) or math.isinf(score) or not (0.0 <= score <= 1.0):
        raise ModelLoadError(f"Model smoke test returned invalid probability: {score!r}")

    return LoadedModel(
        pipeline=pipeline,
        metadata=metadata,
        artifact_path=model_path,
        sha256=actual_sha,
        threshold_high=float(metadata.get("risk_threshold_high", 0.5)),
        threshold_medium=float(metadata.get("risk_threshold_medium", 0.2)),
    )
