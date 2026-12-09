"""Reproducible model training, StratifiedGroupKFold evaluation, and artifact export."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from risk_pipeline import __version__
from risk_pipeline.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FeatureExtractor,
    NUMERIC_FEATURES,
)
from risk_pipeline.schema import SessionRecord, validate_record

logger = logging.getLogger(__name__)

RAW_BASELINE_NUMERIC: tuple[str, ...] = (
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
)
RAW_BASELINE_CAT: tuple[str, ...] = (
    "connection_type",
    "os_family",
    "app_build_channel",
)
CAUSAL_FEATURES: frozenset[str] = frozenset(
    {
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
    }
)


def build_pipeline(
    numeric_cols: list[str] | tuple[str, ...] = NUMERIC_FEATURES,
    categorical_cols: list[str] | tuple[str, ...] = CATEGORICAL_FEATURES,
    c_reg: float = 0.5,
) -> Pipeline:
    """Create the preprocessing + LogisticRegression sklearn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(numeric_cols),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical_cols),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs"),
            ),
        ]
    )


def load_training_records(csv_path: Path) -> list[SessionRecord]:
    """Load, validate, and chronologically sort training sessions."""
    records: list[SessionRecord] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rec = validate_record(row)
            if rec.label is None:
                raise ValueError(f"Training session {rec.session_id} missing label")
            records.append(rec)
    records.sort(key=lambda r: (r.event_dt, r.session_id))
    return records


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    numeric_cols: tuple[str, ...],
    categorical_cols: tuple[str, ...],
    n_splits: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_pr_aucs: list[float] = []
    fold_roc_aucs: list[float] = []

    for train_idx, val_idx in splitter.split(X, y, groups):
        pipe = build_pipeline(numeric_cols, categorical_cols)
        pipe.fit(X.iloc[train_idx], y[train_idx])
        probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = probs
        fold_pr_aucs.append(float(average_precision_score(y[val_idx], probs)))
        fold_roc_aucs.append(float(roc_auc_score(y[val_idx], probs)))

    metrics = {
        "oof_pr_auc": round(float(average_precision_score(y, oof)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "oof_brier_score": round(float(brier_score_loss(y, oof)), 4),
        "oof_log_loss": round(float(log_loss(y, oof)), 4),
        "fold_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 4),
        "fold_pr_auc_std": round(float(np.std(fold_pr_aucs)), 4),
        "fold_roc_auc_mean": round(float(np.mean(fold_roc_aucs)), 4),
        "fold_roc_auc_std": round(float(np.std(fold_roc_aucs)), 4),
    }
    return oof, metrics


def _select_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, dict[str, float]]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    p = precisions[:-1]
    r = recalls[:-1]
    f1s = np.where((p + r) > 0, 2.0 * p * r / (p + r), 0.0)
    best_idx = int(np.argmax(f1s))
    best_thr = float(thresholds[best_idx])
    preds = (probs >= best_thr).astype(int)
    return round(best_thr, 4), {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


def train_and_export(
    train_csv: Path,
    artifact_dir: Path,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Train the risk model, run grouped CV + ablations, and write model artifacts."""
    logger.info("Loading and validating training data from %s", train_csv)
    records = load_training_records(train_csv)
    logger.info("Loaded %d valid sessions (chronologically sorted)", len(records))

    extractor = FeatureExtractor()
    X = extractor.transform_batch(records)
    y = np.array([rec.label for rec in records], dtype=np.int64)
    groups = np.array([rec.account_id for rec in records])

    acct_pos = pd.Series(y).groupby(groups).sum()
    heavy_accounts = set(acct_pos[acct_pos >= 20].index)
    heavy_mask = np.isin(groups, list(heavy_accounts))

    logger.info("Running %d-fold StratifiedGroupKFold (grouped by account_id)...", n_splits)
    oof, cv_metrics = _evaluate_cv(X, y, groups, NUMERIC_FEATURES, CATEGORICAL_FEATURES, n_splits)
    best_threshold, op_metrics = _select_f1_threshold(y, oof)

    cold_mask = X["acct_warmup_ratio"].values < 0.5  # < 5 prior sessions
    cv_metrics["operating_threshold"] = best_threshold
    cv_metrics["operating_point"] = op_metrics
    cv_metrics["subgroups"] = {
        "cold_start_lt5_sessions": {
            "n_sessions": int(cold_mask.sum()),
            "n_positive": int(y[cold_mask].sum()),
            "pr_auc": round(float(average_precision_score(y[cold_mask], oof[cold_mask])), 4),
            "roc_auc": round(float(roc_auc_score(y[cold_mask], oof[cold_mask])), 4),
        },
        "warmed_up_ge5_sessions": {
            "n_sessions": int((~cold_mask).sum()),
            "n_positive": int(y[~cold_mask].sum()),
            "pr_auc": round(float(average_precision_score(y[~cold_mask], oof[~cold_mask])), 4),
            "roc_auc": round(float(roc_auc_score(y[~cold_mask], oof[~cold_mask])), 4),
        },
        "normal_accounts_isolated_positives": {
            "n_sessions": int((~heavy_mask).sum()),
            "n_positive": int(y[~heavy_mask].sum()),
            "pr_auc": round(float(average_precision_score(y[~heavy_mask], oof[~heavy_mask])), 4),
            "roc_auc": round(float(roc_auc_score(y[~heavy_mask], oof[~heavy_mask])), 4),
        },
        "heavy_accounts_within_account_separation": {
            "n_accounts": len(heavy_accounts),
            "n_sessions": int(heavy_mask.sum()),
            "n_positive": int(y[heavy_mask].sum()),
            "roc_auc": round(float(roc_auc_score(y[heavy_mask], oof[heavy_mask])), 4),
        },
    }

    _, raw_metrics = _evaluate_cv(X, y, groups, RAW_BASELINE_NUMERIC, RAW_BASELINE_CAT, n_splits)
    stateless_num = tuple(c for c in NUMERIC_FEATURES if c not in CAUSAL_FEATURES)
    _, stateless_metrics = _evaluate_cv(X, y, groups, stateless_num, CATEGORICAL_FEATURES, n_splits)

    ablation = {
        "1_raw_numeric_and_cat_only": {
            "oof_pr_auc": raw_metrics["oof_pr_auc"],
            "oof_roc_auc": raw_metrics["oof_roc_auc"],
            "oof_brier_score": raw_metrics["oof_brier_score"],
        },
        "2_plus_parsed_4_raw_columns_stateless": {
            "oof_pr_auc": stateless_metrics["oof_pr_auc"],
            "oof_roc_auc": stateless_metrics["oof_roc_auc"],
            "oof_brier_score": stateless_metrics["oof_brier_score"],
        },
        "3_plus_causal_account_history_final": {
            "oof_pr_auc": cv_metrics["oof_pr_auc"],
            "oof_roc_auc": cv_metrics["oof_roc_auc"],
            "oof_brier_score": cv_metrics["oof_brier_score"],
        },
    }

    final_model = build_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    final_model.fit(X, y)

    feat_names = list(final_model.named_steps["preprocessor"].get_feature_names_out())
    coefs = final_model.named_steps["classifier"].coef_[0]
    top_weights = [
        {"feature": name, "weight": round(float(w), 4)}
        for name, w in sorted(zip(feat_names, coefs), key=lambda pair: -abs(pair[1]))[:15]
    ]

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    meta_path = artifact_dir / "model_meta.json"

    joblib.dump(final_model, model_path)
    sha256 = _sha256_file(model_path)

    metadata: dict[str, Any] = {
        "model_version": __version__,
        "model_type": "LogisticRegression(C=0.5) + ColumnTransformer",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "n_train_sessions": len(records),
        "n_train_accounts": int(len(np.unique(groups))),
        "positive_rate": round(float(y.mean()), 5),
        "artifact_file": model_path.name,
        "artifact_sha256": sha256,
        "feature_names": list(ALL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "risk_threshold_high": best_threshold,
        "risk_threshold_medium": round(best_threshold * 0.4, 4),
        "cv_strategy": f"{n_splits}-fold StratifiedGroupKFold(groups=account_id)",
        "cv_metrics": cv_metrics,
        "ablation": ablation,
        "top_feature_weights": top_weights,
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Model saved to %s (sha256=%s...) | OOF PR-AUC=%.4f | ROC-AUC=%.4f | Brier=%.4f",
        model_path,
        sha256[:12],
        cv_metrics["oof_pr_auc"],
        cv_metrics["oof_roc_auc"],
        cv_metrics["oof_brier_score"],
    )
    return metadata
