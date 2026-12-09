# Engineering Decision Log

A living record of the key modeling, data, and architecture decisions made while building `risk_pipeline`, along with the evidence and trade-offs behind each choice.

---

## ADR-001: Lean Pinned Runtime & Excluded Raw Datasets
- **Context:** The submission must run cleanly on any reviewer's machine from a fresh checkout (`make setup && make run`) and lives in a public GitHub repository.
- **Decision:**
  - Pin exact runtime dependencies in `requirements.txt` (`scikit-learn`, `pandas`, `numpy`, `joblib`, `pytest`) and keep EDA/notebook packages (`matplotlib`, `jupyter`) out of runtime requirements.
  - Exclude raw company CSVs (`sessions_train.csv`, `stream_sessions.csv`) and `ASSIGNMENT.md` via `.gitignore`.
- **Trade-off:** Reviewers copy or point `PIPELINE_INPUT_CSV` to `stream_sessions.csv` locally, while keeping the public repo clean and fast to install.

---

## ADR-002: Grouped Cross-Validation (`StratifiedGroupKFold`) & Confounder Exclusion
- **Evidence:** [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)
  - `sessions_train.csv` has 140 accounts; `stream_sessions.csv` has **40 completely disjoint accounts** (0% overlap).
  - **6 of 140 accounts** account for **90.2% (583/646)** of all positive labels.
  - `noise_a` is nearly constant per account (5 of 6 heavy accounts happen to have positive `noise_a`), and `client_ua` app version is 100% constant per account (only 5/35 overlap on stream).
- **Decision:**
  - Evaluate strictly with **5-fold `StratifiedGroupKFold(groups=account_id)`** and use **PR-AUC** as the primary metric (4.2% positive rate makes ROC-AUC overly optimistic).
  - Drop `noise_a`, `noise_b`, `noise_c`, and exclude `client_ua` version numbers from the model feature vector.
- **Trade-off:** Lower apparent CV score compared to a leaky random split, in exchange for honest generalization to unseen stream accounts.

---

## ADR-003: Strict Schema Validation + Dead-Letter Queue (DLQ) Over Silent Imputation
- **Evidence:** [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb) & [src/risk_pipeline/schema.py](../src/risk_pipeline/schema.py)
  - `battery_level` (~7%) and `sensor_consistency` (~4%) are legitimately nullable telemetry in training data.
  - `stream_sessions.csv` contains **8 corrupt records**: 4 `INVALID_NUMERIC_FIELD` (`'N/A'`, `'-'`), 2 `MISSING_TIMESTAMP`, and 2 `MALFORMED_SENSOR_JSON` (truncated JSON).
- **Decision:**
  - Allow `None` only for `battery_level` and `sensor_consistency` (imputed inside the model pipeline with missingness indicators).
  - Raise a typed `ValidationError(error_code, detail)` for any schema corruption so the streaming consumer routes the record to `dead_letter.jsonl` **without mutating per-account state** and continues processing.
- **Why not silently impute corrupt records?** In fraud/risk detection, silently imputing defaults for truncated payloads creates an adversarial evasion vector (attackers could deliberately corrupt `sensor_payload` to appear benign) and hides broken upstream SDK releases.

---

## ADR-004: Shared `FeatureExtractor` + Strictly Causal LRU `AccountStateStore`
- **Context:** Training operates on historical batches (`sessions_train.csv`), while serving scores events one at a time from a live stream (`stream_sessions.csv`). Separate feature codepaths risk training–serving skew, and naive per-account aggregations (e.g., `groupby('account_id').mean()`) leak future sessions into past rows.
- **Decision:**
  - Implement a single `FeatureExtractor` (`src/risk_pipeline/features.py`) shared identically by batch training (`transform_batch`) and online streaming (`extract_one`).
  - Transform all four raw columns (`sensor_payload`, `granted_permissions`, `client_ua`, `event_ts`) into 63 deterministic features (59 numeric + 4 categorical), emitting explicit `battery_level_missing` / `sensor_consistency_missing` flags and `ua_os_mismatch` / `ua_channel_mismatch` cross-field checks.
  - Exclude `noise_a/b/c` and omit parsed `client_ua` version numbers from the model feature vector (`ADR-002`).
  - Compute per-account history strictly causally via `AccountStateStore.peek_features()` **before** `update()`, bounded in memory with an `OrderedDict` LRU cap (`max_accounts=100_000`) and pruned 1h/24h timestamp `deque`s.
- **Trade-off:** Out-of-order events in a live stream could slightly perturb 1h/24h velocity counts (a small watermark buffer would handle this in production), in exchange for O(1) per-event latency, bounded memory, zero future leakage, and guaranteed train/serve parity.

---

## ADR-005: L2 Logistic Regression + Fail-Fast Model Artifact Verification
- **Evidence:** [notebooks/02_modeling_and_eval.ipynb](../notebooks/02_modeling_and_eval.ipynb) & [artifacts/model_meta.json](../artifacts/model_meta.json)
  - On 5-fold `StratifiedGroupKFold(groups=account_id)`, L2 `LogisticRegression(C=0.5)` achieves **0.9512 OOF PR-AUC** (ROC-AUC 0.9894, Brier 0.0060, Log-Loss 0.0268) at **1.3 ms/event** — outperforming `HistGradientBoostingClassifier` (0.9414 PR-AUC, 3.6 ms/event) and `RandomForestClassifier` (0.9293 PR-AUC, 14.7 ms/event).
  - 3-stage ablation confirms each layer's lift: raw telemetry (`0.8752`) → `+4 parsed raw cols` (`0.9178`) → `+causal account state` (`0.9512`), while adding `noise_a/b/c` + `client_ua` version degrades PR-AUC to `0.9492`.
- **Decision:**
  - Package preprocessing (`SimpleImputer(median)` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) and `LogisticRegression(C=0.5)` inside a single scikit-learn `Pipeline` exported to `artifacts/model.joblib` alongside `artifacts/model_meta.json`.
  - Set `risk_threshold_high` (`0.5642`) at OOF F1-max (`F1=0.9169`, `P=0.9472`, `R=0.8885`) and `risk_threshold_medium = 0.4 * high` (`0.2257`) for 3-tier risk banding (`low`/`medium`/`high`).
  - Gate streaming startup behind `load_verified_model()` (`src/risk_pipeline/model_loader.py`): checks file existence, **SHA-256 checksum**, **feature contract (`ALL_FEATURES`)**, clean deserialization, and a **live smoke-test inference** before consuming any stream event.
- **Trade-off:** A linear model cannot automatically learn complex high-order interactions (addressed via explicit engineered features), in exchange for superior out-of-account generalization, well-calibrated probabilities, sub-2ms latency, transparent standardized weights, and a tiny (~11 KB) committed artifact that lets reviewers score streams immediately without retraining.

---

## ADR-006: Decoupled Producer → Bounded Queue → Consumer Streaming Pipeline
- **Context:** The pipeline must continuously replay `stream_sessions.csv`, survive malformed records without crashing or corrupting state, fail fast on bad model artifacts, handle consumer lag cleanly, and run reproducibly on any reviewer's machine without external infrastructure.
- **Decision:**
  - Build a zero-external-infra streaming pipeline (`src/risk_pipeline/pipeline.py`, `src/risk_pipeline/cli.py`) using Python's stdlib `threading` + bounded `queue.Queue(maxsize=256)`.
  - **Fail-fast startup:** Call `load_verified_model()` in `__init__` before opening input/output files (CLI exits with code `2` on `ModelLoadError`).
  - **Fault isolation:** Validate each event *before* `FeatureExtractor.extract_one()`; route `ValidationError` (and any unexpected `SCORING_ERROR`) to line-buffered `dead_letter.jsonl` without mutating `AccountStateStore`.
  - **Backpressure:** Support `overflow_policy="block"` (default, lossless throttling) and `overflow_policy="shed"` (bounded tail latency, overflow routed to `BACKPRESSURE_SHED` in DLQ), with full queue-depth and latency telemetry in `pipeline_summary.json`.
  - **Single scored sink (`scored_sessions.csv`)** + `dead_letter.jsonl` + `pipeline_summary.json`, line-buffered (`buffering=1`) for live tailing, with graceful `SIGINT`/`SIGTERM` drain via `_END_OF_STREAM` sentinel.
- **Trade-off:** Single-process Python threads are GIL-bound and do not persist queue state across crashes, in exchange for zero operational setup on a clean machine. At 100× scale, the exact same consumer logic scales horizontally behind Kafka (partitioned by `account_id`) + Redis/RocksDB state store.
