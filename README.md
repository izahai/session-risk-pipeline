# Session Risk Pipeline (`risk_pipeline`)

[![CI](https://github.com/izahai/session-risk-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/izahai/session-risk-pipeline/actions/workflows/ci.yml)

A reproducible session risk scoring model and fault-tolerant streaming pipeline built for continuous session scoring with strict schema validation, dead-letter quarantine, bounded backpressure, and fail-fast model verification.

- **Exploratory Data Analysis:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)
- **Model Benchmark, Ablation & Calibration:** [notebooks/02_modeling_and_eval.ipynb](notebooks/02_modeling_and_eval.ipynb)
- **Engineering Decision Log (ADRs):** [docs/DECISIONS.md](docs/DECISIONS.md)

---

## 1. How to Run

### Prerequisites
- **Python 3.11** (tested on Python 3.11.1 on macOS and Python 3.11 on Ubuntu in GitHub Actions CI) + `make`
- *(Optional)* **Docker** if you prefer running in a clean container via `make docker-run`
- **Data note:** Raw assignment CSVs (`stream_sessions.csv`, `sessions_train.csv`) are intentionally excluded from this public repository. Place `stream_sessions.csv` in the project root, or pass `PIPELINE_INPUT_CSV=/path/to/stream_sessions.csv`. The trained model artifact (`artifacts/model.joblib` + `artifacts/model_meta.json`) **is committed** so you do not need to retrain to run the pipeline.

### Option A — Local Virtualenv (Recommended)
```bash
git clone https://github.com/izahai/session-risk-pipeline.git
cd session-risk-pipeline

# 1. Create .venv and install pinned dependencies
make setup

# 2. Run unit & failure-mode tests (no CSVs required)
make test

# 3. Copy stream_sessions.csv into the repo root (or set PIPELINE_INPUT_CSV) and run
PIPELINE_INPUT_CSV=/path/to/stream_sessions.csv make run

# 4. Inspect scored output, summary metrics, and dead-letter queue
make inspect
```

### Option B — Clean Docker Container
```bash
PIPELINE_INPUT_CSV=/path/to/stream_sessions.csv make docker-run
make inspect
```

### Retraining From Scratch (Optional)
```bash
TRAIN_CSV=/path/to/sessions_train.csv make train
```

### What to Expect When It Works
Running `make run` on `stream_sessions.csv` (4,430 rows) completes in **~7–8 seconds (~600 events/sec)** with **zero crashes**, writing three files under `output/`:
- `output/scored_sessions.csv` — **4,422 scored sessions** (`session_id`, `account_id`, `event_ts`, `risk_score`, `risk_tier`, `scored_at_utc`)
- `output/dead_letter.jsonl` — **8 quarantined corrupt records** (`INVALID_NUMERIC_FIELD`: 4, `MISSING_TIMESTAMP`: 2, `MALFORMED_SENSOR_JSON`: 2)
- `output/pipeline_summary.json` — run telemetry:
  - `records_received`: `4430` | `records_scored`: `4422` | `records_dead_lettered`: `8`
  - `unique_accounts_tracked`: `40`
  - `risk_tiers`: `low=4186`, `medium=29`, `high=207` (`4.68%` high-risk rate)
  - `scoring_latency_ms`: `p50 ~1.6ms`, `p95 ~1.8ms`

### Configurable Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PIPELINE_INPUT_CSV` | `stream_sessions.csv` | Input stream CSV path |
| `PIPELINE_MODEL_PATH` | `artifacts/model.joblib` | Trained model artifact path |
| `PIPELINE_OUTPUT_DIR` | `output` | Output directory for CSV, DLQ, and summary |
| `PIPELINE_QUEUE_MAXSIZE` | `256` | Bounded queue capacity between producer and consumer |
| `PIPELINE_OVERFLOW_POLICY` | `block` | `block` (lossless backpressure) or `shed` (drop overflow to DLQ) |
| `PIPELINE_REPLAY_RATE_EPS` | `0.0` | Optional replay throttle in events/sec (`0` = uncapped) |
| `PIPELINE_CONSUMER_DELAY_MS` | `0.0` | Artificial per-event consumer lag (for testing backpressure) |

---

## 2. The Model

### Raw Column Feature Engineering (`src/risk_pipeline/features.py`)
One shared `FeatureExtractor` runs identically in batch training and online streaming (**63 features**: 59 numeric + 4 categorical), eliminating training–serving skew:
1. **`sensor_payload` (JSON → 9 features):** sensor count, `mean`/`min`/`max`/`std` of sensor variance, `sensor_low_var_count` (`var <= 0.1`, catching flat/emulated sensors), sample-count stats (`mean_n`, `sum_n`), and `mean_abs_mean`.
2. **`granted_permissions` (semicolon list → 14 features):** total count, sensitive permission count, `perm_has_both_loc`, `perm_unknown_count` (forward-compatible), plus 10 binary flags for known permissions.
3. **`client_ua` (3 inconsistent formats → 4 features):** regex normalizer (`slash`, `os_prefix`, `dash`, `unknown` fallback) emitting `ua_format`, `ua_parse_ok`, and cross-field spoofing checks (`ua_os_mismatch`, `ua_channel_mismatch`). Version numbers are parsed for auditability but **excluded** from the model vector (constant per account, only 5/35 overlap on stream).
4. **`event_ts` (ISO-8601 UTC → 6 stateless + 13 strictly causal features):** cyclical UTC hour/day-of-week (`sin`/`cos`), `is_weekend`, `is_utc_night`, plus strictly causal per-account history via `AccountStateStore.peek_features()` *before* `update()` (`acct_warmup_ratio`, 1h/24h session velocity, `log_time_since_prev_s`, circular hour deviation across midnight, and prior means + deltas for `handshake_ms`, `retry_count`, `sensor_consistency`, and `sensor_mean_var`).
5. **Nullable telemetry & confounders:** `battery_level` (~7% missing) and `sensor_consistency` (~4% missing) emit explicit `*_missing` indicators alongside fold-local median imputation. `noise_a/b/c` are excluded as account-level confounders (`ADR-002`).

### Evaluation Strategy & Results
EDA ([01_eda.ipynb](notebooks/01_eda.ipynb)) showed **0% account overlap** between train (140 accounts) and stream (40 accounts), with **6 accounts producing 90.2% (583/646)** of all positives (`4.20%` overall positive rate). Therefore, we evaluate strictly with **5-fold `StratifiedGroupKFold(groups=account_id)`** (fold-local imputation/scaling inside `Pipeline`) and use **PR-AUC** as the primary metric.

**Model Benchmark (5-fold Grouped OOF, [02_modeling_and_eval.ipynb](notebooks/02_modeling_and_eval.ipynb)):**

| Model | OOF PR-AUC | OOF ROC-AUC | Brier Score | Latency |
| :--- | :---: | :---: | :---: | :---: |
| **L2 LogisticRegression (`C=0.5`)** | **0.9512** | **0.9894** | **0.0060** | **1.3 ms/evt** |
| HistGradientBoosting (`d=4`) | 0.9414 | 0.9870 | 0.0073 | 3.6 ms/evt |
| RandomForest (`d=8`) | 0.9293 | 0.9875 | 0.0083 | 14.7 ms/evt |

**Feature Ablation (L2 LogisticRegression, 5-fold Grouped OOF):**

| Feature Set | Features | OOF PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: |
| 1. Raw telemetry only | 17 | 0.8752 | 0.0115 |
| 2. + Parsed 4 raw columns (stateless) | 50 | 0.9178 (`+0.0426`) | 0.0092 |
| 3. + Causal account history (**Final**) | 63 | **0.9512** (`+0.0334`) | **0.0060** |
| 4. Final + Confounders (`noise_a/b/c` + UA version) | 67 | 0.9492 (`-0.0020`) | 0.0063 |

**Operating thresholds** (from OOF PR curve): `high >= 0.5642` (F1-optimal: `P=0.9472`, `R=0.8885`, `F1=0.9169`), `medium >= 0.2257` (`0.4 × high`, `R=0.9211`).

### Expected Unseen Performance & What I Am Least Confident About
- **Expected unseen performance:** ~`0.92–0.95` PR-AUC on unseen accounts with similar fraud-cluster structure (and indeed, `stream_sessions.csv` flags `4.68%` high-risk sessions concentrated in 2 unseen accounts, closely matching training's `4.20%` base rate).
- **Least confident about:**
  1. **Rare isolated positives on normal accounts:** Across the 134 non-heavy accounts (`0.43%` positive rate, 63 positives), OOF ROC-AUC is `0.8988` but PR-AUC is `0.1652` (~38× lift over random, still noisy at high precision).
  2. **Cold-start sessions (`<5` prior sessions):** PR-AUC is `0.9045` vs. `0.9536` once warmed up (`>=5` sessions).
  3. **Post-deployment drift:** Without delayed ground-truth labels from `stream_sessions.csv`, we can monitor score-distribution drift and DLQ rates, but cannot verify precision drift until analyst feedback arrives.

---

## 3. The Pipeline

### Architecture
```text
stream_sessions.csv
  │
  ▼  [Producer Thread] (optional rate-limit)
Bounded queue.Queue(maxsize=256)  ── overflow_policy: "block" (default) | "shed" (→ DLQ)
  │
  ▼  [Consumer Thread]
  ├─ 1. validate_record()            ── ValidationError ──► output/dead_letter.jsonl (NO state mutation)
  ├─ 2. FeatureExtractor.extract_one(update_state=True)    [LRU AccountStateStore, max 100k accounts]
  ├─ 3. LoadedModel.pipeline.predict_proba() + classify_tier()
  └─ 4. Line-buffered sinks: output/scored_sessions.csv + output/pipeline_summary.json
```

### Why This Design & 100× Scale Blueprint
- **Why stdlib `threading` + `queue.Queue`:** Zero external services (no Kafka/Redis/Spark setup that can fail on a reviewer's machine) while preserving clean producer/consumer decoupling, bounded memory, and real backpressure semantics.
- **What we traded away:** Single-process Python threads are GIL-bound and do not persist in-flight queue state across hard process kills.
- **At 100× volume (~60k+ events/sec):** Keep the exact same `validate_record()` + `FeatureExtractor` + `LoadedModel` core, and swap:
  1. CSV replay + `queue.Queue` → **Kafka topic partitioned by `account_id`** (preserves per-account causal ordering across horizontal worker replicas).
  2. In-memory LRU `AccountStateStore` → **RocksDB (Flink state backend) or Redis Cluster** with TTL eviction.
  3. Single-row `predict_proba` → **micro-batch scoring** (32–128 rows/call) or **ONNX Runtime**.
  4. CSV sink → **Kafka output topic + ClickHouse/BigQuery + real-time alerting webhook** for `high`-tier sessions.

### Artifact Delivery & Failure Modes
- **Training → Pipeline:** `train.py` exports `artifacts/model.joblib` + `artifacts/model_meta.json` (recording SHA-256, `ALL_FEATURES` contract, sklearn version, thresholds, and CV metrics).
- **Malformed record:** `validate_record()` rejects bad types, missing timestamps, truncated JSON, and unaligned CSV rows *before* `FeatureExtractor` runs → quarantined to `dead_letter.jsonl` with structured `error_code`; account state is never mutated and the pipeline keeps running.
- **Model won't load:** `load_verified_model()` enforces 5 fail-fast startup gates (existence, SHA-256 checksum, `ALL_FEATURES` contract, clean deserialization, and a live smoke-test `predict_proba`) *before* opening the stream. Any failure aborts startup with CLI exit code `2`.
- **Consumer falls behind:** Bounded `queue.Queue(maxsize=256)` caps RAM. Default `overflow_policy=block` applies lossless backpressure (throttling the producer and recording `backpressure_events` / `producer_blocked_ms`); optional `overflow_policy=shed` caps tail latency by routing overflow to `BACKPRESSURE_SHED` in `dead_letter.jsonl`.
- **Graceful shutdown:** `SIGINT`/`SIGTERM` stops the producer, enqueues `_END_OF_STREAM`, and lets the consumer drain all queued events before flushing files.

### Before Production
1. **Durable broker & checkpointed state** (Kafka + Redis/RocksDB with event-time watermarks for out-of-order arrivals).
2. **Model registry & shadow/canary rollouts** (artifact promotion gated on grouped-CV PR-AUC + calibration checks).
3. **Monitoring & alerting** (Prometheus metrics for DLQ spike rate, p99 latency, queue depth, PSI feature drift, and score-tier shift).
4. **Feedback loop** (delayed analyst labels joined on `session_id` for periodic recalibration and retraining).
