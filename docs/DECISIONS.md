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
