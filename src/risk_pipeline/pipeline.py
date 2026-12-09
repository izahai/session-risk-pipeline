"""Fault-tolerant streaming scoring pipeline with bounded backpressure and DLQ.

Architecture:
  CSV Stream Replay Producer
        │  (optional rate-limit)
        ▼
  Bounded Queue (maxsize=N, overflow_policy: block | shed)
        │
        ▼
  Scoring Consumer Worker
   ├─ Strict schema validation (ValidationError -> dead_letter.jsonl, no state mutation)
   ├─ Shared FeatureExtractor (causal AccountStateStore, train/serve parity)
   ├─ Fail-fast verified sklearn Pipeline (loaded before touching stream)
   └─ Line-buffered sinks: scored_sessions.csv, dead_letter.jsonl, pipeline_summary.json
"""

from __future__ import annotations

import csv
import json
import logging
import os
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from risk_pipeline.features import AccountStateStore, FeatureExtractor
from risk_pipeline.model_loader import LoadedModel, load_verified_model
from risk_pipeline.schema import ValidationError, validate_record

logger = logging.getLogger(__name__)

_END_OF_STREAM = object()


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration, populated from environment variables or CLI flags."""

    input_csv: Path = Path("stream_sessions.csv")
    model_path: Path = Path("artifacts/model.joblib")
    output_dir: Path = Path("output")
    queue_maxsize: int = 256
    overflow_policy: str = "block"  # "block" (lossless) or "shed" (drop to DLQ)
    enqueue_timeout_s: float = 0.05
    replay_rate_eps: float = 0.0  # 0 = uncapped replay speed
    consumer_delay_ms: float = 0.0  # optional lag for testing backpressure
    max_accounts_in_state: int = 100_000
    log_every_n: int = 1000

    @classmethod
    def from_env(cls) -> PipelineConfig:
        """Load defaults from environment variables."""
        return cls(
            input_csv=Path(os.getenv("PIPELINE_INPUT_CSV", "stream_sessions.csv")),
            model_path=Path(os.getenv("PIPELINE_MODEL_PATH", "artifacts/model.joblib")),
            output_dir=Path(os.getenv("PIPELINE_OUTPUT_DIR", "output")),
            queue_maxsize=int(os.getenv("PIPELINE_QUEUE_MAXSIZE", "256")),
            overflow_policy=os.getenv("PIPELINE_OVERFLOW_POLICY", "block").strip().lower(),
            enqueue_timeout_s=float(os.getenv("PIPELINE_ENQUEUE_TIMEOUT_S", "0.05")),
            replay_rate_eps=float(os.getenv("PIPELINE_REPLAY_RATE_EPS", "0.0")),
            consumer_delay_ms=float(os.getenv("PIPELINE_CONSUMER_DELAY_MS", "0.0")),
            max_accounts_in_state=int(os.getenv("PIPELINE_MAX_ACCOUNTS", "100000")),
            log_every_n=int(os.getenv("PIPELINE_LOG_EVERY_N", "1000")),
        )


@dataclass(slots=True)
class _StreamEnvelope:
    line_number: int
    raw_record: dict[str, Any]
    enqueued_at: float


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


class StreamingRiskPipeline:
    """Decoupled Producer -> Bounded Queue -> Scoring Consumer pipeline."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        loaded_model: LoadedModel | None = None,
    ) -> None:
        if config.queue_maxsize <= 0:
            raise ValueError("queue_maxsize must be positive")
        if config.overflow_policy not in ("block", "shed"):
            raise ValueError(
                f"overflow_policy must be 'block' or 'shed', got {config.overflow_policy!r}"
            )
        self.config = config
        self._stop_event = threading.Event()

        # Fail fast: verify model integrity and run smoke test BEFORE touching the stream.
        self.model: LoadedModel = (
            loaded_model
            if loaded_model is not None
            else load_verified_model(config.model_path)
        )
        self.extractor = FeatureExtractor(
            state_store=AccountStateStore(max_accounts=config.max_accounts_in_state)
        )

    def request_stop(self) -> None:
        """Signal graceful shutdown (stops producer, lets consumer drain queue)."""
        self._stop_event.set()

    def run(self) -> dict[str, Any]:
        """Replay the input CSV through the bounded queue and write scored outputs."""
        if not self.config.input_csv.is_file():
            raise FileNotFoundError(f"Input stream file not found: {self.config.input_csv}")

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        scored_csv_path = self.config.output_dir / "scored_sessions.csv"
        dlq_path = self.config.output_dir / "dead_letter.jsonl"
        summary_path = self.config.output_dir / "pipeline_summary.json"

        event_queue: queue.Queue[Any] = queue.Queue(maxsize=self.config.queue_maxsize)
        dlq_lock = threading.Lock()

        records_received = 0
        records_scored = 0
        records_dead_lettered = 0
        dlq_by_code: Counter[str] = Counter()
        tier_counts: Counter[str] = Counter()
        high_risk_by_account: Counter[str] = Counter()
        scores: list[float] = []
        scoring_latencies_ms: list[float] = []
        queue_wait_latencies_ms: list[float] = []

        max_queue_depth = 0
        backpressure_events = 0
        producer_blocked_ms = 0.0
        worker_errors: list[BaseException] = []

        dlq_file = dlq_path.open("w", encoding="utf-8", buffering=1)
        scored_csv_file = scored_csv_path.open("w", newline="", encoding="utf-8", buffering=1)
        csv_writer = csv.writer(scored_csv_file, lineterminator="\n")
        csv_writer.writerow(
            ["session_id", "account_id", "event_ts", "risk_score", "risk_tier", "scored_at_utc"]
        )

        def write_dlq(
            *,
            line_number: int,
            raw_record: dict[str, Any],
            error_code: str,
            error_detail: str,
        ) -> None:
            nonlocal records_dead_lettered
            entry = {
                "session_id": raw_record.get("session_id") if isinstance(raw_record, dict) else None,
                "line_number": line_number,
                "error_code": error_code,
                "error_detail": error_detail,
                "received_at_utc": datetime.now(timezone.utc).isoformat(),
                "raw_record": (
                    {str(k): v for k, v in raw_record.items()}
                    if isinstance(raw_record, dict)
                    else str(raw_record)
                ),
            }
            with dlq_lock:
                dlq_file.write(json.dumps(entry) + "\n")
                records_dead_lettered += 1
                dlq_by_code[error_code] += 1

        def producer_loop() -> None:
            nonlocal records_received, max_queue_depth, backpressure_events, producer_blocked_ms
            interval = 1.0 / self.config.replay_rate_eps if self.config.replay_rate_eps > 0 else 0.0
            next_emit = time.perf_counter()

            try:
                with self.config.input_csv.open("r", newline="", encoding="utf-8") as fh:
                    for line_num, raw_row in enumerate(csv.DictReader(fh), start=2):
                        if self._stop_event.is_set():
                            logger.info("Producer stopping early due to shutdown signal.")
                            break

                        if interval > 0.0:
                            now = time.perf_counter()
                            if now < next_emit:
                                time.sleep(next_emit - now)
                            next_emit = max(next_emit + interval, time.perf_counter())

                        records_received += 1
                        envelope = _StreamEnvelope(
                            line_number=line_num,
                            raw_record=raw_row,
                            enqueued_at=time.perf_counter(),
                        )
                        max_queue_depth = max(max_queue_depth, event_queue.qsize())

                        try:
                            event_queue.put_nowait(envelope)
                        except queue.Full:
                            backpressure_events += 1
                            max_queue_depth = self.config.queue_maxsize
                            wait_start = time.perf_counter()
                            if self.config.overflow_policy == "shed":
                                try:
                                    event_queue.put(envelope, timeout=self.config.enqueue_timeout_s)
                                except queue.Full:
                                    producer_blocked_ms += (time.perf_counter() - wait_start) * 1000.0
                                    write_dlq(
                                        line_number=line_num,
                                        raw_record=raw_row,
                                        error_code="BACKPRESSURE_SHED",
                                        error_detail=(
                                            f"Queue full ({self.config.queue_maxsize}) for "
                                            f">{self.config.enqueue_timeout_s:.3f}s"
                                        ),
                                    )
                                    continue
                            else:
                                while not self._stop_event.is_set():
                                    try:
                                        event_queue.put(envelope, timeout=self.config.enqueue_timeout_s)
                                        break
                                    except queue.Full:
                                        continue
                            producer_blocked_ms += (time.perf_counter() - wait_start) * 1000.0
            except BaseException as exc:  # pragma: no cover
                worker_errors.append(exc)
                logger.exception("Fatal producer error: %s", exc)
            finally:
                event_queue.put(_END_OF_STREAM)

        def consumer_loop() -> None:
            nonlocal records_scored
            try:
                while True:
                    item = event_queue.get()
                    if item is _END_OF_STREAM:
                        event_queue.task_done()
                        break

                    envelope: _StreamEnvelope = item
                    queue_wait_latencies_ms.append((time.perf_counter() - envelope.enqueued_at) * 1000.0)

                    if self.config.consumer_delay_ms > 0.0:
                        time.sleep(self.config.consumer_delay_ms / 1000.0)

                    score_start = time.perf_counter()
                    try:
                        record = validate_record(envelope.raw_record)
                        feature_dict = self.extractor.extract_one(record, update_state=True)
                        frame = FeatureExtractor.to_dataframe(feature_dict)
                        risk_score = float(self.model.pipeline.predict_proba(frame)[0, 1])
                        risk_tier = self.model.classify_tier(risk_score)
                    except ValidationError as exc:
                        logger.warning(
                            "DLQ line=%d session_id=%r [%s]: %s",
                            envelope.line_number,
                            envelope.raw_record.get("session_id"),
                            exc.error_code,
                            exc.detail,
                        )
                        write_dlq(
                            line_number=envelope.line_number,
                            raw_record=envelope.raw_record,
                            error_code=exc.error_code,
                            error_detail=exc.detail,
                        )
                        event_queue.task_done()
                        continue
                    except Exception as exc:
                        logger.exception(
                            "Unexpected scoring error on line=%d session_id=%r",
                            envelope.line_number,
                            envelope.raw_record.get("session_id"),
                        )
                        write_dlq(
                            line_number=envelope.line_number,
                            raw_record=envelope.raw_record,
                            error_code="SCORING_ERROR",
                            error_detail=f"{type(exc).__name__}: {exc}",
                        )
                        event_queue.task_done()
                        continue

                    scoring_latencies_ms.append((time.perf_counter() - score_start) * 1000.0)
                    csv_writer.writerow(
                        [
                            record.session_id,
                            record.account_id,
                            record.event_ts_raw,
                            f"{round(risk_score, 6):.6f}",
                            risk_tier,
                            datetime.now(timezone.utc).isoformat(),
                        ]
                    )

                    records_scored += 1
                    scores.append(risk_score)
                    tier_counts[risk_tier] += 1
                    if risk_tier == "high":
                        high_risk_by_account[record.account_id] += 1

                    if self.config.log_every_n > 0 and records_scored % self.config.log_every_n == 0:
                        logger.info(
                            "Progress: scored=%d dlq=%d queue_depth=%d",
                            records_scored,
                            records_dead_lettered,
                            event_queue.qsize(),
                        )
                    event_queue.task_done()
            except BaseException as exc:  # pragma: no cover
                worker_errors.append(exc)
                logger.exception("Fatal consumer error: %s", exc)

        run_start = time.perf_counter()
        producer = threading.Thread(target=producer_loop, name="stream-producer", daemon=True)
        consumer = threading.Thread(target=consumer_loop, name="stream-consumer", daemon=True)
        try:
            consumer.start()
            producer.start()
            producer.join()
            consumer.join()
        finally:
            scored_csv_file.close()
            dlq_file.close()

        if worker_errors:
            raise worker_errors[0]

        elapsed_s = max(time.perf_counter() - run_start, 1e-6)
        summary: dict[str, Any] = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_csv": str(self.config.input_csv),
            "model_path": str(self.config.model_path),
            "model_version": self.model.metadata.get("model_version"),
            "model_sha256": self.model.sha256,
            "thresholds": {
                "medium": self.model.threshold_medium,
                "high": self.model.threshold_high,
            },
            "records_received": records_received,
            "records_scored": records_scored,
            "records_dead_lettered": records_dead_lettered,
            "dead_letter_by_code": dict(dlq_by_code),
            "unique_accounts_tracked": len(self.extractor.state_store),
            "elapsed_seconds": round(elapsed_s, 3),
            "throughput_events_per_sec": round(records_received / elapsed_s, 1),
            "scoring_latency_ms": _percentiles(scoring_latencies_ms),
            "queue_wait_latency_ms": _percentiles(queue_wait_latencies_ms),
            "backpressure": {
                "queue_maxsize": self.config.queue_maxsize,
                "overflow_policy": self.config.overflow_policy,
                "max_queue_depth": max_queue_depth,
                "backpressure_events": backpressure_events,
                "producer_blocked_ms": round(producer_blocked_ms, 2),
            },
            "risk_tiers": {
                "low": tier_counts.get("low", 0),
                "medium": tier_counts.get("medium", 0),
                "high": tier_counts.get("high", 0),
            },
            "risk_score_distribution": _percentiles(scores),
            "top_high_risk_accounts": [
                {"account_id": acct, "high_risk_sessions": count}
                for acct, count in high_risk_by_account.most_common(10)
            ],
            "outputs": {
                "scored_csv": str(scored_csv_path),
                "dead_letter_jsonl": str(dlq_path),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        logger.info(
            "Pipeline finished in %.2fs | received=%d scored=%d dlq=%d | "
            "throughput=%.1f eps | p95_score_ms=%.2f | high_risk=%d",
            elapsed_s,
            records_received,
            records_scored,
            records_dead_lettered,
            summary["throughput_events_per_sec"],
            summary["scoring_latency_ms"]["p95"],
            tier_counts.get("high", 0),
        )
        return summary
