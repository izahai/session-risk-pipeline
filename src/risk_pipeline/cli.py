"""Command-line interface for training and running the streaming risk pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path

from risk_pipeline.model_loader import ModelLoadError
from risk_pipeline.pipeline import PipelineConfig, StreamingRiskPipeline
from risk_pipeline.train import train_and_export


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="risk-pipeline",
        description="Session risk model training and fault-tolerant streaming scorer.",
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("PIPELINE_LOG_LEVEL", "INFO"),
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: INFO.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train model, run grouped CV, export artifacts.")
    train_p.add_argument(
        "--train-csv",
        type=Path,
        default=Path(os.getenv("TRAIN_CSV", "sessions_train.csv")),
        help="Path to labelled training CSV (default: sessions_train.csv).",
    )
    train_p.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(os.getenv("ARTIFACT_DIR", "artifacts")),
        help="Directory to write model.joblib and model_meta.json (default: artifacts).",
    )
    train_p.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of StratifiedGroupKFold splits (default: 5).",
    )

    defaults = PipelineConfig.from_env()
    stream_p = sub.add_parser(
        "stream", help="Replay stream CSV through bounded queue and score each session."
    )
    stream_p.add_argument(
        "--input-csv",
        type=Path,
        default=defaults.input_csv,
        help=f"Path to stream CSV (default: {defaults.input_csv}).",
    )
    stream_p.add_argument(
        "--model-path",
        type=Path,
        default=defaults.model_path,
        help=f"Path to trained model artifact (default: {defaults.model_path}).",
    )
    stream_p.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.output_dir,
        help=f"Directory for scored output and DLQ (default: {defaults.output_dir}).",
    )
    stream_p.add_argument(
        "--queue-maxsize",
        type=int,
        default=defaults.queue_maxsize,
        help=f"Bounded queue capacity (default: {defaults.queue_maxsize}).",
    )
    stream_p.add_argument(
        "--overflow-policy",
        choices=("block", "shed"),
        default=defaults.overflow_policy,
        help=f"Backpressure behavior when queue is full (default: {defaults.overflow_policy}).",
    )
    stream_p.add_argument(
        "--replay-rate",
        type=float,
        default=defaults.replay_rate_eps,
        help="Replay rate in events/sec; 0 = uncapped (default: 0).",
    )
    stream_p.add_argument(
        "--consumer-delay-ms",
        type=float,
        default=defaults.consumer_delay_ms,
        help="Optional per-event consumer delay in ms to simulate lag (default: 0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    if args.command == "train":
        meta = train_and_export(
            train_csv=args.train_csv,
            artifact_dir=args.artifact_dir,
            n_splits=args.cv_splits,
        )
        print(
            json.dumps(
                {
                    "status": "trained",
                    "artifact": str(args.artifact_dir / meta["artifact_file"]),
                    "cv_metrics": meta["cv_metrics"],
                    "ablation": meta["ablation"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "stream":
        cfg = PipelineConfig(
            input_csv=args.input_csv,
            model_path=args.model_path,
            output_dir=args.output_dir,
            queue_maxsize=args.queue_maxsize,
            overflow_policy=args.overflow_policy,
            replay_rate_eps=args.replay_rate,
            consumer_delay_ms=args.consumer_delay_ms,
        )
        try:
            pipeline = StreamingRiskPipeline(cfg)
        except ModelLoadError as exc:
            logging.getLogger(__name__).error("Startup aborted (fail-fast): %s", exc)
            return 2

        def _handle_signal(signum: int, _frame: object) -> None:
            logging.getLogger(__name__).warning(
                "Received signal %d; initiating graceful shutdown...", signum
            )
            pipeline.request_stop()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        summary = pipeline.run()
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
