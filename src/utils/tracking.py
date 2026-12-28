"""Lightweight reproducible experiment tracker (CSV + JSON)."""

from __future__ import annotations

import csv
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import get_project_root, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def get_git_commit() -> str:
    """Return current short git commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=get_project_root(),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


class ExperimentTracker:
    """Append-only local experiment tracker writing JSON runs and a summary CSV.

    Each batch has its own directory. Aggregate logs retain earlier runs.
    """

    def __init__(self, experiment_name: str, experiments_dir: str | Path = "experiments") -> None:
        self.batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.experiment_name = experiment_name
        self.experiments_dir = resolve_path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.runs_jsonl = self.experiments_dir / "runs.jsonl"
        self.summary_csv = self.experiments_dir / "experiments_summary.csv"

    def log_run(
        self,
        model_name: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        dataset_fingerprint: str = "",
        dataset_name: str = "",
        duration_sec: float = 0.0,
        seed: int = 42,
        artifacts: list[str] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record a single experiment run to JSONL, per-run JSON, and summary CSV."""
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        record: dict[str, Any] = {
            "run_id": run_id,
            "batch_id": self.batch_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_name": self.experiment_name,
            "model_name": model_name,
            "dataset_name": dataset_name,
            "dataset_fingerprint": dataset_fingerprint,
            "git_commit": get_git_commit(),
            "seed": seed,
            "duration_sec": round(float(duration_sec), 4),
            "params": params,
            "metrics": metrics,
            "artifacts": artifacts or [],
            "notes": notes,
        }

        with self.runs_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

        batch = self.experiments_dir / self.batch_id
        batch.mkdir(exist_ok=True)
        run_file = batch / f"{run_id}_{model_name}.json"
        with run_file.open("w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, default=str)

        self._append_summary_csv(record)
        logger.info("Logged experiment run %s (%s) -> %s", run_id, model_name, run_file.name)
        return record

    def _append_summary_csv(self, record: dict[str, Any]) -> None:
        flat: dict[str, Any] = {
            "run_id": record["run_id"],
            "batch_id": record["batch_id"],
            "artifacts": json.dumps(record["artifacts"]),
            "timestamp_utc": record["timestamp_utc"],
            "experiment_name": record["experiment_name"],
            "model_name": record["model_name"],
            "dataset_name": record["dataset_name"],
            "dataset_fingerprint": record["dataset_fingerprint"],
            "git_commit": record["git_commit"],
            "seed": record["seed"],
            "duration_sec": record["duration_sec"],
            "params_json": json.dumps(record["params"], default=str),
            "notes": record["notes"],
        }
        for k, v in record["metrics"].items():
            flat[f"metric_{k}"] = v

        existing_rows: list[dict[str, Any]] = []
        fieldnames = list(flat.keys())
        if self.summary_csv.exists():
            with self.summary_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                existing_rows = list(reader)
                for col in reader.fieldnames or []:
                    if col not in fieldnames:
                        fieldnames.append(col)
        existing_rows.append(flat)
        with self.summary_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)

