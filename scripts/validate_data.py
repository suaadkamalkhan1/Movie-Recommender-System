"""CLI script to discover and validate available datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validation import run_dataset_validation


def main() -> None:
    report = run_dataset_validation()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
