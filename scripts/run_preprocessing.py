"""CLI script to run full reproducible preprocessing on available real datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import run_preprocessing_pipeline


def main() -> None:
    outputs = run_preprocessing_pipeline()
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
