"""Run the full integrity and pairing audit for controlled dataset v3."""
from __future__ import annotations

import sys
from pathlib import Path

from validate_minecraft_controlled_dataset_v2 import main


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("v3 validator takes no arguments")
    root = Path(__file__).resolve().parent
    sys.argv.extend([
        "--dataset", str(root / "datasets/minecraft_controlled_v3"),
    ])
    main()
