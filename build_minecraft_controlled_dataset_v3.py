"""Build the validated 96-episode balanced-factorial collection v3."""
from __future__ import annotations

import sys
from pathlib import Path

from build_minecraft_controlled_dataset_v2 import main


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("v3 builder takes no arguments")
    root = Path(__file__).resolve().parent
    sys.argv.extend([
        "--plan", str(root / "outputs/minecraft_collection_v3/plan.json"),
        "--output", str(root / "datasets/minecraft_controlled_v3"),
    ])
    main()
