#!/usr/bin/env python3
"""Download the upstream OASIS weights without adding them to Git."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
FILES = ("oasis500m.safetensors", "vit-l-20.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Etched/oasis-500m")
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face token; omit to use the logged-in credential.",
    )
    args = parser.parse_args()
    for filename in FILES:
        cached = Path(hf_hub_download(
            repo_id=args.repo_id,
            filename=filename,
            token=args.token,
        ))
        destination = ROOT / filename
        shutil.copy2(cached, destination)
        print(f"downloaded {destination}")


if __name__ == "__main__":
    main()
