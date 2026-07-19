#!/usr/bin/env python3
"""Regenerate the endpoint/transport runs and aggregate three fixed-f02 seeds."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from _common import (
    ROOT,
    check_base_weights,
    load_config,
    run,
    runtime_environment,
    verify_bundled_assets,
)


def install_official_baseline() -> None:
    source = (
        ROOT / "reproduction/fixed_f02/evidence/official_oasis_full_window.mp4")
    destination = (
        ROOT / "outputs/official_oasis_large_angle_matched_baseline/"
        "official_oasis_full_window.mp4")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default="configs/fixed_f02.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    verify_bundled_assets()
    if args.check_only:
        print("multiseed inputs and bundled baseline: OK")
        return
    check_base_weights(required=True, config_path=args.config)
    install_official_baseline()
    for seed in load_config(args.config)["multiseed"]:
        shared = {"LARGE_ANGLE_SEED": str(seed), "LARGE_ANGLE_ABLATION": "full"}
        run(
            "eval_visual_coupler_large_angle_closed_loop.py",
            runtime_environment(
                args.config,
                **shared,
                OBJECT_MEMORY_TRANSPORT="0",
                DESTROYED_KEYFRAME_RECALL="1",
            ),
        )
        run(
            "eval_visual_coupler_large_angle_closed_loop.py",
            runtime_environment(
                args.config,
                **shared,
                OBJECT_MEMORY_TRANSPORT="1",
                DESTROYED_KEYFRAME_RECALL="0",
            ),
        )
    run(
        "eval_visual_coupler_multiseed_ablation.py",
        runtime_environment(args.config),
    )


if __name__ == "__main__":
    main()
