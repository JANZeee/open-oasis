#!/usr/bin/env python3
"""Regenerate and score the five canonical fixed-f02 component ablations."""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import (
    check_base_weights,
    load_config,
    run,
    runtime_environment,
    verify_bundled_assets,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default="configs/fixed_f02.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    verify_bundled_assets()
    if args.check_only:
        print("ablation inputs: OK")
        return
    check_base_weights(required=True, config_path=args.config)
    run(
        "eval_visual_coupler_large_angle_closed_loop.py",
        runtime_environment(
            args.config,
            OBJECT_MEMORY_TRANSPORT="0",
            DESTROYED_KEYFRAME_RECALL="1",
            LARGE_ANGLE_ABLATION="full",
            LARGE_ANGLE_SEED="2026071502",
        ),
    )
    for variant in load_config(args.config)["ablation_variants"]:
        run(
            "eval_visual_coupler_large_angle_closed_loop.py",
            runtime_environment(
                args.config,
                OBJECT_MEMORY_TRANSPORT="1",
                DESTROYED_KEYFRAME_RECALL="0",
                LARGE_ANGLE_ABLATION=variant,
                LARGE_ANGLE_SEED="2026071502",
            ),
        )
    run(
        "eval_visual_coupler_attribution_ablation.py",
        runtime_environment(args.config),
    )


if __name__ == "__main__":
    main()
