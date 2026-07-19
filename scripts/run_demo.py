#!/usr/bin/env python3
"""Run the canonical fixed-f02 object-transport demonstration."""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import check_base_weights, run, runtime_environment, verify_bundled_assets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default="configs/fixed_f02.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--require-base-weights", action="store_true")
    args = parser.parse_args()
    verify_bundled_assets()
    weights_present = check_base_weights(
        required=args.require_base_weights or not args.check_only,
        config_path=args.config,
    )
    if args.check_only:
        print(
            "bundled fixed-f02 assets: OK; base weights: "
            + ("present" if weights_present else "not downloaded"))
        return
    run(
        "eval_visual_coupler_large_angle_closed_loop.py",
        runtime_environment(
            args.config,
            OBJECT_MEMORY_TRANSPORT="1",
            DESTROYED_KEYFRAME_RECALL="0",
            LARGE_ANGLE_ABLATION="full",
            LARGE_ANGLE_SEED="2026071502",
        ),
    )


if __name__ == "__main__":
    main()
