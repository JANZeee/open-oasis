#!/usr/bin/env python3
"""Run the six lightweight contracts without requiring pytest."""
from __future__ import annotations

import os

from _common import run


TESTS = (
    "test_bridge_state_v1.py",
    "test_tool_mapping.py",
    "test_latent_reference_visual_coupler.py",
    "test_spatial_state_adapter.py",
    "test_state_adapter_trainability.py",
    "test_token_mixing_spatial_state_adapter.py",
)


def main() -> None:
    for test in TESTS:
        print(f"RUN {test}", flush=True)
        run(test, os.environ.copy())
    print(f"PASS: {len(TESTS)} contract scripts")


if __name__ == "__main__":
    main()
