#!/usr/bin/env python3
"""Run the six lightweight contracts without requiring pytest."""
from __future__ import annotations

import os

from _common import run


TESTS = (
    "tests.test_state_spine",
    "tests.test_tool_mapping",
    "tests.test_latent_reference",
    "tests.test_visual_coupler",
    "tests.test_trainability",
    "tests.test_v5_coupler",
)


def main() -> None:
    for test in TESTS:
        print(f"RUN {test}", flush=True)
        run(test, os.environ.copy())
    print(f"PASS: {len(TESTS)} contract scripts")


if __name__ == "__main__":
    main()
