"""Explicit recovery for a crash between PASS report and receipt attachment."""
from __future__ import annotations

import argparse
import json

import run_minecraft_collection_v4 as v4
import run_minecraft_collection_v4_1 as v41


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("calibration", "formal"))
    args = parser.parse_args()
    with v41.installed():
        output, plan_path, prereg_path = v4.paths_for(args.phase)
        if not plan_path.is_file() or not prereg_path.is_file():
            raise RuntimeError("V4.1 plan/preregistration is missing")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        v41.verify_preregistration(args.phase, plan, audit_existing=False)
        result = v41.recover_receipts(plan)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
