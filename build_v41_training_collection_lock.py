"""Create or audit the immutable V4.1 training-source lock."""
from __future__ import annotations

import argparse
import json

import run_minecraft_collection_v4 as v4
import run_minecraft_collection_v4_1 as v41


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.create == args.audit:
        parser.error("choose exactly one of --create or --audit")
    with v41.installed():
        plan = v4.initialize("formal", allow_create=False)
        record = v41.training_collection_lock(plan, create=args.create)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
