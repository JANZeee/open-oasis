"""Standalone integrity validator for minecraft_pilot_v1."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def voxel_fingerprint(snapshot: dict) -> str:
    ids = [snapshot["palette"][index] for index in snapshot["indices"]]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/minecraft_pilot_v1"))
    args = parser.parse_args()
    root = args.dataset.resolve()
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    episode_dir = root / "episodes/episode_000001_break_revisit"
    manifest = json.loads((episode_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = jsonl(episode_dir / "transitions.jsonl")

    images_ok = True
    for row in rows:
        path = episode_dir / row["rgb_path"]
        try:
            with Image.open(path) as image:
                image.verify()
                images_ok &= image.size == (640, 360)
            images_ok &= sha256(path) == row["rgb_sha256"]
        except OSError:
            images_ok = False

    events = [(row["index"], event) for row in rows
              for event in row["events_since_previous_observation"]]
    destroy = [(index, event) for index, event in events
               if event["type"] == "block_destroyed"]
    destroy_index = destroy[0][0] if len(destroy) == 1 else None
    post_destroy = rows[destroy_index:] if destroy_index is not None else []
    tracked_post = [row for row in post_destroy if row["tracked_voxel"]["locked"]]
    view_states = [row["target_in_view_approx"] for row in tracked_post]
    revisit = False
    if view_states and view_states[0]:
        exit_index = next((i for i, value in enumerate(view_states) if not value), None)
        if exit_index is not None:
            revisit = any(view_states[exit_index + 1:])

    privacy_terms = {"player_name", "player_uuid", "access_token", "chat",
                     "multiplayer_server"}
    serialized = json.dumps({"dataset": dataset, "rows": rows})
    checks = {
        "schema_and_status": dataset["schema_version"] == 1
                             and dataset["status"] == "PILOT_SINGLE_EPISODE_NOT_TRAIN_READY",
        "single_unassigned_episode": dataset["episodes"] == 1
                                     and manifest["split"] == "unassigned",
        "transition_count": len(rows) == manifest["transitions"] == 116,
        "indices_sequential": [row["index"] for row in rows] == list(range(len(rows))),
        "source_ticks_strict": [row["source_tick_index"] for row in rows]
                               == sorted({row["source_tick_index"] for row in rows}),
        "action_shape_finite": all(
            len(row["derived_action_25d"]) == 25
            and all(math.isfinite(float(value)) for value in row["derived_action_25d"])
            for row in rows
        ),
        "voxel_payload_and_hash": all(
            row["local_voxels"]["shape_yzx"] == [5, 7, 7]
            and len(row["local_voxels"]["indices"]) == 245
            and voxel_fingerprint(row["local_voxels"])
            == row["local_voxels"]["fingerprint_sha256"] for row in rows
        ),
        "rgb_integrity": images_ok,
        "single_destroy_transition": len(destroy) == 1
                                     and destroy[0][1]["from_block_id"] == "minecraft:grass_block"
                                     and destroy[0][1]["to_block_id"] == "minecraft:air",
        "destroyed_state_persists": bool(tracked_post) and all(
            row["tracked_voxel"]["block_id"] == "minecraft:air"
            and row["tracked_voxel"]["present"] is False
            and row["tracked_voxel"]["version"] == 1 for row in tracked_post
        ),
        "view_exit_and_revisit": revisit,
        "source_hashes_present": len(dataset["provenance"]["source_hashes_sha256"]) == 5,
        "limitations_explicit": len(dataset["known_limitations"]) >= 5,
        "privacy_fields_absent": not any(f'"{term}"' in serialized for term in privacy_terms),
    }
    statistics = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "dataset": str(root),
        "statistics": statistics,
        "destroy_observation_index": destroy_index,
        "checks": checks,
    }
    (root / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
