#!/usr/bin/env python3
"""Validate the explicit H11 recorder-v3 to State Spine V2 conversion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from state_spine_h11_replay import block_id, project_session, tool_id


ROOT = Path(__file__).resolve().parent
DEFAULT_PLAN = ROOT / "outputs/state_spine_h11_ground_triplet_train/plan.json"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def default_session() -> Path:
    plan = json.loads(DEFAULT_PLAN.read_text())
    rows = [row for row in plan["episodes"] if row.get("status") == "PASS"]
    if len(rows) != 1 or not rows[0].get("session"):
        raise RuntimeError("expected exactly one passed H11 Train pilot session")
    return ROOT / rows[0]["session"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    session = args.session or default_session()
    if not session.is_absolute():
        session = ROOT / session
    records = project_session(session)
    terminal_destroy = records[160]
    held_destroy = records[161:163]
    slot_switch = records[228]
    terminal_place = records[230]
    settled_place = records[231]
    target = terminal_destroy.snapshot["target_block"]
    checks = {
        "all_320_ticks_projected": len(records) == 320,
        "vectors_are_72d_finite_float32": all(
            record.vector.shape == (72,)
            and record.vector.dtype == np.float32
            and np.isfinite(record.vector).all()
            for record in records
        ),
        "raw_v3_is_explicitly_translated_to_vector_v2": all(
            record.snapshot["raw_recorder_schema_version"] == 3
            and record.snapshot["state_semantics_version"] == 2
            for record in records
        ),
        "terminal_destroy_expands_damaged_and_destroyed": (
            [event.kind for event in terminal_destroy.result.events]
            == ["block_damaged", "block_destroyed"]
            and terminal_destroy.result.interaction_transition_phase == "attack_transition"
            and terminal_destroy.snapshot["inventory"] == {target: 1}
        ),
        "held_attack_is_normalized_not_repeated_transition": all(
            not record.result.events
            and record.result.interaction_transition_phase == "stable_destroyed"
            for record in held_destroy
        ),
        "real_slot2_selection_is_explicit": (
            [event.kind for event in slot_switch.result.events] == ["tool_selected"]
            and slot_switch.snapshot["selected_hotbar_slot"] == 2
            and slot_switch.snapshot["selected_item_block_id"] == target
            and slot_switch.snapshot["placement_support_valid"] is True
        ),
        "terminal_place_consumes_authoritative_inventory": (
            [event.kind for event in terminal_place.result.events] == ["block_placed"]
            and terminal_place.result.interaction_transition_phase == "placement_transition"
            and terminal_place.snapshot["inventory"] == {}
            and terminal_place.snapshot["object_lifecycle_version"] == 2
        ),
        "post_place_returns_to_tool_and_stable_state": (
            [event.kind for event in settled_place.result.events] == ["tool_selected"]
            and settled_place.snapshot["selected_hotbar_slot"] == 1
            and settled_place.result.interaction_transition_phase == "stable_placed"
        ),
        "three_material_and_tool_maps_declared": (
            block_id("minecraft:dirt") == 2
            and tool_id("minecraft:diamond_shovel") == 1
            and block_id("minecraft:stone") == 3
            and tool_id("minecraft:diamond_pickaxe") == 2
            and block_id("minecraft:oak_log") == 4
            and tool_id("minecraft:diamond_axe") == 3
        ),
    }
    report = {
        "status": "PASS_H11_RECORDER_V3_TO_STATE_SPINE_V2"
        if all(checks.values()) else "FAIL_H11_RECORDER_V3_TO_STATE_SPINE_V2",
        "scope": (
            "semantic conversion contract only; it does not train or evaluate "
            "OASIS, VAE, or a Visual Coupler"
        ),
        "session": str(session.relative_to(ROOT)),
        "records": len(records),
        "checks": checks,
        "terminal_events": {
            "destroy_t160": [event.kind for event in terminal_destroy.result.events],
            "place_t230": [event.kind for event in terminal_place.result.events],
        },
    }
    output = args.output or session / "state_spine_v3_to_v2_report.json"
    if not output.is_absolute():
        output = ROOT / output
    write_json(output, report)
    if not all(checks.values()):
        raise RuntimeError(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
