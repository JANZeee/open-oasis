#!/usr/bin/env python3
"""H11: causal ground break/place sequence collection.

H10 proved that a real Minecraft block can be destroyed and re-placed on
visible grass, but its destroyed state lasted only two clean RGB frames.  H11
is an isolated successor protocol: every lifecycle version has a stable,
small-overlap camera window.  It is data collection and State Spine validation
only; it never invokes OASIS, the VAE, or a Visual Coupler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9


ROOT = Path(__file__).resolve().parent
PROTOCOL = "state_spine_ground_placement_h11_20260810"
COLLECTOR_IMPLEMENTATION_REVISION = 4
MAX_TICKS = 320
BREAK_TICK = 160
PLACE_TICK = 230
STABLE_ANCHOR_TICKS = (24, 72, 168, 208, 240, 276)

DATA_SPLIT = "train"
OUTPUT = ROOT / "outputs/state_spine_h11_ground_triplet_train"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h11_ground_triplet_train"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def configure(split: str) -> None:
    global DATA_SPLIT, OUTPUT, PLAN_PATH, NAMESPACE
    DATA_SPLIT = split
    OUTPUT = ROOT / f"outputs/state_spine_h11_ground_triplet_{split}"
    PLAN_PATH = OUTPUT / "plan.json"
    NAMESPACE = f"state_spine_h11_ground_triplet_{split}"


def source_rows() -> list[dict]:
    source = json.loads(
        (ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    rows = [
        dict(row) for row in source["episodes"]
        if row["split"] == DATA_SPLIT and row["trajectory_direction"] == "right"
    ]
    # H10-F already consumed p4_d00 as a development pilot.  Reserve a fresh
    # H11 development geometry rather than silently reusing its old capture.
    if DATA_SPLIT == "dev":
        rows = [row for row in rows if row["scene_id"] == "p4_d01"]
    expected_counts = {"train": 6, "dev": 1, "test": 2}
    if len(rows) != expected_counts[DATA_SPLIT]:
        raise RuntimeError(f"H11 {DATA_SPLIT} source split changed: {len(rows)}")
    return rows


def expected_episodes() -> list[dict]:
    rows = []
    for row in source_rows():
        for key in (
            "status", "started_at_utc", "completed_at_utc", "gradle_exit_code",
            "session", "error", "source",
        ):
            row.pop(key, None)
        row.update({
            "episode_id": f"h11_{row['scene_id']}_right_correct_tool_break_place",
            "scenario": "correct_tool_break_place",
            "ground_target": True,
            "capture_scene_voxels": True,
            "scene_voxel_radius_xz": 16,
            "scene_voxel_half_height": 8,
            "scene_voxel_warmup_ticks": 6,
            "scene_voxel_anchor_ticks": list(STABLE_ANCHOR_TICKS),
            "status": "PENDING",
        })
        blueprint = {
            "source_p4_blueprint_sha256": row["blueprint_sha256"],
            "protocol": PROTOCOL,
            "target_support": "minecraft:grass_block_top_face",
            "break_tick": BREAK_TICK,
            "place_tick": PLACE_TICK,
            "stable_anchor_ticks": STABLE_ANCHOR_TICKS,
            "small_turn_degrees": 12,
        }
        row["blueprint_sha256"] = hashlib.sha256(
            json.dumps(blueprint, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        identity = {
            key: row[key] for key in (
                "episode_id", "scene_id", "split", "scenario",
                "trajectory_direction", "layout_class", "layout_variant",
                "target_block_id", "target_eye_distance",
                "target_lateral_offset_m", "scene_seed", "blueprint_sha256",
            )
        }
        row["scene_contract_sha256"] = hashlib.sha256(
            json.dumps(
                {
                    "identity": identity,
                    "target_support": "minecraft:grass_block_top_face",
                    "schedule": {
                        "break": BREAK_TICK, "place": PLACE_TICK,
                        "stable_anchors": STABLE_ANCHOR_TICKS,
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        row["h11_contract_sha256"] = hashlib.sha256(
            json.dumps(
                {"identity": identity, "scene_contract_sha256": row["scene_contract_sha256"]},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        rows.append(row)
    return rows


def initialize() -> dict:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": PROTOCOL,
            "collector_implementation_revision": COLLECTOR_IMPLEMENTATION_REVISION,
            "status": "IN_PROGRESS",
            "created_at_utc": now(),
            "data_split": DATA_SPLIT,
            "oasis_or_vae_called": False,
            "visual_coupler_training_performed": False,
            "scope": (
                "Grounded real-Minecraft three-state causal capture. "
                "The small turns retain FOV overlap; this is not an "
                "off-screen-memory evaluation."
            ),
            "capture": {
                "max_ticks": MAX_TICKS,
                "rgb_interval_ticks": 2,
                "resolution": [640, 360],
                "break_tick": BREAK_TICK,
                "place_tick": PLACE_TICK,
                "stable_anchor_ticks": list(STABLE_ANCHOR_TICKS),
                "state_windows": {
                    "v0_intact": [0, BREAK_TICK - 1],
                    "v1_destroyed": [BREAK_TICK + 3, PLACE_TICK - 1],
                    "v2_placed": [PLACE_TICK + 1, MAX_TICKS - 1],
                },
            },
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    if plan.get("collector_implementation_revision", 1) < COLLECTOR_IMPLEMENTATION_REVISION:
        # Preserve prior collections as explicit superseded evidence rather
        # than mixing incompatible world contracts into the current split.
        # Revision 1 omitted H11 from the grounded arena branch.  Revision 2
        # simultaneously pressed vanilla use and called useItemOn, allowing a
        # second adjacent placement after the intended target placement.
        previous_revision = int(plan.get("collector_implementation_revision", 1))
        if previous_revision == 1:
            reason = (
                "H11 was not included in the ground-arena/ground-footY branch; "
                "place@230 correctly failed because TARGET.below was not grass."
            )
        elif previous_revision == 2:
            reason = (
                "The placement controller both pressed vanilla use and called "
                "useItemOn at t230. Scene-voxel anchors show an unintended "
                "second target-material block at TARGET.north, so these rows "
                "do not satisfy the single-target placement contract."
            )
        elif previous_revision == 3:
            # Revision 3 fixed the duplicate-place mutation and its accepted
            # rows are still valid if their recorded ticks were never paused.
            # Preserve those costly, clean captures.  Only the explicitly
            # invalid paused-client attempt is superseded and retried under
            # the new fail-closed pause guard.
            invalid_rows = [row for row in plan["episodes"]
                            if row.get("status") == "INVALID_CAPTURE"]
            plan.setdefault("superseded_attempts", []).append({
                "collector_implementation_revision": previous_revision,
                "reason": (
                    "A paused client can record a predicted destroy followed by "
                    "server reconciliation. Revision 4 disables pause-on-lost-focus "
                    "in the isolated profile and rejects any paused capture."
                ),
                "episodes": [{
                    key: row.get(key) for key in (
                        "episode_id", "status", "session", "started_at_utc",
                        "completed_at_utc", "gradle_exit_code", "error",
                    )
                } for row in invalid_rows],
                "excluded_from_training_and_evaluation": True,
            })
            for row in plan["episodes"]:
                if row.get("status") == "INVALID_CAPTURE":
                    row["status"] = "PENDING"
                    for key in (
                        "session", "error", "started_at_utc", "completed_at_utc",
                        "gradle_exit_code",
                    ):
                        row.pop(key, None)
            plan["collector_implementation_revision"] = COLLECTOR_IMPLEMENTATION_REVISION
            plan["status"] = "IN_PROGRESS"
            plan.setdefault("capture", {})["paused_ticks_fail_closed"] = True
            plan["capture"]["isolated_profile_pause_on_lost_focus"] = False
            write_json(PLAN_PATH, plan)
            return plan
        else:
            reason = "A newer H11 collection contract superseded these rows."
        plan.setdefault("superseded_attempts", []).append({
            "collector_implementation_revision": previous_revision,
            "reason": reason,
            "episodes": [{
                key: row.get(key) for key in (
                    "episode_id", "status", "session", "started_at_utc",
                    "completed_at_utc", "gradle_exit_code",
                )
            } for row in plan["episodes"]],
            "excluded_from_training_and_evaluation": True,
        })
        plan["collector_implementation_revision"] = COLLECTOR_IMPLEMENTATION_REVISION
        plan["status"] = "IN_PROGRESS"
        plan["episodes"] = expected
        write_json(PLAN_PATH, plan)
        return plan
    keys = (
        "episode_id", "scene_id", "split", "scenario", "trajectory_direction",
        "layout_class", "layout_variant", "target_block_id", "target_eye_distance",
        "target_lateral_offset_m", "scene_seed", "blueprint_sha256",
        "scene_contract_sha256", "h11_contract_sha256",
    )
    if plan.get("protocol") != PROTOCOL or [
        {key: row[key] for key in keys} for row in plan["episodes"]
    ] != [
        {key: row[key] for key in keys} for row in expected
    ]:
        raise RuntimeError("H11 plan identity changed")
    return plan


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_state_spine(ticks: list[dict]) -> dict:
    present, inventory, lifecycle = True, 0, 0
    events: list[tuple[int, str]] = []
    for tick in ticks:
        for event in tick["tracked_voxel"]["events"]:
            kind = event["type"]
            if kind == "block_destroyed" and present:
                present, inventory, lifecycle = False, inventory + 1, lifecycle + 1
                events.append((int(tick["index"]), kind))
            elif kind == "block_placed" and not present and inventory > 0:
                present, inventory, lifecycle = True, inventory - 1, lifecycle + 1
                events.append((int(tick["index"]), kind))
            else:
                raise RuntimeError(f"invalid H11 State Spine event {kind}")
    return {
        "present": present, "inventory": inventory, "lifecycle": lifecycle,
        "events": events,
    }


def _tick_by_index(ticks: list[dict], index: int) -> dict:
    matches = [row for row in ticks if int(row["index"]) == index]
    if len(matches) != 1:
        raise RuntimeError(f"missing/duplicate H11 tick {index}")
    return matches[0]


def expected_break_tool(target_block_id: str) -> str:
    return {
        "minecraft:stone": "minecraft:diamond_pickaxe",
        "minecraft:oak_log": "minecraft:diamond_axe",
    }.get(target_block_id, "minecraft:diamond_shovel")


def wrapped_yaw_delta(degrees: float, reference: float) -> float:
    return (float(degrees) - float(reference) + 180.0) % 360.0 - 180.0


def _anchor_paths(session: Path) -> dict[tuple[int, int], Path]:
    result: dict[tuple[int, int], Path] = {}
    for path in session.glob("scene_voxels_v???_t???.json"):
        stem = path.stem
        version = int(stem.split("_")[2][1:])
        tick = int(stem.split("_")[3][1:])
        result[(version, tick)] = path
    return result


def _decode_anchor_blocks(path: Path) -> dict[tuple[int, int, int], str]:
    """Decode a bounded scene-voxel sidecar into world-coordinate block IDs."""
    payload = json.loads(path.read_text())
    origin = tuple(int(value) for value in payload.get("origin_world_xyz", ()))
    shape = tuple(int(value) for value in payload.get("shape_yzx", ()))
    palette = payload.get("palette")
    indices = payload.get("indices")
    if (len(origin) != 3 or len(shape) != 3
            or payload.get("flatten_order") != "y,z,x;x_fastest"
            or not isinstance(palette, list) or not isinstance(indices, list)
            or len(indices) != shape[0] * shape[1] * shape[2]):
        raise RuntimeError(f"invalid H11 scene-voxel anchor: {path.name}")
    blocks: dict[tuple[int, int, int], str] = {}
    size_x = shape[2]
    size_z = shape[1]
    for flat_index, palette_index in enumerate(indices):
        try:
            block_id = str(palette[int(palette_index)])
        except (IndexError, TypeError, ValueError) as error:
            raise RuntimeError(f"invalid H11 palette index in {path.name}") from error
        y_index, remainder = divmod(flat_index, size_z * size_x)
        z_index, x_index = divmod(remainder, size_x)
        blocks[(origin[0] + x_index, origin[1] + y_index, origin[2] + z_index)] = block_id
    return blocks


def _anchor_delta(before: Path, after: Path) -> list[dict]:
    before_blocks = _decode_anchor_blocks(before)
    after_blocks = _decode_anchor_blocks(after)
    if before_blocks.keys() != after_blocks.keys():
        raise RuntimeError("H11 scene-voxel anchor bounds changed")
    return [
        {
            "block_pos": list(position),
            "from_block_id": before_blocks[position],
            "to_block_id": after_blocks[position],
        }
        for position in sorted(before_blocks)
        if before_blocks[position] != after_blocks[position]
    ]


def validate(row: dict) -> dict:
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = load_jsonl(session / "ticks.jsonl")
    rgb = load_jsonl(session / "rgb.jsonl")
    events = [
        (int(tick["index"]), event["type"])
        for tick in ticks for event in tick["tracked_voxel"]["events"]
    ]
    event_payloads = [
        (
            int(tick["index"]),
            event["type"],
            event.get("from_block_id"),
            event.get("to_block_id"),
            event.get("version"),
        )
        for tick in ticks for event in tick["tracked_voxel"]["events"]
    ]
    attacks = [int(tick["index"]) for tick in ticks if tick["input_state"]["attack"]]
    uses = [int(tick["index"]) for tick in ticks if tick["input_state"]["use"]]
    spine = replay_state_spine(ticks)
    break_row = _tick_by_index(ticks, BREAK_TICK)
    place_row = _tick_by_index(ticks, PLACE_TICK)
    break_receipt = break_row.get("interaction_receipt", {})
    place_receipt = place_row.get("interaction_receipt", {})
    anchors = _anchor_paths(session)
    expected_anchor_versions = {
        24: 0, 72: 0, 168: 1, 208: 1, 240: 2, 276: 2,
    }
    anchor_checks = {}
    for tick, version in expected_anchor_versions.items():
        path = anchors.get((version, tick))
        valid = path is not None
        if valid:
            payload = json.loads(path.read_text())
            valid = (
                payload.get("capture_kind") == "declared_stable_anchor"
                and payload.get("captured_tick_index") == tick
                and payload.get("tracked_object_version") == version
            )
        anchor_checks[f"stable_anchor_v{version}_t{tick}"] = valid
    required_anchor_paths = {
        "v0": anchors.get((0, 24)),
        "v1": anchors.get((1, 168)),
        "v2": anchors.get((2, 240)),
    }
    if any(path is None for path in required_anchor_paths.values()):
        raise RuntimeError("missing H11 lifecycle anchor for single-target delta check")
    v0_to_v1_delta = _anchor_delta(required_anchor_paths["v0"], required_anchor_paths["v1"])
    v1_to_v2_delta = _anchor_delta(required_anchor_paths["v1"], required_anchor_paths["v2"])
    target_pos = [8, -59, 16]
    expected_v0_to_v1_delta = [{
        "block_pos": target_pos,
        "from_block_id": row["target_block_id"],
        "to_block_id": "minecraft:air",
    }]
    expected_v1_to_v2_delta = [{
        "block_pos": target_pos,
        "from_block_id": "minecraft:air",
        "to_block_id": row["target_block_id"],
    }]
    stable_state_checks = {
        "v0_present": bool(_tick_by_index(ticks, 72)["tracked_voxel"]["present"]),
        "v1_destroyed": not bool(_tick_by_index(ticks, 208)["tracked_voxel"]["present"]),
        "v2_placed": bool(_tick_by_index(ticks, 276)["tracked_voxel"]["present"]),
        "v0_version": _tick_by_index(ticks, 72)["tracked_voxel"]["object_lifecycle_version"] == 0,
        "v1_version": _tick_by_index(ticks, 208)["tracked_voxel"]["object_lifecycle_version"] == 1,
        "v2_version": _tick_by_index(ticks, 276)["tracked_voxel"]["object_lifecycle_version"] == 2,
    }
    direction = 1.0 if row["trajectory_direction"] == "right" else -1.0
    turn_windows = {
        "v0": (24, range(40, 57), 72),
        "v1": (168, range(176, 193), 208),
        "v2": (240, range(244, 261), 276),
    }
    turn_checks = {}
    for state, (baseline_tick, window, return_tick) in turn_windows.items():
        baseline = float(_tick_by_index(ticks, baseline_tick)["player"]["yaw_deg"])
        peak = max(
            direction * wrapped_yaw_delta(
                _tick_by_index(ticks, tick)["player"]["yaw_deg"], baseline)
            for tick in window
        )
        returned = abs(wrapped_yaw_delta(
            _tick_by_index(ticks, return_tick)["player"]["yaw_deg"], baseline))
        turn_checks[f"{state}_turn_reaches_10_to_14_deg"] = 10.0 <= peak <= 14.0
        turn_checks[f"{state}_turn_returns_within_half_degree"] = returned <= 0.5
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_v2": manifest.get("schema_version") == 2,
        "protocol": manifest.get("controlled_protocol") == PROTOCOL,
        "correct_split": row["split"] == DATA_SPLIT,
        "ticks_exact": len(ticks) == MAX_TICKS,
        "no_paused_ticks": all(not bool(tick.get("paused", False)) for tick in ticks),
        "rgb_sufficient": len(rgb) >= 158 and manifest.get("rgb_drop_records") == 0,
        "engine_events": events == [(BREAK_TICK, "block_destroyed"), (PLACE_TICK, "block_placed")],
        "recorded_attack": attacks == [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
        "recorded_use": uses == [PLACE_TICK],
        "raw_recorder_schema_v3": all(
            tick["tracked_voxel"].get("state_semantics_version") == 3
            for tick in ticks),
        "event_payloads": event_payloads == [
            (BREAK_TICK, "block_destroyed", row["target_block_id"], "minecraft:air", 1),
            (PLACE_TICK, "block_placed", "minecraft:air", row["target_block_id"], 2),
        ],
        "single_target_destroy_voxel_delta": v0_to_v1_delta == expected_v0_to_v1_delta,
        "single_target_place_voxel_delta": v1_to_v2_delta == expected_v1_to_v2_delta,
        "post_event_lifecycle_versions": (
            break_row["tracked_voxel"].get("engine_transition_revision") == 1
            and break_row["tracked_voxel"].get("object_lifecycle_version") == 1
            and place_row["tracked_voxel"].get("engine_transition_revision") == 2
            and place_row["tracked_voxel"].get("object_lifecycle_version") == 2
        ),
        "break_receipt": (
            break_receipt.get("kind") == "attack"
            and break_receipt.get("pre_center_hit", {}).get("block_pos") == [8, -59, 16]
            and break_receipt.get("target_present_before") is True
            and break_receipt.get("selected_hotbar_slot") == 1
            and break_receipt.get("selected_item_id") == expected_break_tool(
                row["target_block_id"])
        ),
        "place_receipt": (
            place_receipt.get("kind") == "use"
            and place_receipt.get("pre_center_hit", {}).get("block_pos") == [8, -60, 16]
            and place_receipt.get("pre_center_hit", {}).get("face") == "up"
            and place_receipt.get("pre_center_hit", {}).get("block_id") == "minecraft:grass_block"
            and place_receipt.get("target_present_before") is False
            and place_receipt.get("selected_hotbar_slot") == 2
            and place_receipt.get("selected_item_id") == row["target_block_id"]
            and int(place_receipt.get("selected_item_count", 0)) >= 1
        ),
        "observed_slot_switch": (
            _tick_by_index(ticks, 227)["input_state"]["selected_hotbar_slot"] == 1
            and all(_tick_by_index(ticks, tick)["input_state"]["selected_hotbar_slot"] == 2
                    for tick in (228, 229, 230))
            and _tick_by_index(ticks, 231)["input_state"]["selected_hotbar_slot"] == 1
        ),
        "state_spine_final": spine == {
            "present": True, "inventory": 0, "lifecycle": 2,
            "events": [(BREAK_TICK, "block_destroyed"), (PLACE_TICK, "block_placed")],
        },
        "replay_20x_identical": len({
            json.dumps(replay_state_spine(ticks), sort_keys=True) for _ in range(20)
        }) == 1,
        **anchor_checks,
        **stable_state_checks,
        **turn_checks,
    }
    return {
        "episode": row["episode_id"],
        "pass": all(checks.values()),
        "checks": checks,
        "state_spine": spine,
        "anchor_files": sorted(path.name for path in anchors.values()),
        "scene_voxel_deltas": {
            "v0_to_v1": v0_to_v1_delta,
            "v1_to_v2": v1_to_v2_delta,
        },
    }


def make_contact(rows: list[dict]) -> None:
    selected_ticks = (24, 72, 160, 168, 208, 230, 240, 276)
    rendered = []
    for row in rows:
        session = ROOT / row["session"]
        rgb = load_jsonl(session / "rgb.jsonl")
        tiles = []
        for tick in selected_ticks:
            source = min(rgb, key=lambda item: abs(int(item["latest_tick_index"]) - tick))
            image = Image.open(session / source["path"]).convert("RGB").resize((192, 108))
            tile = Image.new("RGB", (192, 126), "white")
            tile.paste(image, (0, 18))
            ImageDraw.Draw(tile).text(
                (4, 3), f"t{source['latest_tick_index']}", fill="black")
            tiles.append(tile)
        rendered.append(Image.new("RGB", (192 * len(tiles), 18), "white"))
        ImageDraw.Draw(rendered[-1]).text((4, 3), row["episode_id"], fill="black")
        row_image = Image.new("RGB", (192 * len(tiles), 126), "white")
        for index, tile in enumerate(tiles):
            row_image.paste(tile, (192 * index, 0))
        rendered.append(row_image)
    canvas = Image.new("RGB", (192 * len(selected_ticks), sum(image.height for image in rendered)), "white")
    cursor = 0
    for image in rendered:
        canvas.paste(image, (0, cursor))
        cursor += image.height
    canvas.save(OUTPUT / "h11_engine_contact.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--pilot", action="store_true", help="capture only one episode")
    parser.add_argument("--validate-existing", action="store_true")
    parser.add_argument("--allow-test", action="store_true",
                        help="required to access the held-out test split")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise RuntimeError("H11 test is held out; pass --allow-test only for final evaluation")
    configure(args.split)
    plan = initialize()
    subprocess.run(
        [str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
        cwd=p4.core.MOD_DIR,
        check=True,
    )
    p4.PROTOCOL = PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = OUTPUT, PLAN_PATH, NAMESPACE, MAX_TICKS
    selected = plan["episodes"][:1] if args.pilot else plan["episodes"]
    reports = {}
    for row in selected:
        if not args.validate_existing:
            p9.run_episode(plan, row)
        elif not row.get("session"):
            raise RuntimeError("--validate-existing requires a captured H11 session")
        try:
            report = validate(row)
        except (KeyError, RuntimeError, ValueError) as error:
            row["status"] = "INVALID_CAPTURE"
            row["error"] = f"{type(error).__name__}: {error}"
            write_json(PLAN_PATH, plan)
            raise
        reports[row["episode_id"]] = report
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(json.dumps(report, indent=2))
    make_contact(selected)
    status = f"PASS_H11_{DATA_SPLIT.upper()}_{'PILOT' if args.pilot else 'CAPTURE'}"
    if not args.pilot:
        plan["status"] = status
        write_json(PLAN_PATH, plan)
    summary = {
        "protocol": PROTOCOL,
        "status": status,
        "data_split": DATA_SPLIT,
        "oasis_or_vae_called": False,
        "visual_coupler_training_performed": False,
        "reports": reports,
        "artifacts": {"contact": "h11_engine_contact.png", "plan": "plan.json"},
    }
    write_json(OUTPUT / ("pilot_report.json" if args.pilot else "report.json"), summary)
    print(json.dumps({"status": status, "episodes": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
