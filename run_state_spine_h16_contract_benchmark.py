#!/usr/bin/env python3
"""H16: preregistered real-Minecraft State Spine contract benchmark.

This benchmark intentionally evaluates only deterministic interaction semantics.
It launches the isolated Minecraft recorder, never OASIS/VAE/Coupler, and uses
three already-controlled grounded P4 geometries (dirt, oak log, stone).  The
48 planned trials are real engine captures plus a deterministic State Spine
event replay; they are not visual-model training data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_h16_contract_benchmark"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h16_contract_benchmark"
PROTOCOL = "state_spine_contract_h16_20260813"
MAX_TICKS = 280
BREAK_TICK = 160
PLACE_TICK = 170
TARGET = [8, -59, 16]
SUPPORT = [8, -60, 16]
SOURCE_SCENES = {
    "minecraft:dirt": "p4_t00_right",
    "minecraft:oak_log": "p4_t01_right",
    "minecraft:stone": "p4_t02_right",
}

# Counts are fixed before capture.  There are 16 trials per material, 48 total.
SCENARIO_SPECS = (
    ("valid_break_place", "correct_tool_break_place", 6),
    ("center_ray_miss", "attack_miss_no_place", 3),
    ("wrong_tool", "wrong_tool_attack_no_place", 3),
    ("no_attack", "no_attack", 2),
    ("invalid_placement", "correct_tool_break_invalid_place", 1),
    ("no_inventory_placement", "no_inventory_place", 1),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def expected_tool(block_id: str, *, wrong: bool = False) -> str:
    correct = {
        "minecraft:dirt": "minecraft:diamond_shovel",
        "minecraft:oak_log": "minecraft:diamond_axe",
        "minecraft:stone": "minecraft:diamond_pickaxe",
    }
    wrong_map = {
        "minecraft:dirt": "minecraft:diamond_pickaxe",
        "minecraft:oak_log": "minecraft:diamond_pickaxe",
        "minecraft:stone": "minecraft:diamond_shovel",
    }
    return (wrong_map if wrong else correct)[block_id]


def source_rows() -> dict[str, dict[str, Any]]:
    source = json.loads((ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    by_id = {str(row["episode_id"]): row for row in source["episodes"]}
    selected: dict[str, dict[str, Any]] = {}
    for material, episode_id in SOURCE_SCENES.items():
        row = dict(by_id[episode_id])
        if row.get("split") != "train" or row.get("status") != "PASS":
            raise RuntimeError(f"H16 source is not a passing Train row: {episode_id}")
        if row.get("target_block_id") != material:
            raise RuntimeError(f"H16 material/source mismatch: {episode_id}")
        selected[material] = row
    return selected


def expected_episodes() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for material, source in source_rows().items():
        for family, scenario, count in SCENARIO_SPECS:
            for replicate in range(count):
                row = dict(source)
                for key in (
                    "status", "started_at_utc", "completed_at_utc", "gradle_exit_code",
                    "session", "error", "source",
                ):
                    row.pop(key, None)
                row.update({
                    "episode_id": f"h16_{row['scene_id']}_{family}_{replicate + 1:02d}",
                    "scenario": scenario,
                    "scenario_family": family,
                    "replicate": replicate,
                    "scenario_variant": replicate % 4,
                    "ground_target": True,
                    "capture_scene_voxels": True,
                    "scene_voxel_radius_xz": 16,
                    "scene_voxel_half_height": 8,
                    "scene_voxel_warmup_ticks": 6,
                    "scene_voxel_anchor_ticks": [24, 72, 168, 208, 240, 276],
                    "status": "PENDING",
                })
                geometry_identity = {
                    key: row[key] for key in (
                        "scene_id", "trajectory_direction", "layout_class", "layout_variant",
                        "target_block_id", "target_eye_distance", "target_lateral_offset_m",
                        "scene_seed",
                    )
                }
                row["scene_geometry_sha256"] = hashlib.sha256(
                    json.dumps(geometry_identity, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                trial_identity = {
                    "protocol": PROTOCOL,
                    "episode_id": row["episode_id"],
                    "scenario": scenario,
                    "scenario_family": family,
                    "replicate": replicate,
                    "geometry": geometry_identity,
                    "target": TARGET,
                    "support": SUPPORT,
                    "break_tick": BREAK_TICK,
                    "place_tick": PLACE_TICK,
                }
                row["blueprint_sha256"] = hashlib.sha256(
                    json.dumps(trial_identity, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                row["scene_contract_sha256"] = hashlib.sha256(
                    json.dumps({"trial": trial_identity, "grounded": True},
                               sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                row["h16_contract_sha256"] = hashlib.sha256(
                    json.dumps({"trial": trial_identity,
                                "scene_contract_sha256": row["scene_contract_sha256"]},
                               sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                result.append(row)
    if len(result) != 48:
        raise RuntimeError(f"H16 trial count changed: {len(result)}")
    return result


def identity(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in (
        "episode_id", "scene_id", "target_block_id", "scenario", "scenario_family",
        "replicate", "scenario_variant", "scene_geometry_sha256", "blueprint_sha256",
        "scene_contract_sha256", "h16_contract_sha256",
    )}


def initialize() -> dict[str, Any]:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan: dict[str, Any] = {
            "protocol": PROTOCOL,
            "revision": 1,
            "status": "IN_PROGRESS",
            "created_at_utc": now(),
            "scope": (
                "Pre-registered 48-trial real-Minecraft State Spine contract benchmark. "
                "No OASIS, VAE, Visual Coupler, visual score, training, Dev selection, or Test access."
            ),
            "state_spine_inventory_boundary": (
                "Creative-mode inventory only actuates physical valid placement. "
                "The benchmark ledger is reconstructed from accepted State Spine events."
            ),
            "capture": {
                "max_ticks": MAX_TICKS,
                "warmup_ticks": 80,
                "rgb_interval_ticks": 2,
                "resolution": [640, 360],
                "break_tick": BREAK_TICK,
                "place_tick": PLACE_TICK,
                "paused_ticks_fail_closed": True,
                "voxel_anchor_ticks": [24, 72, 168, 208, 240, 276],
            },
            "preregistered_counts": {family: count * 3 for family, _, count in SCENARIO_SPECS},
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    if plan.get("protocol") != PROTOCOL or [identity(row) for row in plan["episodes"]] != [
            identity(row) for row in expected]:
        raise RuntimeError("H16 plan identity changed; create a new revision instead of rewriting trials")
    return plan


def tick_at(ticks: list[dict[str, Any]], index: int) -> dict[str, Any]:
    matches = [row for row in ticks if int(row["index"]) == index]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one tick {index}, found {len(matches)}")
    return matches[0]


def state_spine_replay(ticks: list[dict[str, Any]], *, initially_present: bool) -> dict[str, Any]:
    present, inventory, lifecycle = initially_present, 0, 0
    events: list[tuple[int, str]] = []
    trace: list[dict[str, Any]] = []
    for row in ticks:
        index = int(row["index"])
        for event in row["tracked_voxel"].get("events", []):
            kind = str(event["type"])
            if kind == "block_destroyed":
                if not present:
                    raise RuntimeError("State Spine rejects destroy of absent target")
                present, inventory, lifecycle = False, inventory + 1, lifecycle + 1
                events.append((index, kind))
            elif kind == "block_placed":
                if present or inventory <= 0:
                    raise RuntimeError("State Spine rejects placement without absent target/inventory")
                present, inventory, lifecycle = True, inventory - 1, lifecycle + 1
                events.append((index, kind))
            elif kind == "block_replaced":
                raise RuntimeError("H16 accepts only destroy/place target events")
        trace.append({"tick": index, "present": present,
                      "inventory": inventory, "lifecycle": lifecycle})
    return {"present": present, "inventory": inventory, "lifecycle": lifecycle,
            "events": events, "trace": trace}


def expected_outcome(row: dict[str, Any]) -> dict[str, Any]:
    family = str(row["scenario_family"])
    outcomes = {
        "valid_break_place": {
            "events": [(BREAK_TICK, "block_destroyed"), (PLACE_TICK, "block_placed")],
            "attacks": [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
            "uses": [PLACE_TICK], "initially_present": True,
            "final": {"present": True, "inventory": 0, "lifecycle": 2},
            "break_receipt": "attack", "place_receipt": "use",
        },
        "center_ray_miss": {
            "events": [], "attacks": [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
            "uses": [], "initially_present": True,
            "final": {"present": True, "inventory": 0, "lifecycle": 0},
            "break_receipt": "attack_rejected_miss", "place_receipt": None,
        },
        "wrong_tool": {
            "events": [], "attacks": [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
            "uses": [], "initially_present": True,
            "final": {"present": True, "inventory": 0, "lifecycle": 0},
            "break_receipt": "attack", "place_receipt": None,
        },
        "no_attack": {
            "events": [], "attacks": [], "uses": [], "initially_present": True,
            "final": {"present": True, "inventory": 0, "lifecycle": 0},
            "break_receipt": None, "place_receipt": None,
        },
        "invalid_placement": {
            "events": [(BREAK_TICK, "block_destroyed")],
            "attacks": [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
            "uses": [PLACE_TICK], "initially_present": True,
            "final": {"present": False, "inventory": 1, "lifecycle": 1},
            "break_receipt": "attack", "place_receipt": "use_rejected_invalid_support",
        },
        "no_inventory_placement": {
            "events": [], "attacks": [], "uses": [PLACE_TICK], "initially_present": False,
            "final": {"present": False, "inventory": 0, "lifecycle": 0},
            "break_receipt": None, "place_receipt": "use_rejected_no_inventory",
        },
    }
    return outcomes[family]


def target_hit(tick: dict[str, Any]) -> bool:
    hit = tick.get("center_hit", {})
    return hit.get("type") == "block" and hit.get("block_pos") == TARGET


def validate(row: dict[str, Any]) -> dict[str, Any]:
    expected = expected_outcome(row)
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = load_jsonl(session / "ticks.jsonl")
    rgb = load_jsonl(session / "rgb.jsonl")
    events = [(int(tick["index"]), str(event["type"])) for tick in ticks
              for event in tick["tracked_voxel"].get("events", [])]
    attacks = [int(tick["index"]) for tick in ticks if tick["input_state"].get("attack")]
    uses = [int(tick["index"]) for tick in ticks if tick["input_state"].get("use")]
    break_row, place_row = tick_at(ticks, BREAK_TICK), tick_at(ticks, PLACE_TICK)
    break_receipt = break_row.get("interaction_receipt")
    place_receipt = place_row.get("interaction_receipt")
    spine = state_spine_replay(ticks, initially_present=bool(expected["initially_present"]))
    replay_hashes = {
        hashlib.sha256(json.dumps(state_spine_replay(
            ticks, initially_present=bool(expected["initially_present"])), sort_keys=True).encode()
        ).hexdigest() for _ in range(20)
    }
    family = str(row["scenario_family"])
    correct_tool = expected_tool(str(row["target_block_id"]))
    checks: dict[str, bool] = {
        "manifest_complete": manifest.get("complete") is True,
        "protocol": manifest.get("controlled_protocol") == PROTOCOL,
        "scene": manifest.get("controlled_scene_id") == row["scene_id"],
        "ticks_exact": len(ticks) == MAX_TICKS,
        "rgb_integrity": len(rgb) >= 138 and manifest.get("rgb_drop_records") == 0,
        "no_paused_ticks": all(not bool(tick.get("paused", False)) for tick in ticks),
        "raw_recorder_schema_v3": all(
            tick["tracked_voxel"].get("state_semantics_version") == 3 for tick in ticks),
        "engine_events": events == expected["events"],
        "attack_pattern": attacks == expected["attacks"],
        "use_pattern": uses == expected["uses"],
        "state_spine_final": all(spine[key] == value for key, value in expected["final"].items()),
        "state_spine_event_trace": spine["events"] == expected["events"],
        "engine_spine_final_presence": bool(ticks[-1]["tracked_voxel"].get("present")) == spine["present"],
        "replay_20x_identical": len(replay_hashes) == 1,
        "no_unexpected_replace_event": all(kind != "block_replaced" for _, kind in events),
    }
    if expected["break_receipt"] is None:
        checks["no_break_receipt"] = break_receipt is None
    else:
        checks["break_receipt_kind"] = (
            isinstance(break_receipt, dict) and break_receipt.get("kind") == expected["break_receipt"])
    if expected["place_receipt"] is None:
        checks["no_place_receipt"] = place_receipt is None
    else:
        checks["place_receipt_kind"] = (
            isinstance(place_receipt, dict) and place_receipt.get("kind") == expected["place_receipt"])
    if family in {"valid_break_place", "wrong_tool", "invalid_placement"}:
        checks["pre_break_center_ray_target"] = target_hit(tick_at(ticks, BREAK_TICK - 1))
    if family == "center_ray_miss":
        checks["pre_break_center_ray_miss"] = not target_hit(tick_at(ticks, BREAK_TICK - 1))
        checks["miss_reason"] = isinstance(break_receipt, dict) and break_receipt.get("rejection_reason") == "center_ray_miss"
    if family == "wrong_tool":
        checks["wrong_tool_receipt"] = isinstance(break_receipt, dict) and (
            break_receipt.get("selected_item_id") == expected_tool(str(row["target_block_id"]), wrong=True)
            and break_receipt.get("selected_item_id") != correct_tool
            and break_receipt.get("selected_hotbar_slot") == 1)
    if family in {"valid_break_place", "invalid_placement"}:
        checks["correct_tool_receipt"] = isinstance(break_receipt, dict) and (
            break_receipt.get("selected_item_id") == correct_tool
            and break_receipt.get("selected_hotbar_slot") == 1)
    if family == "valid_break_place":
        checks["valid_place_receipt"] = isinstance(place_receipt, dict) and (
            place_receipt.get("pre_center_hit", {}).get("block_pos") == SUPPORT
            and place_receipt.get("pre_center_hit", {}).get("face") == "up"
            and place_receipt.get("pre_center_hit", {}).get("block_id") == "minecraft:grass_block"
            and place_receipt.get("selected_hotbar_slot") == 2
            and place_receipt.get("selected_item_id") == row["target_block_id"]
            and int(place_receipt.get("selected_item_count", 0)) >= 1)
    if family == "invalid_placement":
        checks["invalid_place_reason"] = isinstance(place_receipt, dict) and (
            place_receipt.get("rejection_reason") == "center_ray_not_grass_top_face")
    if family == "no_inventory_placement":
        checks["no_inventory_receipt"] = isinstance(place_receipt, dict) and (
            place_receipt.get("rejection_reason") == "inventory_empty"
            and place_receipt.get("selected_hotbar_slot") == 2
            and int(place_receipt.get("selected_item_count", -1)) == 0)
        checks["initial_target_absent"] = not bool(tick_at(ticks, 24)["tracked_voxel"].get("present"))
    return {
        "episode": row["episode_id"], "family": family, "pass": all(checks.values()),
        "checks": checks, "events": events, "attacks": attacks, "uses": uses,
        "state_spine": {key: value for key, value in spine.items() if key != "trace"},
        "replay_sha256": next(iter(replay_hashes)),
    }


def make_contact(rows: list[dict[str, Any]]) -> None:
    chosen: dict[str, dict[str, Any]] = {}
    for row in rows:
        chosen.setdefault(str(row["scenario_family"]), row)
    tiles: list[Image.Image] = []
    for family, _, _ in SCENARIO_SPECS:
        row = chosen.get(family)
        if row is None or not row.get("session"):
            continue
        session = ROOT / row["session"]
        rgb = load_jsonl(session / "rgb.jsonl")
        strip = Image.new("RGB", (192 * 4, 132), "white")
        ImageDraw.Draw(strip).text((4, 4), family, fill="black")
        for column, requested_tick in enumerate((24, 159, 170, 276)):
            source = min(rgb, key=lambda item: abs(int(item["latest_tick_index"]) - requested_tick))
            image = Image.open(session / source["path"]).convert("RGB").resize((192, 108))
            strip.paste(image, (192 * column, 24))
            ImageDraw.Draw(strip).text((192 * column + 4, 112),
                                      f"t{source['latest_tick_index']}", fill="black")
        tiles.append(strip)
    if tiles:
        canvas = Image.new("RGB", (192 * 4, sum(tile.height for tile in tiles)), "white")
        cursor = 0
        for tile in tiles:
            canvas.paste(tile, (0, cursor)); cursor += tile.height
        canvas.save(OUTPUT / "h16_contract_contact.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="run one trial from each of six families")
    parser.add_argument("--run-all", action="store_true", help="run the remaining preregistered trials")
    parser.add_argument("--validate-existing", action="store_true", help="validate only; never launch Minecraft")
    args = parser.parse_args()
    if sum((args.pilot, args.run_all, args.validate_existing)) > 1:
        raise SystemExit("choose at most one execution mode")
    plan = initialize()
    subprocess.run([str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
                   cwd=p4.core.MOD_DIR, check=True)
    p4.PROTOCOL = PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = OUTPUT, PLAN_PATH, NAMESPACE, MAX_TICKS
    if args.pilot:
        # One representative, real-engine capture per scenario family.  The
        # complete material-stratified set is launched only after this gate.
        selected = [row for row in plan["episodes"]
                    if int(row["replicate"]) == 0 and row["scene_id"] == "p4_t00"]
    else:
        selected = list(plan["episodes"])
    reports: dict[str, dict[str, Any]] = {}
    for row in selected:
        if not args.validate_existing:
            p9.run_episode(plan, row)
        elif not row.get("session"):
            raise RuntimeError("--validate-existing requires every selected row to be captured")
        report = validate(row)
        reports[row["episode_id"]] = report
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(json.dumps(report, indent=2))
    all_reports = [validate(row) for row in plan["episodes"] if row.get("status") == "PASS"]
    per_family = Counter(report["family"] for report in all_reports)
    complete = len(all_reports) == 48 and all(report["pass"] for report in all_reports)
    if args.run_all and not complete:
        raise RuntimeError("H16 run-all completed without all 48 passing trials")
    if complete:
        plan["status"] = "PASS_H16_STATE_SPINE_CONTRACT_48_TRIALS"
        write_json(PLAN_PATH, plan)
    make_contact([row for row in plan["episodes"] if row.get("status") == "PASS"])
    summary = {
        "protocol": PROTOCOL,
        "status": plan["status"] if complete else ("PASS_H16_PILOT" if args.pilot else "IN_PROGRESS"),
        "trial_count_passed": len(all_reports),
        "preregistered_trial_count": 48,
        "family_counts_passed": dict(per_family),
        "oasis_or_vae_called": False,
        "visual_coupler_training_performed": False,
        "test_accessed": False,
        "reports": reports,
        "artifacts": {"contact": "h16_contract_contact.png", "plan": "plan.json"},
    }
    write_json(OUTPUT / ("pilot_report.json" if args.pilot else "report.json"), summary)
    print(json.dumps({"status": summary["status"], "passed": len(all_reports),
                      "by_family": dict(per_family)}, indent=2))


if __name__ == "__main__":
    main()
