#!/usr/bin/env python3
"""H9-A: real-engine State Spine break/place semantics pilot.

This Dev-only script deliberately does not run OASIS or train a Visual
Coupler.  It establishes the smallest auditable data contract needed before
collecting placement examples: the same target cell is broken, optionally
restored by a normal centre-ray Minecraft placement, then revisited.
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
OUTPUT = ROOT / "outputs/state_spine_h9a_placement_pilot"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h9a_placement_pilot"
PROTOCOL = "state_spine_placement_h9_20260809"
MAX_TICKS = 280
SCENE_ID = "p4_d00"
TARGET = [8, -59, 16]
PLACEMENT_ANCHOR = {
    "block_pos": [8, -60, 16], "face": "up",
    "purpose": "real Minecraft support for re-placement at TARGET",
}
GROUND_MODE = False
GROUND_PROTOCOL = "state_spine_ground_placement_h10_20260809"


def configure_ground_capture() -> None:
    """Switch this otherwise identical lifecycle pilot to H10 ground data.

    This is intentionally opt-in and changes the protocol, namespace, plan
    location and scene contract.  It can therefore never overwrite or silently
    join the historical H9 suspended-target captures.
    """
    global OUTPUT, PLAN_PATH, NAMESPACE, PROTOCOL, PLACEMENT_ANCHOR, GROUND_MODE
    OUTPUT = ROOT / "outputs/state_spine_h10_ground_placement_pilot"
    PLAN_PATH = OUTPUT / "plan.json"
    NAMESPACE = "state_spine_h10_ground_placement_pilot"
    PROTOCOL = GROUND_PROTOCOL
    PLACEMENT_ANCHOR = {
        "block_pos": [TARGET[0], TARGET[1] - 1, TARGET[2]],
        "block_id": "minecraft:grass_block",
        "face": "up",
        "purpose": "real Minecraft ground surface for target placement",
    }
    GROUND_MODE = True
SCENARIOS = (
    "correct_tool_break_place",
    "correct_tool_break_no_place",
    "correct_tool_break_no_inventory",
    "wrong_tool_attack_no_place",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source() -> dict:
    plan = json.loads((ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    row = next(item for item in plan["episodes"] if item["episode_id"] == f"{SCENE_ID}_right")
    if row["split"] != "dev" or row["status"] != "PASS":
        raise RuntimeError("H9-A requires the existing P4 Dev source scene")
    return row


def expected_episodes() -> list[dict]:
    base = source()
    # Source geometry is immutable, but capture receipts describe the old P4
    # episode and must never be copied into a new H9 experiment plan.
    for key in ("status", "started_at_utc", "completed_at_utc", "gradle_exit_code", "session", "error"):
        base.pop(key, None)
    rows = []
    for scenario in SCENARIOS:
        row = dict(base)
        row.update({
            "episode_id": f"{'h10g' if GROUND_MODE else 'h9a'}_{SCENE_ID}_right_{scenario}",
            "scenario": scenario,
            "status": "PENDING",
            "capture_scene_voxels": True,
            "scene_voxel_radius_xz": 8,
            "scene_voxel_half_height": 4,
        })
        if GROUND_MODE:
            row["ground_target"] = True
        blueprint = {
            "source_p4_blueprint_sha256": row["blueprint_sha256"],
            "protocol": PROTOCOL,
            "placement_anchor": PLACEMENT_ANCHOR,
        }
        row["blueprint_sha256"] = hashlib.sha256(
            json.dumps(blueprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        identity = {key: row[key] for key in (
            "episode_id", "scene_id", "scenario", "trajectory_direction",
            "layout_class", "layout_variant", "target_block_id",
            "target_eye_distance", "target_lateral_offset_m", "scene_seed",
            "blueprint_sha256", "scene_contract_sha256")}
        row["scene_contract_sha256"] = hashlib.sha256(
            json.dumps({"identity": identity, "placement_anchor": PLACEMENT_ANCHOR},
                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        row["h9a_contract_sha256"] = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        rows.append(row)
    return rows


def initialize() -> dict:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": PROTOCOL,
            "revision": 2,
            "status": "IN_PROGRESS",
            "created_at_utc": now(),
            "scope": (
                ("Dev-only ground-target State Spine/data capture pilot. " if GROUND_MODE
                 else "Dev-only State Spine/data capture pilot. ") + "No OASIS inference, "
                "Visual Coupler training, test data, or model selection."),
            "actuator_boundary": (
                "Minecraft creative-mode stacks execute the physical placement only; "
                "State Spine inventory is replayed from authoritative events and "
                "starts at zero."),
            "placement_anchor": PLACEMENT_ANCHOR,
            "ground_target": GROUND_MODE,
            "capture": {
                "max_ticks": MAX_TICKS,
                "warmup_ticks": 80,
                "rgb_interval_ticks": 2,
                "resolution": [640, 360],
                "phases": {
                    "a0_intact": [0, 40], "b1_away": [40, 100],
                    "a1_intact_return": [100, 140], "break": [160, 163],
                    "place": [168, 171], "b2_away": [180, 240],
                    "a2_final_return": [240, 280],
                },
            },
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    keys = (
        "episode_id", "scene_id", "scenario", "trajectory_direction",
        "layout_class", "layout_variant", "target_block_id",
        "target_eye_distance", "target_lateral_offset_m", "scene_seed",
        "blueprint_sha256", "scene_contract_sha256", "h9a_contract_sha256")
    actual_identity = [
        {key: row[key] for key in keys} for row in plan["episodes"]]
    expected_identity = [
        {key: row[key] for key in keys} for row in expected]
    if plan.get("protocol") != PROTOCOL:
        raise RuntimeError("H9-A plan protocol changed")
    if actual_identity != expected_identity:
        # Revision 1 proved that P4's suspended target has no legal placement
        # support. Preserve the failed session path but restart the planned
        # pilot with the explicitly declared H9-only support anchor.
        if plan.get("revision", 1) != 1:
            raise RuntimeError("H9-A plan identity changed")
        plan["superseded_attempts"] = [{
            "revision": 1,
            "reason": "TARGET.below was air; centre-ray placement was correctly rejected",
            "episodes": [{key: row.get(key) for key in (
                "episode_id", "status", "session", "error", "started_at_utc", "completed_at_utc")}
                         for row in plan["episodes"]],
        }]
        plan["revision"] = 2
        plan["placement_anchor"] = PLACEMENT_ANCHOR
        plan["episodes"] = expected
        write_json(PLAN_PATH, plan)
        return plan
    if [
            {key: row[key] for key in keys} for row in plan["episodes"]] != [
            {key: row[key] for key in keys} for row in expected]:
        raise RuntimeError("unreachable H9-A identity check")
    for row in plan["episodes"]:
        if row.get("status") == "PENDING":
            for key in ("started_at_utc", "completed_at_utc", "gradle_exit_code", "session", "error"):
                row.pop(key, None)
    write_json(PLAN_PATH, plan)
    return plan


def replay_state_spine(ticks: list[dict]) -> dict:
    """A deterministic logical reducer; it never reads RGB or engine inventory."""
    present, inventory, version = True, 0, 0
    events: list[tuple[int, str]] = []
    trace = []
    for tick in ticks:
        index = int(tick["index"])
        for event in tick["tracked_voxel"]["events"]:
            kind = event["type"]
            if kind == "block_destroyed" and present:
                present, inventory, version = False, inventory + 1, version + 1
                events.append((index, kind))
            elif kind == "block_placed" and not present:
                if inventory <= 0:
                    raise RuntimeError("placement event violates State Spine inventory precondition")
                present, inventory, version = True, inventory - 1, version + 1
                events.append((index, kind))
            elif kind == "block_replaced":
                raise RuntimeError("H9-A permits only destroy/place transitions")
        trace.append({"tick": index, "present": present, "inventory": inventory, "version": version})
    return {
        "present": present, "inventory": inventory, "version": version,
        "events": events, "trace": trace,
    }


def validate(row: dict) -> dict:
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = load_jsonl(session / "ticks.jsonl")
    rgb = load_jsonl(session / "rgb.jsonl")
    events = [(int(tick["index"]), event["type"]) for tick in ticks
              for event in tick["tracked_voxel"]["events"]]
    attacks = [int(tick["index"]) for tick in ticks if tick["input_state"]["attack"]]
    uses = [int(tick["index"]) for tick in ticks if tick["input_state"]["use"]]
    spine = replay_state_spine(ticks)
    expected = {
        "correct_tool_break_place": {
            "events": [(160, "block_destroyed"), (170, "block_placed")],
            "attacks": [160, 161, 162], "uses": [170], "present": True,
            "inventory": 0, "version": 2},
        "correct_tool_break_no_place": {
            "events": [(160, "block_destroyed")], "attacks": [160, 161, 162],
            "uses": [], "present": False, "inventory": 1, "version": 1},
        "correct_tool_break_no_inventory": {
            "events": [(160, "block_destroyed")], "attacks": [160, 161, 162],
            "uses": [170], "present": False, "inventory": 1, "version": 1},
        "wrong_tool_attack_no_place": {
            "events": [], "attacks": [160, 161, 162], "uses": [],
            "present": True, "inventory": 0, "version": 0},
    }[row["scenario"]]
    support_row = next((tick for tick in ticks if int(tick["index"]) == 169), None)
    pre_break_row = next((tick for tick in ticks if int(tick["index"]) == 159), None)
    pre_break_target_ok = pre_break_row is not None and (
        pre_break_row["center_hit"].get("type") == "block"
        and pre_break_row["center_hit"].get("block_pos") == TARGET
        and pre_break_row["center_hit"].get("block_id") == row["target_block_id"])
    support_ok = support_row is not None and (
        support_row["center_hit"].get("type") == "block"
        and support_row["center_hit"].get("block_pos") == [TARGET[0], TARGET[1] - 1, TARGET[2]]
        and support_row["center_hit"].get("face") == "up"
        and (not GROUND_MODE or support_row["center_hit"].get("block_id") == "minecraft:grass_block"))
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_v2_or_newer": manifest.get("schema_version", 0) >= 2,
        "ticks_280": len(ticks) == MAX_TICKS,
        "rgb_sufficient": len(rgb) >= 138,
        "protocol": manifest.get("controlled_protocol") == PROTOCOL,
        "engine_events": events == expected["events"],
        "recorded_attacks": attacks == expected["attacks"],
        "recorded_uses": uses == expected["uses"],
        "pre_break_target_center_ray": pre_break_target_ok,
        "spine_state": all(spine[key] == expected[key] for key in ("present", "inventory", "version")),
        "engine_spine_final_presence": bool(ticks[-1]["tracked_voxel"]["present"]) == spine["present"],
        "placement_support_center_ray": support_ok if row["scenario"] in (
            "correct_tool_break_place", "correct_tool_break_no_inventory") else True,
        "replay_20x_identical": len({json.dumps(replay_state_spine(ticks), sort_keys=True) for _ in range(20)}) == 1,
    }
    return {"episode": row["episode_id"], "pass": all(checks.values()), "checks": checks,
            "engine_events": events, "attacks": attacks, "uses": uses,
            "spine": {key: value for key, value in spine.items() if key != "trace"}}


def make_contact(rows: list[dict]) -> None:
    """Small visual audit aid; it is not an OASIS evaluation artifact."""
    targets = (0, 138, 160, 169, 170, 278)
    rendered = []
    for row in rows:
        session = ROOT / row["session"]
        rgb = load_jsonl(session / "rgb.jsonl")
        tiles = []
        for tick in targets:
            source = min(rgb, key=lambda item: abs(int(item["latest_tick_index"]) - tick))
            image = Image.open(session / source["path"]).convert("RGB").resize((192, 108))
            tile = Image.new("RGB", (192, 128), "white")
            tile.paste(image, (0, 20))
            ImageDraw.Draw(tile).text((4, 4), f"tick {source['latest_tick_index']}", fill="black")
            tiles.append(tile)
        label = Image.new("RGB", (192 * len(tiles), 20), "white")
        ImageDraw.Draw(label).text((4, 3), row["scenario"], fill="black")
        row_image = Image.new("RGB", (192 * len(tiles), 128), "white")
        for index, tile in enumerate(tiles):
            row_image.paste(tile, (192 * index, 0))
        rendered.extend([label, row_image])
    canvas = Image.new("RGB", (192 * len(targets), sum(item.height for item in rendered)), "white")
    cursor = 0
    for item in rendered:
        canvas.paste(item, (0, cursor))
        cursor += item.height
    canvas.save(OUTPUT / ("h10g_engine_contact.png" if GROUND_MODE else "h9a_engine_contact.png"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="capture valid break/place only")
    parser.add_argument("--validate-existing", action="store_true")
    parser.add_argument("--ground", action="store_true", help="use isolated H10 grass-ground target protocol")
    args = parser.parse_args()
    if args.ground:
        configure_ground_capture()
    plan = initialize()
    subprocess.run([str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
                   cwd=p4.core.MOD_DIR, check=True)
    # Reuse only P9's isolated launcher/reset helper.  H9/H10 semantics and
    # validation remain in this narrow collector; no model is invoked.
    p4.PROTOCOL = PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = OUTPUT, PLAN_PATH, NAMESPACE, MAX_TICKS
    selected = plan["episodes"][:1] if args.pilot else plan["episodes"]
    reports = {}
    for row in selected:
        if not args.validate_existing:
            p9.run_episode(plan, row)
        elif not row.get("session"):
            raise RuntimeError("--validate-existing requires a captured session")
        report = validate(row)
        reports[row["episode_id"]] = report
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(json.dumps(report, indent=2))
    stage = "H10_GROUND" if GROUND_MODE else "H9A"
    status = f"PASS_{stage}_{'PILOT' if args.pilot else 'CAPTURE'}"
    contact_rows = selected if args.pilot else plan["episodes"]
    make_contact(contact_rows)
    plan["status"] = status
    write_json(PLAN_PATH, plan)
    final = {"protocol": PROTOCOL, "status": status, "development_only": True,
             "oasis_run": False, "visual_coupler_training": False, "reports": reports,
             "artifacts": {"contact": "h10g_engine_contact.png" if GROUND_MODE else "h9a_engine_contact.png"}}
    write_json(OUTPUT / ("pilot_report.json" if args.pilot else "report.json"), final)
    print(json.dumps({"status": status, "episodes": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
