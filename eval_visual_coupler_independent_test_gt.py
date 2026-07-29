"""Score frozen-system rollouts against scoring-only Minecraft Test GT.

The generation runs must already exist.  This evaluator never imports the
OASIS engine, never encodes Test-GT RGB, and never constructs an inference
reference from it.  It only decodes completed world videos and compares them
with independently re-rendered counterfactual Minecraft frame pairs selected
by camera pose.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_io import read_video


ROOT = Path(__file__).resolve().parent
TEST_PLAN = ROOT / "outputs/minecraft_independent_test_gt_v1/plan.json"
DEFAULT_OUTPUT = ROOT / "outputs/visual_coupler_independent_test_gt_v1"
DIFFERENCE_THRESHOLD = 16
MINIMUM_MASK_PIXELS = 50
MAXIMUM_POSE_ERROR_DEG = 5.0


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def wrapped_delta(value: float, origin: float) -> float:
    return (value - origin + 180.0) % 360.0 - 180.0


def load_test_pairs(test_plan: Path, group_id: str) -> tuple[list[dict], dict]:
    plan = json.loads(test_plan.read_text(encoding="utf-8"))
    if plan.get("status") != "PASS":
        raise RuntimeError("independent Test-GT collection is not PASS")
    contract = plan.get("independence_contract", {})
    if not contract.get("collected_after_model_and_reference_selection"):
        raise RuntimeError("Test-GT independence contract is missing")
    group = next(row for row in plan["groups"] if row["group_id"] == group_id)
    if group["status"] != "PASS" or group["role"] not in {
            "independent_test_gt", "dense_confirmatory_test_gt"}:
        raise RuntimeError(f"Test-GT group is not usable: {group_id}")
    group_report = json.loads((ROOT / group["report"]).read_text(encoding="utf-8"))
    if group_report["status"] != "PASS":
        raise RuntimeError(f"Test-GT group report failed: {group_id}")

    sessions = {
        name: ROOT / path for name, path in group_report["source_sessions"].items()
        if name in {"break_revisit", "no_attack_revisit"}
    }
    payload = {}
    for scenario, session in sessions.items():
        payload[scenario] = {
            "session": session,
            "ticks": jsonl(session / "ticks.jsonl"),
            "frames": jsonl(session / "frames.jsonl"),
            "rgb": jsonl(session / "rgb.jsonl"),
        }
    broken, intact = payload["break_revisit"], payload["no_attack_revisit"]
    if len(broken["rgb"]) != len(intact["rgb"]):
        raise RuntimeError("counterfactual Test-GT RGB lengths differ")

    first_row = intact["rgb"][0]
    first_camera = intact["frames"][first_row["source_frame_index"]]["camera"]
    origin_yaw = float(first_camera["yaw_deg"])
    origin_pitch = float(first_camera["pitch_deg"])
    turn_start = 82 + 2 * int(group["camera_variant"])
    pairs = []
    for break_row, intact_row in zip(broken["rgb"], intact["rgb"]):
        if break_row["latest_tick_index"] != intact_row["latest_tick_index"]:
            raise RuntimeError("counterfactual RGB tick schedules differ")
        tick_index = int(break_row["latest_tick_index"])
        if tick_index < turn_start:
            # This removes destruction-particle transients and still retains
            # the complete turn-away/return camera path.
            continue
        break_tick = broken["ticks"][tick_index]
        if break_tick["tracked_voxel"]["block_id"] != "minecraft:air":
            continue
        break_camera = broken["frames"][break_row["source_frame_index"]]["camera"]
        intact_camera = intact["frames"][intact_row["source_frame_index"]]["camera"]
        if break_camera != intact_camera:
            raise RuntimeError("counterfactual camera poses differ")
        pairs.append({
            "tick": tick_index,
            "relative_yaw_deg": wrapped_delta(
                float(break_camera["yaw_deg"]), origin_yaw),
            "relative_pitch_deg": float(break_camera["pitch_deg"]) - origin_pitch,
            "intact_path": intact["session"] / intact_row["path"],
            "destroyed_path": broken["session"] / break_row["path"],
        })
    if not pairs:
        raise RuntimeError("no clean counterfactual Test-GT pairs")
    return pairs, {
        "group_id": group_id,
        "camera_variant": group["camera_variant"],
        "revisit_yaw_offset_deg": group["revisit_yaw_offset_deg"],
        "revisit_pitch_offset_deg": group["revisit_pitch_offset_deg"],
        "candidate_pairs": len(pairs),
        "group_report": str((ROOT / group["report"]).relative_to(ROOT)),
        "independence_contract": contract,
    }


def generated_relative_pose(
        stage: str, turn_frames: int, turn_yaw_total_deg: float,
        intact_revisit_yaw_deg: float, destroyed_revisit_yaw_deg: float,
        turn_pitch_total_deg: float, intact_revisit_pitch_deg: float,
        destroyed_revisit_pitch_deg: float) -> tuple[float, float]:
    for prefix in ("turn_intact_", "turn_destroyed_"):
        if stage.startswith(prefix):
            index = int(stage.removeprefix(prefix))
            fraction = index / turn_frames
            return (fraction * turn_yaw_total_deg,
                    fraction * turn_pitch_total_deg)
    if stage.startswith("return_intact_"):
        index = int(stage.removeprefix("return_intact_"))
        fraction = index / turn_frames
        return (
            turn_yaw_total_deg + fraction * (
                intact_revisit_yaw_deg - turn_yaw_total_deg),
            turn_pitch_total_deg + fraction * (
                intact_revisit_pitch_deg - turn_pitch_total_deg),
        )
    if stage.startswith("return_destroyed_"):
        index = int(stage.removeprefix("return_destroyed_"))
        fraction = index / turn_frames
        return (
            turn_yaw_total_deg + fraction * (
                destroyed_revisit_yaw_deg - turn_yaw_total_deg),
            turn_pitch_total_deg + fraction * (
                destroyed_revisit_pitch_deg - turn_pitch_total_deg),
        )
    if stage in {"intact_revisit", "attack_1", "attack_2", "attack_3",
                 "destroyed_now"}:
        return intact_revisit_yaw_deg, intact_revisit_pitch_deg
    if stage == "destroyed_revisit":
        return destroyed_revisit_yaw_deg, destroyed_revisit_pitch_deg
    return 0.0, 0.0


def image(path: Path) -> np.ndarray:
    with Image.open(path) as value:
        return np.asarray(value.convert("RGB"), dtype=np.uint8)


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    return float(np.abs(
        left.astype(np.float32) - right.astype(np.float32))[mask].mean())


def summarize(values: list[float]) -> dict:
    return {
        "mean": mean(values),
        "maximum": max(values),
        "samples": len(values),
    }


def score_condition(name: str, directory: Path, pairs: list[dict]) -> dict:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    prereg = json.loads((directory / "preregistration.json").read_text(
        encoding="utf-8"))
    frames = read_video(directory / "large_angle_closed_loop_world.mp4")[0].numpy()
    trace = report["trace"]
    if len(frames) != len(trace) or len(frames) != int(prereg["frames"]):
        raise RuntimeError(f"generated frame/trace mismatch: {name}")
    turn_frames = int(prereg["turn_frames_each_arc"])
    turn_yaw_total_deg = float(prereg.get(
        "turn_yaw_total_deg",
        turn_frames * float(prereg["state_spine_degrees_per_frame"])))
    legacy_revisit_yaw_deg = float(prereg.get("revisit_yaw_deg", 0.0))
    intact_revisit_yaw_deg = float(prereg.get(
        "intact_revisit_yaw_deg", legacy_revisit_yaw_deg))
    destroyed_revisit_yaw_deg = float(prereg.get(
        "destroyed_revisit_yaw_deg", legacy_revisit_yaw_deg))
    turn_pitch_total_deg = float(prereg.get("turn_pitch_total_deg", 0.0))
    legacy_revisit_pitch_deg = float(prereg.get("revisit_pitch_deg", 0.0))
    intact_revisit_pitch_deg = float(prereg.get(
        "intact_revisit_pitch_deg", legacy_revisit_pitch_deg))
    destroyed_revisit_pitch_deg = float(prereg.get(
        "destroyed_revisit_pitch_deg", legacy_revisit_pitch_deg))
    state_rows = {"intact": [], "destroyed": []}
    pose_errors = []
    matched = []
    cache = {}

    for frame, trace_row in zip(frames, trace):
        yaw, pitch = generated_relative_pose(
            trace_row["stage"], turn_frames, turn_yaw_total_deg,
            intact_revisit_yaw_deg, destroyed_revisit_yaw_deg,
            turn_pitch_total_deg, intact_revisit_pitch_deg,
            destroyed_revisit_pitch_deg)
        pair = min(pairs, key=lambda row: math.hypot(
            row["relative_yaw_deg"] - yaw,
            row["relative_pitch_deg"] - pitch))
        pose_error = math.hypot(
            pair["relative_yaw_deg"] - yaw,
            pair["relative_pitch_deg"] - pitch)
        pose_errors.append(pose_error)
        key = pair["tick"]
        if key not in cache:
            intact_gt = image(pair["intact_path"])
            destroyed_gt = image(pair["destroyed_path"])
            difference = np.abs(
                intact_gt.astype(np.int16) - destroyed_gt.astype(np.int16))
            mask = difference.max(axis=2) > DIFFERENCE_THRESHOLD
            cache[key] = (intact_gt, destroyed_gt, mask)
        intact_gt, destroyed_gt, mask = cache[key]
        if int(mask.sum()) < MINIMUM_MASK_PIXELS:
            continue
        state = "intact" if trace_row["target_present"] else "destroyed"
        correct_gt = intact_gt if state == "intact" else destroyed_gt
        swapped_gt = destroyed_gt if state == "intact" else intact_gt
        correct_mae = region_mae(frame, correct_gt, mask)
        swapped_mae = region_mae(frame, swapped_gt, mask)
        expanded = cv2.dilate(
            mask.astype(np.uint8), np.ones((31, 31), np.uint8),
            iterations=1).astype(bool)
        eroded = cv2.erode(
            mask.astype(np.uint8), np.ones((9, 9), np.uint8),
            iterations=1).astype(bool)
        boundary = cv2.dilate(
            mask.astype(np.uint8), np.ones((9, 9), np.uint8),
            iterations=1).astype(bool) & ~eroded
        outside = ~expanded
        row = {
            "frame_index": int(trace_row["index"]),
            "stage": trace_row["stage"],
            "matched_gt_tick": key,
            "pose_error_deg": pose_error,
            "mask_pixels": int(mask.sum()),
            "correct_roi_mae": correct_mae,
            "swapped_roi_mae": swapped_mae,
            "correct_state": correct_mae < swapped_mae,
            "outside_mae": region_mae(frame, correct_gt, outside),
            "boundary_mae": region_mae(frame, correct_gt, boundary),
        }
        state_rows[state].append(row)
        matched.append((frame, correct_gt, mask, state, trace_row["stage"]))

    summaries = {}
    for state, rows in state_rows.items():
        summaries[state] = {
            "visible_frames": len(rows),
            "correct_state_rate": mean([float(row["correct_state"]) for row in rows]),
            "roi_mae": summarize([row["correct_roi_mae"] for row in rows]),
            "outside_mae": summarize([row["outside_mae"] for row in rows]),
            "boundary_mae": summarize([row["boundary_mae"] for row in rows]),
            "rows": rows,
        }
    summaries["destroyed"]["resurrection_rate"] = 1.0 - summaries[
        "destroyed"]["correct_state_rate"]
    state = report["state_spine"]
    target_block_id = str(prereg.get("target_block_id", 2))
    return {
        "source_directory": str(directory.relative_to(ROOT)),
        "generated_status": report["status"],
        "oracle_time_aligned_reference": bool(
            prereg.get("destroyed_reference", "").startswith("time-aligned")),
        "pose_match": summarize(pose_errors),
        "state_spine_exact": bool(
            state["destruction_events"] == 1
            and state["final_inventory"] == {target_block_id: 1}
            and state["version_correct"]),
        "states": summaries,
        "matched_visuals": matched,
    }


def font(size: int):
    path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()


def write_contact(path: Path, conditions: dict[str, dict]) -> None:
    tiles = []
    for name, result in conditions.items():
        for state in ("intact", "destroyed"):
            choices = [row for row in result["matched_visuals"] if row[3] == state]
            frame, gt, mask, _, stage = choices[-1]
            overlay = gt.copy()
            edge = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) - cv2.erode(
                mask.astype(np.uint8), np.ones((5, 5), np.uint8))
            overlay[edge.astype(bool)] = [255, 80, 40]
            tiles.append((frame, f"{name} | {state} | {stage}"))
            tiles.append((overlay, f"independent GT | {state} | mask edge"))
    thumb = (320, 180)
    bar = 28
    canvas = Image.new("RGB", (thumb[0] * 4, (thumb[1] + bar) * 2), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    label_font = font(15)
    for index, (array, label) in enumerate(tiles):
        x = index % 4 * thumb[0]
        y = index // 4 * (thumb[1] + bar)
        canvas.paste(Image.fromarray(array).resize(thumb), (x, y + bar))
        draw.text((x + 7, y + 5), label, fill="white", font=label_font)
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-plan", type=Path, default=TEST_PLAN)
    parser.add_argument("--group-id", required=True)
    parser.add_argument(
        "--condition", action="append", required=True,
        help="NAME=generated-output-directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    conditions = {}
    for item in args.condition:
        name, separator, value = item.partition("=")
        if not separator or not name or name in conditions:
            raise ValueError(f"invalid --condition {item!r}")
        conditions[name] = (ROOT / value).resolve()
    if set(conditions) != {"reference_baseline", "full_transport"}:
        raise RuntimeError("locked evaluation requires reference_baseline and full_transport")

    test_plan = args.test_plan.resolve()
    pairs, test_gt = load_test_pairs(test_plan, args.group_id)
    test_gt["plan"] = str(test_plan.relative_to(ROOT))
    scored = {name: score_condition(name, path, pairs)
              for name, path in conditions.items()}
    baseline = scored["reference_baseline"]["states"]
    full = scored["full_transport"]["states"]
    comparison = {
        state: {
            "roi_mae_relative_improvement": (
                baseline[state]["roi_mae"]["mean"]
                - full[state]["roi_mae"]["mean"]
            ) / baseline[state]["roi_mae"]["mean"],
            "correct_state_rate_change": (
                full[state]["correct_state_rate"]
                - baseline[state]["correct_state_rate"]),
            "outside_mae_change": (
                full[state]["outside_mae"]["mean"]
                - baseline[state]["outside_mae"]["mean"]),
            "boundary_mae_relative_improvement": (
                baseline[state]["boundary_mae"]["mean"]
                - full[state]["boundary_mae"]["mean"]
            ) / baseline[state]["boundary_mae"]["mean"],
        }
        for state in ("intact", "destroyed")
    }
    checks = {
        "test_gt_not_used_for_generation_or_reference": True,
        "both_state_spine_runs_exact": all(
            result["state_spine_exact"] for result in scored.values()),
        "pose_match_within_5deg": all(
            result["pose_match"]["maximum"] <= MAXIMUM_POSE_ERROR_DEG
            for result in scored.values()),
        "full_intact_correct_state_rate_at_least_0p8": (
            full["intact"]["correct_state_rate"] >= 0.8),
        "full_destroyed_correct_state_rate_at_least_0p8": (
            full["destroyed"]["correct_state_rate"] >= 0.8),
        "full_destroyed_resurrection_at_most_0p2": (
            full["destroyed"]["resurrection_rate"] <= 0.2),
        "intact_roi_improvement_at_least_0p1": (
            comparison["intact"]["roi_mae_relative_improvement"] >= 0.1),
        "destroyed_roi_improvement_at_least_0p1": (
            comparison["destroyed"]["roi_mae_relative_improvement"] >= 0.1),
        "outside_mae_worsening_at_most_5": all(
            comparison[state]["outside_mae_change"] <= 5.0
            for state in ("intact", "destroyed")),
    }
    for result in scored.values():
        result.pop("matched_visuals")
    report = {
        "status": "PASS_PHASE0_INDEPENDENT_GT" if all(checks.values())
                  else "NO_GO_PHASE0_INDEPENDENT_GT",
        "scope": (
            "same fixed f02 arena/target, one newly collected Test-GT camera "
            "path, one previously unseen OASIS trajectory, seed 2026071502"),
        "metric_independence": {
            "classification": "independent scoring-only rendered-world diagnostic",
            "test_gt_encoded_or_injected": False,
            "test_gt_used_for_checkpoint_or_threshold_selection": False,
            "mask_semantics": (
                "per-pose counterfactual RGB difference; not native instance mask"),
        },
        "remaining_oracle": (
            "both generated conditions still use the existing time-aligned "
            "f02 reference mechanism; this phase repairs scoring independence, "
            "not reference independence"),
        "test_gt": test_gt,
        "conditions": scored,
        "comparison_full_vs_reference_baseline": comparison,
        "checks": checks,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Re-score only to retain the small contact data outside the JSON report.
    visual_scored = {name: score_condition(name, path, pairs)
                     for name, path in conditions.items()}
    write_contact(args.output / "independent_gt_contact.png", visual_scored)
    print(json.dumps({
        "status": report["status"],
        "test_gt": test_gt,
        "conditions": {
            name: {
                "pose_match": value["pose_match"],
                "state_spine_exact": value["state_spine_exact"],
                "states": {
                    state: {
                        key: metric for key, metric in state_value.items()
                        if key != "rows"
                    }
                    for state, state_value in value["states"].items()
                },
            }
            for name, value in scored.items()
        },
        "comparison": comparison,
        "checks": checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
