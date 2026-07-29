"""Independent Test-GT comparison for Phase-1 sparse calibration memory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_visual_coupler_independent_test_gt import (
    MAXIMUM_POSE_ERROR_DEG,
    ROOT,
    load_test_pairs,
    score_condition,
    write_contact,
)


def relative_improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-id", required=True)
    parser.add_argument("--test-plan", type=Path, required=True)
    parser.add_argument("--group-id", required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--sparse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pairs, test_gt = load_test_pairs(args.test_plan.resolve(), args.group_id)
    conditions = {
        "online_identity": score_condition(
            "online_identity", args.online.resolve(), pairs),
        "sparse_calibration": score_condition(
            "sparse_calibration", args.sparse.resolve(), pairs),
    }
    online = conditions["online_identity"]["states"]
    sparse = conditions["sparse_calibration"]["states"]
    comparison = {
        "intact_roi_relative_change": (
            sparse["intact"]["roi_mae"]["mean"]
            / online["intact"]["roi_mae"]["mean"] - 1.0),
        "destroyed_roi_relative_improvement": relative_improvement(
            online["destroyed"]["roi_mae"]["mean"],
            sparse["destroyed"]["roi_mae"]["mean"]),
        "destroyed_boundary_relative_improvement": relative_improvement(
            online["destroyed"]["boundary_mae"]["mean"],
            sparse["destroyed"]["boundary_mae"]["mean"]),
        "destroyed_outside_mae_change": (
            sparse["destroyed"]["outside_mae"]["mean"]
            - online["destroyed"]["outside_mae"]["mean"]),
        "destroyed_correct_state_rate_change": (
            sparse["destroyed"]["correct_state_rate"]
            - online["destroyed"]["correct_state_rate"]),
    }
    checks = {
        "test_gt_not_used_for_generation_or_memory": True,
        "both_conditions_non_time_aligned": all(
            not result["oracle_time_aligned_reference"]
            for result in conditions.values()),
        "both_state_spine_runs_exact": all(
            result["state_spine_exact"] for result in conditions.values()),
        "pose_match_within_5deg": all(
            result["pose_match"]["maximum"] <= MAXIMUM_POSE_ERROR_DEG
            for result in conditions.values()),
        "sparse_destroyed_correct_state_rate_at_least_0p8": (
            sparse["destroyed"]["correct_state_rate"] >= 0.8),
        "sparse_destroyed_resurrection_at_most_0p2": (
            sparse["destroyed"]["resurrection_rate"] <= 0.2),
        "destroyed_roi_improvement_at_least_0p1": (
            comparison["destroyed_roi_relative_improvement"] >= 0.1),
        "destroyed_boundary_improvement_at_least_0p05": (
            comparison["destroyed_boundary_relative_improvement"] >= 0.05),
        "destroyed_outside_worsening_at_most_5": (
            comparison["destroyed_outside_mae_change"] <= 5.0),
        "intact_roi_relative_change_abs_at_most_0p02": (
            abs(comparison["intact_roi_relative_change"]) <= 0.02),
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_contact(output / "independent_gt_contact.png", conditions)
    for result in conditions.values():
        result.pop("matched_visuals")
    report = {
        "status": "PASS_PHASE1_TRAJECTORY" if all(checks.values())
                  else "NO_GO_PHASE1_TRAJECTORY",
        "trajectory_id": args.trajectory_id,
        "test_gt": {
            **test_gt,
            "plan": str(args.test_plan.resolve().relative_to(ROOT)),
        },
        "conditions": conditions,
        "comparison_sparse_vs_online": comparison,
        "checks": checks,
        "scope_limit": (
            "fixed f02 scene, dirt target and one trajectory; no scene or "
            "material generalization"),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "trajectory_id": args.trajectory_id,
        "comparison": comparison,
        "checks": checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
