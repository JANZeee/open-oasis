"""Two-fold train-only arena-transfer screen for spatial Adapter variants."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / os.environ.get(
    "TOKEN_AWARE_SCREEN_OUTPUT",
    "outputs/token_aware_spatial_adapter_screen")
STATE_BALANCED_LOSS = os.environ.get(
    "TOKEN_AWARE_SCREEN_STATE_BALANCED_LOSS", "0") == "1"
ARCHITECTURE = os.environ.get(
    "TOKEN_AWARE_SCREEN_ARCHITECTURE", "token_aware_v2")
if ARCHITECTURE not in {
        "token_aware_v2",
        "token_aware_invariant_v3",
        "token_mixing_invariant_v4",
}:
    raise ValueError(f"unsupported token-aware screen architecture: {ARCHITECTURE}")
MIN_LOSS_REDUCTION = float(os.environ.get(
    "TOKEN_AWARE_SCREEN_MIN_LOSS_REDUCTION", "0.05"))
FOLDS = {
    "arena0_to_arena1": {
        "train": ("g00", "g01", "g02", "g03"),
        "validation": ("g04", "g05", "g06", "g07"),
    },
    "arena1_to_arena0": {
        "train": ("g04", "g05", "g06", "g07"),
        "validation": ("g00", "g01", "g02", "g03"),
    },
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = {}
    for fold_name, split in FOLDS.items():
        fold_output = OUTPUT / fold_name
        env = os.environ.copy()
        env.update({
            "SPATIAL_ADAPTER_MULTIGROUP_ARCHITECTURE": ARCHITECTURE,
            "SPATIAL_ADAPTER_MULTIGROUP_INPUT": "none",
            "SPATIAL_ADAPTER_MULTIGROUP_INNER_SPLIT": "1",
            "SPATIAL_ADAPTER_MULTIGROUP_TRAIN_GROUPS": ",".join(split["train"]),
            "SPATIAL_ADAPTER_MULTIGROUP_VALIDATION_GROUPS": ",".join(
                split["validation"]),
            "SPATIAL_ADAPTER_MULTIGROUP_OUTPUT": str(
                fold_output.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIGROUP_EPOCHS": "8",
            "SPATIAL_ADAPTER_MULTIGROUP_UPDATES_PER_GROUP": "8",
            "SPATIAL_ADAPTER_MULTIGROUP_VALIDATE_EVERY": "2",
            "SPATIAL_ADAPTER_MULTIGROUP_RANK_EVERY": "1",
            "SPATIAL_ADAPTER_MULTIGROUP_MIN_LOSS_REDUCTION": str(
                MIN_LOSS_REDUCTION),
            "SPATIAL_ADAPTER_MULTIGROUP_MEAN_RETRIEVAL": "0.65",
            "SPATIAL_ADAPTER_MULTIGROUP_MIN_GROUP_RETRIEVAL": "0.55",
            "SPATIAL_ADAPTER_MULTIGROUP_MIN_STATE_RETRIEVAL": "0.60",
            "SPATIAL_ADAPTER_MULTIGROUP_ALLOW_NO_GO": "1",
            "SPATIAL_ADAPTER_MULTIGROUP_STATE_BALANCED_LOSS": (
                "1" if STATE_BALANCED_LOSS else "0"),
        })
        completed = subprocess.run(
            [sys.executable, "train_spatial_adapter_multigroup_cached.py"],
            cwd=ROOT, env=env, check=False)
        report_path = fold_output / "report.json"
        if completed.returncode != 0 or not report_path.exists():
            raise RuntimeError(
                f"fold {fold_name} failed with return code {completed.returncode}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reports[fold_name] = {
            "status": report["status"],
            "report": str(report_path.relative_to(ROOT)),
            "checkpoint": str(
                (fold_output / "multigroup_adapter.pt").relative_to(ROOT)),
            "best_epoch": report["best_epoch"],
            "best_step": report["best_step"],
            "validation": report["final_validation"]["aggregate"],
            "eligibility": report["final_eligibility"],
            "adapter_parameters": report["adapter_parameters"],
        }
        print(json.dumps({"fold": fold_name, **reports[fold_name]}, indent=2),
              flush=True)

    passed = all(report["status"] == "PASS" for report in reports.values())
    result = {
        "status": "PASS" if passed else "NO_GO",
        "purpose": (
            "train-only two-fold arena-transfer structure screen; g08-g15 "
            "are not indexed by either fold"),
        "architecture": ARCHITECTURE,
        "state_balanced_loss": STATE_BALANCED_LOSS,
        "parameter_budget": "<1,000,000",
        "screen_gate": {
            "mean_retrieval_accuracy": 0.65,
            "minimum_group_retrieval_accuracy": 0.55,
            "destroyed_state_retrieval_accuracy": 0.60,
            "intact_state_retrieval_accuracy": 0.60,
            "relative_masked_loss_reduction": MIN_LOSS_REDUCTION,
            "every_group_positive_margin": True,
            "effect_stronger_inside_mask": True,
            "required_in_both_directions": True,
        },
        "folds": reports,
        "next_gate": (
            "train g00-g07 once, then run one locked g08-g11 validation"
            if passed else
            "stop before development validation; revise architecture or data"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
