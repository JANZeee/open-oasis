"""Train-only two-fold screen for zero-residual v4.1 paired optimization."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / os.environ.get(
    "TOKEN_MIXING_V4_1_SCREEN_OUTPUT",
    "outputs/token_mixing_invariant_v4_1_paired_screen")
HORIZONS = (64, 128, 192, 256)
MIN_LOSS_REDUCTION = 0.02
FOLDS = {
    "arena0_to_arena1": {
        "train": ("g00", "g01", "g02", "g03"),
        "validation": ("g04", "g05", "g06", "g07"),
        "warmstart": (
            "outputs/token_aware_invariant_v3_balanced_screen/"
            "arena0_to_arena1/multigroup_adapter.pt"),
    },
    "arena1_to_arena0": {
        "train": ("g04", "g05", "g06", "g07"),
        "validation": ("g00", "g01", "g02", "g03"),
        "warmstart": (
            "outputs/token_aware_invariant_v3_balanced_screen/"
            "arena1_to_arena0/multigroup_adapter.pt"),
    },
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fold_results = {}
    for fold_name, split in FOLDS.items():
        warmstart = ROOT / split["warmstart"]
        if not warmstart.exists():
            raise FileNotFoundError(f"missing v3 warm-start: {warmstart}")
        fold_output = OUTPUT / fold_name
        env = os.environ.copy()
        env.update({
            "SPATIAL_ADAPTER_MULTIVIEW_INPUT": split["warmstart"],
            "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(
                fold_output.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(split["train"]),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(
                split["validation"]),
            "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(max(HORIZONS)),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": "64",
            "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
                MIN_LOSS_REDUCTION),
            "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
        })
        completed = subprocess.run(
            [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
            cwd=ROOT, env=env, check=False)
        report_path = fold_output / "report.json"
        if completed.returncode != 0 or not report_path.exists():
            raise RuntimeError(
                f"fold {fold_name} failed with return code {completed.returncode}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        by_horizon = {
            int(item["step"]): {
                "eligible": bool(item["eligible"]),
                "relative_final_x0_loss_reduction": item[
                    "relative_final_x0_loss_reduction"],
                "final_x0_correct_mask_mse": item["aggregate"][
                    "final_x0_correct_mask_mse"],
                "correct_state_retrieval_accuracy": item["aggregate"][
                    "correct_state_retrieval_accuracy"],
                "destroyed_state_retrieval_accuracy": item["aggregate"][
                    "destroyed_state_retrieval_accuracy"],
                "intact_state_retrieval_accuracy": item["aggregate"][
                    "intact_state_retrieval_accuracy"],
                "minimum_group_retrieval_accuracy": item["aggregate"][
                    "minimum_group_retrieval_accuracy"],
                "minimum_group_correct_state_margin": item["aggregate"][
                    "minimum_group_correct_state_margin"],
            }
            for item in report["validations"]
        }
        if set(by_horizon) != set(HORIZONS):
            raise RuntimeError(
                f"fold {fold_name} validation horizons drifted: {sorted(by_horizon)}")
        fold_results[fold_name] = {
            "report": str(report_path.relative_to(ROOT)),
            "warmstart": split["warmstart"],
            "train_groups": list(split["train"]),
            "validation_groups": list(split["validation"]),
            "horizons": by_horizon,
        }
        print(json.dumps({"fold": fold_name, **fold_results[fold_name]}, indent=2),
              flush=True)

    common_eligible = [
        horizon for horizon in HORIZONS
        if all(result["horizons"][horizon]["eligible"]
               for result in fold_results.values())
    ]
    # Preregistered selection: the earliest horizon passing both directions.
    # This minimizes local compute and reduces overfitting risk.  The formal
    # g00-g07 -> g08-g11 run must use this fixed horizon without reselection.
    selected = min(common_eligible) if common_eligible else None
    result = {
        "status": "PASS" if selected is not None else "NO_GO",
        "purpose": (
            "train-only bidirectional paired-view optimizer/structure screen; "
            "g08-g11 are not evaluated or used for horizon selection"),
        "architecture": "token_mixing_invariant_v4_1",
        "changes_under_test": [
            "bitwise-equivalent v3 warm-start with zero-residual mixer",
            "destroyed/intact pair gradient accumulation",
        ],
        "horizons": list(HORIZONS),
        "minimum_loss_reduction": MIN_LOSS_REDUCTION,
        "selection_policy": "earliest horizon eligible in both directions",
        "common_eligible_horizons": common_eligible,
        "selected_formal_horizon": selected,
        "folds": fold_results,
        "untouched_by_screen": [
            "g08", "g09", "g10", "g11", "g12", "g13", "g14", "g15"],
        "historical_holdout_note": (
            "g12-g15 were used by older v1 work and are not globally pristine"),
        "next_gate": (
            f"fixed-{selected} formal g00-g07 to g08-g11 run"
            if selected is not None else
            "stop before g08-g11; expand paired data/camera diversity"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if selected is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
