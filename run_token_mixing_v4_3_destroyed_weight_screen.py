"""Train-pool-only v4.3 screen with extra destroyed-state supervision."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter_multiview_v3_train_pool"
OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_3_destroyed_weight_screen"
WARMSTART = ROOT / (
    "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt")
FORMAL_HOLDOUT = (
    "f01", "f05", "f11", "f15", "f17", "f21", "f27", "f31")
FOLD_A = (
    "f02", "f03", "f10", "f00", "f24", "f25",
    "f22", "f23", "f30", "f12", "f13", "f20")
FOLD_B = (
    "f18", "f19", "f26", "f08", "f09", "f16",
    "f06", "f07", "f14", "f04", "f28", "f29")
FOLDS = {
    "fold_a_to_b": {"train": FOLD_A, "validation": FOLD_B},
    "fold_b_to_a": {"train": FOLD_B, "validation": FOLD_A},
}
STATE_REPLAYS = 192
PAIR_PASSES = 4
DESTROYED_LOSS_WEIGHT = 2.0
INTACT_LOSS_WEIGHT = 1.0
MIN_LOSS_REDUCTION = 0.02
MEAN_RGB_MAE_LIMIT = 25.0
MAX_DESTROYED_RGB_MAE_LIMIT = 45.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    previous = load_json(
        ROOT / "outputs/token_mixing_invariant_v4_2_factorial_screen/report.json")
    if previous.get("status") != "PASS" or previous.get(
            "selected_pair_passes") != PAIR_PASSES:
        raise RuntimeError("v4.2 pair-pass selection is not locked")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "status": "LOCKED_BEFORE_V4_3_SCREEN",
        "purpose": (
            "test whether emphasizing the hard destroyed state removes RGB "
            "ghosting without losing intact quality or state retrieval"),
        "data_boundary": (
            "24 train-pool groups only; the opened v3 formal holdout is not "
            "used for training, selection or evaluation"),
        "source_manifest_sha256": sha256(SOURCE / "multiview_manifest.jsonl"),
        "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
        "warmstart_sha256": sha256(WARMSTART),
        "folds": {
            name: {key: list(value) for key, value in split.items()}
            for name, split in FOLDS.items()
        },
        "pair_passes": PAIR_PASSES,
        "state_replays_per_direction": STATE_REPLAYS,
        "destroyed_loss_weight": DESTROYED_LOSS_WEIGHT,
        "intact_loss_weight": INTACT_LOSS_WEIGHT,
        "loss_weight_normalization": "divide by the pair's total weight",
        "latent_minimum_loss_reduction": MIN_LOSS_REDUCTION,
        "rgb_acceptance": {
            "mean_intact_and_destroyed_mask_mae_max": MEAN_RGB_MAE_LIMIT,
            "every_destroyed_mask_mae_max": MAX_DESTROYED_RGB_MAE_LIMIT,
            "pair_and_individual_state_win_rate_min": 0.75,
            "zero_mask_bitwise_neutral": True,
            "inside_effect_stronger_than_outside": True,
        },
        "selection_policy": "both directions must pass latent and RGB gates",
        "formal_holdout_payloads_indexed_by_this_screen": [],
    }
    prereg_path = OUTPUT / "preregistration.json"
    prereg_path.write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "v4_3": "preregistered",
        "destroyed_loss_weight": DESTROYED_LOSS_WEIGHT,
        "formal_holdout_payloads_indexed": [],
    }), flush=True)

    results = {}
    for fold_name, split in FOLDS.items():
        fold_output = OUTPUT / fold_name
        train_output = fold_output / "latent"
        rgb_output = fold_output / "rgb"
        fold_output.mkdir(parents=True, exist_ok=True)
        train_env = os.environ.copy()
        train_env.update({
            "SPATIAL_ADAPTER_MULTIVIEW_SOURCE": str(SOURCE.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_INPUT": str(WARMSTART.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(
                train_output.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(split["train"]),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(
                split["validation"]),
            "SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS": ",".join(
                FORMAL_HOLDOUT),
            "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(STATE_REPLAYS),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(STATE_REPLAYS),
            "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
                MIN_LOSS_REDUCTION),
            "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_LOSS_WEIGHT": str(
                DESTROYED_LOSS_WEIGHT),
            "SPATIAL_ADAPTER_MULTIVIEW_INTACT_LOSS_WEIGHT": str(
                INTACT_LOSS_WEIGHT),
            "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
        })
        train_output.mkdir(parents=True, exist_ok=True)
        train_log = train_output / "train.log"
        print(json.dumps({"fold": fold_name, "phase": "latent_started"}),
              flush=True)
        with train_log.open("w", encoding="utf-8") as log:
            train_process = subprocess.run(
                [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
                cwd=ROOT, env=train_env, stdout=log, stderr=subprocess.STDOUT,
                check=False)
        train_report_path = train_output / "report.json"
        if train_process.returncode != 0 or not train_report_path.exists():
            raise RuntimeError(
                f"{fold_name} latent process failed; inspect {train_log}")
        train_report = load_json(train_report_path)
        latent_pass = train_report.get("status") == "PASS"

        rgb_report = None
        rgb_process = None
        if latent_pass:
            rgb_env = os.environ.copy()
            rgb_env.update({
                "SPATIAL_ADAPTER_RGB_SOURCE": str(SOURCE.relative_to(ROOT)),
                "SPATIAL_ADAPTER_RGB_CHECKPOINT": str((
                    train_output / "onpolicy_multiview_adapter.pt").relative_to(ROOT)),
                "SPATIAL_ADAPTER_RGB_OUTPUT": str(rgb_output.relative_to(ROOT)),
                "SPATIAL_ADAPTER_RGB_GROUPS": ",".join(split["validation"]),
                "SPATIAL_ADAPTER_RGB_REFERENCE_GROUPS": ",".join(split["train"]),
                "SPATIAL_ADAPTER_RGB_SCREEN_MODE": "1",
                "SPATIAL_ADAPTER_RGB_MEAN_MAE_LIMIT": str(MEAN_RGB_MAE_LIMIT),
                "SPATIAL_ADAPTER_RGB_MAX_DESTROYED_MAE_LIMIT": str(
                    MAX_DESTROYED_RGB_MAE_LIMIT),
            })
            rgb_output.mkdir(parents=True, exist_ok=True)
            rgb_log = rgb_output / "eval.log"
            print(json.dumps({"fold": fold_name, "phase": "rgb_started"}),
                  flush=True)
            with rgb_log.open("w", encoding="utf-8") as log:
                rgb_process = subprocess.run(
                    [sys.executable, "eval_token_mixing_v4_2_formal_rgb.py"],
                    cwd=ROOT, env=rgb_env, stdout=log,
                    stderr=subprocess.STDOUT, check=False)
            if (rgb_output / "report.json").exists():
                rgb_report = load_json(rgb_output / "report.json")
        rgb_pass = bool(rgb_report and rgb_report.get("status") == "PASS")
        results[fold_name] = {
            "train_groups": list(split["train"]),
            "validation_groups": list(split["validation"]),
            "latent": {
                "status": train_report.get("status"),
                "relative_final_x0_loss_reduction": train_report[
                    "final_eligibility"]["relative_final_x0_loss_reduction"],
                "aggregate": train_report["final_validation"]["aggregate"],
                "report": str(train_report_path.relative_to(ROOT)),
            },
            "rgb": {
                "status": rgb_report.get("status") if rgb_report else "SKIPPED",
                "returncode": rgb_process.returncode if rgb_process else None,
                "aggregate": rgb_report.get("aggregate") if rgb_report else None,
                "acceptance": rgb_report.get("acceptance") if rgb_report else None,
                "report": (str((rgb_output / "report.json").relative_to(ROOT))
                           if rgb_report else None),
            },
            "pass": latent_pass and rgb_pass,
        }
        print(json.dumps({
            "fold": fold_name,
            "latent_status": train_report.get("status"),
            "rgb_status": results[fold_name]["rgb"]["status"],
            "pass": results[fold_name]["pass"],
        }), flush=True)

    status = "PASS" if all(item["pass"] for item in results.values()) else "NO_GO"
    report = {
        "status": status,
        "purpose": preregistration["purpose"],
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "destroyed_loss_weight": DESTROYED_LOSS_WEIGHT,
        "intact_loss_weight": INTACT_LOSS_WEIGHT,
        "pair_passes": PAIR_PASSES,
        "results": results,
        "formal_holdout_payloads_indexed_by_this_screen": [],
        "next_gate": (
            "collect a new image/scene-disjoint blind set before formal v4.3"
            if status == "PASS" else
            "do not collect/open a new blind set; diagnose failed fold"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
