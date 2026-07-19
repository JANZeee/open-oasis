"""Train-pool-only v4.7 screen with frozen token LayerNorm affine."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from run_token_mixing_v4_3_destroyed_weight_screen import (
    FOLDS, FORMAL_HOLDOUT, MAX_DESTROYED_RGB_MAE_LIMIT,
    MEAN_RGB_MAE_LIMIT, MIN_LOSS_REDUCTION, PAIR_PASSES, SOURCE,
    STATE_REPLAYS, WARMSTART, load_json, sha256,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_7_frozen_norm_screen"
DIAGNOSTIC_LOG = ROOT / (
    "outputs/token_mixing_invariant_v4_5_gradient_diagnostic.console.log")
MIXER_KERNEL_SIZE = 5
SUPERVISION_TIMESTEPS = (299, 99)
EXPECTED_PARAMETERS = 156_497
EXPECTED_TRAINABLE_PARAMETERS = 154_449


def main() -> None:
    previous = load_json(
        ROOT / "outputs/token_mixing_invariant_v4_5_multistep_screen/report.json")
    if (previous.get("status") != "NO_GO"
            or previous.get("supervision_timesteps")
            != list(SUPERVISION_TIMESTEPS)
            or previous.get("formal_holdout_payloads_indexed_by_this_screen")
            != [] or not DIAGNOSTIC_LOG.exists()):
        raise RuntimeError("v4.5/gradient diagnostic evidence is unavailable")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "status": "LOCKED_BEFORE_V4_7_SCREEN",
        "purpose": (
            "test whether preventing pretrained token LayerNorm affine from "
            "dominating global gradient clipping improves state/spatial paths"),
        "diagnostic_evidence": {
            "log": str(DIAGNOSTIC_LOG.relative_to(ROOT)),
            "log_sha256": sha256(DIAGNOSTIC_LOG),
            "representative_post_update_total_gradient_norm": 203.072,
            "token_norm_bias_l2": 198.842382,
            "token_norm_weight_l2": 40.1745,
            "interpretation": (
                "token_norm affine accounts for approximately 99.8% of "
                "pre-clip squared gradient norm"),
        },
        "only_training_variable_from_v4_5": (
            "freeze the warm-started token_norm weight and bias; optimizer "
            "updates all other Adapter parameters"),
        "total_adapter_parameters": EXPECTED_PARAMETERS,
        "trainable_adapter_parameters": EXPECTED_TRAINABLE_PARAMETERS,
        "frozen_parameters": EXPECTED_PARAMETERS - EXPECTED_TRAINABLE_PARAMETERS,
        "unchanged_contract": {
            "source_manifest_sha256": sha256(
                SOURCE / "multiview_manifest.jsonl"),
            "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
            "warmstart_sha256": sha256(WARMSTART),
            "folds": {
                name: {key: list(value) for key, value in split.items()}
                for name, split in FOLDS.items()},
            "mixer_kernel_size": MIXER_KERNEL_SIZE,
            "supervision_timesteps": list(SUPERVISION_TIMESTEPS),
            "write_region": "authoritative spatial mask only",
            "pair_passes": PAIR_PASSES,
            "state_replays_per_direction": STATE_REPLAYS,
            "destroyed_and_intact_state_weights": [1.0, 1.0],
            "destroyed_pixel_multiplier": 1.0,
        },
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
        "v4_7": "preregistered",
        "trainable_parameters": EXPECTED_TRAINABLE_PARAMETERS,
        "formal_holdout_payloads_indexed": []}), flush=True)

    results = {}
    for fold_name, split in FOLDS.items():
        fold_output = OUTPUT / fold_name
        train_output = fold_output / "latent"
        rgb_output = fold_output / "rgb"
        train_output.mkdir(parents=True, exist_ok=True)
        train_env = os.environ.copy()
        train_env.update({
            "SPATIAL_ADAPTER_MULTIVIEW_SOURCE": str(SOURCE.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_INPUT": str(WARMSTART.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(train_output.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(split["train"]),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(
                split["validation"]),
            "SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS": ",".join(
                FORMAL_HOLDOUT),
            "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_FREEZE_TOKEN_NORM_AFFINE": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_MIXER_KERNEL_SIZE": str(MIXER_KERNEL_SIZE),
            "SPATIAL_ADAPTER_MULTIVIEW_SUPERVISION_TIMESTEPS": ",".join(
                str(value) for value in SUPERVISION_TIMESTEPS),
            "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(STATE_REPLAYS),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(STATE_REPLAYS),
            "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
                MIN_LOSS_REDUCTION),
            "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_LOSS_WEIGHT": "1.0",
            "SPATIAL_ADAPTER_MULTIVIEW_INTACT_LOSS_WEIGHT": "1.0",
            "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
        })
        train_log = train_output / "train.log"
        print(json.dumps({"fold": fold_name, "phase": "latent_started"}),
              flush=True)
        with train_log.open("w", encoding="utf-8") as log:
            train_process = subprocess.run(
                [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
                cwd=ROOT, env=train_env, stdout=log,
                stderr=subprocess.STDOUT, check=False)
        train_report_path = train_output / "report.json"
        if train_process.returncode != 0 or not train_report_path.exists():
            raise RuntimeError(f"{fold_name} latent failed; inspect {train_log}")
        train_report = load_json(train_report_path)
        manifest = train_report["manifest"]
        if (train_report.get("adapter_parameters") != EXPECTED_PARAMETERS
                or train_report.get("trainable_adapter_parameters")
                != EXPECTED_TRAINABLE_PARAMETERS
                or not manifest.get("freeze_token_norm_affine")
                or manifest.get("supervision_timesteps")
                != list(SUPERVISION_TIMESTEPS)):
            raise RuntimeError("v4.7 training contract drifted")
        latent_pass = train_report.get("status") == "PASS"

        rgb_report = None
        rgb_process = None
        if latent_pass:
            rgb_output.mkdir(parents=True, exist_ok=True)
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
            "fold": fold_name, "latent_status": train_report.get("status"),
            "rgb_status": results[fold_name]["rgb"]["status"],
            "pass": results[fold_name]["pass"]}), flush=True)

    status = "PASS" if all(item["pass"] for item in results.values()) else "NO_GO"
    report = {
        "status": status,
        "purpose": preregistration["purpose"],
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "supervision_timesteps": list(SUPERVISION_TIMESTEPS),
        "freeze_token_norm_affine": True,
        "adapter_parameters": EXPECTED_PARAMETERS,
        "trainable_adapter_parameters": EXPECTED_TRAINABLE_PARAMETERS,
        "pair_passes": PAIR_PASSES,
        "results": results,
        "formal_holdout_payloads_indexed_by_this_screen": [],
        "next_gate": (
            "collect a new image/scene-disjoint blind set before formal v4.7"
            if status == "PASS" else
            "retain v4.7 optimization fix and collect targeted large-mask data"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
