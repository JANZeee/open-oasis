"""Locked v4.1 formal latent gate followed by conditional RGB validation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCREEN = ROOT / "outputs/token_mixing_invariant_v4_1_paired_screen/report.json"
TRAIN_OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_1_formal_multiview"
RGB_OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_1_formal_rgb"
WORKFLOW_OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_1_formal_workflow"
WARMSTART = "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt"
LOCKED_HORIZON = 192


def load_report(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    screen = load_report(SCREEN)
    if not screen or screen.get("status") != "PASS":
        raise RuntimeError("v4.1 train-only screen did not PASS")
    if screen.get("selected_formal_horizon") != LOCKED_HORIZON:
        raise RuntimeError("formal horizon differs from preregistered screen result")
    WORKFLOW_OUTPUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "SPATIAL_ADAPTER_MULTIVIEW_INPUT": WARMSTART,
        "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(TRAIN_OUTPUT.relative_to(ROOT)),
        "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": (
            "g00,g01,g02,g03,g04,g05,g06,g07"),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": "g08,g09,g10,g11",
        "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "0",
        "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(LOCKED_HORIZON),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(LOCKED_HORIZON),
        "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": "0.05",
        "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
    })
    train_process = subprocess.run(
        [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
        cwd=ROOT, env=env, check=False)
    train_report = load_report(TRAIN_OUTPUT / "report.json")
    latent_pass = bool(
        train_process.returncode == 0 and train_report
        and train_report.get("status") == "PASS")

    if latent_pass:
        rgb_env = os.environ.copy()
        rgb_env.update({
            "SPATIAL_ADAPTER_CHECKPOINT": str(
                (TRAIN_OUTPUT / "onpolicy_multiview_adapter.pt").relative_to(ROOT)),
            "SPATIAL_ADAPTER_OUTPUT": str(RGB_OUTPUT.relative_to(ROOT)),
            "SPATIAL_ADAPTER_GROUPS": "g08,g09,g10,g11",
            "SPATIAL_ADAPTER_GATE_SCALE": "1.0",
        })
        rgb_process = subprocess.run(
            [sys.executable, "eval_spatial_adapter_rgb_ab.py"],
            cwd=ROOT, env=rgb_env, check=False)
        rgb_report = load_report(RGB_OUTPUT / "report.json")
    else:
        rgb_process = None
        rgb_report = None
    rgb_pass = bool(
        rgb_process and rgb_process.returncode == 0 and rgb_report
        and rgb_report.get("status") == "PASS")
    report = {
        "status": (
            "MACHINE_PASS_VISUAL_REVIEW_REQUIRED" if latent_pass and rgb_pass
            else "NO_GO"),
        "claim_boundary": (
            "locked 192-state-replay g00-g07 training; one g08-g11 latent "
            "validation and conditional one-frame RGB gate; no temporal claim"),
        "screen_report": str(SCREEN.relative_to(ROOT)),
        "locked_horizon": LOCKED_HORIZON,
        "formal_selection_uses_g08_g11": False,
        "latent": {
            "process_returncode": train_process.returncode,
            "status": train_report.get("status") if train_report else None,
            "report": str((TRAIN_OUTPUT / "report.json").relative_to(ROOT)),
        },
        "rgb": {
            "process_returncode": (
                rgb_process.returncode if rgb_process is not None else None),
            "status": rgb_report.get("status") if rgb_report else None,
            "report": (
                str((RGB_OUTPUT / "report.json").relative_to(ROOT))
                if rgb_report else None),
            "skipped": None if latent_pass else "formal latent gate did not pass",
        },
        "next_gate": (
            "manual RGB review, then cross-8-frame rollout"
            if latent_pass and rgb_pass else
            "stop before temporal training and diagnose the failed gate"),
    }
    (WORKFLOW_OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not (latent_pass and rgb_pass):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
