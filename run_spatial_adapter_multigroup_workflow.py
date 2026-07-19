"""Run the locked multi-group train -> g08-g11 RGB validation workflow."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_OUTPUT",
    "outputs/spatial_adapter_multigroup_ddim10",
)
RGB_OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_RGB_OUTPUT",
    "outputs/spatial_adapter_multigroup_ddim10_rgb",
)
WORKFLOW_OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_WORKFLOW_OUTPUT",
    "outputs/spatial_adapter_multigroup_workflow",
)


def run(command: list[str], env: dict[str, str]) -> dict:
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
    return {"command": command, "returncode": completed.returncode}


def read_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    WORKFLOW_OUTPUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    train = run([sys.executable, "train_spatial_adapter_multigroup_cached.py"], env)
    train_report = read_report(TRAIN_OUTPUT / "report.json")
    if train["returncode"] == 0 and train_report and train_report["status"] == "PASS":
        rgb_env = env.copy()
        rgb_env.update({
            "SPATIAL_ADAPTER_CHECKPOINT": str(
                (TRAIN_OUTPUT / "multigroup_adapter.pt").relative_to(ROOT)),
            "SPATIAL_ADAPTER_OUTPUT": str(RGB_OUTPUT.relative_to(ROOT)),
            "SPATIAL_ADAPTER_GROUPS": "g08,g09,g10,g11",
        })
        rgb = run([sys.executable, "eval_spatial_adapter_rgb_ab.py"], rgb_env)
    else:
        rgb = {
            "command": [sys.executable, "eval_spatial_adapter_rgb_ab.py"],
            "returncode": None,
            "skipped": "diffusion-space training validation did not PASS",
        }
    rgb_report = read_report(RGB_OUTPUT / "report.json")
    machine_pass = bool(
        train_report
        and train_report.get("status") == "PASS"
        and rgb_report
        and rgb_report.get("status") == "PASS"
    )
    report = {
        "status": "MACHINE_PASS_VISUAL_REVIEW_REQUIRED" if machine_pass else "NO_GO",
        "claim_boundary": (
            "g00-g07 training and g08-g11 checkpoint/RGB validation only; "
            "g12-g15 are untouched by this workflow and no temporal claim is made"),
        "train_process": train,
        "rgb_process": rgb,
        "train_report": str((TRAIN_OUTPUT / "report.json").relative_to(ROOT)),
        "rgb_report": (
            str((RGB_OUTPUT / "report.json").relative_to(ROOT))
            if rgb_report else None),
        "machine_acceptance": {
            "diffusion_space_validation_pass": bool(
                train_report and train_report.get("status") == "PASS"),
            "g08_g11_rgb_validation_pass": bool(
                rgb_report and rgb_report.get("status") == "PASS"),
            "g12_g15_not_requested": True,
        },
        "next_gate": (
            "manual contact-sheet review before temporal training"
            if machine_pass
            else "stop and diagnose; do not start temporal training"),
    }
    (WORKFLOW_OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not machine_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
