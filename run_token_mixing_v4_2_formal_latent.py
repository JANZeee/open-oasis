"""Run the single locked v4.2 compositional-holdout latent evaluation."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCREEN = ROOT / "outputs/token_mixing_invariant_v4_2_factorial_screen/report.json"
CACHE = ROOT / "outputs/spatial_state_adapter_multiview_v3_formal_cache"
OUTPUT = ROOT / "outputs/token_mixing_invariant_v4_2_formal_latent"
WARMSTART = ROOT / (
    "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt")
TRAIN_GROUPS = (
    "f00", "f02", "f03", "f04", "f06", "f07", "f08", "f09",
    "f10", "f12", "f13", "f14", "f16", "f18", "f19", "f20",
    "f22", "f23", "f24", "f25", "f26", "f28", "f29", "f30")
HOLDOUT_GROUPS = (
    "f01", "f05", "f11", "f15", "f17", "f21", "f27", "f31")
LOCKED_PAIR_PASSES = 4
LOCKED_STATE_REPLAYS = 384
MIN_LOSS_REDUCTION = 0.02


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    screen = load_json(SCREEN)
    merge = load_json(CACHE / "merge_report.json")
    if (screen.get("status") != "PASS"
            or screen.get("selected_pair_passes") != LOCKED_PAIR_PASSES
            or screen.get("selected_formal_state_replays")
            != LOCKED_STATE_REPLAYS):
        raise RuntimeError("screen-selected formal budget drifted")
    if (merge.get("status") != "PASS_WITH_LIMITATION"
            or tuple(merge["train_groups"]) != tuple(sorted(TRAIN_GROUPS))
            or tuple(merge["holdout_groups"]) != tuple(sorted(HOLDOUT_GROUPS))):
        raise RuntimeError("formal cache contract drifted")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "status": "LOCKED_BEFORE_FORMAL_TRAINING",
        "claim_boundary": (
            "single fixed-budget evaluation on a group-disjoint controlled "
            "compositional holdout; not image-disjoint or new-scene evidence"),
        "screen_report": str(SCREEN.relative_to(ROOT)),
        "cache_report": str((CACHE / "merge_report.json").relative_to(ROOT)),
        "source_manifest_sha256": sha256(CACHE / "multiview_manifest.jsonl"),
        "source_latents_sha256": sha256(CACHE / "multiview_latents.pt"),
        "warmstart_sha256": sha256(WARMSTART),
        "train_groups": list(TRAIN_GROUPS),
        "holdout_groups": list(HOLDOUT_GROUPS),
        "locked_pair_passes": LOCKED_PAIR_PASSES,
        "locked_state_replays": LOCKED_STATE_REPLAYS,
        "minimum_loss_reduction": MIN_LOSS_REDUCTION,
        "eligibility": (
            "loss reduction >=2%; aggregate and per-state retrieval >=75%; "
            "minimum group retrieval >=50%; every group margin positive"),
        "checkpoint_selection_on_holdout": False,
        "holdout_novelty": merge["holdout_novelty"],
        "next_gate_if_pass": (
            "fixed-checkpoint RGB A/B on the same holdout, reported separately "
            "for all records and image-novel records where possible"),
    }
    prereg_path = OUTPUT / "preregistration.json"
    prereg_path.write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "formal": "preregistered",
        "state_replays": LOCKED_STATE_REPLAYS,
        "holdout_groups": len(HOLDOUT_GROUPS),
        "claim": preregistration["claim_boundary"],
    }), flush=True)

    env = os.environ.copy()
    env.update({
        "SPATIAL_ADAPTER_MULTIVIEW_SOURCE": str(CACHE.relative_to(ROOT)),
        "SPATIAL_ADAPTER_MULTIVIEW_INPUT": str(WARMSTART.relative_to(ROOT)),
        "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(OUTPUT.relative_to(ROOT)),
        "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(TRAIN_GROUPS),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(
            HOLDOUT_GROUPS),
        "SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS": "",
        "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "0",
        "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(LOCKED_STATE_REPLAYS),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(
            LOCKED_STATE_REPLAYS),
        "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
            MIN_LOSS_REDUCTION),
        "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
    })
    log_path = OUTPUT / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            check=False)
    train_report_path = OUTPUT / "report.json"
    if process.returncode != 0 or not train_report_path.exists():
        raise RuntimeError(
            f"formal trainer failed ({process.returncode}); inspect {log_path}")
    train_report = load_json(train_report_path)
    aggregate = train_report["final_validation"]["aggregate"]
    final = {
        "status": train_report["status"],
        "claim_boundary": preregistration["claim_boundary"],
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "trainer_report": str(train_report_path.relative_to(ROOT)),
        "trainer_log": str(log_path.relative_to(ROOT)),
        "checkpoint": str(
            (OUTPUT / "onpolicy_multiview_adapter.pt").relative_to(ROOT)),
        "locked_pair_passes": LOCKED_PAIR_PASSES,
        "locked_state_replays": LOCKED_STATE_REPLAYS,
        "optimizer_updates_per_paired_view": train_report["manifest"][
            "optimizer_updates_per_paired_view"],
        "relative_final_x0_loss_reduction": train_report[
            "final_eligibility"]["relative_final_x0_loss_reduction"],
        "aggregate": aggregate,
        "checks": train_report["final_eligibility"]["checks"],
        "holdout_novelty": merge["holdout_novelty"],
        "next_gate": (
            "fixed-checkpoint RGB A/B and novel-record stratification"
            if train_report["status"] == "PASS" else
            "stop before RGB/temporal evaluation and diagnose latent failure"),
    }
    (OUTPUT / "formal_summary.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))
    if final["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
