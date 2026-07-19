"""Preregistered bidirectional screen on the balanced v3 train pool.

The eight formal-holdout groups are deliberately absent from the latent cache.
Training horizons are normalized by optimizer updates per paired view instead
of reusing one absolute step count across differently sized datasets.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter_multiview_v3_train_pool"
OUTPUT = ROOT / os.environ.get(
    "TOKEN_MIXING_V4_2_SCREEN_OUTPUT",
    "outputs/token_mixing_invariant_v4_2_factorial_screen")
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
PAIR_PASSES = (4, 8, 12)
TRAIN_VIEWS_PER_GROUP = 2
STATES_PER_VIEW = 2
STATE_REPLAYS_PER_PAIR_PASS = (
    len(FOLD_A) * TRAIN_VIEWS_PER_GROUP * STATES_PER_VIEW)
HORIZONS = tuple(
    pair_pass * STATE_REPLAYS_PER_PAIR_PASS for pair_pass in PAIR_PASSES)
MIN_LOSS_REDUCTION = 0.02


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cache_groups() -> tuple[str, ...]:
    records = [
        json.loads(line)
        for line in (SOURCE / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    return tuple(dict.fromkeys(record["group_id"] for record in records))


def group_metadata(group_id: str) -> dict:
    report = load_json(
        ROOT / "outputs/minecraft_collection_v3/group_reports"
        / f"{group_id}.json")
    if report.get("status") != "PASS":
        raise RuntimeError(f"group report is not PASS: {group_id}")
    return report["group"]


def assert_balanced_folds() -> dict:
    train_pool = tuple(load_json(SOURCE / "preparation_report.json")[
        "allowed_groups"])
    cached = cache_groups()
    if set(cached) != set(train_pool) or len(cached) != len(train_pool):
        raise RuntimeError("prepared train-pool groups and latent cache disagree")
    if set(FOLD_A) & set(FOLD_B) or set(FOLD_A + FOLD_B) != set(train_pool):
        raise RuntimeError("screen folds do not partition the complete train pool")
    if set(FORMAL_HOLDOUT) & set(cached):
        raise RuntimeError("formal holdout leaked into the train-pool cache")
    features = (
        "target_block_id", "arena_variant", "replicate", "camera_variant",
        "revisit_yaw_offset_deg", "revisit_pitch_offset_deg")
    rows = {group: group_metadata(group) for group in train_pool}
    balances = {}
    for feature in features:
        a = Counter(rows[group][feature] for group in FOLD_A)
        b = Counter(rows[group][feature] for group in FOLD_B)
        if a != b:
            raise RuntimeError(
                f"folds are not exactly balanced for {feature}: {a} != {b}")
        balances[feature] = {str(key): value for key, value in sorted(
            a.items(), key=lambda item: str(item[0]))}
    return {
        "cached_groups": list(cached),
        "formal_holdout_groups": list(FORMAL_HOLDOUT),
        "formal_holdout_payloads_indexed": [],
        "fold_balance_per_direction": balances,
    }


def compact_horizon(item: dict) -> dict:
    aggregate = item["aggregate"]
    return {
        "eligible": bool(item["eligible"]),
        "relative_final_x0_loss_reduction": item[
            "relative_final_x0_loss_reduction"],
        "final_x0_correct_mask_mse": aggregate["final_x0_correct_mask_mse"],
        "correct_state_retrieval_accuracy": aggregate[
            "correct_state_retrieval_accuracy"],
        "destroyed_state_retrieval_accuracy": aggregate[
            "destroyed_state_retrieval_accuracy"],
        "intact_state_retrieval_accuracy": aggregate[
            "intact_state_retrieval_accuracy"],
        "minimum_group_retrieval_accuracy": aggregate[
            "minimum_group_retrieval_accuracy"],
        "minimum_group_correct_state_margin": aggregate[
            "minimum_group_correct_state_margin"],
    }


def main() -> None:
    if not WARMSTART.exists():
        raise FileNotFoundError(f"missing v3 warm-start: {WARMSTART}")
    preparation = load_json(SOURCE / "preparation_report.json")
    encoding = load_json(SOURCE / "latent_encoding_report.json")
    if preparation.get("status") != "PASS" or encoding.get("status") != "PASS":
        raise RuntimeError("v3 train-pool preparation/encoding gate is not PASS")
    balance = assert_balanced_folds()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "status": "LOCKED_BEFORE_SCREEN",
        "purpose": (
            "select one optimizer-update budget using only the balanced v3 "
            "train pool; do not index the formal holdout"),
        "architecture": "token_mixing_invariant_v4_2",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_manifest_sha256": sha256(SOURCE / "multiview_manifest.jsonl"),
        "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
        "warmstart": str(WARMSTART.relative_to(ROOT)),
        "warmstart_sha256": sha256(WARMSTART),
        "folds": {
            name: {key: list(value) for key, value in split.items()}
            for name, split in FOLDS.items()
        },
        "pair_passes": list(PAIR_PASSES),
        "state_replays_per_pair_pass": STATE_REPLAYS_PER_PAIR_PASS,
        "state_replay_horizons": list(HORIZONS),
        "selection_policy": "earliest pair-pass horizon eligible both ways",
        "minimum_loss_reduction": MIN_LOSS_REDUCTION,
        "eligibility": (
            "loss reduction >=2%; aggregate and per-state retrieval >=75%; "
            "minimum group retrieval >=50%; every group margin positive"),
        **balance,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "screen": "preregistered",
        "horizons": HORIZONS,
        "formal_holdout_payloads_indexed": [],
    }), flush=True)

    fold_results = {}
    for fold_name, split in FOLDS.items():
        fold_output = OUTPUT / fold_name
        fold_output.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "SPATIAL_ADAPTER_MULTIVIEW_SOURCE": str(SOURCE.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_INPUT": str(WARMSTART.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": str(fold_output.relative_to(ROOT)),
            "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(split["train"]),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(
                split["validation"]),
            "SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS": ",".join(
                FORMAL_HOLDOUT),
            "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
            "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(max(HORIZONS)),
            "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(HORIZONS[0]),
            "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
                MIN_LOSS_REDUCTION),
            "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "1",
        })
        log_path = fold_output / "train.log"
        print(json.dumps({
            "fold": fold_name,
            "status": "STARTED",
            "train_groups": len(split["train"]),
            "validation_groups": len(split["validation"]),
        }), flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, "train_spatial_adapter_onpolicy_multiview.py"],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                check=False)
        report_path = fold_output / "report.json"
        if completed.returncode != 0 or not report_path.exists():
            raise RuntimeError(
                f"fold {fold_name} failed with return code "
                f"{completed.returncode}; inspect {log_path}")
        report = load_json(report_path)
        by_horizon = {
            int(item["step"]): compact_horizon(item)
            for item in report["validations"]
        }
        if set(by_horizon) != set(HORIZONS):
            raise RuntimeError(
                f"fold {fold_name} validation horizons drifted: "
                f"{sorted(by_horizon)}")
        updates_per_view = report["manifest"][
            "optimizer_updates_per_paired_view"]
        if updates_per_view != PAIR_PASSES[-1]:
            raise RuntimeError(
                f"pair-pass normalization drifted: {updates_per_view}")
        fold_results[fold_name] = {
            "report": str(report_path.relative_to(ROOT)),
            "log": str(log_path.relative_to(ROOT)),
            "train_groups": list(split["train"]),
            "validation_groups": list(split["validation"]),
            "horizons": by_horizon,
        }
        print(json.dumps({
            "fold": fold_name,
            "status": report["status"],
            "horizons": by_horizon,
        }), flush=True)

    common_eligible = [
        horizon for horizon in HORIZONS
        if all(result["horizons"][horizon]["eligible"]
               for result in fold_results.values())
    ]
    selected_horizon = min(common_eligible) if common_eligible else None
    selected_pair_passes = (
        selected_horizon // STATE_REPLAYS_PER_PAIR_PASS
        if selected_horizon is not None else None)
    result = {
        "status": "PASS" if selected_horizon is not None else "NO_GO",
        "purpose": preregistration["purpose"],
        "architecture": preregistration["architecture"],
        "preregistration": str(
            (OUTPUT / "preregistration.json").relative_to(ROOT)),
        "pair_passes": list(PAIR_PASSES),
        "state_replay_horizons": list(HORIZONS),
        "common_eligible_horizons": common_eligible,
        "selected_pair_passes": selected_pair_passes,
        "selected_screen_state_replays": selected_horizon,
        "formal_state_replays_formula": (
            "selected_pair_passes * 24 train groups * 2 views * 2 states"),
        "selected_formal_state_replays": (
            selected_pair_passes * 24 * 2 * 2
            if selected_pair_passes is not None else None),
        "folds": fold_results,
        **balance,
        "next_gate": (
            "prepare and encode the eight locked holdout groups exactly once"
            if selected_horizon is not None else
            "stop before holdout access; revise structure or training objective"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if selected_horizon is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
