"""Execute the immutable V4.1 two-fold selection and final-fit workflow.

This entry point is intentionally fail-closed:

* it accepts no tunable command-line arguments;
* it reuses only the receipted N00--N15 cache and the canonical V4-k5
  direct-restore checkpoint;
* A->B and B->A each use exactly 128 state replays / 64 optimizer updates;
* both independently recomputed latent and RGB fold gates must PASS before
  the all-16-group 256-replay / 128-update final fit can start;
* that refit must then PASS the same frozen metrics on fixed A and B
  non-selective sanity partitions before it can be frozen;
* every output path is new, and an interrupted output is never resumed; and
* ``blind_unlock.json`` is written only after the independent frozen-training
  verifier has completed successfully.

The sealed Z00--Z07 payloads are never opened or indexed by this process.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import run_minecraft_collection_v4 as collection_v4
import run_minecraft_collection_v4_1 as collection_v41
import verify_v41_frozen_training as frozen


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
PLAN = ROOT / "outputs/minecraft_collection_v4_1/plan.json"
PREREGISTRATION = ROOT / "outputs/minecraft_collection_v4_1/preregistration.json"
COLLECTION_LOCK = ROOT / (
    "outputs/minecraft_collection_v4_1/training_collection_lock.json")
DATASET_ROOT = ROOT / "outputs/minecraft_collection_v4_1/training/dataset"
DATASET_MANIFEST = DATASET_ROOT / "dataset_source_manifest.json"
WORKFLOW_OUTPUT = ROOT / (
    "outputs/minecraft_collection_v4_1/training/token_mixing_v41_twofold")
BLIND_UNLOCK = ROOT / "outputs/minecraft_collection_v4_1/blind_unlock.json"
BLIND_GATE_LOCK = ROOT / "outputs/minecraft_collection_v4_1/blind_gate_lock.json"
VERIFY_SCRIPT = ROOT / "verify_v41_frozen_training.py"
TRAINER = ROOT / "train_spatial_adapter_onpolicy_multiview.py"
LATENT_EVALUATOR = ROOT / "eval_spatial_adapter_v41_latent.py"
RGB_EVALUATOR = ROOT / "eval_spatial_adapter_v41_rgb.py"
RGB_BACKEND = ROOT / "eval_token_mixing_v4_2_formal_rgb.py"
WARMSTART = ROOT / frozen.FROZEN_MODEL_INPUTS["warmstart"]["path"]
BLIND_GROUPS = tuple(f"Z{index:02d}" for index in range(8))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON artifact is not an object: {path}")
    return value


def project_relative(path: Path) -> str:
    candidate = path
    if candidate.is_symlink() or not candidate.is_file():
        raise RuntimeError(f"required project file is missing or symbolic: {path}")
    resolved = candidate.resolve(strict=True)
    try:
        relative = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError(f"artifact escapes the project root: {path}") from error
    if (ROOT / relative).resolve(strict=True) != resolved:
        raise RuntimeError(f"artifact path is not canonical: {path}")
    return relative


def artifact_record(path: Path) -> dict:
    relative = project_relative(path)
    return {"path": relative, "sha256": file_sha256(ROOT / relative)}


def write_new_json(path: Path, value: object) -> None:
    """Create one JSON file exclusively; partial files remain quarantined."""
    encoded = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"refusing to overwrite workflow artifact: {path}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def clean_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("SPATIAL_ADAPTER_")
    }
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    if extra:
        environment.update(extra)
    return environment


def run_logged(
        label: str, command: list[str], log_path: Path,
        *, environment: dict[str, str] | None = None,
) -> None:
    """Run one fixed subprocess while teeing auditable progress to a new log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() or log_path.is_symlink():
        raise RuntimeError(f"subprocess log is not new: {log_path}")
    print(json.dumps({"stage": label, "status": "START"}), flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        log.write(json.dumps({"argv": command}, ensure_ascii=False) + "\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment or clean_environment(),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=1)
        try:
            if process.stdout is None:
                raise RuntimeError(f"subprocess output pipe is missing: {label}")
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{label}] {line}", end="", flush=True)
            returncode = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            log.flush()
            os.fsync(log.fileno())
    if returncode != 0:
        raise RuntimeError(
            f"{label} failed with return code {returncode}; inspect {log_path}")
    print(json.dumps({"stage": label, "status": "PASS"}), flush=True)


def snapshot_files(paths: list[Path]) -> dict[str, str]:
    snapshot = {}
    for path in paths:
        relative = project_relative(path)
        if relative in snapshot:
            raise RuntimeError(f"duplicate immutable workflow input: {relative}")
        snapshot[relative] = file_sha256(path)
    return snapshot


def assert_snapshot(snapshot: dict[str, str]) -> None:
    for relative, expected in snapshot.items():
        path = ROOT / relative
        if (project_relative(path) != relative
                or file_sha256(path) != expected):
            raise RuntimeError(f"workflow input changed during execution: {relative}")


def derive_partitions(plan: dict) -> tuple[dict[str, list[str]], list[str]]:
    train = [
        row for row in plan.get("groups", [])
        if row.get("role") == collection_v41.TRAIN_ROLE]
    blind = [
        row for row in plan.get("groups", [])
        if row.get("role") == collection_v41.BLIND_ROLE]
    folds = {
        fold: sorted(row["group_id"] for row in train if row.get("fold") == fold)
        for fold in ("A", "B")
    }
    blind_ids = sorted(row["group_id"] for row in blind)
    if (folds != {
            "A": [f"N{index:02d}" for index in range(8)],
            "B": [f"N{index:02d}" for index in range(8, 16)],
            }
            or blind_ids != list(BLIND_GROUPS)
            or any(row.get("status") != "PENDING" for row in blind)
            or any(
                row.get("status") != "PENDING"
                or any(field in row for field in ("session", "report", "receipt"))
                for row in plan.get("episodes", [])
                if row.get("role") == collection_v41.BLIND_ROLE)):
        raise RuntimeError("formal folds or untouched sealed-blind partition changed")
    return folds, blind_ids


def validate_dataset(
        plan: dict, collection_record: dict, folds: dict[str, list[str]],
        blind_ids: list[str],
) -> tuple[dict, dict]:
    collection = load_json(COLLECTION_LOCK)
    dataset_record = artifact_record(DATASET_MANIFEST)
    seen = {
        PLAN.resolve(strict=True), COLLECTION_LOCK.resolve(strict=True),
        DATASET_MANIFEST.resolve(strict=True),
    }
    summary = frozen.validate_dataset_manifest(
        DATASET_MANIFEST, dataset_record, collection_record, collection,
        folds, blind_ids, seen)
    fixed_manifest = DATASET_ROOT / "multiview_manifest.jsonl"
    fixed_latents = DATASET_ROOT / "multiview_latents.pt"
    if (summary["prepared_manifest_sha256"] != file_sha256(fixed_manifest)
            or summary["cached_latents_sha256"] != file_sha256(fixed_latents)):
        raise RuntimeError("verified dataset is not the trainer's fixed V4.1 cache")
    if plan.get("protocol", {}).get("training_selection_policy") != frozen.POLICY:
        raise RuntimeError("formal plan no longer contains the frozen training policy")
    return dataset_record, summary


def preflight() -> dict:
    for path in (WORKFLOW_OUTPUT, BLIND_UNLOCK, BLIND_GATE_LOCK):
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"new-output prerequisite failed: {path}")
    if (not PYTHON.is_file() or not os.access(PYTHON, os.X_OK)
            or DATASET_ROOT.is_symlink() or not DATASET_ROOT.is_dir()):
        raise RuntimeError("project Python or the canonical V4.1 dataset is unavailable")
    sealed_root = ROOT / (
        "minecraft_recorder_mod/run/oasis_recorder/sessions/v41_sealed_blind")
    if sealed_root.exists() and (
            not sealed_root.is_dir() or any(sealed_root.iterdir())):
        raise RuntimeError("sealed-blind session namespace is not physically untouched")

    with collection_v41.installed():
        plan = collection_v4.initialize("formal", allow_create=False)
        collection_record = collection_v41.training_collection_lock(
            plan, create=False)
    if collection_record.get("path") != project_relative(COLLECTION_LOCK):
        raise RuntimeError("training collection lock moved from its canonical path")
    folds, blind_ids = derive_partitions(plan)
    dataset_record, dataset_summary = validate_dataset(
        plan, collection_record, folds, blind_ids)
    frozen_inputs = frozen.verify_frozen_model_inputs()
    if (frozen_inputs.get("status") != "PASS"
            or frozen_inputs.get("frozen_model_inputs")
            != frozen.FROZEN_MODEL_INPUTS
            or frozen_inputs.get("frozen_model_inputs_root_sha256")
            != frozen.FROZEN_MODEL_INPUTS_ROOT_SHA256):
        raise RuntimeError("canonical frozen model inputs did not PASS deep verification")

    immutable_paths = [
        PLAN, PREREGISTRATION, COLLECTION_LOCK, DATASET_MANIFEST,
        DATASET_ROOT / "multiview_manifest.jsonl",
        DATASET_ROOT / "multiview_tensors.pt",
        DATASET_ROOT / "multiview_latents.pt", VERIFY_SCRIPT, RGB_BACKEND,
        *(
            ROOT / path
            for path in frozen.EXPECTED_PREPROCESSING_CODE_PATHS.values()),
        *(
            ROOT / path
            for path in frozen.EXPECTED_TRAINING_CODE_PATHS.values()),
    ]
    snapshot = snapshot_files(immutable_paths)
    return {
        "plan": plan,
        "collection_record": collection_record,
        "folds": folds,
        "blind_ids": blind_ids,
        "dataset_record": dataset_record,
        "dataset_summary": dataset_summary,
        "snapshot": snapshot,
    }


def trainer_environment(
        output: Path, train_groups: list[str], evaluation_groups: list[str],
        *, final_fit: bool,
) -> dict[str, str]:
    config = frozen.POLICY["execution"]["training_configuration"]
    state_replays = (
        frozen.POLICY["final_state_replays"] if final_fit
        else frozen.POLICY["fold_state_replays"])
    validate_every = (
        config["final_fit_validate_every"] if final_fit
        else config["fold_validate_every"])
    values = {
        "SPATIAL_ADAPTER_MULTIVIEW_SOURCE": DATASET_ROOT.relative_to(ROOT).as_posix(),
        "SPATIAL_ADAPTER_MULTIVIEW_INPUT": WARMSTART.relative_to(ROOT).as_posix(),
        "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT": output.relative_to(ROOT).as_posix(),
        "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS": ",".join(train_groups),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS": ",".join(evaluation_groups),
        "SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS": ",".join(BLIND_GROUPS),
        "SPATIAL_ADAPTER_MULTIVIEW_FINAL_FIT_MODE": "1" if final_fit else "0",
        "SPATIAL_ADAPTER_MULTIVIEW_V41_LOCKED": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT": (
            "0" if final_fit else "1"),
        "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_GRADIENT_DIAGNOSTICS": "0",
        "SPATIAL_ADAPTER_MULTIVIEW_FREEZE_TOKEN_NORM_AFFINE": "1",
        "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3": "0",
        "SPATIAL_ADAPTER_MULTIVIEW_MIXER_KERNEL_SIZE": str(
            config["mixer_kernel_size"]),
        "SPATIAL_ADAPTER_MULTIVIEW_STEPS": str(state_replays),
        "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY": str(validate_every),
        "SPATIAL_ADAPTER_MULTIVIEW_LR": str(config["learning_rate"]),
        "SPATIAL_ADAPTER_MULTIVIEW_INITIAL_GATE": str(config["initial_gate"]),
        "SPATIAL_ADAPTER_MULTIVIEW_OUTSIDE_LOSS_WEIGHT": str(
            config["outside_loss_weight"]),
        "SPATIAL_ADAPTER_MULTIVIEW_PIXEL_LOSS_WEIGHT": str(
            config["pixel_loss_weight"]),
        "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION": str(
            config["minimum_loss_reduction"]),
        "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_LOSS_WEIGHT": str(
            config["destroyed_loss_weight"]),
        "SPATIAL_ADAPTER_MULTIVIEW_INTACT_LOSS_WEIGHT": str(
            config["intact_loss_weight"]),
        "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_MAX_MULTIPLIER": str(
            config["destroyed_pixel_max_multiplier"]),
        "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_AREA_START": str(
            config["destroyed_pixel_area_start"]),
        "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_AREA_FULL": str(
            config["destroyed_pixel_area_full"]),
        "SPATIAL_ADAPTER_MULTIVIEW_SUPERVISION_TIMESTEPS": ",".join(
            str(value) for value in config["supervision_timesteps"]),
        "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO": "0",
    }
    return clean_environment(values)


def validate_trainer_result(
        name: str, report: dict, checkpoint: Path,
        train_groups: list[str], evaluation_groups: list[str],
        dataset_summary: dict, *, final_fit: bool,
) -> tuple[int, int]:
    config = frozen.POLICY["execution"]["training_configuration"]
    expected_replays = (
        frozen.POLICY["final_state_replays"] if final_fit
        else frozen.POLICY["fold_state_replays"])
    expected_updates = (
        frozen.POLICY["final_optimizer_steps"] if final_fit
        else frozen.POLICY["fold_optimizer_steps"])
    manifest = report.get("manifest", {})
    if (report.get("schema") != "oasis_v41_locked_trainer_report"
            or report.get("schema_version") != 1
            or report.get("status") != "PASS"
            or report.get("adapter_parameters") != config["adapter_parameters"]
            or report.get("trainable_adapter_parameters")
            != config["trainable_parameters"]
            or manifest.get("input_checkpoint")
            != frozen.FROZEN_MODEL_INPUTS["warmstart"]["path"]
            or manifest.get("input_checkpoint_sha256")
            != frozen.FROZEN_MODEL_INPUTS["warmstart"]["sha256"]
            or manifest.get("source_manifest_sha256")
            != dataset_summary["prepared_manifest_sha256"]
            or manifest.get("source_latents_sha256")
            != dataset_summary["cached_latents_sha256"]
            or manifest.get("initialization_policy") != "direct checkpoint restore"
            or manifest.get("initial_module_sha256")
            != config["initial_module_sha256"]
            or manifest.get("train_groups") != train_groups
            or manifest.get("validation_groups") != evaluation_groups
            or manifest.get("state_replays") != expected_replays
            or manifest.get("optimizer_steps") != expected_updates
            or manifest.get("final_fit_mode") is not final_fit
            or manifest.get("blind_groups") != list(BLIND_GROUPS)
            or manifest.get("blind_group_payloads_indexed") != []):
        raise RuntimeError(f"locked trainer result changed: {name}")
    count = frozen.checkpoint_parameter_count(
        checkpoint, expected_blind_groups=list(BLIND_GROUPS))
    if count != config["adapter_parameters"]:
        raise RuntimeError(f"Adapter parameter count changed: {name}: {count}")
    return expected_replays, expected_updates


def run_training(
        name: str, train_groups: list[str], evaluation_groups: list[str],
        dataset_summary: dict, *, final_fit: bool,
) -> dict:
    run_root = WORKFLOW_OUTPUT / "runs" / name
    trainer_output = run_root / "trainer"
    if run_root.exists() or run_root.is_symlink():
        raise RuntimeError(f"training run output is not new: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    run_logged(
        f"train.{name}", [str(PYTHON), str(TRAINER)],
        run_root / "train.log",
        environment=trainer_environment(
            trainer_output, train_groups, evaluation_groups,
            final_fit=final_fit))
    report_path = trainer_output / "report.json"
    checkpoint_path = trainer_output / "onpolicy_multiview_adapter.pt"
    report = load_json(report_path)
    replays, updates = validate_trainer_result(
        name, report, checkpoint_path, train_groups, evaluation_groups,
        dataset_summary, final_fit=final_fit)
    return {
        "record": {
            "train_groups": train_groups,
            "evaluation_groups": evaluation_groups,
            "state_replays": replays,
            "optimizer_steps": updates,
            "initial_module_sha256": frozen.POLICY["execution"][
                "training_configuration"]["initial_module_sha256"],
            "trainer_report": artifact_record(report_path),
            "checkpoint": artifact_record(checkpoint_path),
        },
        "checkpoint_path": checkpoint_path,
    }


def run_fold_evaluation(
        name: str, train_groups: list[str], evaluation_groups: list[str],
        checkpoint: Path, dataset_summary: dict,
) -> tuple[dict, dict]:
    evidence_root = WORKFLOW_OUTPUT / "evidence" / name
    if evidence_root.exists() or evidence_root.is_symlink():
        raise RuntimeError(f"fold evidence output is not new: {evidence_root}")
    evidence_root.mkdir(parents=True, exist_ok=False)
    latent_path = evidence_root / "latent.json"
    rgb_path = evidence_root / "rgb.json"
    backend_output = evidence_root / "rgb_backend"
    groups_csv = ",".join(evaluation_groups)
    run_logged(
        f"latent.{name}", [
            str(PYTHON), str(LATENT_EVALUATOR),
            "--source", str(DATASET_ROOT),
            "--baseline-checkpoint", str(WARMSTART),
            "--checkpoint", str(checkpoint),
            "--groups", groups_csv,
            "--seed", str(frozen.POLICY["execution"][
                "latent_evaluation"]["seed"]),
            "--output", str(latent_path),
        ], evidence_root / "latent.log", environment=clean_environment())
    run_logged(
        f"rgb.{name}", [
            str(PYTHON), str(RGB_EVALUATOR),
            "--source", str(DATASET_ROOT),
            "--checkpoint", str(checkpoint),
            "--evaluation-groups", groups_csv,
            "--reference-groups", ",".join(train_groups),
            "--backend-output", str(backend_output),
            "--output", str(rgb_path),
        ], evidence_root / "rgb.log", environment=clean_environment())
    rgb_payload = load_json(rgb_path)
    backend = rgb_payload.get("backend", {})
    backend_report_record = {
        "path": backend.get("report_path"),
        "sha256": backend.get("report_sha256"),
    }
    if (not isinstance(backend, dict)
            or set(backend) != {
                "path", "sha256", "report_path", "report_sha256", "returncode"}
            or backend.get("returncode") != 0
            or not all(isinstance(value, str) and value
                       for value in backend_report_record.values())):
        raise RuntimeError(f"frozen RGB backend did not PASS: {name}")
    backend_report_path = ROOT / backend_report_record["path"]
    if (artifact_record(backend_report_path) != backend_report_record
            or load_json(backend_report_path).get("status") != "PASS"):
        raise RuntimeError(f"frozen RGB backend report did not PASS: {name}")
    checkpoint_record = artifact_record(checkpoint)
    metrics = frozen.recompute_fold_metrics(
        name, evaluation_groups, latent_path, rgb_path,
        expected_lineage={
            "source_manifest_sha256": dataset_summary[
                "prepared_manifest_sha256"],
            "source_latents_sha256": dataset_summary[
                "cached_latents_sha256"],
            "baseline_checkpoint_sha256": frozen.FROZEN_MODEL_INPUTS[
                "warmstart"]["sha256"],
            "checkpoint_sha256": checkpoint_record["sha256"],
            "reference_groups": train_groups,
            "seed": frozen.POLICY["execution"]["training_configuration"]["seed"],
            "rgb_backend_path": RGB_BACKEND.relative_to(ROOT).as_posix(),
            "rgb_backend_sha256": file_sha256(RGB_BACKEND),
        })
    if metrics.get("pass") is not True:
        raise RuntimeError(f"independently recomputed fold did not PASS: {name}")
    evidence = {
        "train_groups": train_groups,
        "evaluation_groups": evaluation_groups,
        "checkpoint": checkpoint_record,
        "latent_evidence": artifact_record(latent_path),
        "rgb_evidence": artifact_record(rgb_path),
    }
    print(json.dumps({"fold": name, "metrics": metrics}, indent=2), flush=True)
    return evidence, metrics


def revalidate_preflight(preflight_state: dict) -> None:
    assert_snapshot(preflight_state["snapshot"])
    with collection_v41.installed():
        plan = collection_v4.initialize("formal", allow_create=False)
        collection_record = collection_v41.training_collection_lock(
            plan, create=False)
    folds, blind_ids = derive_partitions(plan)
    dataset_record, summary = validate_dataset(
        plan, collection_record, folds, blind_ids)
    if (collection_record != preflight_state["collection_record"]
            or folds != preflight_state["folds"]
            or blind_ids != preflight_state["blind_ids"]
            or dataset_record != preflight_state["dataset_record"]
            or summary != preflight_state["dataset_summary"]):
        raise RuntimeError("formal source provenance changed during training")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the fixed V4.1 two-fold workflow; no tunables are accepted.")
    parser.parse_args()
    state = preflight()
    WORKFLOW_OUTPUT.mkdir(parents=True, exist_ok=False)
    assert_snapshot(state["snapshot"])

    folds = state["folds"]
    dataset_summary = state["dataset_summary"]
    run_results = {}
    fold_evidence = {}
    fold_metrics = {}
    directions = {
        "A_to_B": (folds["A"], folds["B"]),
        "B_to_A": (folds["B"], folds["A"]),
    }
    for name, (train_groups, evaluation_groups) in directions.items():
        assert_snapshot(state["snapshot"])
        result = run_training(
            name, train_groups, evaluation_groups, dataset_summary,
            final_fit=False)
        run_results[name] = result["record"]
        evidence, metrics = run_fold_evaluation(
            name, train_groups, evaluation_groups,
            result["checkpoint_path"], dataset_summary)
        if evidence["checkpoint"] != result["record"]["checkpoint"]:
            raise RuntimeError(f"fold checkpoint changed during evaluation: {name}")
        fold_evidence[name] = evidence
        fold_metrics[name] = metrics
        assert_snapshot(state["snapshot"])

    if not all(metrics.get("pass") is True for metrics in fold_metrics.values()):
        raise RuntimeError("ALL_FOLDS_MUST_PASS gate was not satisfied")

    final_result = run_training(
        "final_fit", folds["A"] + folds["B"], [], dataset_summary,
        final_fit=True)
    run_results["final_fit"] = final_result["record"]

    final_checkpoint_record = final_result["record"]["checkpoint"]
    sanity_evaluations = {}
    sanity_metrics = {}
    sanity_partitions = {
        "final_on_A": (folds["B"], folds["A"]),
        "final_on_B": (folds["A"], folds["B"]),
    }
    for name, (reference_groups, evaluation_groups) in sanity_partitions.items():
        evidence, metrics = run_fold_evaluation(
            name, reference_groups, evaluation_groups,
            final_result["checkpoint_path"], dataset_summary)
        if evidence["checkpoint"] != final_checkpoint_record:
            raise RuntimeError(
                f"final-fit checkpoint changed during sanity evaluation: {name}")
        sanity_evaluations[name] = {
            "reference_groups": reference_groups,
            "evaluation_groups": evaluation_groups,
            "latent_evidence": evidence["latent_evidence"],
            "rgb_evidence": evidence["rgb_evidence"],
        }
        sanity_metrics[name] = metrics
    if not all(
            metrics.get("pass") is True for metrics in sanity_metrics.values()):
        raise RuntimeError("final-fit ALL_PARTITIONS_MUST_PASS gate failed")
    final_sanity = {
        "schema": "oasis_v41_final_fit_sanity_evidence",
        "schema_version": 1,
        "rule": "ALL_PARTITIONS_MUST_PASS",
        "checkpoint": final_checkpoint_record,
        "evaluations": sanity_evaluations,
        "metrics": sanity_metrics,
        "status": "PASS",
    }
    final_sanity_path = WORKFLOW_OUTPUT / "final_fit_sanity.json"
    write_new_json(final_sanity_path, final_sanity)
    final_sanity_record = artifact_record(final_sanity_path)
    revalidate_preflight(state)
    for name, run in run_results.items():
        for field in ("trainer_report", "checkpoint"):
            record = run[field]
            if artifact_record(ROOT / record["path"]) != record:
                raise RuntimeError(
                    f"frozen training artifact changed before provenance: "
                    f"{name}.{field}")

    code = {
        name: artifact_record(ROOT / path)
        for name, path in frozen.EXPECTED_TRAINING_CODE_PATHS.items()
    }
    provenance = {
        "schema": "oasis_v41_training_provenance",
        "schema_version": 1,
        "dataset_source_manifest": state["dataset_record"],
        "model_inputs": copy.deepcopy(frozen.FROZEN_MODEL_INPUTS),
        "configuration": copy.deepcopy(
            frozen.POLICY["execution"]["training_configuration"]),
        "runs": run_results,
        "code": code,
    }
    provenance_path = WORKFLOW_OUTPUT / "training_provenance.json"
    write_new_json(provenance_path, provenance)
    provenance_record = artifact_record(provenance_path)

    selection = {
        "schema": "oasis_v41_selection_report",
        "schema_version": 1,
        "dataset_source_manifest": state["dataset_record"],
        "training_provenance": provenance_record,
        "thresholds": copy.deepcopy(frozen.POLICY),
        "final_checkpoint": final_checkpoint_record,
        "fold_evidence": fold_evidence,
        "final_fit_sanity": final_sanity_record,
    }
    selection_path = WORKFLOW_OUTPUT / "selection_report.json"
    write_new_json(selection_path, selection)
    selection_record = artifact_record(selection_path)

    manifest = {
        "schema": "oasis_v41_frozen_model_manifest",
        "schema_version": 1,
        "training_collection_lock": state["collection_record"],
        "dataset_source_manifest": state["dataset_record"],
        "training_provenance": provenance_record,
        "selection_report": selection_record,
        "final_checkpoint": final_checkpoint_record,
        "final_fit_sanity": final_sanity_record,
    }
    manifest_path = WORKFLOW_OUTPUT / "frozen_model_manifest.json"
    write_new_json(manifest_path, manifest)
    manifest_record = artifact_record(manifest_path)

    verify_report_path = WORKFLOW_OUTPUT / "frozen_training_verification.json"
    run_logged(
        "verify.frozen_training", [
            str(PYTHON), str(VERIFY_SCRIPT),
            "--plan", str(PLAN),
            "--training-collection-lock", str(COLLECTION_LOCK),
            "--manifest", str(manifest_path),
            "--output", str(verify_report_path),
        ], WORKFLOW_OUTPUT / "frozen_training_verification.log",
        environment=clean_environment())
    verification = load_json(verify_report_path)
    if (verification.get("status") != "PASS"
            or verification.get("fold_metrics") != fold_metrics):
        raise RuntimeError("independent frozen-training verification changed")
    if artifact_record(final_sanity_path) != final_sanity_record:
        raise RuntimeError("final-fit sanity evidence changed after verification")
    assert_snapshot(state["snapshot"])

    unlock = {
        "schema_version": 1,
        "collection_design_sha256": state["plan"]["design_sha256"],
        "episode_design_sha256": state["plan"]["episode_design_sha256"],
        "protocol_sha256": collection_v4.canonical_sha256(
            state["plan"]["protocol"]),
        "preregistration_sha256": file_sha256(PREREGISTRATION),
        "training_collection_lock": state["collection_record"],
        "frozen_model_inputs": copy.deepcopy(frozen.FROZEN_MODEL_INPUTS),
        "frozen_model_inputs_root_sha256": (
            frozen.FROZEN_MODEL_INPUTS_ROOT_SHA256),
        "frozen_model_manifest": manifest_record,
    }
    write_new_json(BLIND_UNLOCK, unlock)
    summary = {
        "status": "PASS",
        "fold_metrics": fold_metrics,
        "training_provenance": provenance_record,
        "selection_report": selection_record,
        "frozen_model_manifest": manifest_record,
        "final_fit_sanity": final_sanity_record,
        "verification_report": artifact_record(verify_report_path),
        "blind_unlock": artifact_record(BLIND_UNLOCK),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
