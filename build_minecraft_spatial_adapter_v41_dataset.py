"""Build the receipt-bound V4.1 training dataset index and final manifest.

This script has two deliberately separate stages.  ``source`` runs only after
the immutable training collection lock exists and indexes the 48 receipted
N00--N15 episodes.  ``finalize`` runs after preparation and VAE encoding and
binds every produced artifact into the dataset source manifest consumed by the
frozen-training verifier.

No calibration, failed-V4, or sealed-blind path is opened by this producer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from verify_v41_frozen_model_inputs import EXPECTED_FROZEN_MODEL_INPUTS


ROOT = Path(__file__).resolve().parent
FORMAL_ROOT = ROOT / "outputs/minecraft_collection_v4_1"
DATASET_ROOT = FORMAL_ROOT / "training/dataset"
COLLECTION_LOCK = FORMAL_ROOT / "training_collection_lock.json"
SOURCE_INDEX = DATASET_ROOT / "source_index.jsonl"
SOURCE_REPORT = DATASET_ROOT / "source_build_report.json"
PREPARED_MANIFEST = DATASET_ROOT / "multiview_manifest.jsonl"
TENSORS = DATASET_ROOT / "multiview_tensors.pt"
LATENTS = DATASET_ROOT / "multiview_latents.pt"
PREPARATION_REPORT = DATASET_ROOT / "preparation_report.json"
ENCODING_REPORT = DATASET_ROOT / "latent_encoding_report.json"
DATASET_MANIFEST = DATASET_ROOT / "dataset_source_manifest.json"

GROUP_IDS = tuple(f"N{index:02d}" for index in range(16))
SCENARIOS = ("attack_miss", "break_revisit", "no_attack_revisit")
VIEW_IDS = ("initial_clean", "stable_revisit")
SELECTION_POLICY = {
    "initial_clean": (
        "last zero-action RGB observation at the initial camera before scripted "
        "motion, at least 8 RGB observations after the first destroyed observation"
    ),
    "stable_revisit": "maximum tick in the validated stable_revisit_ticks set",
}
EXPECTED_EXCLUDED = {
    "v41_calibration_group_ids": [f"R{index:02d}" for index in range(10)],
    "failed_v4_group_ids": ["T00"],
    "sealed_blind_group_ids": [f"Z{index:02d}" for index in range(8)],
}
PREPROCESSING_CODE = {
    "builder": "build_minecraft_spatial_adapter_v41_dataset.py",
    "preparation": "prepare_minecraft_spatial_adapter_multiview_v41.py",
    "encoder": "encode_minecraft_spatial_adapter_multiview_v41.py",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON artifact is not an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise RuntimeError(f"JSONL row is not an object: {path}:{line_number}")
        rows.append(row)
    return rows


def project_file(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise RuntimeError(f"non-relative project artifact: {label}")
    candidate = ROOT / value
    if candidate.is_symlink():
        raise RuntimeError(f"symbolic-link artifact: {label}")
    path = candidate.resolve(strict=True)
    if (not path.is_file()
            or path.relative_to(ROOT.resolve()).as_posix() != value):
        raise RuntimeError(f"non-canonical project artifact: {label}")
    return path


def verified_artifact(record: object, label: str) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise RuntimeError(f"invalid artifact record: {label}")
    path = project_file(record["path"], label)
    if file_sha256(path) != record["sha256"]:
        raise RuntimeError(f"artifact digest changed: {label}")
    return path


def artifact_record(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"artifact is missing or invalid: {path}")
    resolved = path.resolve(strict=True)
    relative = resolved.relative_to(ROOT.resolve()).as_posix()
    return {"path": relative, "sha256": file_sha256(resolved)}


def collection_record_and_payload() -> tuple[dict, dict]:
    if COLLECTION_LOCK.is_symlink() or not COLLECTION_LOCK.is_file():
        raise RuntimeError("immutable V4.1 training collection lock is missing")
    lock = load_json(COLLECTION_LOCK)
    without_root = {key: value for key, value in lock.items()
                    if key != "locked_root_sha256"}
    receipts = lock.get("training_receipts")
    if (lock.get("schema_version") != 1
            or lock.get("training_group_ids") != list(GROUP_IDS)
            or lock.get("excluded_sources") != EXPECTED_EXCLUDED
            or lock.get("frozen_model_inputs") != EXPECTED_FROZEN_MODEL_INPUTS
            or lock.get("frozen_model_inputs_root_sha256")
            != canonical_sha256(EXPECTED_FROZEN_MODEL_INPUTS)
            or lock.get("locked_root_sha256") != canonical_sha256(without_root)
            or not isinstance(receipts, dict)
            or not isinstance(receipts.get("episodes"), list)
            or len(receipts["episodes"]) != 48
            or not isinstance(receipts.get("groups"), list)
            or len(receipts["groups"]) != 16
            or receipts.get("root_sha256") != canonical_sha256({
                "episodes": receipts.get("episodes"),
                "groups": receipts.get("groups"),
            })):
        raise RuntimeError("training collection lock identity changed")
    record = {
        "path": COLLECTION_LOCK.relative_to(ROOT).as_posix(),
        "sha256": file_sha256(COLLECTION_LOCK),
        "locked_root_sha256": lock["locked_root_sha256"],
    }
    return record, lock


def verify_session_manifest(receipt: dict, episode_id: str) -> None:
    session = receipt.get("session")
    if not isinstance(session, str) or not session:
        raise RuntimeError(f"session path is missing: {episode_id}")
    root = ROOT / session
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"session root is invalid: {episode_id}")
    root_resolved = root.resolve(strict=True)
    if root_resolved.relative_to(ROOT.resolve()).as_posix() != session:
        raise RuntimeError(f"session root is non-canonical: {episode_id}")
    manifest = receipt.get("session_manifest")
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or not files:
        raise RuntimeError(f"session receipt has no file manifest: {episode_id}")
    actual_paths = []
    total_bytes = 0
    for item in files:
        if (not isinstance(item, dict)
                or set(item) != {"path", "size", "sha256"}
                or not isinstance(item["path"], str)
                or not item["path"]):
            raise RuntimeError(f"invalid session file record: {episode_id}")
        candidate = root / item["path"]
        if candidate.is_symlink():
            raise RuntimeError(f"session file is a symlink: {episode_id}:{item['path']}")
        path = candidate.resolve(strict=True)
        if (not path.is_file() or not path.is_relative_to(root_resolved)
                or path.relative_to(root_resolved).as_posix() != item["path"]
                or path.stat().st_size != item["size"]
                or file_sha256(path) != item["sha256"]):
            raise RuntimeError(f"receipted session file changed: {episode_id}:{item['path']}")
        actual_paths.append(item["path"])
        total_bytes += item["size"]
    disk_paths = []
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise RuntimeError(f"invalid entry in receipted session: {episode_id}:{path}")
        if path.is_file():
            disk_paths.append(path.relative_to(root).as_posix())
    disk_paths.sort()
    if (actual_paths != sorted(actual_paths) or disk_paths != actual_paths
            or manifest.get("file_count") != len(files)
            or manifest.get("total_bytes") != total_bytes
            or manifest.get("tree_sha256") != canonical_sha256(files)):
        raise RuntimeError(f"receipted session tree changed: {episode_id}")


def _write_new_bytes(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    if pending.exists() or pending.is_symlink():
        raise RuntimeError(f"partial artifact already exists: {pending}")
    try:
        with pending.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(path)
    except Exception:
        pending.unlink(missing_ok=True)
        raise


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def _jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                   allow_nan=False) + "\n"
        for row in rows).encode("utf-8")


def build_source_index() -> dict:
    collection_record, lock = collection_record_and_payload()
    if DATASET_ROOT.exists() and DATASET_ROOT.is_symlink():
        raise RuntimeError("dataset root cannot be a symbolic link")
    if DATASET_ROOT.exists() and any(DATASET_ROOT.iterdir()):
        raise RuntimeError("source stage requires a pristine dataset root")
    for path in (SOURCE_INDEX, SOURCE_REPORT, DATASET_MANIFEST):
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"source stage is not pristine: {path}")

    receipts = lock["training_receipts"]
    episode_locks = {row.get("episode_id"): row
                     for row in receipts.get("episodes", [])}
    group_locks = {row.get("group_id"): row
                   for row in receipts.get("groups", [])}
    expected_episodes = {
        f"{group_id}_{scenario}" for group_id in GROUP_IDS
        for scenario in SCENARIOS}
    if (set(episode_locks) != expected_episodes
            or set(group_locks) != set(GROUP_IDS)
            or len(episode_locks) != 48 or len(group_locks) != 16):
        raise RuntimeError("training receipt index is not exactly N00--N15")

    folds: dict[str, list[str]] = {"A": [], "B": []}
    group_receipts: dict[str, dict] = {}
    for group_id in GROUP_IDS:
        item = group_locks[group_id]
        receipt_path = verified_artifact(
            {"path": item.get("path"), "sha256": item.get("sha256")},
            f"group receipt {group_id}")
        receipt = load_json(receipt_path)
        report_path = verified_artifact({
            "path": receipt.get("group_report"),
            "sha256": receipt.get("group_report_sha256"),
        }, f"group report {group_id}")
        report = load_json(report_path)
        fold = report.get("group", {}).get("fold")
        if (receipt.get("group_id") != group_id
                or report.get("status") != "PASS"
                or report.get("group_id") != group_id
                or fold not in folds):
            raise RuntimeError(f"invalid receipted training group: {group_id}")
        expected = {
            f"{group_id}_{scenario}" for scenario in SCENARIOS}
        actual = {row.get("episode_id")
                  for row in receipt.get("episode_receipts", [])}
        if (actual != expected
                or len(receipt.get("episode_receipts", [])) != len(SCENARIOS)):
            raise RuntimeError(f"group receipt triplet changed: {group_id}")
        folds[fold].append(group_id)
        group_receipts[group_id] = receipt
    for fold in folds:
        folds[fold].sort()
        if len(folds[fold]) != 8:
            raise RuntimeError(f"training fold {fold} is not balanced")

    rows = []
    for group_id in GROUP_IDS:
        fold = "A" if group_id in folds["A"] else "B"
        group_receipt_items = {
            row["episode_id"]: row
            for row in group_receipts[group_id]["episode_receipts"]}
        for scenario in SCENARIOS:
            episode_id = f"{group_id}_{scenario}"
            locked = episode_locks[episode_id]
            receipt_path = verified_artifact({
                "path": locked.get("path"), "sha256": locked.get("sha256"),
            }, f"episode receipt {episode_id}")
            receipt = load_json(receipt_path)
            grouped = group_receipt_items[episode_id]
            if (receipt.get("episode_id") != episode_id
                    or receipt.get("session_namespace") != "v41_train"
                    or locked.get("session_tree_sha256")
                    != receipt.get("session_manifest", {}).get("tree_sha256")
                    or grouped.get("scenario") != scenario
                    or grouped.get("path") != locked.get("path")
                    or grouped.get("sha256") != locked.get("sha256")
                    or grouped.get("session_tree_sha256")
                    != locked.get("session_tree_sha256")):
                raise RuntimeError(f"episode receipt lineage changed: {episode_id}")
            verify_session_manifest(receipt, episode_id)
            rows.append({
                "episode_id": episode_id,
                "group_id": group_id,
                "scenario": scenario,
                "fold": fold,
                "episode_receipt": {
                    "path": locked["path"], "sha256": locked["sha256"],
                },
                "session": receipt["session"],
                "session_tree_sha256": locked["session_tree_sha256"],
            })

    source_payload = _jsonl_bytes(rows)
    partition = {
        "training_role": "supplement_train",
        "folds": folds,
        "excluded_calibration_groups": [f"R{index:02d}" for index in range(10)],
        "excluded_failed_v4_groups": ["T00"],
        "excluded_blind_groups": [f"Z{index:02d}" for index in range(8)],
    }
    report = {
        "schema": "oasis_v41_source_build_report",
        "schema_version": 1,
        "status": "PASS",
        "training_collection_lock": collection_record,
        "partition": partition,
        "records": len(rows),
        "groups": list(GROUP_IDS),
        "source_index": {
            "path": SOURCE_INDEX.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(source_payload).hexdigest(),
        },
        "canonical_rows_sha256": canonical_sha256(rows),
        "blind_group_payloads_indexed": [],
    }
    _write_new_bytes(SOURCE_INDEX, source_payload)
    try:
        _write_new_bytes(SOURCE_REPORT, _json_bytes(report))
    except Exception:
        SOURCE_INDEX.unlink(missing_ok=True)
        raise
    return report


def finalize_manifest() -> dict:
    collection_record, _ = collection_record_and_payload()
    expected_entries = {
        SOURCE_INDEX.name, SOURCE_REPORT.name, PREPARED_MANIFEST.name,
        TENSORS.name, LATENTS.name, PREPARATION_REPORT.name,
        ENCODING_REPORT.name, "masks",
    }
    if (DATASET_ROOT.is_symlink() or not DATASET_ROOT.is_dir()
            or {path.name for path in DATASET_ROOT.iterdir()} != expected_entries):
        raise RuntimeError("dataset root contains missing or untracked preprocessing artifacts")
    source_report = load_json(SOURCE_REPORT)
    preparation = load_json(PREPARATION_REPORT)
    encoding = load_json(ENCODING_REPORT)
    source_rows = read_jsonl(SOURCE_INDEX)
    prepared_rows = read_jsonl(PREPARED_MANIFEST)
    expected_masks = {f"{row.get('pair_id')}.png" for row in prepared_rows}
    mask_root = DATASET_ROOT / "masks"
    if (mask_root.is_symlink() or not mask_root.is_dir()
            or len(expected_masks) != 32
            or {path.name for path in mask_root.iterdir()} != expected_masks
            or any(path.is_symlink() or not path.is_file()
                   for path in mask_root.iterdir())):
        raise RuntimeError("prepared mask directory contains missing or untracked artifacts")
    if (source_report.get("schema") != "oasis_v41_source_build_report"
            or source_report.get("status") != "PASS"
            or source_report.get("training_collection_lock") != collection_record
            or source_report.get("source_index") != artifact_record(SOURCE_INDEX)
            or source_report.get("canonical_rows_sha256")
            != canonical_sha256(source_rows)
            or len(source_rows) != 48
            or preparation.get("schema") != "oasis_v41_preparation_report"
            or preparation.get("status") != "PASS"
            or preparation.get("source_index") != artifact_record(SOURCE_INDEX)
            or preparation.get("prepared_manifest")
            != artifact_record(PREPARED_MANIFEST)
            or preparation.get("cached_tensors") != artifact_record(TENSORS)
            or preparation.get("prepared_rows_sha256")
            != canonical_sha256(prepared_rows)
            or len(prepared_rows) != 64
            or encoding.get("schema") != "oasis_v41_latent_encoding_report"
            or encoding.get("status") != "PASS"
            or encoding.get("prepared_manifest")
            != artifact_record(PREPARED_MANIFEST)
            or encoding.get("cached_tensors") != artifact_record(TENSORS)
            or encoding.get("cached_latents") != artifact_record(LATENTS)
            or encoding.get("vae_model_input") != EXPECTED_FROZEN_MODEL_INPUTS["vae"]):
        raise RuntimeError("preprocessing artifacts are incomplete or changed")

    code = {
        name: artifact_record(ROOT / value)
        for name, value in PREPROCESSING_CODE.items()}
    manifest = {
        "schema": "oasis_v41_dataset_source_manifest",
        "schema_version": 1,
        "training_collection_lock": collection_record,
        "partition": source_report["partition"],
        "source_index": artifact_record(SOURCE_INDEX),
        "prepared_records": {
            "manifest": artifact_record(PREPARED_MANIFEST),
            "records": 64,
            "pairs": 32,
            "views_per_group": 2,
            "view_ids": list(VIEW_IDS),
            "selection_policy": SELECTION_POLICY,
            "states_per_pair": 2,
            "canonical_rows_sha256": canonical_sha256(prepared_rows),
        },
        "cache": {
            "tensors": artifact_record(TENSORS),
            "latents": artifact_record(LATENTS),
            "prepared_rows_sha256": canonical_sha256(prepared_rows),
            "vae_model_input": EXPECTED_FROZEN_MODEL_INPUTS["vae"],
        },
        "preprocessing_code": code,
    }
    _write_new_bytes(DATASET_MANIFEST, _json_bytes(manifest))
    return {
        "status": "PASS",
        "dataset_source_manifest": artifact_record(DATASET_MANIFEST),
        "records": 64,
        "pairs": 32,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("source", "finalize"))
    args = parser.parse_args()
    result = build_source_index() if args.stage == "source" else finalize_manifest()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
