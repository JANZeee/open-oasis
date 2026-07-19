"""Merge locked v3 train-pool and holdout caches with a novelty audit."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "outputs/spatial_state_adapter_multiview_v3_train_pool"
HOLDOUT = ROOT / "outputs/spatial_state_adapter_multiview_v3_formal_holdout"
OUTPUT = ROOT / "outputs/spatial_state_adapter_multiview_v3_formal_cache"
TENSOR_KEYS = ("states", "actions", "patch_masks", "latent_masks")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(folder: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (folder / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]


def assert_source(folder: Path, expected_status_files: tuple[str, ...]) -> None:
    for filename in expected_status_files:
        report = json.loads((folder / filename).read_text(encoding="utf-8"))
        if report.get("status") != "PASS":
            raise RuntimeError(f"source gate is not PASS: {folder / filename}")


def main() -> None:
    screen_path = (
        ROOT / "outputs/token_mixing_invariant_v4_2_factorial_screen/report.json")
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    if (screen.get("status") != "PASS"
            or screen.get("selected_pair_passes") != 4
            or screen.get("selected_formal_state_replays") != 384):
        raise RuntimeError("formal training budget is not safely locked")
    assert_source(TRAIN, ("preparation_report.json", "latent_encoding_report.json"))
    assert_source(HOLDOUT, ("preparation_report.json", "latent_encoding_report.json"))
    train_records = read_records(TRAIN)
    holdout_records = read_records(HOLDOUT)
    train_groups = {record["group_id"] for record in train_records}
    holdout_groups = {record["group_id"] for record in holdout_records}
    if (len(train_records), len(train_groups)) != (96, 24):
        raise RuntimeError("train-pool cache count drifted")
    if (len(holdout_records), len(holdout_groups)) != (32, 8):
        raise RuntimeError("holdout cache count drifted")
    if train_groups & holdout_groups:
        raise RuntimeError("group leakage between train pool and holdout")
    if holdout_groups != set(screen["formal_holdout_groups"]):
        raise RuntimeError("formal holdout group contract drifted")

    train_payload = torch.load(
        TRAIN / "multiview_latents.pt", map_location="cpu", weights_only=True)
    holdout_payload = torch.load(
        HOLDOUT / "multiview_latents.pt", map_location="cpu", weights_only=True)
    scalar_keys = set(train_payload) - set(TENSOR_KEYS) - {"latents"}
    if scalar_keys != set(holdout_payload) - set(TENSOR_KEYS) - {"latents"}:
        raise RuntimeError("cache scalar metadata keys differ")
    for key in scalar_keys:
        if train_payload[key] != holdout_payload[key]:
            raise RuntimeError(f"cache scalar metadata differs: {key}")
    for records, payload, name in (
            (train_records, train_payload, "train"),
            (holdout_records, holdout_payload, "holdout")):
        if any(record["sample_index"] != index
               for index, record in enumerate(records)):
            raise RuntimeError(f"{name} sample indices are not contiguous")
        if any(payload[key].shape[0] != len(records)
               for key in TENSOR_KEYS + ("latents",)):
            raise RuntimeError(f"{name} tensor/manifest count mismatch")

    combined_records = []
    for record in train_records + holdout_records:
        combined_records.append({**record, "sample_index": len(combined_records)})
    combined = {
        key: torch.cat([train_payload[key], holdout_payload[key]], dim=0)
        for key in TENSOR_KEYS + ("latents",)
    }
    combined.update({key: train_payload[key] for key in scalar_keys})

    train_hashes = {record["rgb_sha256"] for record in train_records}
    holdout_hashes = {record["rgb_sha256"] for record in holdout_records}
    holdout_by_pair: dict[str, list[dict]] = defaultdict(list)
    for record in holdout_records:
        holdout_by_pair[record["pair_id"]].append(record)
    novel_records = sum(
        record["rgb_sha256"] not in train_hashes for record in holdout_records)
    fully_novel_pairs = sum(
        all(record["rgb_sha256"] not in train_hashes for record in records)
        for records in holdout_by_pair.values())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "multiview_manifest.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in combined_records),
        encoding="utf-8")
    torch.save(
        {key: combined[key] for key in TENSOR_KEYS}
        | {key: combined[key] for key in scalar_keys},
        OUTPUT / "multiview_tensors.pt")
    torch.save(combined, OUTPUT / "multiview_latents.pt")
    report = {
        "status": "PASS_WITH_LIMITATION",
        "claim_boundary": (
            "group-disjoint controlled compositional holdout; not an "
            "image-disjoint or new-scene holdout"),
        "selection_report": str(screen_path.relative_to(ROOT)),
        "locked_pair_passes": screen["selected_pair_passes"],
        "locked_formal_state_replays": screen["selected_formal_state_replays"],
        "records": len(combined_records),
        "train_records": len(train_records),
        "holdout_records": len(holdout_records),
        "train_groups": sorted(train_groups),
        "holdout_groups": sorted(holdout_groups),
        "group_overlap": [],
        "holdout_novelty": {
            "unique_train_rgb_hashes": len(train_hashes),
            "unique_holdout_rgb_hashes": len(holdout_hashes),
            "overlapping_unique_rgb_hashes": len(train_hashes & holdout_hashes),
            "novel_holdout_records": novel_records,
            "total_holdout_records": len(holdout_records),
            "fully_novel_holdout_pairs": fully_novel_pairs,
            "total_holdout_pairs": len(holdout_by_pair),
            "reason": (
                "same flat world/camera can produce identical intact frames; "
                "destroyed frames erase material identity and often share an "
                "identical background"),
        },
        "source_hashes": {
            "train_manifest": sha256(TRAIN / "multiview_manifest.jsonl"),
            "train_latents": sha256(TRAIN / "multiview_latents.pt"),
            "holdout_manifest": sha256(HOLDOUT / "multiview_manifest.jsonl"),
            "holdout_latents": sha256(HOLDOUT / "multiview_latents.pt"),
        },
        "artifacts": {
            "manifest": "multiview_manifest.jsonl",
            "tensors": "multiview_tensors.pt",
            "latents": "multiview_latents.pt",
        },
    }
    (OUTPUT / "merge_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
