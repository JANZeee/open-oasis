"""Encode the receipt-bound V4.1 paired RGB cache with the frozen OASIS VAE."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image

import build_minecraft_spatial_adapter_v41_dataset as build
from vae import VAE_models
from verify_v41_frozen_model_inputs import EXPECTED_FROZEN_MODEL_INPUTS


ROOT = build.ROOT
DATASET_ROOT = build.DATASET_ROOT
MANIFEST = build.PREPARED_MANIFEST
TENSORS = build.TENSORS
PREPARATION_REPORT = build.PREPARATION_REPORT
OUTPUT_LATENTS = build.LATENTS
OUTPUT_REPORT = build.ENCODING_REPORT

VAE_SPEC = EXPECTED_FROZEN_MODEL_INPUTS["vae"]
VAE_PATH = ROOT / VAE_SPEC["path"]
VAE_REGISTRY = "vit-l-20-shallow-encoder"
VAE_SCALING_FACTOR = 0.07843137255
IMAGE_SIZE_WH = (640, 360)
CONTROL_SHAPES = {
    "states": (64, 64),
    "actions": (64, 25),
    "patch_masks": (64, 9, 16),
    "latent_masks": (64, 18, 32),
}


def load_rgb(path: Path, expected_sha256: str) -> torch.Tensor:
    if build.file_sha256(path) != expected_sha256:
        raise RuntimeError(f"receipt-bound RGB changed before encoding: {path}")
    with Image.open(path) as image:
        if image.size != IMAGE_SIZE_WH:
            raise RuntimeError(f"RGB dimensions changed before encoding: {path}")
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def validate_frozen_vae() -> None:
    if (VAE_SPEC.get("registry") != VAE_REGISTRY
            or VAE_PATH.is_symlink() or not VAE_PATH.is_file()
            or VAE_PATH.resolve().relative_to(ROOT.resolve()).as_posix()
            != VAE_SPEC["path"]
            or VAE_PATH.stat().st_size != VAE_SPEC["bytes"]
            or build.file_sha256(VAE_PATH) != VAE_SPEC["sha256"]):
        raise RuntimeError("the preregistered frozen VAE input changed")


def validate_controls(payload: object, records: list[dict]) -> dict:
    expected_fields = {
        "format_version", "bridge_state_schema_version", *CONTROL_SHAPES}
    if (not isinstance(payload, dict) or set(payload) != expected_fields
            or payload.get("format_version") != 1
            or type(payload.get("format_version")) is not int
            or payload.get("bridge_state_schema_version") != 1
            or type(payload.get("bridge_state_schema_version")) is not int
            or len(records) != 64
            or [row.get("sample_index") for row in records] != list(range(64))
            or any(tuple(payload[key].shape) != shape
                   for key, shape in CONTROL_SHAPES.items())
            or any(payload[key].dtype != torch.float32 for key in CONTROL_SHAPES)
            or any(not bool(torch.isfinite(payload[key]).all())
                   for key in CONTROL_SHAPES)
            or int(torch.count_nonzero(payload["actions"]).item()) != 0):
        raise RuntimeError("prepared control cache changed before VAE encoding")
    return payload


def mps_memory() -> dict[str, int] | None:
    if not torch.backends.mps.is_available():
        return None
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
    }


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "V4.1 latent production is preregistered for MPS bitwise recomputation")
    device = torch.device("mps")
    validate_frozen_vae()

    expected_entries = {
        build.SOURCE_INDEX.name, build.SOURCE_REPORT.name, MANIFEST.name,
        TENSORS.name, PREPARATION_REPORT.name, "masks",
    }
    if (DATASET_ROOT.is_symlink() or not DATASET_ROOT.is_dir()
            or {path.name for path in DATASET_ROOT.iterdir()} != expected_entries):
        raise RuntimeError("encoding requires exactly the committed preparation stage")

    preparation = build.load_json(PREPARATION_REPORT)
    records = build.read_jsonl(MANIFEST)
    if (preparation.get("schema") != "oasis_v41_preparation_report"
            or preparation.get("status") != "PASS"
            or preparation.get("prepared_manifest") != build.artifact_record(MANIFEST)
            or preparation.get("cached_tensors") != build.artifact_record(TENSORS)
            or preparation.get("prepared_rows_sha256")
            != build.canonical_sha256(records)):
        raise RuntimeError("V4.1 preparation report or artifacts changed")
    controls = validate_controls(torch.load(
        TENSORS, map_location="cpu", weights_only=True), records)
    for path in (OUTPUT_LATENTS, OUTPUT_REPORT):
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"encoding output is not pristine: {path}")
    stage = DATASET_ROOT / ".encoding.pending"
    if stage.exists() or stage.is_symlink():
        raise RuntimeError(f"partial encoding transaction exists: {stage}")
    stage.mkdir(parents=True)

    started = time.perf_counter()
    model = None
    try:
        model = VAE_models[VAE_REGISTRY]()
        checkpoint = torch.load(
            VAE_PATH, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(checkpoint, strict=True)
        del checkpoint
        model.requires_grad_(False).eval().to(device)

        encoded: list[torch.Tensor] = []
        elapsed_by_record: list[float] = []
        unique_hashes: set[str] = set()
        for index, record in enumerate(records):
            digest = record.get("rgb_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise RuntimeError(f"invalid prepared RGB digest: row {index}")
            unique_hashes.add(digest)
            path_value = record.get("rgb_path")
            path = build.project_file(path_value, f"prepared RGB row {index}")
            image = load_rgb(path, digest)[None].to(device)
            item_started = time.perf_counter()
            with torch.inference_mode():
                distribution = model.encode(image * 2.0 - 1.0)
                latent = distribution.mean * VAE_SCALING_FACTOR
                latent = rearrange(
                    latent, "b (h w) c -> b c h w", h=18, w=32)[0]
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed_by_record.append(time.perf_counter() - item_started)
            latent = latent.to(device="cpu", dtype=torch.float32).contiguous()
            if (tuple(latent.shape) != (16, 18, 32)
                    or not bool(torch.isfinite(latent).all())):
                raise RuntimeError(
                    f"invalid frozen-VAE latent: row {index}: {tuple(latent.shape)}")
            encoded.append(latent)
            if len(encoded) % 8 == 0:
                print(
                    f"encoded {len(encoded)}/64 receipt-bound RGB records",
                    flush=True)

        latents = torch.stack(encoded)
        if (latents.dtype != torch.float32
                or tuple(latents.shape) != (64, 16, 18, 32)
                or not bool(torch.isfinite(latents).all())):
            raise RuntimeError("combined VAE latent cache contract changed")
        payload = {
            "format_version": controls["format_version"],
            "bridge_state_schema_version": controls[
                "bridge_state_schema_version"],
            "states": controls["states"],
            "actions": controls["actions"],
            "patch_masks": controls["patch_masks"],
            "latent_masks": controls["latent_masks"],
            "latents": latents,
            "vae_scaling_factor": VAE_SCALING_FACTOR,
        }
        staged_latents = stage / OUTPUT_LATENTS.name
        torch.save(payload, staged_latents)
        reloaded = torch.load(
            staged_latents, map_location="cpu", weights_only=True)
        if (set(reloaded) != set(payload)
                or any(not torch.equal(reloaded[key], controls[key])
                       for key in CONTROL_SHAPES)
                or not torch.equal(reloaded["latents"], latents)
                or type(reloaded.get("vae_scaling_factor")) is not float
                or reloaded.get("vae_scaling_factor") != VAE_SCALING_FACTOR):
            raise RuntimeError("serialized latent cache failed bitwise round-trip")
        report = {
            "schema": "oasis_v41_latent_encoding_report",
            "schema_version": 1,
            "status": "PASS",
            "prepared_manifest": build.artifact_record(MANIFEST),
            "cached_tensors": build.artifact_record(TENSORS),
            "cached_latents": {
                "path": OUTPUT_LATENTS.relative_to(ROOT).as_posix(),
                "sha256": build.file_sha256(staged_latents),
            },
            "vae_model_input": VAE_SPEC,
            "vae_registry": VAE_REGISTRY,
            "vae_scaling_factor": VAE_SCALING_FACTOR,
            "device": str(device),
            "precision": "float32",
            "records": len(records),
            "unique_rgb_hashes": len(unique_hashes),
            "rgb_records_actually_encoded": len(encoded),
            "deduplicated_records": 0,
            "latent_shape": list(latents.shape),
            "latent_min": float(latents.min()),
            "latent_max": float(latents.max()),
            "latent_mean": float(latents.mean()),
            "latent_std": float(latents.std()),
            "elapsed_seconds": time.perf_counter() - started,
            "mean_record_encode_seconds": (
                sum(elapsed_by_record) / len(elapsed_by_record)),
            "mps_memory_before_release": mps_memory(),
            "blind_group_payloads_indexed": [],
        }
        staged_report = stage / OUTPUT_REPORT.name
        staged_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        os.replace(staged_latents, OUTPUT_LATENTS)
        os.replace(staged_report, OUTPUT_REPORT)
        stage.rmdir()
    except Exception:
        if stage.exists() and not any(
                path.exists() for path in (OUTPUT_LATENTS, OUTPUT_REPORT)):
            import shutil
            shutil.rmtree(stage)
        raise
    finally:
        del model
        if device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
