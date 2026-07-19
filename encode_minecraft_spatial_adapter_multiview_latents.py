"""Encode the validated g00-g11 paired multiview samples exactly once."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from encode_minecraft_spatial_adapter_latents import (
    ROOT,
    SCALING,
    VAE_CHECKPOINT,
    mps_memory,
    sha256,
)
from vae import VAE_models


INPUT = ROOT / "outputs/spatial_state_adapter_multiview_v1"
ALLOWED_GROUPS = {f"g{index:02d}" for index in range(12)}
BLIND_GROUPS = {f"g{index:02d}" for index in range(12, 16)}


def load_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (640, 360):
            raise ValueError(f"unexpected paired RGB size: {path}: {image.size}")
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tensors = torch.load(
        INPUT / "multiview_tensors.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (INPUT / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    expected_records = len(ALLOWED_GROUPS) * 4
    if (len(records) != expected_records
            or tensors["states"].shape[0] != len(records)):
        raise ValueError("multiview manifest/tensor count mismatch")
    observed_groups = {record["group_id"] for record in records}
    if observed_groups != ALLOWED_GROUPS or observed_groups & BLIND_GROUPS:
        raise ValueError(f"unexpected multiview groups: {sorted(observed_groups)}")

    model = VAE_models["vit-l-20-shallow-encoder"]()
    checkpoint = torch.load(VAE_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False).eval().to(device)

    unique: dict[str, torch.Tensor] = {}
    elapsed_by_hash: dict[str, float] = {}
    started = time.perf_counter()
    for index, record in enumerate(records):
        digest = record["rgb_sha256"]
        if digest in unique:
            continue
        image_path = ROOT / record["rgb_path"]
        if sha256(image_path) != digest:
            raise ValueError(f"RGB changed after multiview preparation: {image_path}")
        image = load_image(image_path)[None].to(device)
        item_started = time.perf_counter()
        with torch.inference_mode():
            latent = model.encode(image * 2.0 - 1.0).mean * SCALING
            latent = rearrange(
                latent, "b (h w) c -> b c h w", h=18, w=32)[0]
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed_by_hash[digest] = time.perf_counter() - item_started
        latent = latent.float().cpu()
        if latent.shape != (16, 18, 32) or not torch.isfinite(latent).all():
            raise ValueError(f"invalid VAE latent: {image_path}: {tuple(latent.shape)}")
        unique[digest] = latent
        if len(unique) % 8 == 0:
            print(
                f"encoded {len(unique)} unique images "
                f"({index + 1}/{len(records)} records)", flush=True)

    latents = torch.stack([unique[record["rgb_sha256"]] for record in records])
    payload = dict(tensors)
    payload["latents"] = latents
    payload["vae_scaling_factor"] = SCALING
    torch.save(payload, INPUT / "multiview_latents.pt")
    if device.type == "mps":
        torch.mps.synchronize()
    report = {
        "status": "PASS",
        "claim_boundary": (
            f"frozen-VAE encoding of {len(ALLOWED_GROUPS)} explicitly allowed "
            "paired-view groups only"),
        "device": str(device),
        "precision": "float32",
        "records": len(records),
        "unique_rgb_images_encoded": len(unique),
        "deduplicated_records": len(records) - len(unique),
        "latent_shape": list(latents.shape),
        "latent_min": float(latents.min()),
        "latent_max": float(latents.max()),
        "latent_mean": float(latents.mean()),
        "latent_std": float(latents.std()),
        "elapsed_seconds": time.perf_counter() - started,
        "mean_unique_encode_seconds": (
            sum(elapsed_by_hash.values()) / len(elapsed_by_hash)),
        "vae_checkpoint_sha256": sha256(VAE_CHECKPOINT),
        "mps_memory_before_release": mps_memory(),
        "allowed_groups": sorted(ALLOWED_GROUPS),
        "blind_groups": sorted(BLIND_GROUPS),
        "blind_group_payloads_indexed": [],
        "artifact": "multiview_latents.pt",
    }
    (INPUT / "latent_encoding_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
