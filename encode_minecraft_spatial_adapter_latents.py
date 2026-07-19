"""Encode canonical Minecraft samples once, then release the frozen VAE."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from vae import VAE_models


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "outputs/spatial_state_adapter"
VAE_CHECKPOINT = ROOT / "vit-l-20.pt"
SCALING = 0.07843137255


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mps_memory() -> dict[str, int] | None:
    if not torch.backends.mps.is_available():
        return None
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
    }


def load_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (640, 360):
            raise ValueError(f"unexpected canonical RGB size: {path}: {image.size}")
        array = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tensors = torch.load(INPUT / "canonical_tensors.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (INPUT / "canonical_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(records) != 48 or tensors["states"].shape[0] != len(records):
        raise ValueError("canonical manifest/tensor count mismatch")

    model = VAE_models["vit-l-20-shallow-encoder"]()
    checkpoint = torch.load(VAE_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False).eval().to(device)

    unique = {}
    elapsed_by_hash = {}
    started = time.perf_counter()
    for index, record in enumerate(records):
        digest = record["rgb_sha256"]
        if digest in unique:
            continue
        image_path = ROOT / record["rgb_path"]
        if sha256(image_path) != digest:
            raise ValueError(f"RGB changed since canonical preparation: {image_path}")
        image = load_image(image_path)[None].to(device)
        item_started = time.perf_counter()
        with torch.inference_mode():
            latent = model.encode(image * 2.0 - 1.0).mean * SCALING
            latent = rearrange(latent, "b (h w) c -> b c h w", h=18, w=32)[0]
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed_by_hash[digest] = time.perf_counter() - item_started
        latent = latent.float().cpu()
        if latent.shape != (16, 18, 32) or not torch.isfinite(latent).all():
            raise ValueError(f"invalid VAE latent for {image_path}: {tuple(latent.shape)}")
        unique[digest] = latent
        if len(unique) % 4 == 0:
            print(f"encoded {len(unique)} unique images ({index + 1}/{len(records)} records)", flush=True)

    latents = torch.stack([unique[record["rgb_sha256"]] for record in records])
    payload = dict(tensors)
    payload["latents"] = latents
    payload["vae_scaling_factor"] = SCALING
    torch.save(payload, INPUT / "canonical_latents.pt")

    if device.type == "mps":
        torch.mps.synchronize()
    report = {
        "status": "PASS",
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
        "mean_unique_encode_seconds": sum(elapsed_by_hash.values()) / len(elapsed_by_hash),
        "vae_checkpoint_sha256": sha256(VAE_CHECKPOINT),
        "mps_memory_before_release": mps_memory(),
    }
    (INPUT / "latent_encoding.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
