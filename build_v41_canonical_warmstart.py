"""Create/audit the one deterministic V4.1 k5 Adapter baseline.

This is run once before V4.1 preregistration.  Every fold and the final fit
directly restore the resulting V4 checkpoint; no run performs a fresh random
v3-to-v4 conversion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from spatial_state_adapter import (
    OBJECT_VISUAL_STATE_INDICES,
    TokenMixingInvariantSpatialStateAdapter,
    save_token_mixing_invariant_spatial_adapter_checkpoint,
    warmstart_token_mixing_invariant_from_v3_checkpoint,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt"
OUTPUT = ROOT / "outputs/v41_frozen_inputs/warmstart_v4_k5_seed20260716.pt"
SOURCE_SHA256 = "34ac1e190c9f0913afe24f0e0642a102e82075b5c150fe5655878a2fc7ff9e1c"
SEED = 20260716
GATE = 0.2
GATE_FLOAT32 = float(torch.tensor(GATE, dtype=torch.float32))
EXPECTED_MODULE_SHA256 = (
    "59af9246fc067a03e20fd42fb7a6c805ae1d0fc9b58a8ac047dd7cebebbf022a")
EXPECTED_PARAMETERS = 156_497


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def expected_extra() -> dict:
    return {
        "status": "FROZEN_V41_BASELINE",
        "purpose": "deterministic direct-restore baseline for every V4.1 run",
        "source_v3": str(SOURCE.relative_to(ROOT)),
        "source_v3_sha256": SOURCE_SHA256,
        "torch_seed": SEED,
        "module_state_sha256": EXPECTED_MODULE_SHA256,
        "initial_gate": GATE,
        "mixer_kernel_size": 5,
        "freeze_token_norm_affine": True,
        "pair_accumulation": True,
        "training_groups": [],
        "blind_groups": [],
    }


def build_adapter() -> TokenMixingInvariantSpatialStateAdapter:
    if SOURCE.is_symlink() or sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("V3 source warmstart is missing, linked, or changed")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    adapter = TokenMixingInvariantSpatialStateAdapter(
        64, 1024, state_bottleneck=128, token_bottleneck=64,
        state_feature_indices=OBJECT_VISUAL_STATE_INDICES,
        mixer_kernel_size=5)
    warmstart_token_mixing_invariant_from_v3_checkpoint(SOURCE, adapter)
    with torch.no_grad():
        adapter.gate.fill_(GATE)
    if (sum(parameter.numel() for parameter in adapter.parameters())
            != EXPECTED_PARAMETERS
            or torch.count_nonzero(adapter.spatial_pointwise.weight).item() != 0
            or state_sha256(adapter.state_dict()) != EXPECTED_MODULE_SHA256):
        raise RuntimeError("deterministic V4.1 baseline construction changed")
    return adapter


def audit(path: Path = OUTPUT) -> dict:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("canonical V4.1 warmstart is missing or linked")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format", "schema_version", "state_dim", "hidden_size",
        "state_bottleneck", "token_bottleneck", "state_feature_indices",
        "mixer_kernel_size", "state_dict", "extra",
    }
    metadata = {
        "format": "oasis_token_mixing_invariant_spatial_state_adapter_v4",
        "schema_version": 1,
        "state_dim": 64,
        "hidden_size": 1024,
        "state_bottleneck": 128,
        "token_bottleneck": 64,
        "state_feature_indices": tuple(OBJECT_VISUAL_STATE_INDICES),
        "mixer_kernel_size": 5,
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise RuntimeError("canonical warmstart top-level schema changed")
    for key, expected in metadata.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != expected or (key != "state_feature_indices"
                                  and type(actual) is not type(expected)):
            raise RuntimeError(f"canonical warmstart metadata changed: {key}")
    state = payload.get("state_dict")
    if (not isinstance(state, dict) or len(state) != 13
            or sum(int(value.numel()) for value in state.values())
            != EXPECTED_PARAMETERS
            or any(value.dtype != torch.float32
                   or not bool(torch.isfinite(value).all()) for value in state.values())
            or state_sha256(state) != EXPECTED_MODULE_SHA256
            or float(state["gate"]) != GATE_FLOAT32
            or int(torch.count_nonzero(state["spatial_pointwise.weight"]).item()) != 0
            or payload.get("extra") != expected_extra()):
        raise RuntimeError("canonical warmstart tensor/derivation contract changed")
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "module_state_sha256": EXPECTED_MODULE_SHA256,
        "parameters": EXPECTED_PARAMETERS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.create:
        if OUTPUT.exists() or OUTPUT.is_symlink():
            raise RuntimeError("refusing to overwrite canonical V4.1 warmstart")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        adapter = build_adapter()
        temporary = OUTPUT.with_suffix(".pt.pending")
        if temporary.exists() or temporary.is_symlink():
            raise RuntimeError("stale canonical warmstart pending file exists")
        save_token_mixing_invariant_spatial_adapter_checkpoint(
            temporary, adapter, extra=expected_extra())
        os.replace(temporary, OUTPUT)
    print(json.dumps(audit(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
