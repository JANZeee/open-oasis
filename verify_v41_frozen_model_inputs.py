"""Independent deep verifier for the three immutable V4.1 model inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_FROZEN_MODEL_INPUTS = {
    "warmstart": {
        "path": "outputs/v41_frozen_inputs/warmstart_v4_k5_seed20260716.pt",
        "sha256": "eb869223e04b341a618ef2c73827aa7a2f6f8fb9676a857b83169318e86a7ca8",
        "bytes": 632452,
        "torch_container": "v4_adapter_checkpoint",
        "format": "oasis_token_mixing_invariant_spatial_state_adapter_v4",
        "schema_version": 1,
        "architecture": "token_mixing_invariant_v4_k5_frozen_norm",
        "tensor_count": 13,
        "numel": 156497,
        "dtype": "torch.float32",
        "tensor_schema_sha256": "72b6f820ecb250f4d94625115cfc7124203310bf7688758e4fa5cef4f5cb177d",
        "module_state_sha256": "59af9246fc067a03e20fd42fb7a6c805ae1d0fc9b58a8ac047dd7cebebbf022a",
        "initial_gate_float32": 0.20000000298023224,
        "source_v3_sha256": "34ac1e190c9f0913afe24f0e0642a102e82075b5c150fe5655878a2fc7ff9e1c",
        "torch_seed": 20260716,
    },
    "oasis_dit": {
        "path": "oasis500m.pt",
        "sha256": "7890c09c2affea1ea1c70698b611d48e2168adb02f7572e902d85fb1d4719486",
        "bytes": 2431873914,
        "torch_container": "state_dict",
        "registry": "DiT-S/2",
        "tensor_count": 300,
        "numel": 607943744,
        "dtype": "torch.float32",
        "tensor_schema_sha256": "42ddfef0e5e99e8008f67e66aa64164036221344dc3ca23ae4946793e56a4fe0",
        "allowed_recomputed_buffer_count": 34,
        "allowed_recomputed_buffers_sha256": "afa976cef2bb8e7413cebcf22f7ef4082f56d3f7e2e3a89781d2af1c76d97e13",
    },
    "vae": {
        "path": "vit-l-20.pt",
        "sha256": "bd9edac4c9ddb671541356da4e4b676a0bf9a94432ed83cf93e5e3c6804bb220",
        "bytes": 917056274,
        "torch_container": "state_dict",
        "registry": "vit-l-20-shallow-encoder",
        "tensor_count": 228,
        "numel": 229246160,
        "dtype": "torch.float32",
        "tensor_schema_sha256": "ee7272b68c453746bf2dc66de90959ae93a2fc03a3928e25b66f41b84eae4482",
        "allowed_recomputed_buffer_count": 0,
        "allowed_recomputed_buffers_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    },
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def tensor_schema(state: dict) -> str:
    rows = [{
        "name": name, "shape": list(value.shape), "dtype": str(value.dtype),
    } for name, value in sorted(state.items())]
    return canonical_sha256(rows)


def module_state_sha256(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_checked(name: str):
    import torch

    spec = EXPECTED_FROZEN_MODEL_INPUTS[name]
    path = ROOT / spec["path"]
    if (path.is_symlink() or not path.is_file()
            or path.resolve().relative_to(ROOT.resolve()).as_posix() != spec["path"]
            or path.stat().st_size != spec["bytes"]
            or file_sha256(path) != spec["sha256"]):
        raise RuntimeError(f"frozen model input changed: {name}")
    payload = torch.load(
        path, map_location="cpu", weights_only=True, mmap=True)
    state = payload.get("state_dict") if name == "warmstart" else payload
    if (not isinstance(state, dict)
            or len(state) != spec["tensor_count"]
            or sum(int(value.numel()) for value in state.values()) != spec["numel"]
            or {str(value.dtype) for value in state.values()} != {spec["dtype"]}
            or tensor_schema(state) != spec["tensor_schema_sha256"]):
        raise RuntimeError(f"frozen model tensor schema changed: {name}")
    return payload, state


def verify_warmstart() -> None:
    import torch

    spec = EXPECTED_FROZEN_MODEL_INPUTS["warmstart"]
    payload, state = load_checked("warmstart")
    required = {
        "format", "schema_version", "state_dim", "hidden_size",
        "state_bottleneck", "token_bottleneck", "state_feature_indices",
        "mixer_kernel_size", "state_dict", "extra",
    }
    extra = payload.get("extra")
    if (set(payload) != required or payload.get("format") != spec["format"]
            or payload.get("schema_version") != spec["schema_version"]
            or payload.get("state_dim") != 64 or payload.get("hidden_size") != 1024
            or payload.get("state_bottleneck") != 128
            or payload.get("token_bottleneck") != 64
            or tuple(payload.get("state_feature_indices", ()))
            != (20, 21, 22, 23, 24, 25, 30, 31)
            or payload.get("mixer_kernel_size") != 5
            or module_state_sha256(state) != spec["module_state_sha256"]
            or float(state["gate"]) != spec["initial_gate_float32"]
            or int(torch.count_nonzero(state["spatial_pointwise.weight"]).item()) != 0
            or not isinstance(extra, dict)
            or extra.get("source_v3_sha256") != spec["source_v3_sha256"]
            or extra.get("torch_seed") != spec["torch_seed"]
            or extra.get("module_state_sha256") != spec["module_state_sha256"]
            or extra.get("training_groups") != []
            or extra.get("blind_groups") != []):
        raise RuntimeError("canonical V4.1 warmstart derivation changed")


def verify_registry_compatibility() -> None:
    import torch
    from dit import DiT_models
    from vae import VAE_models

    _, dit_state = load_checked("oasis_dit")
    _, vae_state = load_checked("vae")
    with torch.device("meta"):
        models = {
            "oasis_dit": DiT_models["DiT-S/2"](),
            "vae": VAE_models["vit-l-20-shallow-encoder"](),
        }
    for name, model in models.items():
        checkpoint = dit_state if name == "oasis_dit" else vae_state
        model_state = model.state_dict()
        missing = sorted(set(model_state) - set(checkpoint))
        unexpected = sorted(set(checkpoint) - set(model_state))
        incompatible = [key for key in set(checkpoint) & set(model_state)
                        if (list(checkpoint[key].shape) != list(model_state[key].shape)
                            or checkpoint[key].dtype != model_state[key].dtype)]
        spec = EXPECTED_FROZEN_MODEL_INPUTS[name]
        if (unexpected or incompatible
                or len(missing) != spec["allowed_recomputed_buffer_count"]
                or canonical_sha256(missing)
                != spec["allowed_recomputed_buffers_sha256"]
                or (name == "oasis_dit"
                    and any(not key.endswith("rotary_emb.freqs") for key in missing))):
            raise RuntimeError(f"frozen input is incompatible with registry: {name}")


def verify_all() -> dict:
    verify_warmstart()
    verify_registry_compatibility()
    return {
        "schema": "oasis_v41_frozen_model_inputs_verification",
        "schema_version": 1,
        "status": "PASS",
        "frozen_model_inputs": EXPECTED_FROZEN_MODEL_INPUTS,
        "frozen_model_inputs_root_sha256": canonical_sha256(
            EXPECTED_FROZEN_MODEL_INPUTS),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify_all()
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        if args.output.exists() or args.output.is_symlink():
            raise RuntimeError("frozen-input verification output already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
