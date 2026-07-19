"""Deterministic evaluation-only latent evidence writer for V4.1 folds.

This entry point never trains or updates an Adapter.  It measures the frozen
baseline and selected checkpoints on the exact two-view counterfactual pairs
and emits the per-state evidence consumed by ``verify_v41_frozen_training``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "outputs/minecraft_collection_v4_1/training/dataset"
BASELINE_SHA256 = (
    "eb869223e04b341a618ef2c73827aa7a2f6f8fb9676a857b83169318e86a7ca8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_state(path: Path, *, expected_blind_groups: list[str]) -> dict:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict)
            or payload.get("format")
            != "oasis_token_mixing_invariant_spatial_state_adapter_v4"
            or payload.get("schema_version") != 1
            or payload.get("state_dim") != 64
            or payload.get("hidden_size") != 1024
            or payload.get("state_bottleneck") != 128
            or payload.get("token_bottleneck") != 64
            or tuple(payload.get("state_feature_indices", ()))
            != (20, 21, 22, 23, 24, 25, 30, 31)
            or payload.get("mixer_kernel_size") != 5
            or not isinstance(payload.get("state_dict"), dict)
            or payload.get("extra", {}).get("blind_groups")
            != expected_blind_groups
            or payload.get("extra", {}).get(
                "blind_group_payloads_indexed", []) != []):
        raise RuntimeError(f"invalid or blind-contaminated Adapter checkpoint: {path}")
    return payload["state_dict"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    baseline_path = args.baseline_checkpoint.resolve(strict=True)
    checkpoint_path = args.checkpoint.resolve(strict=True)
    groups = tuple(item.strip() for item in args.groups.split(",") if item.strip())
    if (source != DATASET_ROOT.resolve()
            or sha256(baseline_path) != BASELINE_SHA256
            or checkpoint_path == baseline_path
            or len(groups) != 8 or len(set(groups)) != 8
            or any(not group.startswith("N") for group in groups)
            or isinstance(args.seed, bool) or args.seed != 20260716
            or args.output.exists() or args.output.is_symlink()):
        raise RuntimeError("V4.1 latent evaluation requires eight unique N-groups")
    os.environ["SPATIAL_ADAPTER_MULTIVIEW_SOURCE"] = str(source.relative_to(ROOT))

    import torch
    final_state = checkpoint_state(
        checkpoint_path,
        expected_blind_groups=[f"Z{index:02d}" for index in range(8)])

    if not torch.backends.mps.is_available():
        raise RuntimeError("V4.1 latent evaluation requires MPS")
    from oasis_engine import OasisEngine
    from overfit_spatial_adapter_transition_pair import region_losses
    from spatial_state_adapter import TokenMixingInvariantSpatialStateAdapter
    from train_spatial_adapter_onpolicy_ddim import rollout_snapshots
    from train_spatial_adapter_onpolicy_multiview import build_pairs, pair_payload

    cache_path = source / "multiview_latents.pt"
    manifest_path = source / "multiview_manifest.jsonl"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    records = [json.loads(line) for line in manifest_path.read_text(
        encoding="utf-8").splitlines() if line]
    pairs, by_group = build_pairs(records, groups)
    torch.manual_seed(args.seed)
    torch.mps.manual_seed(args.seed)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    adapter = engine.install_spatial_state_adapter(baseline_path)
    if not isinstance(adapter, TokenMixingInvariantSpatialStateAdapter):
        raise RuntimeError("baseline is not the locked token-mixing V4 Adapter")
    adapter.eval()

    @torch.inference_mode()
    def distances(*, include_swapped: bool) -> tuple[list[float], list[dict]]:
        losses = []
        comparisons = []
        for group_offset, group_id in enumerate(groups):
            for view_offset, pair_id in enumerate(by_group[group_id]):
                payload = pair_payload(cache, records, pairs, pair_id, engine.device)
                engine.reset(payload["prompt"])
                for item, state in enumerate(("destroyed", "intact")):
                    rollout_seed = (
                        args.seed + 1000 * group_offset + 10 * view_offset + item)
                    _, correct = rollout_snapshots(
                        engine, payload["states"][item:item + 1],
                        payload["patch_masks"][item:item + 1], rollout_seed)
                    target = payload["targets"][item:item + 1]
                    mask = payload["latent_masks"][item:item + 1]
                    correct_loss = float(region_losses(
                        (correct - target).square(), mask)[0].cpu())
                    losses.append(correct_loss)
                    if include_swapped:
                        _, swapped = rollout_snapshots(
                            engine, payload["states"][1 - item:2 - item],
                            payload["patch_masks"][item:item + 1], rollout_seed)
                        wrong_loss = float(region_losses(
                            (swapped - target).square(), mask)[0].cpu())
                        comparisons.append({
                            "group_id": group_id,
                            "pair_id": pair_id,
                            "state": state,
                            "correct_distance": correct_loss,
                            "wrong_distance": wrong_loss,
                        })
        return losses, comparisons

    before, _ = distances(include_swapped=False)
    adapter.load_state_dict(final_state, strict=True)
    adapter.eval()
    after, comparisons = distances(include_swapped=True)
    if len(before) != 32 or len(after) != 32 or len(comparisons) != 32:
        raise RuntimeError("latent evidence count changed")
    for index, row in enumerate(comparisons):
        # Keep the aggregate arrays for a compact learning-curve projection,
        # but bind every value to the same identity-bearing comparison row so
        # the independent verifier can reject internally inconsistent evidence.
        row["baseline_distance"] = before[index]
    report = {
        "schema": "oasis_v41_latent_fold_evidence",
        "schema_version": 1,
        "groups": list(groups),
        "seed": args.seed,
        "source_manifest_sha256": sha256(manifest_path),
        "source_latents_sha256": sha256(cache_path),
        "baseline_checkpoint_sha256": sha256(baseline_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "loss_before": before,
        "loss_after": after,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
