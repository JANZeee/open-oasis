"""Static contracts for the paired two-view cache and trainer grouping."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from train_spatial_adapter_onpolicy_multiview import (
    BLIND_GROUPS,
    SOURCE,
    TRAIN_GROUPS,
    VALIDATION_GROUPS,
    build_pairs,
    destroyed_pixel_loss_multiplier,
    pair_payload,
    top_parameter_gradient_stats,
)


def main() -> None:
    records = [
        json.loads(line)
        for line in (SOURCE / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    cache = torch.load(
        SOURCE / "multiview_latents.pt", map_location="cpu", weights_only=True)
    pairs, by_group = build_pairs(records)
    assert len(pairs) == 24
    assert set(by_group) == set(TRAIN_GROUPS + VALIDATION_GROUPS)
    assert not set(BLIND_GROUPS) & set(by_group)
    for group_id, pair_ids in by_group.items():
        assert len(pair_ids) == 2
        assert {records[pairs[pair_id]["destroyed"]]["view_id"]
                for pair_id in pair_ids} == {"initial_clean", "stable_revisit"}
        for pair_id in pair_ids:
            payload = pair_payload(
                cache, records, pairs, pair_id, torch.device("cpu"))
            assert payload["targets"].shape == (2, 1, 16, 18, 32)
            assert payload["states"].shape == (2, 1, 64)
            assert payload["patch_masks"].shape == (2, 1, 9, 16)
            assert payload["latent_masks"].shape == (2, 1, 18, 32)
            assert records[payload["pair"][0]]["target_state_class"] == "destroyed"
            assert records[payload["pair"][1]]["target_state_class"] == "intact"
    inner_pairs, inner_by_group = build_pairs(
        records, tuple(f"g{index:02d}" for index in range(8)))
    assert len(inner_pairs) == 16
    assert set(inner_by_group) == {f"g{index:02d}" for index in range(8)}
    assert all(
        records[index]["group_id"] in inner_by_group
        for state_indices in inner_pairs.values()
        for index in state_indices.values())
    assert destroyed_pixel_loss_multiplier(0.090, 1, 2.0, 0.050, 0.085) == 1.0
    assert destroyed_pixel_loss_multiplier(0.041, 0, 2.0, 0.050, 0.085) == 1.0
    assert destroyed_pixel_loss_multiplier(0.085, 0, 2.0, 0.050, 0.085) == 2.0
    assert abs(destroyed_pixel_loss_multiplier(
        0.0675, 0, 2.0, 0.050, 0.085) - 1.5) < 1e-9
    probe = torch.nn.Sequential(
        torch.nn.Linear(3, 2, bias=True), torch.nn.Linear(2, 1, bias=False))
    for index, parameter in enumerate(probe.parameters(), start=1):
        parameter.grad = torch.full_like(parameter, float(index))
    gradient_stats = top_parameter_gradient_stats(probe, limit=2)
    assert len(gradient_stats) == 2
    assert gradient_stats[0]["l2_norm"] >= gradient_stats[1]["l2_norm"]
    assert all(set(row) == {"name", "l2_norm", "max_abs", "elements"}
               for row in gradient_stats)
    report = {
        "status": "PASS",
        "pairs": len(pairs),
        "groups": len(by_group),
        "views_per_group": 2,
        "state_order": ["destroyed", "intact"],
        "blind_group_payloads_indexed": [],
        "filtered_inner_pairs": len(inner_pairs),
    }
    output = Path("outputs/spatial_adapter_multiview_unit")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
