"""Prepare the locked v3 formal holdout after train-pool selection is fixed."""
from __future__ import annotations

import json
from pathlib import Path

import prepare_minecraft_spatial_adapter_multiview as preparation


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    screen = json.loads((
        root / "outputs/token_mixing_invariant_v4_2_factorial_screen/report.json"
    ).read_text(encoding="utf-8"))
    if (screen.get("status") != "PASS"
            or screen.get("selected_pair_passes") != 4
            or screen.get("formal_holdout_payloads_indexed") != []):
        raise RuntimeError("v4.2 train-pool selection is not safely locked")
    plan = json.loads((
        root / "outputs/minecraft_collection_v3/plan.json").read_text(
            encoding="utf-8"))
    preparation.DATASET = root / "datasets/minecraft_controlled_v3"
    preparation.OUTPUT = (
        root / "outputs/spatial_state_adapter_multiview_v3_formal_holdout")
    preparation.ALLOWED_GROUPS = tuple(
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "formal_holdout")
    preparation.BLIND_GROUPS = tuple(
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "train_pool")
    if (len(preparation.ALLOWED_GROUPS) != 8
            or len(preparation.BLIND_GROUPS) != 24
            or set(preparation.ALLOWED_GROUPS) != set(
                screen["formal_holdout_groups"])):
        raise RuntimeError("locked v3 holdout split drifted")
    preparation.main()
