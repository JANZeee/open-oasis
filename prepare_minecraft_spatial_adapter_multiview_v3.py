"""Prepare only the preregistered v3 train-pool paired views."""
from __future__ import annotations

import json
from pathlib import Path

import prepare_minecraft_spatial_adapter_multiview as preparation


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    plan = json.loads((
        root / "outputs/minecraft_collection_v3/plan.json").read_text(
            encoding="utf-8"))
    preparation.DATASET = root / "datasets/minecraft_controlled_v3"
    preparation.OUTPUT = (
        root / "outputs/spatial_state_adapter_multiview_v3_train_pool")
    preparation.ALLOWED_GROUPS = tuple(
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "train_pool")
    preparation.BLIND_GROUPS = tuple(
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "formal_holdout")
    if (len(preparation.ALLOWED_GROUPS) != 24
            or len(preparation.BLIND_GROUPS) != 8):
        raise RuntimeError("locked v3 split drifted")
    preparation.main()
