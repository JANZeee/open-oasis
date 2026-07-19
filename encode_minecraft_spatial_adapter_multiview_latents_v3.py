"""Encode only the preregistered v3 train-pool multiview cache."""
from __future__ import annotations

import json
from pathlib import Path

import encode_minecraft_spatial_adapter_multiview_latents as encoding


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    plan = json.loads((
        root / "outputs/minecraft_collection_v3/plan.json").read_text(
            encoding="utf-8"))
    encoding.INPUT = root / "outputs/spatial_state_adapter_multiview_v3_train_pool"
    encoding.ALLOWED_GROUPS = {
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "train_pool"}
    encoding.BLIND_GROUPS = {
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "formal_holdout"}
    if len(encoding.ALLOWED_GROUPS) != 24 or len(encoding.BLIND_GROUPS) != 8:
        raise RuntimeError("locked v3 split drifted")
    encoding.main()
