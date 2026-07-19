"""Encode the locked v3 holdout once, after the train-pool screen passes."""
from __future__ import annotations

import json
from pathlib import Path

import encode_minecraft_spatial_adapter_multiview_latents as encoding


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    screen = json.loads((
        root / "outputs/token_mixing_invariant_v4_2_factorial_screen/report.json"
    ).read_text(encoding="utf-8"))
    if (screen.get("status") != "PASS"
            or screen.get("selected_pair_passes") != 4):
        raise RuntimeError("v4.2 train-pool selection is not locked")
    plan = json.loads((
        root / "outputs/minecraft_collection_v3/plan.json").read_text(
            encoding="utf-8"))
    encoding.INPUT = (
        root / "outputs/spatial_state_adapter_multiview_v3_formal_holdout")
    encoding.ALLOWED_GROUPS = {
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "formal_holdout"}
    encoding.BLIND_GROUPS = {
        row["group_id"] for row in plan["groups"]
        if row["split_role"] == "train_pool"}
    if (len(encoding.ALLOWED_GROUPS) != 8
            or len(encoding.BLIND_GROUPS) != 24
            or encoding.ALLOWED_GROUPS != set(screen["formal_holdout_groups"])):
        raise RuntimeError("locked v3 holdout split drifted")
    encoding.main()
