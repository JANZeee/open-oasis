"""Integrity and temporal-alignment validator for tiny_voxel_interactions_v1."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(args):
    root = Path(args.dataset)
    meta = json.loads((root / "dataset.json").read_text())
    splits = json.loads((root / "splits.json").read_text())
    manifest = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]
    ids = [row["episode_id"] for row in manifest]
    assert len(ids) == len(set(ids)) == meta["episodes"]
    split_ids = [x for values in splits.values() for x in values]
    assert sorted(ids) == sorted(split_ids), "splits must cover every episode exactly once"
    assert len(split_ids) == len(set(split_ids)), "split leakage"

    failures = []
    variant_outcomes = {}
    total_bytes = 0
    for row in manifest:
        path = root / row["path"]
        total_bytes += path.stat().st_size
        d = np.load(path)
        t, h, w = d["rgb"].shape[:3]
        checks = [
            d["rgb"].dtype == np.uint8 and d["rgb"].shape == (t, h, w, 3),
            d["depth"].shape == (t, h, w) and np.isfinite(d["depth"]).all(),
            d["semantic"].shape == (t, h, w), d["instance"].shape == (t, h, w),
            d["actions"].shape == (t, 25), d["camera"].shape == (t, 6),
            d["local_voxels"].shape[0] == t, len(d["target_present"]) == t,
        ]
        target = tuple(d["target_index_yzx"].tolist())
        voxel_presence = (d["local_voxels"][(slice(None),) + target] > 0).astype(np.uint8)
        checks.append(np.array_equal(voxel_presence, d["target_present"]))
        # Once broken, an authoritative target may never resurrect.
        present = d["target_present"].astype(bool)
        if (~present).any():
            first_absent = int(np.flatnonzero(~present)[0])
            checks.append(not present[first_absent:].any())
        if not all(checks):
            failures.append(row["episode_id"])
        variant_outcomes[(row["scene_id"], row["variant"])] = bool(row["target_broken"])

    scene_ids = sorted({row["scene_id"] for row in manifest})
    for scene in scene_ids:
        assert variant_outcomes[(scene, "break")], f"scene {scene}: correct tool must break"
        assert not variant_outcomes[(scene, "wrong_tool")], f"scene {scene}: wrong tool broke"
        assert not variant_outcomes[(scene, "no_attack")], f"scene {scene}: control broke"
    if failures:
        raise AssertionError(f"invalid episodes: {failures}")
    report = {
        "status": "PASS", "episodes": len(manifest),
        "total_frames": sum(x["frames"] for x in manifest),
        "compressed_mb": round(total_bytes / 1024 ** 2, 2),
        "splits": {k: len(v) for k, v in splits.items()},
        "counterfactual_triplets": len(scene_ids),
        "temporal_alignment": meta["action_alignment"],
    }
    (root / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="datasets/tiny_voxel_interactions_v1")
    main(p.parse_args())
