"""Replay every dataset transition through WorldBridge and compare state_t+1."""
import argparse
import json
from pathlib import Path

import numpy as np

from world_bridge import WorldBridge


def main(args):
    root = Path(args.dataset)
    manifest = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]
    mismatches, step_ms = [], []
    max_camera_error = max_progress_error = 0.0
    transitions = 0
    destroyed_events = 0
    for row in manifest:
        with np.load(root / row["path"]) as d:
            bridge = WorldBridge.from_episode(d)
            for t in range(len(d["rgb"]) - 1):
                result = bridge.step(d["actions"][t])
                step_ms.append(result.step_ms)
                transitions += 1
                destroyed_events += sum(e.kind == "block_destroyed" for e in result.events)
                camera_error = float(np.max(np.abs(bridge.camera - d["camera"][t + 1])))
                progress_error = abs(bridge.break_progress - float(d["break_progress"][t + 1]))
                max_camera_error = max(max_camera_error, camera_error)
                max_progress_error = max(max_progress_error, progress_error)
                voxel_equal = np.array_equal(bridge.voxels, d["local_voxels"][t + 1])
                present_equal = bridge.target_present == bool(d["target_present"][t + 1])
                if not (voxel_equal and present_equal and camera_error < 1e-4
                        and progress_error < 5e-4):
                    mismatches.append({
                        "episode_id": row["episode_id"], "t": t,
                        "voxel_equal": voxel_equal, "present_equal": present_equal,
                        "camera_error": camera_error, "progress_error": progress_error,
                    })
    report = {
        "status": "PASS" if not mismatches else "FAIL",
        "episodes": len(manifest), "transitions": transitions,
        "mismatches": len(mismatches), "destroyed_events": destroyed_events,
        "max_camera_error": max_camera_error, "max_progress_error": max_progress_error,
        "step_ms_mean": round(float(np.mean(step_ms)), 6),
        "step_ms_p95": round(float(np.percentile(step_ms, 95)), 6),
        "first_mismatches": mismatches[:10],
    }
    (root / "bridge_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="datasets/tiny_voxel_interactions_v1")
    main(p.parse_args())
