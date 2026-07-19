"""PyTorch transition loader for datasets/tiny_voxel_interactions_v1."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TinyVoxelTransitionDataset(Dataset):
    """One sample is (state_t, action_t, state_t+1).

    RGB is returned channel-first in [-1, 1]; depth is normalized by the
    dataset's 16-block ray range. Structured arrays retain exact integer IDs.
    """

    def __init__(self, root="datasets/tiny_voxel_interactions_v1", split="train",
                 structured_only=False):
        self.root = Path(root)
        self.structured_only = structured_only
        splits = json.loads((self.root / "splits.json").read_text())
        if split not in splits:
            raise ValueError(f"unknown split {split!r}; expected one of {list(splits)}")
        manifest = {
            row["episode_id"]: row
            for row in map(json.loads, (self.root / "manifest.jsonl").read_text().splitlines())
        }
        self.episodes = [manifest[x] for x in splits[split]]
        self.data = []
        self.index = []
        for episode_index, row in enumerate(self.episodes):
            with np.load(self.root / row["path"]) as d:
                self.data.append({key: d[key].copy() for key in d.files})
            self.index.extend((episode_index, t) for t in range(row["frames"] - 1))

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _rgb(x):
        return torch.from_numpy(x.copy()).permute(2, 0, 1).float().div(127.5).sub(1.0)

    def __getitem__(self, index):
        episode_index, t = self.index[index]
        row = self.episodes[episode_index]
        d = self.data[episode_index]
        sample = {
                "depth": torch.from_numpy(d["depth"][t].astype(np.float32))[None].div(16.0),
                "semantic": torch.from_numpy(d["semantic"][t].copy()).long(),
                "voxel": torch.from_numpy(d["local_voxels"][t].copy()).long(),
                "action": torch.from_numpy(d["actions"][t].astype(np.float32)),
                "camera": torch.from_numpy(d["camera"][t].copy()),
                "target_present": torch.tensor(bool(d["target_present"][t])),
                "target_present_next": torch.tensor(bool(d["target_present"][t + 1])),
                "break_progress": torch.tensor(float(d["break_progress"][t])),
                "break_progress_next": torch.tensor(float(d["break_progress"][t + 1])),
                "selected_tool": torch.tensor(int(d["selected_tool"][t])),
                "target_block": torch.tensor(int(d["initial_voxels"][tuple(
                    d["target_index_yzx"].tolist())])),
                "episode_id": row["episode_id"],
                "t": t,
        }
        if not self.structured_only:
            sample.update({
                "rgb": self._rgb(d["rgb"][t]),
                "rgb_next": self._rgb(d["rgb"][t + 1]),
                "instance": torch.from_numpy(d["instance"][t].astype(np.int32)).long(),
                "voxel_next": torch.from_numpy(d["local_voxels"][t + 1].copy()).long(),
                "camera_next": torch.from_numpy(d["camera"][t + 1].copy()),
            })
        return sample
