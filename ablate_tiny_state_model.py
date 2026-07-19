"""Scene-disjoint, fixed-3-seed input ablations for TinyStateModel."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tiny_voxel_dataset import TinyVoxelTransitionDataset
from train_tiny_state_model import train_seed


MODES = ("full", "no_voxel", "no_action", "no_tool",
         "shuffled_action", "shuffled_tool", "no_current_state")


class AblatedDataset(Dataset):
    def __init__(self, base, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.base, self.mode = base, mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        sample["action_original"] = sample["action"].clone()
        mode = self.mode
        if mode == "no_voxel":
            sample["voxel"] = torch.zeros_like(sample["voxel"])
        elif mode == "no_action":
            sample["action"] = torch.zeros_like(sample["action"])
        elif mode == "no_tool":
            sample["selected_tool"] = torch.tensor(0)
        elif mode == "shuffled_action":
            other = self.base[(index + 17) % len(self.base)]
            sample["action"] = other["action"].clone()
        elif mode == "shuffled_tool":
            other = self.base[(index + 17) % len(self.base)]
            sample["selected_tool"] = other["selected_tool"].clone()
        elif mode == "no_current_state":
            sample["target_present"] = torch.tensor(False)
            sample["break_progress"] = torch.tensor(0.0)
        return sample


def main(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    seeds = [0, 1, 2]
    settings = SimpleNamespace(lr=args.lr, epochs=args.epochs, patience=args.patience)
    report = {
        "protocol": {
            "seeds": seeds, "epochs": args.epochs, "patience": args.patience,
            "selection": "validation loss only; test never selects checkpoints",
            "split": "scene-disjoint existing train/val/test",
            "shuffle": "fixed cyclic offset 17 within each split",
        },
        "modes": {},
    }
    for mode in MODES:
        bases = {s: TinyVoxelTransitionDataset(args.dataset, s, structured_only=True)
                 for s in ("train", "val", "test")}
        datasets = {s: AblatedDataset(base, mode) for s, base in bases.items()}
        loaders = {
            s: DataLoader(ds, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=0)
            for s, ds in datasets.items()
        }
        runs = []
        for seed in seeds:
            _, run = train_seed(seed, loaders, device, settings)
            metrics = run["test"]
            runs.append({
                "seed": seed, "best_epoch": run["best_epoch"],
                "destroy_f1": metrics["destroy_f1"],
                "destroy_recall": metrics["destroy_recall"],
                "progress_mae": metrics["progress_mae"],
                "attack_progress_mae": metrics["attack_progress_mae"],
            })
        report["modes"][mode] = {
            "runs": runs,
            "mean": {key: float(np.mean([r[key] for r in runs]))
                     for key in ("destroy_f1", "destroy_recall", "progress_mae",
                                 "attack_progress_mae")},
        }
        print(mode, json.dumps(report["modes"][mode]["mean"]))
    full = report["modes"]["full"]["mean"]
    no_voxel = report["modes"]["no_voxel"]["mean"]
    voxel_f1_drop = full["destroy_f1"] - no_voxel["destroy_f1"]
    voxel_progress_increase = no_voxel["progress_mae"] - full["progress_mae"]
    voxel_necessary = voxel_f1_drop > 0.05 or voxel_progress_increase > 0.005
    report["conclusion"] = {
        "voxel_necessary_in_current_task": voxel_necessary,
        "destroy_f1_drop_no_voxel": voxel_f1_drop,
        "progress_mae_increase_no_voxel": voxel_progress_increase,
        "statement": ("Current task provides evidence that voxel input matters."
                      if voxel_necessary else
                      "Current task does not demonstrate that voxel input is necessary."),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["conclusion"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="datasets/tiny_voxel_interactions_v1")
    p.add_argument("--output", default="outputs/tiny_state_model/ablation.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=1)
    main(p.parse_args())
