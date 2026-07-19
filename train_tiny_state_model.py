"""Train/evaluate the tiny state probe on scene-disjoint splits and 3 seeds."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from voxel_schema import KEY_IDX
from tiny_state_model import TinyStateModel
from tiny_voxel_dataset import TinyVoxelTransitionDataset


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def loss_fn(output, batch):
    absent = (~batch["target_present_next"].bool()).float()
    transition = batch["target_present"].bool() & (~batch["target_present_next"].bool())
    metric_action = batch.get("action_original", batch["action"])
    attack = metric_action[:, KEY_IDX["attack"]] > 0.5
    bce = F.binary_cross_entropy_with_logits(output["absent_logit"], absent, reduction="none")
    cls_weight = 1.0 + transition.float() * 6.0 + attack.float() * 1.5
    progress_error = (output["progress"] - batch["break_progress_next"].float()).square()
    progress_weight = 1.0 + attack.float() * 2.0
    return (bce * cls_weight).mean() + 3.0 * (progress_error * progress_weight).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        batch = move(batch, device)
        out = model(batch)
        rows.append({
            "absent_prob": torch.sigmoid(out["absent_logit"]).cpu(),
            "progress": out["progress"].cpu(),
            "present": batch["target_present"].cpu(),
            "present_next": batch["target_present_next"].cpu(),
            "progress_next": batch["break_progress_next"].cpu(),
            "attack": (batch.get("action_original", batch["action"])
                       [:, KEY_IDX["attack"]] > 0.5).cpu(),
        })
    cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    pred_absent = cat["absent_prob"] >= 0.5
    true_absent = ~cat["present_next"].bool()
    tp = int((pred_absent & true_absent).sum())
    fp = int((pred_absent & ~true_absent).sum())
    fn = int((~pred_absent & true_absent).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    pred_destroy = cat["present"].bool() & pred_absent
    true_destroy = cat["present"].bool() & true_absent
    dtp = int((pred_destroy & true_destroy).sum())
    dfp = int((pred_destroy & ~true_destroy).sum())
    dfn = int((~pred_destroy & true_destroy).sum())
    dprecision = dtp / max(dtp + dfp, 1)
    drecall = dtp / max(dtp + dfn, 1)
    df1 = 2 * dprecision * drecall / max(dprecision + drecall, 1e-12)
    attack_mask = cat["attack"].bool()
    return {
        "presence_accuracy": float((pred_absent == true_absent).float().mean()),
        "absent_precision": precision, "absent_recall": recall, "absent_f1": f1,
        "destroy_precision": dprecision, "destroy_recall": drecall, "destroy_f1": df1,
        "destroy_true": int(true_destroy.sum()), "destroy_pred": int(pred_destroy.sum()),
        "progress_mae": float((cat["progress"] - cat["progress_next"]).abs().mean()),
        "attack_progress_mae": float((cat["progress"][attack_mask]
                                      - cat["progress_next"][attack_mask]).abs().mean()),
    }


def persistence_baseline(loader):
    present, present_next = [], []
    for batch in loader:
        present.append(batch["target_present"].bool())
        present_next.append(batch["target_present_next"].bool())
    current, nxt = torch.cat(present), torch.cat(present_next)
    pred_destroy = torch.zeros_like(current)
    true_destroy = current & ~nxt
    return {
        "presence_accuracy": float((current == nxt).float().mean()),
        "destroy_recall": 0.0, "destroy_f1": 0.0,
        "destroy_true": int(true_destroy.sum()), "destroy_pred": int(pred_destroy.sum()),
    }


def train_seed(seed, loaders, device, args):
    seed_all(seed)
    model = TinyStateModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_state, best_val, best_epoch, stale = None, float("inf"), -1, 0
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        for batch in loaders["train"]:
            batch = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
        # Use the same weighted objective for early stopping, never test metrics.
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in loaders["val"]:
                batch = move(batch, device)
                val_losses.append(float(loss_fn(model(batch), batch)))
        val = float(np.mean(val_losses))
        if val < best_val - 1e-5:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, {
        "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val,
        "train_seconds": round(time.perf_counter() - start, 3),
        "val": evaluate(model, loaders["val"], device),
        "test": evaluate(model, loaders["test"], device),
    }


def main(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    datasets = {s: TinyVoxelTransitionDataset(args.dataset, s, structured_only=True)
                for s in ("train", "val", "test")}
    loaders = {
        s: DataLoader(ds, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=0)
        for s, ds in datasets.items()
    }
    seeds = [int(x) for x in args.seeds.split(",")]
    runs, models = [], []
    for seed in seeds:
        model, report = train_seed(seed, loaders, device, args)
        runs.append(report)
        models.append(model.cpu())
        print(json.dumps(report, indent=2))
    test_f1 = [r["test"]["destroy_f1"] for r in runs]
    test_acc = [r["test"]["presence_accuracy"] for r in runs]
    report = {
        "device": str(device), "parameters": sum(p.numel() for p in models[0].parameters()),
        "dataset_sizes": {k: len(v) for k, v in datasets.items()},
        "persistence_baseline_test": persistence_baseline(loaders["test"]),
        "runs": runs,
        "aggregate": {
            "presence_accuracy_mean": float(np.mean(test_acc)),
            "presence_accuracy_min": float(np.min(test_acc)),
            "destroy_f1_mean": float(np.mean(test_f1)),
            "destroy_f1_min": float(np.min(test_f1)),
        },
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Save every seed rather than cherry-picking a test winner.
    for model, run in zip(models, runs):
        torch.save({"model": model.state_dict(), "report": run}, out / f"seed{run['seed']}.pt")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="datasets/tiny_voxel_interactions_v1")
    p.add_argument("--output", default="outputs/tiny_state_model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=1)
    main(p.parse_args())
