"""Reproduction of Kermany et al. (Cell 2018), pneumonia vs normal.

What the paper did (STAR Methods, "Transfer Learning Methods"):
  - InceptionV3 pretrained on ImageNet; all convolutional layers frozen and used as a fixed feature
    extractor. Each image's "bottleneck" features are computed once and cached.
  - Only a new final softmax layer is trained: Adam, lr 0.001, batches of 1,000, "10,000 steps, or 100
    epochs". These disagree: with ~5,200 training images, 100 epochs of 1,000 is only ~500 steps.
  - The test partition was evaluated after every step and the best-performing model was kept.

What we do:
  - Same frozen InceptionV3 (299 x 299 input) and cached 2,048-d features; same optimiser, lr and batch.
  - Both readings of the training length: 100 epochs, and 10,000 steps (2,000 epochs at 5 steps/epoch).
  - A 2-class softmax equals a sigmoid on one logit, so we train nn.Linear(2048, 1) with BCE.
  - The final model is picked by lowest *validation* loss. We also record the paper's protocol
    (best epoch by test accuracy) to measure how optimistic it is.

Usage (Kaggle): python -m mohamed_kotb_paper1.train --seeds 0 1 2
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common.data import ChestXrayDataset, find_data_root, get_transforms, make_splits
from common.metrics import binary_metrics
from common.utils import get_device, save_json, set_seed

IMG_SIZE = 299  # InceptionV3 input size
FEATURE_DIM = 2048
PAPER_RESULTS = {"accuracy": 0.928, "sensitivity": 0.932, "specificity": 0.901, "auc": 0.968}
BATCH_SIZE = 1000
# The paper's two descriptions of the training length (see module docstring)
SCHEDULES = {"100 epochs": {"epochs": 100}, "10,000 steps": {"steps": 10_000}}


def build_feature_extractor() -> nn.Module:
    """ImageNet InceptionV3 with the classifier removed; outputs the 2,048-d pooled features."""
    from torchvision.models import Inception_V3_Weights, inception_v3

    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()  # in eval mode the auxiliary classifier is skipped and a plain tensor is returned
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def extract_features(model, records, device, batch_size=64, num_workers=2):
    """Run every image once through the frozen network (the paper's cached "bottlenecks").
    No augmentation: cached features are fixed, exactly as in the paper."""
    loader = DataLoader(ChestXrayDataset(records, get_transforms(IMG_SIZE, train=False)),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.to(device)
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            f = model(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels).float()


def load_or_extract(splits, cache_dir: Path, device) -> dict:
    """Features for every split, cached to disk so re-runs and extra seeds are instant."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, model = {}, None
    for name, records in splits.items():
        path = cache_dir / f"inceptionv3_{name}.pt"
        if path.exists():
            out[name] = torch.load(path)
            if len(out[name][1]) == len(records):
                continue
        if model is None:
            model = build_feature_extractor()
        print(f"extracting {name} features ({len(records)} images)...")
        out[name] = extract_features(model, records, device)
        torch.save(out[name], path)
    return out


def train_head(features: dict, seed: int, device, epochs=100, batch_size=1000, lr=1e-3) -> dict:
    """Train the new final layer. Records validation loss and test metrics every epoch."""
    set_seed(seed)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = (
        (features[s][0].to(device), features[s][1].to(device)) for s in ("train", "val", "test"))
    head = nn.Linear(FEATURE_DIM, 1).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(x_tr), generator=gen).to(device)
        train_loss = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            loss = loss_fn(head(x_tr[idx]).squeeze(1), y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(idx)

        head.eval()
        with torch.no_grad():
            val_logits = head(x_va).squeeze(1)
            test_logits = head(x_te).squeeze(1)
            val_loss = loss_fn(val_logits, y_va).item()
        history.append({
            "epoch": epoch,
            "train_loss": train_loss / len(perm),
            "val_loss": val_loss,
            "val": binary_metrics(y_va.cpu().numpy(), torch.sigmoid(val_logits).cpu().numpy()),
            "test": binary_metrics(y_te.cpu().numpy(), torch.sigmoid(test_logits).cpu().numpy()),
        })

    by_val = min(history, key=lambda h: h["val_loss"])            # our protocol
    by_test = max(history, key=lambda h: h["test"]["accuracy"])   # the paper's protocol
    return {"seed": seed,
            "best_by_val": {"epoch": by_val["epoch"], "val_accuracy": by_val["val"]["accuracy"], **by_val["test"]},
            "best_by_test": {"epoch": by_test["epoch"], **by_test["test"]},
            "history": history}


def summarize(results: list[dict]) -> dict:
    """Mean and std over seeds of the test metrics, for both selection protocols."""
    keys = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "epoch"]
    summary = {}
    for protocol in ("best_by_val", "best_by_test"):
        vals = {k: [r[protocol][k] for r in results] for k in keys}
        summary[protocol] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in vals.items()}
    va = [r["best_by_val"]["val_accuracy"] for r in results]
    summary["best_by_val"]["val_accuracy"] = {"mean": float(np.mean(va)), "std": float(np.std(va))}
    return summary


def run(seeds=(0, 1, 2), data_root=None, out_dir="results/paper1", split_seed=42, schedules=None):
    """Train the head for every schedule and seed. Returns ({schedule: summary}, {schedule: runs})."""
    device = get_device()
    print("device:", device)
    root = find_data_root(data_root)
    splits = make_splits(root, mode="official", seed=split_seed)
    out_dir = Path(out_dir)
    features = load_or_extract(splits, out_dir / "cache", device)
    steps_per_epoch = math.ceil(len(splits["train"]) / BATCH_SIZE)

    summaries, all_runs = {}, {}
    for name, sched in (schedules or SCHEDULES).items():
        epochs = sched.get("epochs") or math.ceil(sched["steps"] / steps_per_epoch)
        print(f"--- {name}: {epochs} epochs x {steps_per_epoch} steps")
        runs = []
        for seed in seeds:
            r = train_head(features, seed, device, epochs=epochs, batch_size=BATCH_SIZE)
            print(f"seed {seed}: by val -> epoch {r['best_by_val']['epoch']}, acc {r['best_by_val']['accuracy']:.4f} | "
                  f"by test (paper) -> epoch {r['best_by_test']['epoch']}, acc {r['best_by_test']['accuracy']:.4f}")
            runs.append(r)
        summaries[name], all_runs[name] = summarize(runs), runs

    save_json({"paper": PAPER_RESULTS, "summary": summaries, "runs": all_runs}, out_dir / "results.json")
    print("saved", out_dir / "results.json")
    return summaries, all_runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default="results/paper1")
    args = ap.parse_args()
    run(args.seeds, args.data_root, args.out_dir)
