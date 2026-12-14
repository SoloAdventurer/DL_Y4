"""Run one fine-tuning experiment (a model + training recipe) over several seeds and save everything:
per-seed test metrics, training history, test-set probabilities (for ROC curves) and, for the first
seed, the trained weights (for Grad-CAM). Used by Papers 2 and 3 and by the improvement.
"""
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import cache_resized, class_counts, find_data_root, make_loaders, make_splits
from .losses import FocalLoss, WeightedBCE
from .metrics import binary_metrics
from .models import build_model
from .train import fit, predict
from .utils import get_device, save_json, set_seed

METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]


def make_loss(name: str, train_records):
    if name == "bce":
        return torch.nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        return WeightedBCE(*class_counts(train_records))
    if name == "focal":
        return FocalLoss(*class_counts(train_records), gamma=2.0)
    raise ValueError(f"unknown loss: {name}")


def make_optimizer(name: str, params, lr: float):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    raise ValueError(f"unknown optimizer: {name}")


def summarize(runs: list[dict]) -> dict:
    out = {}
    for part in ("test", "val"):
        out[part] = {k: {"mean": float(np.mean([r[part][k] for r in runs])),
                         "std": float(np.std([r[part][k] for r in runs]))} for k in METRICS}
    out["best_epoch"] = {"mean": float(np.mean([r["best_epoch"] for r in runs])),
                         "std": float(np.std([r["best_epoch"] for r in runs]))}
    return out


def run_experiment(name: str, model: str | Callable, loss: str, optimizer: str, lr: float,
                   seeds=(0, 1, 2), epochs: int = 15, batch_size: int = 16, img_size: int = 224,
                   plateau_scheduler: bool = False, plateau_patience: int = 0, early_stop_patience: int | None = 4,
                   balanced: bool = False, split_mode: str = "official", split_seed: int = 42,
                   out_dir="results", data_root=None, num_workers: int = 4) -> tuple[dict, list[dict]]:
    """model: a name for common.models.build_model, or a function returning a model.
    plateau_scheduler: divide lr by 10 whenever validation loss stops improving (CheXNet).
    plateau_patience: epochs without improvement before each cut (CheXNet: 0, i.e. after every bad epoch).
    Returns (summary over seeds, list of per-seed results)."""
    device = get_device()
    out_dir = Path(out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    root = find_data_root(data_root)
    splits = make_splits(root, mode=split_mode, seed=split_seed)
    splits = cache_resized(splits, img_size)
    config = {k: v for k, v in locals().items() if k in (
        "name", "loss", "optimizer", "lr", "epochs", "batch_size", "img_size", "plateau_scheduler",
        "plateau_patience", "early_stop_patience", "balanced", "split_mode", "split_seed")}
    config["model"] = model if isinstance(model, str) else getattr(model, "__name__", "custom")
    print(f"=== {name} on {device} | " + ", ".join(f"{k}={v}" for k, v in config.items() if k != "name"))

    runs = []
    for seed in seeds:
        set_seed(seed)
        loaders = make_loaders(splits, img_size, batch_size, num_workers=num_workers, balanced=balanced)
        net = build_model(model) if isinstance(model, str) else model()
        loss_fn = make_loss(loss, splits["train"])
        opt = make_optimizer(optimizer, net.parameters(), lr)
        sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1,
                                                            patience=plateau_patience)
                 if plateau_scheduler else None)
        t0 = time.time()
        print(f"--- seed {seed}")
        history, best_epoch = fit(net, loaders, loss_fn, opt, device, epochs, scheduler=sched,
                                  early_stop_patience=early_stop_patience)
        y_val, p_val, _ = predict(net, loaders["val"], device)
        y_test, p_test, _ = predict(net, loaders["test"], device)
        r = {"seed": seed, "best_epoch": best_epoch, "minutes": (time.time() - t0) / 60,
             "val": binary_metrics(y_val, p_val), "test": binary_metrics(y_test, p_test),
             "test_labels": y_test.tolist(), "test_probs": p_test.tolist(), "history": history}
        print(f"seed {seed}: best epoch {best_epoch} | test acc {r['test']['accuracy']:.4f} "
              f"sens {r['test']['sensitivity']:.4f} spec {r['test']['specificity']:.4f} "
              f"AUC {r['test']['auc']:.4f} | val acc {r['val']['accuracy']:.4f} | {r['minutes']:.1f} min")
        if seed == seeds[0]:
            torch.save(net.state_dict(), out_dir / f"model_seed{seed}.pt")
        runs.append(r)
        del net, opt, loaders
        torch.cuda.empty_cache()

    summary = summarize(runs)
    save_json({"config": config, "summary": summary, "runs": runs}, out_dir / "results.json")
    print(f"saved {out_dir / 'results.json'}")
    return summary, runs
