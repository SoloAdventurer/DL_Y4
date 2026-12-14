"""Our improvement: CheXNet's DenseNet-121 + CBAM attention + focal loss, with an ablation.

The baseline is our CheXNet reproduction (mohamed_kotb_paper2). Every variant uses exactly its recipe
(Adam, lr 0.001 divided by 10 on validation plateau, batch 16, up to 15 epochs, early stopping after 4,
lowest-validation-loss model, same seeds 0-2, same splits and augmentation) and changes one thing at a time:

    baseline                 DenseNet-121          weighted BCE   (Paper 2 results, not re-run)
    focal                    DenseNet-121          focal loss
    cbam                     DenseNet-121 + CBAM   weighted BCE
    cbam_focal (ours)        DenseNet-121 + CBAM   focal loss

Because the focal loss uses the same class weights as weighted BCE (see common.losses.FocalLoss), the
"focal" row isolates the effect of focusing on hard examples, and the "cbam" row the effect of attention.

Follow-up (notebook 05): CheXNet's schedule cuts the lr after *every* epoch without improvement, which in
one CBAM + focal run took the lr to 1e-7 by epoch 6 and stopped training after epoch 2. SCHEDULE_EXPERIMENTS
re-runs the baseline and CBAM + focal with a gentler schedule (cut after 3 bad epochs, early stop after 6).

Usage (Kaggle): python -m improvement.train   |   python -m improvement.train --schedule
"""
import argparse
import json
from pathlib import Path

from common.experiment import run_experiment
from improvement.cbam import densenet121_cbam

RECIPE = dict(optimizer="adam", lr=1e-3, batch_size=16, plateau_scheduler=True)

EXPERIMENTS = {
    "improvement_focal": dict(model="densenet121", loss="focal"),
    "improvement_cbam": dict(model=densenet121_cbam, loss="weighted_bce"),
    "improvement_cbam_focal": dict(model=densenet121_cbam, loss="focal"),
}

GENTLE_SCHEDULE = dict(plateau_patience=2, early_stop_patience=6)
SCHEDULE_EXPERIMENTS = {
    "schedule_baseline": dict(model="densenet121", loss="weighted_bce", **GENTLE_SCHEDULE),
    "schedule_cbam_focal": dict(model=densenet121_cbam, loss="focal", **GENTLE_SCHEDULE),
}

# CheXNet reproduction run on Kaggle with the same code and seeds (committed to the repo)
BASELINE_RESULTS = (Path(__file__).resolve().parent.parent / "results" / "kaggle" / "paper2" / "results"
                    / "paper2_chexnet_densenet121" / "results.json")


def load_baseline() -> tuple[dict, list[dict]]:
    with open(BASELINE_RESULTS, encoding="utf-8") as f:
        d = json.load(f)
    return d["summary"], d["runs"]


def run(experiments=tuple(EXPERIMENTS), seeds=(0, 1, 2), out_dir="results", epochs=15, data_root=None):
    """Returns {name: (summary, runs)}, including the baseline loaded from disk as "baseline"."""
    results = {"baseline": load_baseline()}
    table = {**EXPERIMENTS, **SCHEDULE_EXPERIMENTS}
    for name in experiments:
        results[name] = run_experiment(name, **{**RECIPE, **table[name]}, seeds=seeds, epochs=epochs,
                                       out_dir=out_dir, data_root=data_root)
    return results


def run_schedule(seeds=(0, 1, 2), out_dir="results", epochs=15, data_root=None):
    return run(tuple(SCHEDULE_EXPERIMENTS), seeds, out_dir, epochs, data_root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                    choices=list(EXPERIMENTS) + list(SCHEDULE_EXPERIMENTS))
    ap.add_argument("--schedule", action="store_true", help="run the gentler-schedule follow-up")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    run(tuple(SCHEDULE_EXPERIMENTS) if args.schedule else args.experiments, args.seeds, args.out_dir, args.epochs)
