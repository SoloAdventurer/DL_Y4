"""Reproduction of Rahman et al. (Applied Sciences 2020), normal vs pneumonia.

What the paper did (Sec. 3):
  - Four ImageNet CNNs fine-tuned in MATLAB; we reproduce ResNet-18 (cheapest) and DenseNet-201 (best).
  - SGD with momentum 0.9, lr 0.0003, mini-batch 16, 224 x 224 inputs.
  - Augmentation (rotation, 10% scaling, 10% shifts) used to grow each class to 4,500 training images,
    i.e. a class-balanced training set.
  - Its own random image-level split of the pooled Kaggle images (binary test set of 419 images), no
    patient-level split described. Reported DenseNet-201: accuracy 98.0%, sensitivity 99%, specificity 97%.

What we do:
  - Same models, optimiser, lr, batch size and input size; class balance via a balanced sampler.
  - Main results on our official split (patient-level validation, official 624-image test set).
  - Critique experiment: DenseNet-201 trained and tested on a random image-level split like the paper's.
    If it scores much higher than on the official test set, Paper 3's 98% was partly inflated by its split.
  - No epoch count is given: up to 15 epochs, early stopping after 4 without validation improvement,
    constant lr (no schedule is mentioned).

Usage (Kaggle): python -m mohamed_kotb_paper3.train
"""
import argparse

from common.experiment import run_experiment

PAPER_RESULTS = {
    "resnet18": {"accuracy": 0.964, "sensitivity": 0.97, "specificity": 0.95, "precision": 0.954, "auc": 0.963, "f1": 0.965},
    "densenet201": {"accuracy": 0.98, "sensitivity": 0.99, "specificity": 0.97, "precision": 0.97, "auc": 0.98, "f1": 0.981},
}
RECIPE = dict(loss="bce", optimizer="sgd", lr=3e-4, batch_size=16, balanced=True)


def run(models=("resnet18", "densenet201"), random_split=True, seeds=(0, 1, 2), out_dir="results",
        epochs=15, data_root=None):
    """Returns {experiment name: (summary, runs)}."""
    results = {}
    for m in models:
        name = f"paper3_{m}"
        results[name] = run_experiment(name, m, seeds=seeds, epochs=epochs, out_dir=out_dir,
                                       data_root=data_root, **RECIPE)
    if random_split:
        name = "paper3_densenet201_random_split"
        results[name] = run_experiment(name, "densenet201", split_mode="random", seeds=seeds,
                                       epochs=epochs, out_dir=out_dir, data_root=data_root, **RECIPE)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["resnet18", "densenet201"])
    ap.add_argument("--no-random-split", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    run(args.models, not args.no_random_split, args.seeds, args.out_dir, args.epochs)
