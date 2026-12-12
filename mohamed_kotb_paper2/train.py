"""Reproduction of CheXNet (Rajpurkar et al. 2017), pneumonia detection.

What the paper did (Sec. 2-3):
  - DenseNet-121 pretrained on ImageNet, final layer replaced by one sigmoid output, trained end to end.
  - Weighted binary cross-entropy: w+ = |N| / (|P| + |N|), w- = |P| / (|P| + |N|).
  - Adam (beta1 0.9, beta2 0.999), batch 16, lr 0.001 divided by 10 each time the validation loss
    plateaus after an epoch; the model with the lowest validation loss is kept.
  - 224 x 224 inputs, ImageNet normalisation, random horizontal flips.
  - Trained and tested on ChestX-ray14 (112,120 adult X-rays); class activation maps for heatmaps.

What we do:
  - Same model, loss, optimiser, batch size, learning-rate schedule and selection rule.
  - Our pediatric dataset and splits (ChestX-ray14 is too large for the project time), so the paper's
    F1 0.435 / AUROC 0.768 are not directly comparable; we compare with Papers 1 and 3 instead.
  - The paper gives no epoch count: we train up to 15 epochs with early stopping after 4 epochs
    without validation improvement. Shared augmentation (flip + small affine) as for every model.

Usage (Kaggle): python -m mohamed_kotb_paper2.train
"""
import argparse

from common.experiment import run_experiment

PAPER_RESULTS = {"f1": 0.435, "auc": 0.768, "note": "ChestX-ray14, adult X-rays; not directly comparable"}


def run(seeds=(0, 1, 2), out_dir="results", epochs=15, data_root=None):
    return run_experiment("paper2_chexnet_densenet121", "densenet121", loss="weighted_bce",
                          optimizer="adam", lr=1e-3, batch_size=16, plateau_scheduler=True,
                          seeds=seeds, epochs=epochs, out_dir=out_dir, data_root=data_root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    run(args.seeds, args.out_dir, args.epochs)
