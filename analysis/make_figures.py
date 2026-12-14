"""Day 5: figures for the report and slides, built only from result files committed in results/.

    results/per_seed_results.csv      every fine-tuned run (experiment, seed, test metrics, val accuracy)
    results/kaggle/paper2/.../results.json   CheXNet per-image test probabilities (ROC curve)

Usage (no GPU needed):  python -m analysis.make_figures   ->  results/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
N_POS, N_NEG = 390, 234  # official test set: pneumonia, normal

# colours: categorical slots in fixed order, recessive ink and grid
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})

# experiment id -> (label, group); "ours" rows are highlighted
MODELS = {
    "paper1_inceptionv3": ("Paper 1: InceptionV3, frozen", "Reproductions"),
    "paper2_chexnet_densenet121": ("Paper 2: CheXNet DenseNet-121", "Reproductions"),
    "paper3_resnet18": ("Paper 3: ResNet-18", "Reproductions"),
    "paper3_densenet201": ("Paper 3: DenseNet-201", "Reproductions"),
    "improvement_focal": ("+ focal loss", "Ablation (CheXNet schedule)"),
    "improvement_cbam": ("+ CBAM", "Ablation (CheXNet schedule)"),
    "improvement_cbam_focal": ("+ CBAM + focal (ours)", "Ablation (CheXNet schedule)"),
    "schedule_baseline": ("DenseNet-121 baseline", "Gentle lr schedule"),
    "schedule_cbam_focal": ("+ CBAM + focal (ours)", "Gentle lr schedule"),
}
OURS = {"improvement_cbam_focal", "schedule_cbam_focal"}


def load_runs() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "per_seed_results.csv")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_reported_vs_ours(runs):
    """The papers' accuracy vs ours on the official test set, and the effect of Paper 3's random split."""
    mean = runs.groupby("experiment").mean(numeric_only=True)
    rows = [("Paper 1: InceptionV3", 0.928, "paper1_inceptionv3", None),
            ("Paper 3: ResNet-18", 0.964, "paper3_resnet18", None),
            ("Paper 3: DenseNet-201", 0.980, "paper3_densenet201", "paper3_densenet201_random_split")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (label, reported, ours, random_split) in enumerate(rows):
        y = len(rows) - 1 - i
        acc = mean.loc[ours, "accuracy"]
        ax.plot([acc, reported], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(reported, y, s=90, color=BLUE, zorder=3, label="Reported in the paper" if i == 0 else None)
        ax.scatter(acc, y, s=90, color=ORANGE, zorder=3, label="Ours, official test set" if i == 0 else None)
        ax.annotate(f"{reported:.1%}", (reported, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
        ax.annotate(f"{acc:.1%}", (acc, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
        if random_split:
            r = mean.loc[random_split, "accuracy"]
            y -= 0.22  # sits just below the paper's dot, which it would otherwise cover
            ax.scatter(r, y, s=90, marker="D", color=AQUA, edgecolor="white", lw=1.5, zorder=4,
                       label="Ours, paper's random split (leaks patients)")
            ax.annotate(f"{r:.1%}", (r, y), xytext=(0, -15), textcoords="offset points",
                        ha="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.75, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Test accuracy (mean of 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=9)
    ax.set_title("Published accuracy vs our reproductions", loc="left", color=INK)
    save(fig, "reported_vs_ours.png")


def fig_all_models(runs):
    """Every model on the official test set: per-seed dots and the mean, one panel per metric."""
    order = list(MODELS)
    metrics = [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
               ("auc", "AUC")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    ys = {e: len(order) - 1 - i for i, e in enumerate(order)}
    for ax, (m, title) in zip(axes, metrics):
        for e in order:
            v = runs.loc[runs.experiment == e, m].to_numpy()
            c = ORANGE if e in OURS else BLUE
            ax.scatter(v, [ys[e]] * len(v), s=14, color=c, alpha=0.45, lw=0, zorder=2)
            ax.scatter(v.mean(), ys[e], s=70, marker="|", color=c, lw=2.5, zorder=3)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
        # group separators
        for y in (ys["paper3_densenet201"] - 0.5, ys["improvement_cbam_focal"] - 0.5):
            ax.axhline(y, color=GRID, lw=1)
    axes[0].set_yticks([ys[e] for e in order], [MODELS[e][0] for e in order])
    for ax, lim in zip(axes, [(0.78, 0.95), (0.96, 1.0), (0.45, 0.9), (0.92, 0.985)]):
        ax.set_xlim(*lim)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle("All models on the official test set (dots: seeds 0-2, bar: mean)", x=0.01, ha="left",
                 color=INK)
    fig.tight_layout()
    save(fig, "all_models_test_metrics.png")


def fig_val_vs_test(runs):
    """Validation accuracy (images from the training folder) vs official test accuracy."""
    mean = runs.groupby("experiment").mean(numeric_only=True)
    order = [e for e in MODELS if e in mean.index] + ["paper3_densenet201_random_split"]
    labels = {**{e: MODELS[e][0] for e in MODELS},
              "paper3_densenet201_random_split": "DenseNet-201, random split"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, e in enumerate(order):
        y = len(order) - 1 - i
        v, t = mean.loc[e, "val_accuracy"], mean.loc[e, "accuracy"]
        ax.plot([t, v], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(v, y, s=60, color=BLUE, zorder=3, label="Validation (training folder)" if i == 0 else None)
        ax.scatter(t, y, s=60, color=ORANGE, zorder=3, label="Official test set" if i == 0 else None)
        ax.annotate(f"−{v - t:.1%}" if v > t else f"+{t - v:.1%}", (min(v, t), y), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", color=INK_2, fontsize=8)
    ax.axhline(0.5, color=GRID, lw=1)
    ax.set_yticks(range(len(order)), [labels[e] for e in order][::-1])
    ax.set_xlim(0.72, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Accuracy (mean of 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=9)
    ax.set_title("Validation vs test accuracy: the official test set is harder", loc="left", color=INK)
    save(fig, "val_vs_test.png")


def fig_confusion(runs):
    """Mean confusion matrices (over 3 seeds) at threshold 0.5, reconstructed from sensitivity/specificity."""
    shown = ["paper1_inceptionv3", "paper2_chexnet_densenet121", "paper3_resnet18", "schedule_cbam_focal"]
    titles = ["Paper 1: InceptionV3", "Paper 2: CheXNet", "Paper 3: ResNet-18", "Ours: CBAM + focal"]
    mean = runs.groupby("experiment").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, e, title in zip(axes, shown, titles):
        sens, spec = mean.loc[e, "sensitivity"], mean.loc[e, "specificity"]
        cm = np.array([[spec * N_NEG, (1 - spec) * N_NEG], [(1 - sens) * N_POS, sens * N_POS]])
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.0f}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if rate[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
        ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, color=INK, fontsize=10)
    fig.suptitle("Confusion matrices on the official test set (234 normal, 390 pneumonia; mean of 3 seeds)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "confusion_matrices.png")


def fig_roc_chexnet():
    """CheXNet ROC curves: the model ranks well (AUC 0.97); the problem is where threshold 0.5 sits."""
    path = RESULTS / "kaggle" / "paper2" / "results" / "paper2_chexnet_densenet121" / "results.json"
    runs = json.load(open(path, encoding="utf-8"))["runs"]
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    shades = [BLUE, "#5f9be3", "#93bcef"]
    at_spec90 = []
    for r, c in zip(runs, shades):
        y, p = np.array(r["test_labels"]), np.array(r["test_probs"])
        fpr, tpr, thr = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"seed {r['seed']} (AUC {roc_auc_score(y, p):.3f})")
        pred = p >= 0.5
        ax.scatter(((y == 0) & pred).sum() / (y == 0).sum(), ((y == 1) & pred).sum() / (y == 1).sum(),
                   s=60, color=ORANGE, zorder=4, edgecolor="white", lw=1.5)
        at_spec90.append(np.interp(0.10, fpr, tpr))
    ax.scatter([], [], s=60, color=ORANGE, edgecolor="white", lw=1.5, label="threshold 0.5")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.axvline(0.10, color=MUTED, lw=1, ls=":")
    ax.annotate(f"at 90% specificity:\nsensitivity {np.mean(at_spec90):.0%}", (0.10, 0.55), xytext=(8, 0),
                textcoords="offset points", color=INK_2, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("Sensitivity")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("CheXNet ROC on the official test set", loc="left", color=INK)
    save(fig, "roc_chexnet.png")
    return float(np.mean(at_spec90))


def main():
    runs = load_runs()
    fig_reported_vs_ours(runs)
    fig_all_models(runs)
    fig_val_vs_test(runs)
    fig_confusion(runs)
    s90 = fig_roc_chexnet()
    print(f"CheXNet sensitivity at 90% specificity: {s90:.3f}")
    g = runs.drop(columns="seed").groupby("experiment")
    # population std (ddof=0), matching the ± values in the notebooks' tables
    summary = pd.concat({"mean": g.mean(), "std": g.std(ddof=0)}, axis=1).swaplevel(axis=1).sort_index(axis=1)
    summary = summary.round(4)
    summary.to_csv(OUT / "summary_by_experiment.csv")
    print("wrote", OUT / "summary_by_experiment.csv")


if __name__ == "__main__":
    main()
