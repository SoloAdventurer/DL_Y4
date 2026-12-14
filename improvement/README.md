# Improvement: DenseNet-121 + CBAM + focal loss

## Motivation (from our reproductions)
On the official 624-image test set every reproduced model catches about 99% of pneumonia cases but
correctly clears only 76-79% of normal X-rays (CheXNet: sensitivity 0.985, specificity 0.792). Grad-CAM
shows that for many normal images the heat sits on the image edges, the shoulders or the "R" marker
rather than the lungs, which suggests the model leans on shortcuts.

## What we change
Starting from our CheXNet reproduction (`mohamed_kotb_paper2`), we change one thing at a time:

| Experiment | Model | Loss |
|---|---|---|
| baseline | DenseNet-121 | weighted BCE (CheXNet) |
| `improvement_focal` | DenseNet-121 | focal loss |
| `improvement_cbam` | DenseNet-121 + CBAM | weighted BCE |
| `improvement_cbam_focal` (ours) | DenseNet-121 + CBAM | focal loss |

- **CBAM** (Woo et al., ECCV 2018), `cbam.py`: channel attention (which features matter) followed by
  spatial attention (where in the image) after each of DenseNet-121's four dense blocks. Adds about
  0.3M parameters to the 7M of DenseNet-121.
- **Focal loss** (Lin et al., ICCV 2017), `common/losses.py`: multiplies each image's loss by
  (1 - p_t)^gamma with gamma = 2, so confidently classified images contribute little and training
  focuses on hard ones. The class weights alpha are CheXNet's (|N|/(|P|+|N|) for pneumonia), so with
  gamma = 0 the focal loss equals the weighted BCE exactly; the ablation isolates the focusing term.

Everything else matches the baseline: ImageNet weights, Adam, lr 0.001 divided by 10 on validation
plateau, batch 16, up to 15 epochs with early stopping after 4, lowest-validation-loss model, the same
seeds (0, 1, 2), splits and augmentation. The baseline is not re-run: its results (from the same code)
are loaded from `results/kaggle/paper2/`.

## Running
- `notebooks/04_improvement_cbam_focal.ipynb`: the ablation (about 70 min). Or `python -m improvement.train`.
- `notebooks/05_schedule_followup.ipynb`: the gentler-schedule follow-up (about 50 min). Or
  `python -m improvement.train --schedule`.

On Kaggle: GPU, Internet on, dataset attached, **Save Version -> Save & Run All**.

## Results
Official 624-image test set, mean ± std over seeds 0-2 (`results/kaggle/improvement/`,
`results/kaggle/schedule/`, per-seed values in `results/per_seed_results.csv`).

**1. Ablation with CheXNet's schedule** (lr cut after every epoch without improvement):

| | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| DenseNet-121, weighted BCE (CheXNet baseline) | 0.912 ± 0.012 | 0.985 ± 0.004 | 0.792 ± 0.029 | 0.972 ± 0.002 |
| + focal loss | **0.919 ± 0.009** | 0.977 ± 0.004 | **0.822 ± 0.019** | 0.968 ± 0.007 |
| + CBAM | 0.916 ± 0.003 | 0.989 ± 0.003 | 0.793 ± 0.008 | 0.971 ± 0.002 |
| + CBAM + focal (ours) | 0.887 ± 0.033 | 0.992 ± 0.004 | 0.712 ± 0.087 | 0.962 ± 0.014 |

The combined model was worse, mostly because of one seed: its validation loss spiked at epoch 3, the
schedule cut the lr to 10⁻⁷ by epoch 6, and the epoch-2 weights were kept (specificity 0.59).

**2. Follow-up with a gentler schedule** (cut after 3 epochs without improvement, early stop after 6),
both models re-run:

| | Accuracy | Sensitivity | Specificity | AUC | Best epoch |
|---|---|---|---|---|---|
| DenseNet-121, weighted BCE | 0.914 ± 0.018 | 0.996 ± 0.001 | 0.778 ± 0.049 | 0.975 ± 0.004 | 14.7 |
| + CBAM + focal (ours) | 0.910 ± 0.010 | 0.991 ± 0.005 | 0.775 ± 0.034 | 0.970 ± 0.002 | 13.3 |

Per seed, CBAM + focal minus baseline in specificity: −11.1, +1.7, +8.6 points (mean −0.3).

## Conclusions
1. **The proposed improvement does not beat CheXNet.** With a fair schedule, CBAM + focal loss ties with
   the baseline (0.910 vs 0.914 accuracy); with CheXNet's schedule it is worse.
2. **Focal loss alone gave the only gain**: +3 points of specificity (2 of 3 seeds better, 1 equal) at a
   cost of ~1 point of sensitivity. With 3 seeds this is suggestive, not conclusive.
3. **CBAM adds nothing measurable**, and Grad-CAM still shows heat on the image edges and the "R" marker
   for many normal images: attention did not remove the shortcut.
4. **CheXNet's schedule is fragile.** Cutting the lr after every bad epoch can freeze a run after 2
   epochs; waiting 3 epochs removed the failure and cut the seed-to-seed spread of the combined model
   from ±0.033 to ±0.010 accuracy.
5. **The limit is the data, not the model.** Every fine-tuned model lands at ~91% accuracy, AUC ~0.97
   and 71-82% specificity, and changing only the seed moves specificity by up to 12 points — more than
   any architecture or loss change. All fine-tuned models score 4-9 points higher on validation images from the
   training folder than on the official test set (`results/figures/val_vs_test.png`). The ROC curves show
   the models rank images well (CheXNet: 94% sensitivity at 90% specificity); the errors come from where
   the 0.5 threshold falls on a test set that differs from the training data.

**Future work:** choose the decision threshold on data that resembles the deployment setting (a small
labelled sample from the target hospital), domain-adaptation or stronger intensity/contrast
augmentation, masking text markers before training, and more seeds or longer training (the
gentle-schedule models picked epochs 13-15 of 15).
