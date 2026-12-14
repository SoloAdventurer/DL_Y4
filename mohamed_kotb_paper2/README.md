# Paper 2 — Mohamed Kotb (Team Lead)

**Project:** DL-1 Medical Image Diagnosis (Pneumonia detection from chest X-rays)

## Paper
- Title: CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning
- Authors / Year: Rajpurkar et al., arXiv 2017
- Link: https://arxiv.org/abs/1711.05225

## Summary & Critique

**Problem.** Pneumonia detection on adult frontal chest X-rays (ChestX-ray14, 112,120 images), compared
with four radiologists on a 420-image test set, then extended to all 14 labelled diseases.

**Architecture.** DenseNet-121 pretrained on ImageNet, final layer replaced by a single sigmoid output,
fine-tuned end to end. Class activation maps (CAM) show which regions drive the prediction.

**Math.** With p = σ(z) the predicted pneumonia probability, the paper uses a weighted binary
cross-entropy that up-weights the rarer class:

  L(X, y) = −w₊ · y · log p − w₋ · (1 − y) · log(1 − p),  w₊ = |N| / (|P| + |N|),  w₋ = |P| / (|P| + |N|)

On our training data (1,214 normal, 3,490 pneumonia) this gives w₊ = 0.258, w₋ = 0.742.
Optimisation: Adam (β = 0.9, 0.999), batch 16, lr 0.001 divided by 10 whenever validation loss plateaus;
the model with the lowest validation loss is kept.

**Reported results.** F1 0.435 vs a radiologist average of 0.387; pneumonia AUROC 0.768.

**Strengths.** A clear, simple recipe; model selection on validation, not test; a comparison with
radiologists; heatmaps for interpretability.

**Assumptions and limitations we found.**
1. **Weak evidence for "radiologist-level".** It rests on 420 images and an F1 of only 0.435; labels for
   training are mined automatically from reports and are noisy; frontal views only and no patient
   history (the paper acknowledges this).
2. **Not directly comparable to our dataset.** We could not train on ChestX-ray14 in the project time, so
   we apply the recipe to the pediatric dataset of Papers 1 and 3. There it works well: **91.2%
   accuracy, AUC 0.972**, within 1.6 points of the accuracy Paper 1 *reported*, with honest validation
   selection.
3. **The learning-rate schedule is too aggressive.** "Divide by 10 when validation loss plateaus",
   implemented as a cut after every epoch without improvement, takes the lr to 10⁻⁸ by epoch 10–13 in our
   runs (`results/kaggle/paper2/.../curves.png`), so late epochs do almost nothing. In our improvement
   ablation it made one run stop learning after epoch 2. Waiting 3 epochs before each cut removed that
   failure (see `improvement/README.md`).
4. **The weakness is specificity, and it is a threshold problem.** Sensitivity is 98.5% but specificity
   only 79%: about 1 in 5 normal children would be flagged. The ROC curve shows the model *ranks*
   images well — at 90% specificity it still has **94% sensitivity**, better than Paper 1's reported
   operating point — but the default threshold of 0.5, tuned implicitly on training-folder images, sits
   in the wrong place for the official test set (`results/figures/roc_chexnet.png`).
5. **Heatmaps reveal shortcuts.** For correctly detected pneumonia, Grad-CAM sits on the lungs; for many
   normal images it sits on the image edges, the shoulders or the "R" side marker.

## Implementation
- Code: `train.py` (recipe), shared code in `common/` (`losses.WeightedBCE`, `train.fit`,
  `experiment.run_experiment`, `gradcam.GradCAM`); notebook `notebooks/02_paper2_chexnet.ipynb`.
- Data: Kaggle *Chest X-Ray Images (Pneumonia)*; official 624-image test set; 10% patient-level
  validation split. 224 × 224, ImageNet normalisation, horizontal flip + small affine augmentation.
- Training: up to 15 epochs, early stopping after 4 epochs without validation improvement, mixed
  precision, 3 seeds. About 7 minutes per seed on a Kaggle T4.
- Grad-CAM (equal to CheXNet's CAM up to a constant for a GAP + linear head) on `model.features`.
- Run on Kaggle (GPU): `python -m mohamed_kotb_paper2.train`.

**Results** (official test set, mean ± std over 3 seeds; `results/kaggle/paper2/`). Two separate Kaggle
runs gave identical numbers.

| | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| CheXNet recipe, test (ours) | 0.912 ± 0.012 | 0.985 ± 0.004 | 0.792 ± 0.029 | 0.934 ± 0.008 | 0.972 ± 0.002 |
| CheXNet recipe, validation (ours) | 0.967 ± 0.003 | 0.958 ± 0.005 | 0.990 ± 0.003 | 0.977 ± 0.002 | 0.998 |

## Proposed Improvement
Our improvement builds directly on this model: DenseNet-121 + CBAM attention + focal loss. See
[`improvement/README.md`](../improvement/README.md).
