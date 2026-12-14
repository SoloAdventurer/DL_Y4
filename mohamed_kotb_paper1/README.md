# Paper 1 — Mohamed Kotb (Team Lead)

**Project:** DL-1 Medical Image Diagnosis (Pneumonia detection from chest X-rays)

## Paper
- Title: Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning
- Authors / Year: Kermany et al., Cell 2018
- Link: https://doi.org/10.1016/j.cell.2018.02.010

## Summary & Critique

**Problem.** The paper is mainly about retinal OCT scans; pneumonia vs normal on pediatric chest X-rays is
a second, shorter experiment. It also released the chest X-ray dataset that all three of our papers use
(5,232 training images, official test set of 624: 390 pneumonia, 234 normal).

**Architecture.** Transfer learning with a fixed feature extractor: InceptionV3 pretrained on ImageNet,
every convolutional layer frozen, and only a new softmax layer trained on the 2,048-d pooled features.
The authors report that fine-tuning the convolutional layers overfitted.

**Math.** For features h = f(x) from the frozen network, the trained layer is
p(y | x) = softmax(W h + b), fitted by minimising the cross-entropy
L = −Σᵢ log p(yᵢ | xᵢ) with Adam (lr 0.001, batch 1,000). With two classes this equals a logistic
regression on h, which is what we train: one logit z = wᵀh + b and binary cross-entropy.

**Reported results.** Accuracy 92.8%, sensitivity 93.2%, specificity 90.1%, AUC 0.968.

**Strengths.** Very cheap (features are computed once), a public dataset with an official, held-out test
set, and evaluation at the patient-population level rather than on a random image split.

**Assumptions and limitations we found.**
1. **Model selection on the test set.** The test partition was evaluated after every step and the best
   model kept. We measured the effect: picking the epoch by test accuracy instead of by validation loss
   adds 0.4–1.4 points of accuracy (table below). This is optimistic, but small.
2. **Inconsistent training length.** "10,000 steps, or 100 epochs" disagree: with ~5,200 images and
   batches of 1,000, 100 epochs is only ~500 steps. We ran both; neither changes the result.
3. **We could not reproduce 92.8%.** With the frozen InceptionV3 the paper describes, we get 80.3% on the
   official test set. The model calls about half of the normal test X-rays pneumonia (specificity 49%),
   while reaching 97% on validation images drawn from the training folder. The official test set is
   visibly harder than the training folder (see `results/figures/val_vs_test.png`), and frozen ImageNet
   features do not transfer across that gap.
4. **Fine-tuning helps here, contrary to the paper.** Fine-tuned networks (Papers 2 and 3) reach 91% on
   the same test set, so freezing all layers is the main reason for the gap, not overfitting.
5. **Data.** Children only, one hospital (Guangzhou), about 3:1 pneumonia:normal imbalance, and an
   official validation folder of only 16 images.

## Implementation
- Code: `train.py` (feature extraction, cached features, linear head), notebook
  `notebooks/01_paper1_inceptionv3.ipynb`.
- Data: Kaggle *Chest X-Ray Images (Pneumonia)*; official 624-image test set; 10% validation split by
  patient from the training data (no patient overlap; checked in `notebooks/00_data_check.ipynb`).
- Training: frozen InceptionV3 at 299 × 299, Adam lr 0.001, batch 1,000; both schedules; 3 seeds;
  final model by lowest validation loss.
- Run on Kaggle (GPU): `python -m mohamed_kotb_paper1.train --seeds 0 1 2`.

**Results** (official test set, mean ± std over 3 seeds; `results/kaggle/paper1/`):

| | Accuracy | Sensitivity | Specificity | AUC | Val. acc. |
|---|---|---|---|---|---|
| Paper 1 (reported) | 0.928 | 0.932 | 0.901 | 0.968 | |
| 100 epochs, epoch by val. loss (ours) | 0.803 ± 0.003 | 0.992 | 0.487 ± 0.007 | 0.931 | 0.969 |
| 100 epochs, epoch by test acc. (paper's protocol) | 0.807 ± 0.002 | 0.992 | 0.499 ± 0.004 | 0.931 | |
| 10,000 steps, epoch by val. loss (ours) | 0.800 ± 0.001 | 0.982 | 0.497 ± 0.002 | 0.929 | 0.972 |
| 10,000 steps, epoch by test acc. (paper's protocol) | 0.814 ± 0.002 | 0.992 | 0.516 ± 0.005 | 0.932 | |

## Proposed Improvement
See [`improvement/README.md`](../improvement/README.md): DenseNet-121 + CBAM + focal loss, compared with all
three reproductions on the same test set.
