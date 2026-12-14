# Paper 3 — Mohamed Kotb (Team Lead)

**Project:** DL-1 Medical Image Diagnosis (Pneumonia detection from chest X-rays)

## Paper
- Title: Transfer Learning with Deep Convolutional Neural Network (CNN) for Pneumonia Detection Using Chest X-ray
- Authors / Year: Rahman et al., Applied Sciences 2020
- Link: https://doi.org/10.3390/app10093233

## Summary & Critique

**Problem.** Normal vs pneumonia (plus bacterial vs viral, and all three classes) on the same Kaggle
pediatric dataset as Paper 1.

**Architecture.** Four ImageNet CNNs fine-tuned end to end in MATLAB: AlexNet, ResNet-18, DenseNet-201
and SqueezeNet. We reproduce ResNet-18 (cheapest) and DenseNet-201 (best reported).

**Math.** Standard cross-entropy, trained with SGD with momentum:
v ← 0.9 · v − η ∇L(θ),  θ ← θ + v, with η = 0.0003 and mini-batches of 16. Augmentation (rotation, 10%
scaling, 10% shifts) grows each class to 4,500 training images, so the classes are balanced; we get the
same balance with a balanced sampler.

**Reported results.** DenseNet-201: accuracy 98.0%, sensitivity 99%, specificity 97%.
ResNet-18: accuracy 96.4%, sensitivity 97%, specificity 95%.

**Strengths.** Compares several architectures under one recipe; handles class imbalance explicitly;
reports sensitivity and specificity, not just accuracy.

**Assumptions and limitations we found.**
1. **The split leaks patients, and that explains the 98%.** The paper pools all images and splits them
   at random, image by image; no patient-level split is described. In this dataset one child often has
   several X-rays. Using the same kind of random split, **63% of test images (294 of 469) come from a
   child who is also in the training set**. Our experiment, with the same model and recipe:

   | DenseNet-201 | Accuracy | Specificity | AUC |
   |---|---|---|---|
   | Paper 3, reported (random split) | 0.980 | 0.970 | 0.980 |
   | Ours, random split like the paper | **0.982 ± 0.004** | 0.984 ± 0.006 | 0.998 |
   | Ours, official test set | **0.904 ± 0.014** | 0.759 ± 0.040 | 0.974 |

   We match the paper's number exactly on its kind of split, and lose 8 points on the official test set.
   The model partly recognises patients it has already seen (`results/figures/reported_vs_ours.png`).
2. **Bigger is not better on the honest test set.** DenseNet-201 (20M parameters) is no better than
   ResNet-18 (11M): 90.4% vs 91.5% accuracy, and it varies more between seeds.
3. **Cross-validation is claimed but one split is reported**, and the results cannot be compared with
   Paper 1, which used the official test set.
4. **Missing details.** No epoch count or learning-rate schedule is given; we use up to 15 epochs with
   early stopping after 4 and a constant lr.
5. **Same weakness as every model.** On the official test set it catches ~99% of pneumonia but clears
   only 76–79% of normal X-rays, and Grad-CAM for correctly classified normal images often sits on the
   image corners and the "R" marker rather than the lungs.

## Implementation
- Code: `train.py` (recipe, `RECIPE`), shared code in `common/`; notebook
  `notebooks/03_paper3_resnet_densenet.ipynb`.
- Splits (`common/data.py`): `official` (patient-level validation, official 624-image test set) and
  `random` (all images pooled and split image by image, 8% test, as in the paper).
- Training: SGD momentum 0.9, lr 0.0003, batch 16, 224 × 224, balanced sampler, up to 15 epochs with
  early stopping after 4, 3 seeds. ResNet-18 ~2 min per seed, DenseNet-201 ~10 min on a Kaggle T4.
- Run on Kaggle (GPU): `python -m mohamed_kotb_paper3.train`.

**Results** (test set of each split, mean ± std over 3 seeds; `results/kaggle/paper3/`):

| | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| ResNet-18, reported | 0.964 | 0.970 | 0.950 | 0.965 | 0.963 |
| DenseNet-201, reported | 0.980 | 0.990 | 0.970 | 0.981 | 0.980 |
| ResNet-18, official split (ours) | 0.915 ± 0.004 | 0.989 ± 0.007 | 0.791 ± 0.017 | 0.935 ± 0.003 | 0.974 ± 0.002 |
| DenseNet-201, official split (ours) | 0.904 ± 0.014 | 0.991 ± 0.001 | 0.759 ± 0.040 | 0.928 ± 0.010 | 0.974 ± 0.004 |
| DenseNet-201, random split (ours) | 0.982 ± 0.004 | 0.981 ± 0.007 | 0.984 ± 0.006 | 0.987 ± 0.003 | 0.998 ± 0.001 |

## Proposed Improvement
See [`improvement/README.md`](../improvement/README.md): DenseNet-121 + CBAM + focal loss, evaluated on the
official test set only, for the reason above.
