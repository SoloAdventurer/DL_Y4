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
`notebooks/04_improvement_cbam_focal.ipynb` on Kaggle (GPU, Internet, dataset attached),
**Save Version -> Save & Run All**. About 70 minutes. Or: `python -m improvement.train`.

## Results
To be filled in after the Kaggle run.
