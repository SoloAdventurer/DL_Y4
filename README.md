# DL-1 Medical Image Diagnosis: Pneumonia Detection from Chest X-rays

Deep Learning course project, Fall 2026 (solo: Mohamed Kotb). Plan: [`DL-1_Project_Plan.pdf`](DL-1_Project_Plan.pdf).

We reproduce three transfer-learning papers on the same dataset and splits, then test an improvement
(DenseNet-121 + CBAM attention + focal loss).

| Folder | Paper | Model |
|---|---|---|
| `mohamed_kotb_paper1/` | Kermany et al., Cell 2018 | InceptionV3, frozen features + softmax |
| `mohamed_kotb_paper2/` | Rajpurkar et al., CheXNet, 2017 | DenseNet-121, weighted BCE |
| `mohamed_kotb_paper3/` | Rahman et al., Applied Sciences 2020 | ResNet-18, DenseNet-201 |
| `improvement/` | Ours | DenseNet-121 + CBAM + focal loss |

## Layout
```
common/       data.py (dataset, splits, transforms), metrics.py, utils.py (seeding)
notebooks/    Kaggle/Colab entry points, run in order (00_data_check, ...)
results/      split files, metrics, figures
slides/       final presentation
```

## Data
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia),
the dataset released with Kermany et al. On Kaggle, add it to the notebook as an input; on Colab,
the first notebook downloads it with the Kaggle API.

**Splits** (`common/data.py`):
- `official` (all comparisons): the official 624-image test set; the 16-image official `val/` is merged
  into train, and a new 10% validation set is split off **by patient**. The test set is never used for
  model selection.
- `random` (critique of Paper 3 only): all images pooled and split at random, image by image, as in
  Paper 3. This lets the same patient appear in train and test.

## Running
1. Open `notebooks/00_data_check.ipynb` on Kaggle or Colab (it clones this repo automatically).
2. Run all cells: it checks counts, patient overlap and augmentation.
3. `notebooks/01_paper1_inceptionv3.ipynb` (GPU on): leakage check between train and test, then Paper 1.

Seeds: the data split uses a fixed seed (42); training seeds are set with `common.utils.set_seed`.
