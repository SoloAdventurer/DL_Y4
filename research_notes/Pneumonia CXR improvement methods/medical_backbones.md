# Medical-domain and self-supervised pretrained backbones for Kermany pediatric pneumonia classification

Scope note: research done 2026-12-14 with about 16 search/fetch calls. Items marked "(inference)" are my reasoning, not sourced facts. Cost/VRAM figures are estimates (inference) unless cited.

## TorchXRayVision (Cohen et al.): weights, input conventions, use on Kermany

### Takeaway
TorchXRayVision is the easiest "CXR-native" swap for the current DenseNet-121: same architecture, `pip install torchxrayvision`, and 1-channel input scaled to [-1024, 1024]. Several weight sets exist, including one trained on RSNA Pneumonia, and the model already outputs a "Pneumonia" logit. I found no published linear-probe or fine-tune result for it on the Kermany official test set.

### Cited Findings
- DenseNet-121 (224 px) weights: `densenet121-res224-all`, `-rsna` (RSNA Pneumonia Challenge), `-nih`, `-pc` (PadChest), `-chex` (CheXpert), `-mimic_nb`, `-mimic_ch`. Also `resnet50-res512-all` (512x512), the JF Healthcare DenseNet, the official Stanford CheXpert model, Emory race and Riken age models, and an IEEE8023 VQGAN autoencoder — [GitHub mlmed/torchxrayvision](https://github.com/mlmed/torchxrayvision)
- Input convention: convert the 8-bit image to the [-1024, 1024] range, use a single colour channel, then center-crop and resize to 224 (or 512 for ResNet-50) — [GitHub README](https://github.com/mlmed/torchxrayvision)
- Loading: `model = xrv.models.DenseNet(weights="densenet121-res224-all")`. Outputs map to `model.pathologies` (18 labels including Pneumonia, Consolidation, Atelectasis, Effusion and others) — [GitHub README](https://github.com/mlmed/torchxrayvision)
- Paper: "TorchXRayVision: A library of chest X-ray datasets and models", Cohen, Viviano, Bertin, ... Bertrand (arXiv Oct 2021; MIDL 2022). The models are offered "to serve as baselines or feature extractors". The abstract has no cross-dataset numbers — [arXiv 2111.00595](https://arxiv.org/abs/2111.00595)

### Inferences
- All TorchXRayVision weights were trained on adult CXR (NIH, CheXpert, MIMIC, PadChest, RSNA). Pediatric Kermany images (ages 1–5) are out of domain for them too. Expect better low-level CXR features than ImageNet, but not a cure for the adult-to-child gap.
- Pitfall: do not feed ImageNet-normalized 3-channel tensors. Use `xrv.datasets.normalize(img, 255)` plus 1 channel. A wrong scale silently degrades features.
- Cheap experiments:
  1. Zero-shot: use the built-in "Pneumonia" (or Pneumonia+Consolidation) logit and pick a threshold on validation only.
  2. Linear probe on the 1024-d pooled features.
  3. LP-FT.
- Cost (inference): DenseNet-121 is about 8M params / about 30 MB, the same cost as the current baseline. Feature extraction for about 5.8k images takes about 1–2 min on a T4. A full fine-tune is similar to the existing runs (<1 GPU-h).
- `resnet50-res512-all` at 512 px needs about 4x the compute per image. Batch 16–32 should fit on a 16 GB T4 with AMP (inference).

### Gaps
- No source found reporting TorchXRayVision linear-probe or fine-tune accuracy, specificity or AUC on the Kermany 624-image test set.
- The license file of the repo was not read (the arXiv paper itself is CC BY 4.0). The licenses of the individual weights were not checked.

## RadImageNet (Mei et al. 2022, Radiology: AI)

### Takeaway
RadImageNet is pretrained on CT, MRI and ultrasound only, with no chest X-rays. Its reported pneumonia gain over ImageNet is small: AUC 0.85 vs 0.83 on adult RSNA. It is a weak candidate for this problem.

### Cited Findings
- Training data: 1.35M annotated CT, MRI and US images, 3 modalities, 11 anatomic regions. No chest radiographs — [PMC9530758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/)
- Pneumonia task: RSNA dataset (26,685 CXRs: 6,012 pneumonia, 20,672 non-pneumonia). AUC 0.85 ± 0.02 (RadImageNet) vs 0.83 ± 0.05 (ImageNet), a 1.9% gain with P < .001 — [PMC9530758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/)
- Larger gains appeared on small non-CXR datasets: thyroid US 0.85 vs 0.76, breast US 0.94 vs 0.90, ACL MRI 0.97 vs 0.91, meniscus MRI 0.96 vs 0.92 — [PMC9530758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/)
- Protocol: 24 scenarios. Full unfreezing used lr 1e-3 or 1e-4. Frozen or top-10-unfrozen used lr 1e-2 or 1e-3 — [PMC9530758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/)
- PyTorch weights (ResNet50, DenseNet121, InceptionResNetV2, InceptionV3) are distributed via a Google Drive link from the official repo. Code and models are CC BY 4.0 — [GitHub BMEII-AI/RadImageNet](https://www.github.com/BMEII-AI/RadImageNet); [PMC9530758](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/)

### Inferences
- With no CXR in pretraining and only about 2 AUC points on adult pneumonia, RadImageNet is low priority. TorchXRayVision or RAD-DINO are more on-domain.
- Pitfall: the Google Drive download can be awkward on Kaggle (it needs `gdown`, and quota limits may apply). The PyTorch weights are community-converted state dicts, so check the key names.

### Gaps
- No RadImageNet result on the Kermany dataset was found.

## Vision-language and foundation models (BiomedCLIP, CheXzero, MedCLIP, KAD, BiomedParse, RAD-DINO, CXR Foundation, MedImageInsight)

### Takeaway
RAD-DINO (MIT license, ViT-B/14, DINOv2 on 883k CXRs) has the strongest evidence for robustness across the adult-to-pediatric shift. A 2026 benchmark found it the most stable model when moving from adult to pediatric data, with linear probing matching or beating full fine-tuning. BiomedCLIP is the easiest zero-shot model, but its default zero-shot underperforms supervised baselines unless the threshold is calibrated on validation. Google CXR Foundation needs a gated licence and I did not verify its framework.

### Cited Findings
**RAD-DINO**
- ViT-B/14, 86.6M params, F32 safetensors, MIT license, research use only ("not meant to be used for clinical practice") — [HF microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino)
- Trained on 882,775 CXRs from MIMIC-CXR, CheXpert, NIH-CXR, PadChest and BRAX — all adult — [HF model card](https://huggingface.co/microsoft/rad-dino)
- Preprocessing: shorter side resized to 518 px with B-spline interpolation, min-max scaled to [0, 255]. Load with `from rad_dino import RadDino; encoder = RadDino(); cls, patch = encoder.extract_features(image)`. The `rad-dino` package is on PyPI, and the model is also loadable via HF transformers — [HF model card](https://huggingface.co/microsoft/rad-dino); [PyPI rad-dino](https://pypi.org/project/rad-dino/)
- The card says fine-tuning is typically unnecessary for downstream tasks — [HF model card](https://huggingface.co/microsoft/rad-dino)
- Linear probe with a frozen backbone at 518 px on RSNA-Pneumonia (5,337 test images):

  | Model | AUPRC | AUROC | Source |
  |---|---|---|---|
  | RAD-DINO | 71.0 | 88.4 | [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3) |
  | MRM | 71.4 | 89.0 | [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3) |
  | BiomedCLIP | 68.4 | 87.5 | [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3) |
  | BioViL-T | 66.8 | 86.9 | [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3) |
  | CLIP@336 | 60.0 | 84.2 | [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3) |

  On VinDr-CXR macro AUPRC: RAD-DINO 52.8, MRM 51.3, CheXzero 40.0, BiomedCLIP 35.9.
- Adult-to-pediatric benchmark (Inácio, Proença, Neves, arXiv 2610.21809). Models: DenseNet-121, EfficientNet-B0, CLIP, DINOv2, BiomedCLIP, MedCLIP, BioViL-T, RAD-DINO. Pediatric set: PediCXR, 9,125 images (7,728 train / 1,397 test), 5 labels — not Kermany. Pediatric macro-AUROC:

  | Model | Linear probe | Full fine-tune |
  |---|---|---|
  | RAD-DINO | 79.19 | 78.77 |
  | MedCLIP | 79.31 | 76.54 |
  | BiomedCLIP | 74.95 | — |
  | DenseNet-121 | 56.11 | 66.35 |

  The authors report that "all models suffer a substantial performance degradation when transferred from adult to pediatric data, with drops exceeding 10 percentage points". RAD-DINO was the most consistent across domains, and strong in-domain performance did not guarantee robustness — [arXiv 2610.21809](https://arxiv.org/html/2610.21809)

**BiomedCLIP**
- Loads via open_clip: `create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')`. ViT-B/16 at 224 px with a PubMedBERT text encoder (256 tokens). MIT license, but "any deployed use case ... is currently out of scope" — [HF model card](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
- PneumoniaMNIST (MedMNIST v2; 4,708 train / 524 val / 624 test), from "Does Bigger Mean Better?":

  | Model | Accuracy | F1 | AUC |
  |---|---|---|---|
  | BiomedCLIP zero-shot, argmax | 0.766 | 0.775 | 0.923 |
  | BiomedCLIP, threshold calibrated on validation | 0.854 | 0.884 | 0.923 |
  | Small supervised CNN (285k params, 64x64 input) | 0.832 | 0.880 | 0.931 |

  Prompts were 5 per class, e.g. "a chest X-ray showing pneumonia". Specificity and linear probe were not reported — [arXiv 2510.00411](https://arxiv.org/html/2510.00411v3)

**CheXzero**
- Image-text contrastive model for zero-shot CXR classification. A multinational benchmark reports that all models, including CheXzero, perform worse on pediatric cases — [search result pointing to arXiv 2505.16027](https://arxiv.org/pdf/2505.16027v1.pdf). This is snippet-level only: the HTML fetch returned 404, so no numbers were verified.

**MedImageInsight**
- "Beyond the Prompt" (PMLR v301, 2026) used MedImageInsight embeddings to predict pneumonia in adults and children:
  - Zero-shot prompt choice changed MCC by up to 46% and TPR by up to 56%.
  - Text+vision embedding ensembles beat fine-tuning and linear probing in low-data settings by up to 43% MCC (adults) and 35% (pediatric).

  Dataset names were not visible in the abstract — [PMLR fay26a](https://proceedings.mlr.press/v301/fay26a.html)

**Google CXR Foundation**
- Part of Google's Health AI Developer Foundations (HAI-DEF). It offers ELIXR v2.0 embeddings (32x768) and ELIXR-contrastive embeddings for zero-shot use and retrieval. It is gated on Hugging Face under the "hai-def" terms of use, and you must accept the conditions first — [HF google/cxr-foundation](https://huggingface.co/google/cxr-foundation); [model card](https://developers.google.com/health-ai-developer-foundations/cxr-foundation/model-card); [HAI-DEF arXiv 2411.15128](https://arxiv.org/html/2411.15128)

### Inferences
- **RAD-DINO.** It has the best-supported fit to our goal of "features that generalize across shift", and 86.6M params (about 350 MB fp32) fits easily on a T4.
  - Frozen feature extraction at 518 px for about 5.8k images: roughly 5–10 min on a T4 with fp16.
  - A logistic-regression or linear head on the CLS token (optionally concatenated with mean-pooled patch tokens) takes seconds.
  - A full fine-tune at 518 px is heavy: batch about 8–16 with AMP and gradient checkpointing, roughly 1–2 GPU-h for 10 epochs. LP-FT with a small lr (about 1e-5) is the sensible fine-tune variant.
- **BiomedCLIP.**
  - Zero-shot is a cheap "no training" baseline: about 1 min.
  - The probability threshold must be calibrated on validation, never on test.
  - The 3-channel 224 px input via open_clip's `preprocess` is simple.
- **PneumoniaMNIST.** Its 624 test images match the size of the Kermany official test split. PneumoniaMNIST is derived from Kermany, but at 28 px (or MedMNIST+ 64–224 px). Numbers from it are only loosely comparable to our 224 px setup.
- **Expected effect.** Specificity is our weak point (71–82%). Frozen CXR-native features plus a linear head with a validation-chosen threshold should mainly improve calibration and specificity. Do not expect large gains in AUC (already 0.97).
- **Kaggle pitfalls.**
  - Gated HF repos (CXR Foundation) need an HF token stored as a Kaggle secret.
  - CXR Foundation is distributed as TensorFlow/Keras-style artifacts (the repo shows `variables` folders). This is inference only and not verified, but it would complicate a pure-PyTorch pipeline.

### Gaps
- MedCLIP, KAD, BiomedParse, MedImageInsight: I did not fetch model cards. Loading details, licences and sizes are unverified. BiomedParse is a segmentation/parsing model and is likely irrelevant for image-level classification (inference).
- I found no paper reporting RAD-DINO, CheXzero, KAD or CXR Foundation results on the Kermany official 624-image test set.
- The exact MedImageInsight pneumonia AUCs and dataset names in "Beyond the Prompt" were not available from the abstract page.

## General self-supervised backbones (DINOv2, MAE): linear probe vs fine-tune on CXR

### Takeaway
Domain-specific SSL (RAD-DINO) beats generic CLIP on CXR linear probes by about 4–11 AUPRC points on RSNA pneumonia. Generic DINOv2 linear-probed on pediatric CXR also fell well below RAD-DINO and MedCLIP in the adult-to-child benchmark. Prefer a CXR-pretrained SSL model over generic DINOv2 or MAE.

### Cited Findings
- On RSNA pneumonia linear probe: CLIP@224 scored 60.1 AUPRC / 83.7 AUROC vs RAD-DINO 71.0 / 88.4 — [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3)
- The RAD-DINO paper notes that image-only SSL is better on texture-based findings, while text supervision helps with large anatomical structures — [arXiv 2401.10815](https://arxiv.org/html/2401.10815v3)
- DINOv2 and CLIP were included in the adult-to-pediatric benchmark. RAD-DINO and MedCLIP were the top pediatric linear-probe models (about 79 macro-AUROC). DenseNet-121 linear probe was 56.11, rising to 66.35 with full fine-tuning — [arXiv 2610.21809](https://arxiv.org/html/2610.21809)

### Inferences
- The pattern matches ours. ImageNet-CNN features are poor frozen (our frozen InceptionV3 reached 80%; in the benchmark, DenseNet-121 linear probe scored 56 vs 66 fine-tuned). CXR-SSL features are good frozen, and fine-tuning them gives little or negative gain under shift.

### Gaps
- DINOv2-specific pediatric numbers in arXiv 2610.21809 were not extracted.
- MAE-on-CXR results were not found in this pass.
- A search snippet claimed that frozen DINOv3-7B features underperform fully adapted 86–89M backbones on 7 CXR datasets, but I did not open or verify the source paper.

## Linear probing vs fine-tuning vs LP-FT (Kumar et al. 2022)

### Takeaway
Under distribution shift, full fine-tuning gives about 2% better in-distribution accuracy but about 7% worse out-of-distribution accuracy than linear probing. LP-FT (train the head first, then fine-tune everything) gets the best of both. This directly matches our 4–9-point validation-to-test gap.

### Cited Findings
- Across 10 distribution-shift datasets: fine-tuning is on average +2% in-distribution and −7% out-of-distribution vs linear probing. LP-FT is +1% in-distribution and +10% out-of-distribution vs full fine-tuning — [arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- Mechanism: with a randomly initialised head, fine-tuning distorts features for in-distribution data while out-of-distribution features change less. This happens even with a very small lr — [arXiv 2202.10054](https://arxiv.org/abs/2202.10054); [ICLR 2022 oral](https://iclr.cc/virtual/2022/oral/5946)
- Medical corroboration: in the adult-to-pediatric CXR benchmark, RAD-DINO linear probe (79.19) ≥ full fine-tune (78.77), and MedCLIP linear probe (79.31) > full fine-tune (76.54) — [arXiv 2610.21809](https://arxiv.org/html/2610.21809)

### Inferences
- **Recommended protocol (inference).**
  1. Extract frozen features once.
  2. Fit a logistic regression. Choose C and the decision threshold on the validation split, or on a patient-wise held-out part of train. Kermany's official 16-image val is too small, so the existing re-split should be used.
  3. Initialise the head from that fit and fine-tune the full net with lr about 1e-5 and few epochs (LP-FT).
  4. Report linear probe, fine-tune and LP-FT side by side.
- LP-FT also applies to the existing ImageNet DenseNet. It is a cheap ablation that isolates whether "feature distortion" explains part of the validation-to-test gap.

### Gaps
- I found no Kermany-specific LP vs fine-tune vs LP-FT study.

## Reported Kermany official-test results with these backbones, and protocol honesty

### Takeaway
I found no peer-reviewed result for TorchXRayVision, RAD-DINO, CXR Foundation or CheXzero on the official Kermany 624-image test set. The closest result is BiomedCLIP on PneumoniaMNIST's 624-image test: 76.6% zero-shot, 85.4% calibrated. This is below our ~91% fine-tuned ImageNet CNNs.

### Cited Findings
- BiomedCLIP on PneumoniaMNIST (624 test): accuracy 0.766 (argmax), 0.854 (threshold calibrated on validation); AUC 0.923 — [arXiv 2510.00411](https://arxiv.org/html/2510.00411v3)
- Many Kermany papers use the 5,856-image dataset (one source lists 3,883 pneumonia / 1,349 normal). Results from random re-splits are not comparable to the official test split — [JMIR AI 2025 e67621](https://ai.jmir.org/2025//e67621/)

### Inferences
- Honesty checks for any number we cite or produce:
  - Was the threshold picked on test?
  - Was the split patient-level? Kermany has multiple images per patient, so random re-splits leak.
  - Was the official 624-image test used, or a re-split?
  - Was the model selected on test?
- A medical backbone that reaches about 90% accuracy with ≥85% specificity using a validation-chosen threshold would be a meaningful result even without beating 91% accuracy (inference).

### Gaps
- Papers with Code "chest-x-ray-pneumonia" leaderboard entries were not retrieved. Papers with Code has been deprecated, so it may be unavailable.
- Kermany-specific numbers for RadImageNet, TorchXRayVision and RAD-DINO remain unreported in the sources found.

## Cost on Kaggle T4, expected effect and pitfalls (summary)

### Takeaway
All candidates fit a T4 easily. Frozen-feature experiments cost minutes, so 3–4 backbones can be screened in under 1 GPU-h total. Only full fine-tuning of RAD-DINO at 518 px is expensive (about 1–2 GPU-h).

### Cited Findings
- Model sizes:

  | Model | Size | Input | Source |
  |---|---|---|---|
  | RAD-DINO | 86.6M params | 518 px | [HF](https://huggingface.co/microsoft/rad-dino) |
  | BiomedCLIP | ViT-B/16 | 224 px | [HF](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) |
  | TorchXRayVision DenseNet-121 | — | 224 px | [GitHub](https://github.com/mlmed/torchxrayvision) |
  | TorchXRayVision ResNet-50 | — | 512 px | [GitHub](https://github.com/mlmed/torchxrayvision) |

- Licences:

  | Model | Licence / terms | Source |
  |---|---|---|
  | RAD-DINO | MIT, research use | [HF](https://huggingface.co/microsoft/rad-dino) |
  | BiomedCLIP | MIT, no deployment | [HF](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) |
  | RadImageNet | CC BY 4.0 | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530758/) |
  | CXR Foundation | Gated, HAI-DEF terms | [HF](https://huggingface.co/google/cxr-foundation) |

### Inferences
- Estimated cost and priority on a T4:

  | Priority | Backbone | Download | Frozen LP cost | Full FT / LP-FT | Expected effect | Main pitfalls |
  |---|---|---|---|---|---|---|
  | 1 | RAD-DINO | ~350 MB | ~5–10 min (518 px, fp16) | 1–2 h | Best evidence of shift robustness; LP may match FT | Must follow 518 px / min-max preprocessing; heavy at full res; adult-only pretraining |
  | 2 | TorchXRayVision DenseNet-121 (`-all`, `-rsna`) | ~30 MB | ~2 min | <1 h | CXR-native, drop-in for the current architecture; built-in Pneumonia logit | [-1024, 1024] 1-channel input; 18-label head must be replaced or ignored |
  | 3 | BiomedCLIP | ~800 MB (with text encoder) | ~2 min; zero-shot needs no training | ~1 h | Zero-shot ~77–85% (PneumoniaMNIST); LP likely better | Prompt sensitivity; threshold must come from validation |
  | 4 | TorchXRayVision ResNet-50 at 512 px | ~100 MB | ~5 min | ~2 h | Higher resolution may help subtle opacities | 4x compute |
  | 5 | RadImageNet | ~100 MB | ~2 min | <1 h | Small gain at best; no CXR in pretraining | Google Drive download |

- Download sizes are estimates from param counts. BiomedCLIP's text encoder is PubMedBERT-base, so about 110M extra params.

### Gaps
- No measured T4 timings were found in the sources; all timings above are estimates.
