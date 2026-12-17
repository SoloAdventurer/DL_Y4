# Shortcut mitigation for CXR pneumonia classifiers: preprocessing, segmentation, augmentation, group-robustness

Context: Kermany pediatric CXR (Kaggle "Chest X-Ray Images (Pneumonia)"), official test set of 624 images. Our models: ~91% accuracy, AUC ~0.97, sensitivity ~99%, specificity 71-82%. Grad-CAM shows heat on edges, shoulders and the "R" marker. CBAM and focal loss did not help.

Budget note: about 18 tool calls were used. Several primary sources were paywalled or blocked: the DeGrave Nature MI paper (nature.com redirect; medRxiv returned 403), the ISNet Nature Comms full text, and PubMed 37940797. Where only an abstract or a news summary was available, that is stated.

## Q1. Off-the-shelf lung segmentation, then crop or mask: which models, and does it help or hurt?

### Takeaway
Off-the-shelf PyTorch lung segmenters exist (TorchXRayVision ChestX-Det PSPNet, HybridGNet/CheXmask weights), and one Kermany-based project already uses the TorchXRayVision PSPNet. The evidence is mixed. Hard masking (zeroing non-lung pixels) usually lowers in-distribution scores, and it lowers them significantly on PA views. Bounding-box cropping is roughly neutral in-distribution and in some reports transfers better to external hospitals. Segmentation moves saliency onto the lungs, but it does not remove dataset/source bias.

### Cited Findings
**Available models**
- TorchXRayVision ships `xrv.baseline_models.chestx_det.PSPNet()`. It outputs `[1, 14, 512, 512]` masks for 14 structures: left and right clavicles, scapulae and lungs, plus hilus pulmonis, heart, aorta, diaphragm surface, mediastinum, esophagus and spine. Usage: `seg_model = xrv.baseline_models.chestx_det.PSPNet(); output = seg_model(image)`. — [mlmed/torchxrayvision GitHub](https://github.com/mlmed/torchxrayvision)
- A Kermany ResNet-18 project (ImageNet init) produced lung masks with the TorchXRayVision ChestX-Det PSPNet. It ran "lungs-only" and "lungs-removed" masking tests, measured the Grad-CAM fraction inside the lungs, and validated externally on 1,000 RSNA Pneumonia Challenge patients. Numbers are only in its `full_results_summary.json`, which I did not read. — [sean-kim05/cs184a-shortcut-learning](https://github.com/sean-kim05/cs184a-shortcut-learning)
- HybridGNet (graph-based landmark segmentation) has public weights and inference scripts in the CheXmask repo. It produced 657,566 anatomical masks across 6 public adult datasets (CANDID-PTX, ChestX-ray8, CheXpert, MIMIC-CXR-JPG, PadChest, VinDr-CXR). — [CheXmask-Database GitHub](https://github.com/ngaggion/CheXmask-Database); [CheXmask paper, Sci Data 2024 (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11101488/); [HybridGNet repo](https://github.com/ngaggion/HybridGNet)
- Teixeira et al. trained a U-Net lung segmenter on 1,645 images: Cohen v7labs 489, Montgomery 138, Shenzhen 566, JSRT 247, plus 205 manually annotated. Test Dice was 0.982 ± 0.014 and Jaccard distance 0.034 ± 0.027. Inputs were 400×400, resized to 300×300 after segmentation. — [Teixeira et al. 2021, ar5iv full text](https://ar5iv.labs.arxiv.org/html/2009.09780); [Sensors 21(21):7116](https://www.mdpi.com/1424-8220/21/21/7116)

**Effect on performance and shortcuts**
- Teixeira et al. 2021 (COVID / lung opacity / normal):
  - Segmentation **lowered** in-distribution macro-F1 from 0.90–0.92 (full image) to 0.85–0.88 (segmented). The drop was significant (Wilcoxon p=0.019).
  - Grad-CAM/LIME on full-image models was "more chaotic"; heatmaps for the lung opacity and normal classes "almost did not focus on the lung area at all". Segmented models focused on the lungs.
  - A classifier trained to predict the *source database* still reached macro-F1 0.75–0.78 on segmented images, against 0.91–0.93 on full images (p=0.024). Segmentation reduces source bias but leaves a lot of it.
  - Cross-dataset COVID F1 with segmentation was 0.71–0.74 with AUC 0.90. No non-segmented cross-dataset number was reported for comparison. — [ar5iv 2009.09780](https://ar5iv.labs.arxiv.org/html/2009.09780)
- Bassi & Attux 2022 (Research on Biomedical Engineering): a U-Net + DenseNet-201 stack in which a module multiplies the image by the lung mask. On an external test set of 150 images, segmentation gave 78.7% accuracy and AUC 0.917, against 74.0% and 0.906 without it (+4.7 pts accuracy). Bayesian means were 76.1% vs 71.7% with overlapping intervals. The data were adult only, not Kermany. — [PMC9628459](https://pmc.ncbi.nlm.nih.gov/articles/PMC9628459/)
- Min et al. 2026 (Bioengineering 13(11):1260), MIMIC-CXR pneumonia, 41,503 images, MedSAM3 and CheXmask masks, several backbones:
  - Mask-guided **cropping** vs raw: AUROC differences of −0.0022 to +0.0049 on AP views and about 0 on PA views. None were significant.
  - **Hard masking** lowered AUROC on average by −0.0057/−0.0046 on AP and −0.0141/−0.0142 on PA. Four PA comparisons were significant after Holm correction. 74–79% of pixels were exactly zero after masking.
  - Conclusion: no universal benefit from lung-focused preprocessing. — [MDPI Bioengineering 13/11/1260](https://www.mdpi.com/2306-5354/13/11/1260)
- Pediatric pneumonia study (Bioengineering 13(12):1520, 2026), Kermany-type 5,856 films. Ensemble macro-F1 by preprocessing:
  - letterbox 0.843, standard 256×256 resize 0.830, outer 12% frame zeroed 0.822, center-square crop 0.814, lung-mask multiply 0.805.
  - Binary AUROC stayed between 0.990 and 0.995 in every variant.
  - The pretrained segmenter **failed on 191 of 5,856 films (3.3%)**, which were left unmasked.
  - **Image metadata alone (native width, height, aspect ratio) predicted normal vs pneumonia with AUROC 0.90–0.91.** — [MDPI Bioengineering 13/12/1520](https://www.mdpi.com/2306-5354/13/12/1520)
- A segmentation-guided U-Net + EfficientNet-B0 3-class project reports that "cropping to the lungs transferred best to the external hospital". It measured Grad-CAM lung energy and macro-F1 with the lungs removed. These are repo claims, not peer reviewed. — [solomonrajannadar/seg-guided-cxr](https://github.com/solomonrajannadar/seg-guided-cxr)
- DeGrave et al. 2021 (Nature MI): saliency showed models relying on laterality tokens, image corners and the diaphragm instead of, or as well as, the lung fields. Performance fell on external hospital data. This comes from the UW news summary; the full text was paywalled. — [UW Allen School news](https://news.cs.washington.edu/2021/06/01/allen-school-researchers-discover-medical-ai-models-rely-on-shortcuts-that-could-lead-to-misdiagnosis-of-covid-19-and-other-diseases); [Nature MI article](https://www.nature.com/articles/s42256-021-00338-7)

### Inferences
- On Kermany, a lung-bbox **crop** with a margin (about 10–15%) is the lower-risk variant. It removes the corners, the "R" marker and most of the shoulders. Hard masking is likely to cost 0.5–1.5 AUROC points and makes the segmenter's errors harder to recover from.
- TorchXRayVision PSPNet is the fastest route because it is pip-installable. It expects its own normalization (`xrv.datasets.normalize`, range [-1024, 1024], 1 channel, 512px). Check this in its demo notebook. All of these segmenters were trained on adults, so pediatric failure cases (small thorax, arms up, rotation) should be checked visually. The 3.3% failure rate in the pediatric study is a realistic prior.
- Estimated cost: segment all ~5,856 images once and cache the bboxes, roughly 0.5–1 GPU h on a T4. Then retrain about 3 seeds of DenseNet-121 (as currently). Total about 4–6 h of work.
- **Pitfall:** Kermany's image size and aspect ratio leak the label (AUROC 0.90–0.91 from metadata alone). Any resize or crop that keeps aspect-ratio cues can still carry this shortcut. Letterboxing or a fixed square lung crop is a sensible control.
- Segmentation lowered in-distribution scores in Teixeira and Min. On our test set, the realistic goal is better specificity and saliency, not higher AUC.

### Gaps
- No peer-reviewed paper found reporting segmented-crop vs full-image results on the official 624-image Kermany test set with numbers.
- DeGrave full-text numbers (internal vs external AUROC, GAN counterfactual results) could not be retrieved because of a paywall and a medRxiv 403.
- lungVAE pretrained availability was not verified.
- The numeric results in the sean-kim05 repo were not retrieved.

## Q2. Laterality marker / text removal and border cropping

### Takeaway
The direct evidence is mostly diagnostic, not interventional. Laterality tokens and corners are documented shortcuts. A frame-zeroing ablation on pediatric data cost about 0.8 macro-F1 points (0.830 to 0.822) and did not show that the model depended on borders.

### Cited Findings
- DeGrave et al.: models relied on laterality tokens and image corners. — [UW news](https://news.cs.washington.edu/2021/06/01/allen-school-researchers-discover-medical-ai-models-rely-on-shortcuts-that-could-lead-to-misdiagnosis-of-covid-19-and-other-diseases)
- Pneumonia networks relied on hospital-specific metal tokens rather than pneumonia features (Zech et al., as summarized in the DFR paper's motivation). — [Kirichenko et al. arXiv 2204.02937](https://arxiv.org/pdf/2204.02937)
- Pediatric study:
  - Zeroing the outer 12% frame gave macro-F1 0.822 (standard 0.830) with AUROC still 0.990–0.995.
  - The authors: "These checks did not show that the networks depend on image shape, on the borders or on tissue outside the segmented lungs, but they cannot show that no such dependence exists."
  - Each check tested a single cue with one seed. — [MDPI 13/12/1520](https://www.mdpi.com/2306-5354/13/12/1520)

### Inferences
- The cheapest experiment, about 1–2 h, is at **test time only**: zero or blur the corners, or the outer 10–12% frame, on the 624 test images and measure the specificity change. A large change confirms the shortcut without retraining.
- To find markers, OCR or template matching of the "R" glyph is more involved than a lung bbox crop, which removes markers in most layouts anyway. OpenCV `cv2.inpaint` on a thresholded bright-text mask is possible, but untested on this data in any source I found.

### Gaps
- No study found that measures the effect of marker inpainting on Kermany or on pneumonia generalization.

## Q3. Intensity normalization (CLAHE, HE, gamma)

### Takeaway
The evidence that CLAHE or HE helps cross-dataset generalization is weak and small. The one external comparison found shows CLAHE at about the same external AUC as HE, and both below a tailored pipeline. Kermany papers that use CLAHE report test accuracies (about 87%) no better than ours.

### Cited Findings
- Mobile X-ray external test (PubMed 37940797, details via the search snippet only): XM-pipeline AUC 0.949 vs HE 0.933, CLAHE 0.932 and unsharp masking 0.925. — [PubMed 37940797](https://pubmed.ncbi.nlm.nih.gov/37940797) (abstract not retrievable; numbers from search snippet, treat with caution)
- A Kermany pipeline with an "Image Quality Agent" applying CLAHE reported 87% accuracy on the 624-image test split. — [arXiv 2602.00212 (search snippet)](https://arxiv.org/pdf/2602.00212). The attribution was not verified by fetch.
- CLAHE and unsharp masking have been studied as augmentations for out-of-domain TB screening. — [ResearchGate: Adaptive image preprocessing and augmentation for TB on out-of-domain CXR](https://www.researchgate.net/publication/366318074_Adaptive_image_preprocessing_and_augmentation_for_Tuberculosis_screening_on_out-of-domain_chest_x-ray_dataset)

### Inferences
- Better as **random augmentation** (random CLAHE, gamma 0.7–1.5, brightness/contrast jitter) than as fixed preprocessing, because exposure differences are a plausible shift between the train and test sets. Cost is under 1 h of code plus one training run (about 1–1.5 GPU h).
- Expect at most a 1–2 point change. Do not expect it to fix specificity on its own.

### Gaps
- No controlled CLAHE vs no-CLAHE ablation on the official Kermany test set was found from a reliable source.

## Q4. Augmentations for domain generalization (mixup, CutMix, RandAugment, AugMix)

### Takeaway
These are commonly used on CXR, but I found no chest X-ray study in this search that isolates their external-test effect with numbers.

### Cited Findings
- MixUp, CutMix and RandAugment are used in CXR work to increase robustness. — [Mix and Reason, arXiv 2210.07571](https://arxiv.org/pdf/2210.07571); [Tips and tricks for CNN CXR, arXiv 2106.00997](https://arxiv.org/pdf/2106.00997)
- A content-aware style-invariant model for unseen-domain CXR disease detection targets style/intensity shift. — [arXiv 2302.13991](https://arxiv.org/pdf/2302.13991)

### Inferences
- Mixup and CutMix soften the overconfident predictions behind our 99%-sensitivity / low-specificity pattern. CutMix can paste markers across classes, which weakens the marker–label correlation. Each is about 1 h of code plus 1 GPU h per run.
- Torchvision `TrivialAugmentWide` is a one-line change. Its colour ops need checking on 1-channel images replicated to 3 channels.

### Gaps
- No quantified CXR external-test results for mixup, CutMix, RandAugment or AugMix were retrieved within the call budget.

## Q5. Group-robustness methods without group labels (JTT, DFR, RRR / mask losses)

### Takeaway
DFR is the most feasible option: minutes of training on frozen features. It needs a small group- or class-balanced held-out set; for us that could be a balanced validation split, or crop/masked versions of training images. JTT costs about 3× ERM. Attention-mask losses (RRR, GradMask, ISNet) need lung masks only at training time. Evidence is mixed: ISNet reports strong external gains, but Viviano et al. find attribution correction does not reliably track generalization.

### Cited Findings
- DFR (Kirichenko, Izmailov, Wilson; ICLR 2023): retrains only the last layer on a small reweighting set where the spurious correlation does not hold. It matches or beats state of the art on Waterbirds and CelebA, and reduces background/texture reliance "after only minutes of training on a single GPU". — [arXiv 2204.02937](https://arxiv.org/abs/2204.02937)
- JTT uses group labels only on validation for tuning and is "on average three times as expensive as ERM". — [AFR, Qiu et al. ICML 2023](https://proceedings.mlr.press/v202/qiu23c/qiu23c.pdf); [arXiv 2306.11074](https://arxiv.org/html/2306.11074)
- RRR penalizes input gradients outside a ground-truth mask; GradMask extends it, with "small improvements on real data". It has been used for pneumothorax with lung-periphery masks. — [arXiv 2206.08794](https://ar5iv.labs.arxiv.org/html/2206.08794)
- Viviano et al. (ICLR 2021, "Saliency is a possible red herring"): masked-saliency training (RRR, GradMask, ActDiff) can improve generalization under shift. However, there is "no strong correspondence between the correction of attribution towards the features a human expert has labelled as important and generalization performance". — [arXiv 1910.00199](https://arxiv.org/abs/1910.00199)
- ISNet (Bassi, Dertkigil, Cavalli; Nature Comms 15:291, 2024) optimizes LRP heatmaps with lung masks during training, with no added inference cost and no masks at inference. On external COVID-19, TB and pneumonia CXR tests it "significantly surpassed" U-Net+classifier, RRR, GAIN and standard models (abstract-level claim). — [arXiv 2202.00232](https://arxiv.org/abs/2202.00232); [Nature Comms](https://www.nature.com/articles/s41467-023-44371-z)

### Inferences
- **DFR variant feasible in 1 day:** freeze the trained DenseNet. Fit a logistic-regression head on embeddings of a class-balanced set that mixes original and lung-cropped (or corner-masked) images. Choose the regularization on validation. Cost is about 2–3 h; GPU time is minutes.
- **Grad-CAM-outside-lung loss (RRR-style):** about 4–8 h to implement. Use input gradients, or Grad-CAM of the last block upsampled and multiplied by (1 − dilated lung mask), with weight λ chosen on validation. Training takes about 1.5–2× normal time per epoch because of double backprop. Per Viviano, saliency may improve without any improvement in test accuracy.
- **JTT:** about 3× training GPU hours, and it needs error-set upweighting tuned without group labels. It is lower priority within one week.
- None of these is allowed to choose λ or thresholds on the 624 test labels.

### Gaps
- No published DFR, JTT or RRR results on Kermany were found.
- The ISNet numeric external results were not retrieved because the full text was paywalled.

## Q6. Kermany papers reporting segmentation or CLAHE effects on the official test set

### Takeaway
There is little rigorous evidence. The most relevant study, Bioengineering 13(12):1520 (pediatric, 2026), found that all crop/mask variants keep AUROC at 0.990–0.995 and lower macro-F1 slightly. It also found a strong metadata (image-size) shortcut. CLAHE reports on the 624 test set are in low-tier venues (about 87% accuracy).

### Cited Findings
- Preprocessing variants and the metadata AUROC of 0.90–0.91: see Q1. — [MDPI 13/12/1520](https://www.mdpi.com/2306-5354/13/12/1520)
- CLAHE-based pipeline at 87% on the 624 test images, and a separate architecture at 91.03%. — [arXiv 2602.00212 (search snippet)](https://arxiv.org/pdf/2602.00212)
- Other Kermany projects that study shortcuts or external generalization (repos, not peer reviewed): [HaiderRasoolQadri/pneumonia-xai-benchmarking](https://github.com/HaiderRasoolQadri/pneumonia-xai-benchmarking), [aqsaakram00109/cxr-pneumonia-domain-generalization](https://github.com/aqsaakram00109/cxr-pneumonia-domain-generalization), [wlghd5524/pneumonia-lung-preprocessing](https://github.com/wlghd5524/pneumonia-lung-preprocessing), [emir-mutlu/pneumonia-cxr-detection](https://github.com/emir-mutlu/pneumonia-cxr-detection)
- Masked-autoencoder pretraining for pediatric pneumonia. — [PMC10937919](https://pmc.ncbi.nlm.nih.gov/articles/PMC10937919)

### Inferences
- Priority for 1 week and about 30 GPU h, by evidence and cost:
  1. Test-time corner/frame masking diagnostic (1–2 h).
  2. TorchXRayVision PSPNet lung-bbox crop and retrain (4–6 h).
  3. Intensity augmentation plus mixup (2–3 h).
  4. DFR head on crop/original mix (2–3 h).
  5. RRR-style lung-mask Grad-CAM loss (6–8 h, uncertain payoff).
- Report the metadata shortcut check as a cheap logistic regression on (width, height, aspect ratio) → label. If it reaches about 0.9 AUROC on our split, report that as a finding.

### Gaps
- The contents of the GitHub repos were not checked for test-set tuning or numbers.
- No source found quantifies specificity gains from these methods on the Kermany test set.
