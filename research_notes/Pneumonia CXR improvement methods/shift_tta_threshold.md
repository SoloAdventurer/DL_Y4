# Distribution shift, test-time adaptation and threshold/calibration methods for the Kermany pediatric CXR pneumonia dataset

Context assumed throughout: fine-tuned ImageNet CNNs at 224px, ~91% test accuracy, AUC ~0.97, sensitivity ~99%, specificity 71-82% at t=0.5; patient-level 10% validation split from the train folder; train prior ~74% pneumonia, official test prior 62.5% pneumonia (390/624). Constraint: no tuning on test labels.

## Q1. Is the train vs test shift in the Kermany dataset documented, and what differs?

### Takeaway
Yes. A 2026 arXiv case study (Vangala et al.) measures it directly: a classifier separates the official test split from the training pool at AUC 0.697, and at AUC 0.898 for NORMAL images only. File-format properties encode the label inside the training pool but not in the test split. The study also reproduces our exact symptom: at t=0.5 specificity is low, a validation-chosen threshold helps a lot, and an oracle test threshold helps more still. The official test split "behaves as a small transfer set" and is not an i.i.d. sample.

### Cited Findings
- Official distribution: 5,216 train / 16 val / 624 test images. The 16-image val folder (8 per class) is "too small for stable early stopping, threshold selection, or calibration" — [Vangala et al., arXiv 2609.37848](https://arxiv.org/abs/2609.37848) ([HTML](https://arxiv.org/html/2609.37848))
- The official test split is 62.5% positive, so an always-positive classifier gets 0.625 accuracy. The authors therefore emphasise balanced accuracy — [arXiv 2609.37848](https://arxiv.org/html/2609.37848)
- Partition classifier (frozen ResNet-50 features + logistic regression, predicting "train pool vs official test"): AUC 0.697 overall vs 0.503 with shuffled labels. AUC is **0.898 for normal radiographs** and 0.664 for pneumonia. Proxy A-distance for the normal class is 1.226, against 0.117 for a train-vs-validation control. Quote: the test split "behaves as a small transfer set rather than as an exchangeable sample from the training pool" — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- File-only shortcut: a gradient-boosted tree on file properties only (pixel dimensions, aspect ratio, file size, bytes/pixel, image mode, JPEG quantization tables; no pixels) reaches **0.992 balanced accuracy within the training pool but 0.496 on the official test split**. So construction artifacts give the label away within the train folder, and that shortcut does not transfer — [arXiv 2609.37848](https://arxiv.org/abs/2609.37848)
- Threshold effect across 9 classifiers: changing the decision threshold changes balanced accuracy by 0.090 on average. The mean balanced accuracy is 0.707 at t=0.5, **0.797 with a validation-selected Youden threshold**, and 0.870 with an oracle threshold fitted on test, which leaves a further 0.083 gap — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Example from the same study (ViT-B/16): sensitivity 0.942 / specificity 0.513 at t=0.5, and 0.996 / 0.626 at the validation-selected threshold — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Backbone choice matters less than protocol. Eight pretrained backbones differ by only 0.026 AUROC, while frozen vs fine-tuned changes AUROC by 0.044 on average — [arXiv 2609.37848 abstract](https://arxiv.org/abs/2609.37848)
- Their protocol: remove exact byte duplicates (26 in train, 6 in test), then build a patient-disjoint validation split from the training pool (4,420 train / 770 val / 618 test). No official test image has a near-twin in train at correlation ≥0.98; 14 of 624 are flagged at ≥0.95 — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Temperature scaling fitted on validation transferred poorly to the official test split. Mean ECE moved only from 0.172 to 0.169, calibration got worse in 9 of 26 runs, and the mean fitted temperature was 1.41 — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Seven reporting recommendations, including stating the threshold-selection method, where calibration was fitted and evaluated, bootstrap CIs (about ±0.02 AUROC on 624 images) and a train-to-test shift check — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Dataset provenance: anterior-posterior CXRs from retrospective cohorts of pediatric patients aged 1-5 at Guangzhou Women and Children's Medical Center, taken in routine care. Low-quality scans were removed, labels were "graded by two expert physicians", and "the evaluation set was also checked by a third expert". So the test labels had an extra review step that the training labels did not — [HF dataset card mirroring Kaggle/Mendeley description](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia); original data on [Mendeley Data (Kermany, Zhang, Goldbaum 2018, V2)](https://data.mendeley.com/datasets/rscbjbr9sj/2)
- The 5,232-image set (the Cell paper split) has 3,883 pneumonia (2,538 bacterial, 1,345 viral) and 1,349 normal — [arXiv 1807.00431](https://arxiv.org/pdf/1807.00431v2.pdf)
- Kermany et al. (Cell 2018) reported 92.8% accuracy for pneumonia vs normal — [search summary citing Cell 2018; see PMC9715345](https://pmc.ncbi.nlm.nih.gov/articles/PMC9715345/) (secondary citation; the primary Cell page returned 403)

### Inferences
- The fact that NORMAL images are the most shifted class (AUC 0.898) fits our pattern: sensitivity ~99%, specificity 71-82%. Test normals look "more pneumonia-like" to the model than validation normals do, which is covariate shift within the normal class.
- Our 4-9 point validation-test gap is expected. A patient-level split of the train folder shares the train folder's acquisition and file artifacts. The file-only result shows that within-folder validation can be optimistic for reasons that have nothing to do with anatomy.
- The extra (third-expert) review of the test set makes label quality differ between partitions. Some train "pneumonia" labels may be noisier, which would push the model toward calling borderline cases pneumonia. This is speculative and nobody has quantified it.
- We can honestly run our own version of the partition-classifier check (features of train folder vs test images, no test labels) and report its AUC as evidence of shift. This costs about 1 hour.

### Gaps
- I found no primary statement of *why* test differs (different time period, scanner, or export pipeline). The Mendeley/Kaggle descriptions do not say how test patients were chosen. The Kaggle discussion pages could not be fetched (they render via JS).
- I could not get the exact Cell 2018 sensitivity/specificity figures from a primary source (cell.com returned 403).
- arXiv 2609.37848 is a recent preprint (Sept 2026) and not peer-reviewed. Its numbers should be cited as preprint results.

## Q2. Label/prior-shift correction without target labels (EM, BBSE, RLLS, logit adjustment)

### Takeaway
All of these are post-hoc on saved softmax/sigmoid outputs. They need no GPU, take hours rather than days to build, and use only unlabeled test predictions, which is honest. The best-supported recipe is EM (Saerens) on top of bias-corrected temperature scaling fitted on validation. It beats BBSE and RLLS in a large ICML 2020 comparison. For our setting (74% to 62.5% pneumonia) the expected threshold move is modest, because pure prior correction moves the cut-off from 0.5 to roughly 0.64. Prior shift can therefore explain only part of the specificity loss, since the study above shows covariate shift in normals as well.

### Cited Findings
- EM prior adjustment: iteratively re-estimates the test priors from the model's posteriors on unlabeled test data and re-weights the posteriors by p_test(y)/p_train(y) — [Saerens, Latinne, Decaestecker 2002, Neural Computation 14(1)](https://doi.org/10.1162/089976602753284446)
- BBSE estimates the test label distribution when p(y) changes but p(x|y) does not. It works even with "biased, inaccurate, or uncalibrated" predictors as long as the confusion matrix (estimated on held-out labeled source data) is invertible. It comes with consistency guarantees and a statistical test for detecting shift — [Lipton, Wang, Smola, ICML 2018, arXiv 1802.03916](https://arxiv.org/abs/1802.03916)
- RLLS (regularized BBSE): [Azizzadenesheli et al., ICLR 2019, arXiv 1903.09734](https://arxiv.org/abs/1903.09734) (not fetched; cited from the comparison below)
- "Combining maximum likelihood with a type of calibration we call bias-corrected calibration outperforms both BBSL and RLLS." The paper also proves the ML objective is concave and proposes estimating source priors to guard against poor calibration — [Alexandari, Kundaje, Shrikumar, ICML 2020, arXiv 1901.06852](https://arxiv.org/abs/1901.06852)
- Post-hoc logit adjustment: subtract tau·log(prior) from logits of an already-trained model, which improves balanced error on imbalanced data — [Menon et al., ICLR 2021, arXiv 2007.07314](https://arxiv.org/abs/2007.07314)

### Inferences
- **Arithmetic for our case.** Bayes prior correction for a binary sigmoid gives logit_test = logit_train + log(π_t/(1−π_t)) − log(π_s/(1−π_s)). With π_s≈0.744 and π_t=0.625 the shift is log(1.667) − log(2.906) ≈ 0.511 − 1.067 = **−0.556**. That is equivalent to raising the probability threshold from 0.5 to about **0.636**.
- Using π_t=0.625 directly is using test labels and is not allowed. Honest options are (a) estimate π_t from unlabeled test predictions with EM or BBSE and report the estimate next to the true value, or (b) a pre-specified balanced prior (π_t=0.5, plain logit adjustment toward balanced error). Option (b) gives shift −1.067, i.e. a threshold of about 0.744, and needs no test information at all.
- EM needs calibrated probabilities. Fit temperature scaling (or BCTS = temperature plus per-class bias) on the patient-level validation split first, then run EM on the test predictions. An overconfident fine-tuned CNN predicts near 0/1, so uncalibrated EM can badly misestimate π_t. Alexandari et al. stress exactly this point.
- BBSE in the binary case needs the validation confusion matrix. With sensitivity near 99% and specificity near 90% on validation it is invertible and fine. However, BBSE assumes p(x|y) is unchanged, and the shift study shows p(x|NORMAL) does change (AUC 0.898). The estimated π_t will then be biased, most likely overestimating pneumonia, because shifted normals get classified as pneumonia.
- Implementation cost: about 2-4 h total for EM, BBSE and logit adjustment in numpy on cached logits (30-50 lines). Report the estimated prior, the resulting threshold, and test sens/spec/balanced accuracy with bootstrap CIs.
- Expected effect: specificity gain is bounded by moving the threshold to about 0.64-0.74. Our own operating curve (94% sensitivity at 90% specificity) suggests these thresholds could recover several specificity points at a cost of 1-4 sensitivity points. Confirm by computing it from the saved test scores, but only for reporting, not for choosing.

### Gaps
- I found no paper applying EM, BBSE or RLLS specifically to the Kermany dataset, and no medical-imaging effect sizes for them.
- RLLS and Saerens were not fetched directly; citations are from the DOI and arXiv IDs and the Alexandari comparison.

## Q3. Test-time adaptation with unlabeled test images (AdaBN / BN-stat recalibration, TENT)

### Takeaway
Recomputing BatchNorm statistics on the unlabeled test set (AdaBN, Schneider et al. 2020) is a one-afternoon change. It has strong results on synthetic corruptions and is legitimate as a clearly labelled transductive or unsupervised-adaptation setting. In a 2-class problem with a skewed test set, BN statistics depend on class composition, and entropy-minimisation methods (TENT) are known to collapse toward the majority class. Both effects are dangerous here, because the majority class is pneumonia, the class we already over-predict.

### Cited Findings
- Replacing training-set BN activation statistics with statistics of the shifted images improves ResNet-50 ImageNet-C mCE from 76.7% to 62.2%, and DeepAugment+AugMix ResNet-50 from 53.6% to 45.4%. 32 samples were enough for most of the gain, and the method was tested on 25 models — [Schneider et al., NeurIPS 2020, arXiv 2006.16971](https://arxiv.org/abs/2006.16971)
- AdaBN, the original BN-statistics domain adaptation: [Li et al. 2016, arXiv 1603.04779](https://arxiv.org/abs/1603.04779) (not fetched)
- TENT minimises prediction entropy at test time and updates only the normalization statistics and the channel-wise affine (BN γ/β) parameters, with one test-time epoch — [Wang et al., ICLR 2021, arXiv 2006.10726](https://arxiv.org/abs/2006.10726)
- "Batch norm layer is a crucial factor hindering TTA stability". TTA fails or hurts under small batches, mixed shifts, and imbalanced label distributions. Entropy-based TTA tends to collapse, predicting all samples as one class — [Niu et al. (SAR), ICLR 2023, arXiv 2302.12400](https://arxiv.org/abs/2302.12400)
- Entropy minimisation is biased toward classes that dominate the source data, raising confidence in the dominant class — [Label Shift Adapter, arXiv 2308.08810](https://arxiv.org/pdf/2308.08810)
- Test-batch BN statistics under label shift: with single-class batches on CIFAR-10, accuracy drops from 95.0% (source) to 20% after test-time normalization. The authors explain that re-centering on one class's centroid moves examples across the decision boundary — [Vianna et al., arXiv 2402.04958](https://arxiv.org/html/2402.04958v2)
- TTN interpolates source and test BN statistics per layer according to each layer's shift sensitivity, a softer form of AdaBN — [Lim et al., ICLR 2023, arXiv 2302.05155](https://arxiv.org/abs/2302.05155)
- Medical TTA: a benchmark of 20 TTA methods across 7 modalities including chest X-ray (segmentation, not classification) found 17/20 methods beat the baseline Dice on the CXR task. It covers TENT, EATA, AdaBN and others — [MedSeg-TTA, arXiv 2512.02497](https://arxiv.org/html/2512.02497)
- CXR-specific classification TTA work exists, e.g. [Leveraging Pathology Co-occurrence for TTA in CXR Diagnosis, arXiv 2607.03715](https://arxiv.org/pdf/2607.03715) (not fetched)

### Inferences
- **Recommended honest AdaBN variant.** Put BN layers in train mode with `momentum=None` (cumulative average). Run one forward pass over all 624 unlabeled test images (no grad, no augmentation), then eval. Using the whole test set rather than per-batch statistics avoids the single-class-batch failure. The statistics still reflect a 62.5/37.5 mixture, compared with about 74/26 in training. That mixture is closer to balanced, so the label-shift bias of the statistics should be mild. Also run a softer version that mixes source and test statistics (TTN-style, e.g. α=0.5), chosen a priori.
- DenseNet-121/201 and ResNet-18 all use BatchNorm, so AdaBN applies directly. Cost is about 1-3 h with saved checkpoints on a T4, and inference on 624 images takes seconds.
- TENT on a binary task with a pneumonia-majority test set risks pushing even more images to "pneumonia", the opposite of what we need. If tried, use small learning rates and 1 epoch, and report collapse checks (predicted-positive rate vs the estimated prior). Cost is about 3-5 h. I rank it lower than AdaBN plus threshold or prior methods.
- **Legitimacy and reporting.** Using unlabeled test images is standard "transductive" or "fully test-time adaptation" (Schneider 2020 frames it as unlabeled corrupted samples being available; TENT calls it fully test-time). To report it honestly:
  - label it "transductive, uses unlabeled test images";
  - fix every hyperparameter (α, lr, steps, batch size) before looking at test metrics;
  - always report the non-adapted model next to it;
  - state that a deployment setting would need a batch of unlabeled target images.
- Combining methods: AdaBN can change the score distribution, so re-estimate the prior with EM after AdaBN rather than reusing a threshold tuned without it.

### Gaps
- I found no published TTA or AdaBN result specifically on Kermany pneumonia classification, so the effect size here is unknown. The literature numbers are from ImageNet-C and CIFAR corruptions, or from segmentation.
- I did not verify whether BN adaptation improves the specificity of medical *binary classifiers* under acquisition shift. The direction of the effect is uncertain.

## Q4. Calibration (temperature/Platt) and validation-chosen thresholds: when do they transfer under shift?

### Takeaway
Calibration and thresholds chosen on in-distribution validation transfer only partly under shift. On this exact dataset, a validation Youden threshold recovered about half the gap to the oracle threshold (balanced accuracy 0.707 → 0.797 vs oracle 0.870). Temperature scaling barely changed test ECE and made it worse in about 35% of runs. Threshold choice is the highest-value, lowest-cost fix. Calibration is mainly useful as a prerequisite for EM prior estimation, not as a fix by itself.

### Cited Findings
- On Kermany: the Youden threshold from a patient-disjoint validation split gives balanced accuracy 0.707 → 0.797, against 0.870 with the oracle test threshold — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- On Kermany: temperature scaling fitted on validation moved test ECE from 0.172 to 0.169 and worsened it in 9/26 runs. Quote: "the phrase 'the model was calibrated' is incomplete unless the paper states where calibration was fitted and where it was evaluated" — [arXiv 2609.37848 HTML](https://arxiv.org/html/2609.37848)
- Large benchmark: "traditional post-hoc calibration does indeed fall short" under dataset shift, while ensembles were more robust — [Ovadia et al., NeurIPS 2019, arXiv 1906.02530](https://arxiv.org/abs/1906.02530)
- Temperature scaling: a single scalar T fitted by NLL on validation. It is simple and effective in-distribution — [Guo et al., ICML 2017, arXiv 1706.04599](https://arxiv.org/abs/1706.04599) (not fetched; standard reference)
- Bias-corrected temperature scaling (T plus a per-class bias) is the calibration that makes EM label-shift correction work best — [Alexandari et al., ICML 2020](https://arxiv.org/abs/1901.06852)

### Inferences
- Temperature scaling alone is monotone and does not change the ranking, so it does not change the operating point at a fixed threshold rank. It matters only together with a probability threshold (0.5) or with EM. Platt scaling (a and b fitted) does move the 0.5 cut-off, because the bias term acts like a threshold shift.
- **Pre-registered threshold rules** to compute on validation only and report on test:
  1. Youden J.
  2. The threshold reaching a target validation specificity (e.g. 90% or 95%). Because test normals are shifted toward pneumonia, test specificity will come out lower than the target.
  3. The prior-corrected threshold (EM-estimated π_t or a balanced prior).
  4. Optionally, an unsupervised quantile rule: set the threshold so the predicted-positive rate on unlabeled test equals the EM-estimated prior. This is transductive but label-free.

  Report all of them, not just the best one.
- Our validation is in-distribution with respect to the train folder, so a validation-chosen threshold may under-correct. In the study above, half the gap remained.
- Better validation construction is legitimate and cheap. Hold out a patient-level split, deduplicate, and consider checking file-property leakage (JPEG size and quantization) between classes in our own validation.
- Cost: threshold selection plus temperature/Platt on cached validation logits takes about 1-2 h. Bootstrap CIs on test take about 1 h. Ensembles (which Ovadia found more robust) cost about 0 extra hours if several trained models (DenseNet-121/201, ResNet-18) are already saved: average their probabilities and apply the same rules.

### Gaps
- I found no study quantifying how far a validation threshold over-shoots on this dataset for a target-specificity rule (only Youden was reported).
- Platt scaling under shift on this dataset was not specifically studied in the sources found.
