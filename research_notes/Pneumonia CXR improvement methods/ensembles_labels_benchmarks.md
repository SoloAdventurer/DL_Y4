# Ensembles, label quality and honest benchmarks for the Kermany pediatric CXR pneumonia dataset

Scope note: I hit the tool-call budget (about 17 calls), so some sections are thinner than planned. Where a claim comes from well-known primary papers that I did not re-fetch in this session (deep ensembles, SWA, SWAG, model soups, snapshot ensembles), I only link the arXiv primary source and state the qualitative claim, without inventing numbers. Anything I could not verify is listed under Gaps.

## (a) Methods that reduce seed variance and improve robustness cheaply (ensembles, SWA, soups, EMA, TTA)

### Takeaway
Averaging the predicted probabilities of the 3 seeds you already have is the cheapest, best-supported way to reduce seed variance: it costs no training and only 3x inference on 624 images. SWA/EMA give a weaker but similar "averaging" effect inside one run. TTA is not reliably helpful on medical images. One recent study found it hurts by default, so validate it on the val split before using it.

### Cited Findings
- Deep ensembles (independently trained networks with different random inits, predictions averaged) improve accuracy and predictive uncertainty and are a strong baseline for uncertainty under shift. Venue: NeurIPS 2017. — [Lakshminarayanan et al. 2017, arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- Snapshot ensembles collect several models from one training run using cyclic (cosine-restart) learning rates, so the ensemble costs about as much as one run. Venue: ICLR 2017. — [Huang et al. 2017, arXiv:1704.00109](https://arxiv.org/abs/1704.00109)
- SWA averages the weights along the SGD trajectory (constant or cyclic LR at the end of training) and finds flatter minima with better generalization at almost no extra cost. It needs a BatchNorm statistics recompute after averaging. Venue: UAI 2018. — [Izmailov et al. 2018, arXiv:1803.05407](https://arxiv.org/abs/1803.05407)
- SWAG fits a Gaussian around the SWA solution, using the SWA mean plus a low-rank and diagonal covariance, and samples weights from it for Bayesian model averaging. It improves calibration over SWA. Venue: NeurIPS 2019. — [Maddox et al. 2019, arXiv:1902.02476](https://arxiv.org/abs/1902.02476)
- Model soups average the weights of several models fine-tuned from the same pretrained initialization with different hyperparameters. The "greedy soup" adds a model only if held-out accuracy improves. The paper reports gains in accuracy and robustness under distribution shift with no extra inference cost. Venue: ICML 2022. — [Wortsman et al. 2022, arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
- Evidence from a chest X-ray calibration study (CheXpert, MIMIC-CXR; scanner, population and prevalence shifts): deep ensembles improve accuracy and uncertainty, and architecturally diverse ensembles can be more robust under shift. There is also contradictory evidence that ensembles are not necessarily better calibrated than their members. Calibrating each member *before* ensembling works better under shift than calibrating afterwards. Entropy regularisation plus label smoothing gave the best-calibrated raw probabilities under shift. — [“Where are we with calibration under dataset shift in image classification?”, arXiv:2507.07780](https://arxiv.org/html/2507.07780v2)
- On the Kermany test set specifically, Chouhan et al. 2020 report individual ImageNet-pretrained CNNs at 92.0–94.2% test accuracy (AlexNet 92.86, DenseNet121 92.62, InceptionV3 92.01, GoogLeNet 93.12, ResNet18 94.23) and a 5-model ensemble at 96.39% accuracy, 99.62% recall, 93.28% precision and 99.34% AUC on 624 test images. This is +2.2 points over the best single model, but see the protocol caveat in section (c). — [Chouhan et al., Applied Sciences 2020, 10(2):559](https://mdpi.com/2076-3417/10/2/559)
- On multi-label CheXpert, an ensemble scored 0.889 against 0.878 for the best single model on the validation set, and a weighted-average ensemble with differential-evolution weights reached 85.4% AUROC. These numbers are search-snippet level and I did not verify them in full text. — [CheX-DS, arXiv:2505.11168](https://arxiv.org/pdf/2505.11168); [SynthEnsemble, arXiv:2311.07750](https://arxiv.org/html/2311.07750v3)
- TTA in medical imaging: a 2026 arXiv study on 3 MedMNIST v2 datasets and 4 architectures found that TTA with standard augmentation pipelines *degrades* accuracy relative to single-pass inference in most settings, by up to 31.6 points (ResNet-18, pathology). The only gain was +1.6% (ResNet-18, dermatology). Intensity-only augmentations hurt less than geometric ones, and including the unaugmented image only partly mitigates the drop. The authors attribute the drop to distribution shift between augmented and training inputs, amplified by a BatchNorm statistics mismatch, and recommend validating TTA per model-dataset pair. This is a preprint by a single author. — [Medeiros, arXiv:2604.09697](https://arxiv.org/abs/2604.09697)
- BayTTA reports positive results for a Bayesian-weighted TTA on skin cancer, breast cancer and chest X-ray datasets. I saw only the snippet, so the magnitude is not verified. — [BayTTA, arXiv:2406.17640](https://arxiv.org/html/2406.17640v2)

### Inferences
- Your observed seed spread (specificity moving up to 12 points) is larger than any reported method gain. Averaging the 3 existing seeds' probabilities per model ("seed ensemble") directly targets that variance. It needs 0 extra GPU hours, and inference on 624 images × 3 models takes seconds to a minute on a T4. It should give a test specificity close to or above the seed mean, with lower variance. Report it alongside mean ± SD (or min–max) of the single seeds. These are expectations, not measured results.
- Ensembling probabilities does not fix the operating point. With sensitivity at about 99% and specificity at 71–82%, the threshold is a major lever. Choose it on validation data (not test), for example for a target sensitivity, and apply it unchanged to test.
- Weight averaging (a soup) across your 3 seeds only works if the runs share the same pretrained init and stay in one loss basin. Wortsman's setting is fine-tuning from a shared pretrained model, which matches yours. Use a "uniform soup" or "greedy soup" selected on validation, and recompute BN statistics. It is cheap (minutes) but riskier than probability averaging.
- SWA/EMA: torch.optim.swa_utils (AveragedModel, SWALR, update_bn) adds the last N epochs of averaging, about 10–25% extra training time per run. Assuming a run is about 0.5–1 T4-hour, that is roughly 0.1–0.25 T4-hours per seed. Pitfalls: forgetting update_bn, and averaging over a phase where the LR is too high or too low.
- Snapshot ensembles give several members from one run, but members of one run are less diverse than independent seeds. Since you already have seeds, independent-seed ensembling dominates.
- TTA: if you try it, use only horizontal flip and mild intensity changes, always include the original image, and decide on validation. Do not claim a gain from test-set TTA comparisons alone.

### Gaps
- I found no paper reporting SWA, SWAG, model soups or EMA specifically on the Kermany pneumonia test set.
- I did not re-fetch exact numeric gains from Lakshminarayanan, Izmailov, Maddox or Wortsman in this session. Cite them qualitatively, or check the numbers in the PDFs.
- I found no published measurement of seed-to-seed variance on the Kermany test set. Your 12-point specificity spread appears to be novel evidence worth reporting.

## (b) Label quality of the Kermany dataset

### Takeaway
I found no published radiologist re-read, relabeling study or cleanlab analysis of the Kermany pediatric pneumonia labels. The documented critique is a lack of transparency: no inter-rater agreement is reported for the original labels. Studies that "relabel" or "add label noise" use ChestX-ray14 or synthetic noise, not real Kermany errors.

### Cited Findings
- Dataset origin: retrospective cohorts of pediatric patients aged 1–5 from Guangzhou Women and Children's Medical Center, 5,863 images (anterior-posterior), acquired as part of routine care. — [Kermany et al., Cell 2018 (via secondary description in arXiv:2507.18647)](https://arxiv.org/pdf/2507.18647); [HF dataset card](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia)
- Critique: Kermany et al. report no consensus metric such as Cohen's kappa, and it is unknown whether multiple raters were involved. Given the subtle, overlapping radiographic signs of viral and bacterial pneumonia, this raises the possibility of label noise. — [Ridwan, “XAI-Guided Analysis of Residual Networks for Interpretable Pneumonia Detection in Paediatric Chest X-rays”, arXiv:2507.18647](https://arxiv.org/pdf/2507.18647)
- Hibi, Zhu & Tyrrell (Tomography 2023, 9(3):74) used 1,000 Kermany images (500/500) and *synthetic* label errors at 5–25% (false positives, false negatives, random). At 15% injected error, baseline AUC fell by about 10–14%. A regularized loss (paired softmax divergence) kept AUC at 75–84%, against 65–79% for the baseline. They did not re-read the real labels and note that the biases are artificial. — [Hibi et al., Tomography 2023](https://www.mdpi.com/2379-139X/9/3/74)
- A frequently cited "3 radiologists re-labelled the 100 most and least valuable images" study (Shapley-value data valuation) is on a *different* dataset (ChestX-ray14 pneumonia), not Kermany. In that literature, ChestX-ray14 pneumonia labels had about 50% PPV on expert review. Do not cite it as evidence about Kermany. — [Tang et al., “Data Valuation for Medical Imaging Using Shapley Value”, arXiv:2010.08006](https://arxiv.org/pdf/2010.08006)
- Oakden-Rayner's well-known label-quality critiques target ChestX-ray14 (NLP-mined labels), not Kermany. — referenced in [arXiv:2010.08006](https://arxiv.org/pdf/2010.08006)
- A 2025–2026 critique of public CXR datasets (label quality, domain shift, bias, evaluation) covers MIMIC-CXR, CheXpert, ChestX-ray14 and PadChest only, and does not analyze Kermany. — [Rafferty & Rajan, arXiv:2509.15107](https://arxiv.org/html/2509.15107v2)

### Inferences
- Because there is no audited label set, a test set of 390/234 could contain a handful of label errors, and at n_normal = 234 each normal image is about 0.43 specificity points. Seed-dependent flips of 10–30 borderline normal images explain your 12-point spread. This is an inference, not documented.
- Cheap options: label smoothing (ε ≈ 0.05–0.1), which also helps calibration per arXiv:2507.07780 above, costs nothing. Confident learning (the cleanlab library) on out-of-fold predicted probabilities from train data can flag suspect training labels for manual inspection, at the cost of k-fold training (k × one run). Co-teaching requires two networks trained jointly (about 2× cost) and is designed for heavy noise, which is not established here. None of these have published evidence of helping *on Kermany*. If you use cleanlab, only *inspect* or *report* flagged test images; never relabel the test set to raise your score.

### Gaps
- I found no radiologist re-read of the Kermany test set, no cleanlab/confident-learning audit, and no Oakden-Rayner post specifically on this dataset.
- I could not confirm the claim that "the test set comes from a different time window" with a source. Treat it as unverified.

## (c) Honest published results on the official 624-image test set, and dataset critiques

### Takeaway
Results on the official 624-image test set cluster at about 90–93% accuracy for single models. Your ~91% accuracy and AUC ~0.97 match the Kermany 2018 reference (92.8% / AUC 96.8%). Claims of 96–99% usually come from re-splitting or cross-validating the pooled 5,856 images, or from a protocol with no held-out validation set (implicit test-set selection). Many papers do not report specificity at all.

### Cited Findings (benchmark table)

| Paper (venue) | Protocol | Reported result | Honesty flag |
|---|---|---|---|
| Kermany et al. 2018, *Cell* ([Cell](https://www.cell.com/cell/fulltext/S0092-8674(18)30154-5)) | Original train/test (624) | Acc 92.8%, sens 93.2%, spec 90.1%, AUC 96.8% (numbers as quoted by [JMIR AI 2025](https://ai.jmir.org/2025/1/e67621/PDF)) | Reference baseline; official split |
| Liang & Zheng 2020, *Comput. Methods Programs Biomed.* 187 ([record](https://eld.bl.uk/catalog/100104466479_0x000001)) | Official test set (per abstract "test dataset") | Recall 96.7%, F1 92.7%; accuracy 90.5% as cited by [Kundu et al. Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC8423280) | Appears honest; specificity not in abstract |
| Chouhan et al. 2020, *Applied Sciences* 10(2):559 ([MDPI](https://mdpi.com/2076-3417/10/2/559)) | 5,232 train / 624 test; no validation set described | Ensemble acc 96.39%, recall 99.62%, precision 93.28%, AUC 99.34%; single models 92.0–94.2% | **Flag:** no separate validation set described, so model, epoch and ensemble choices probably used the test set. Specificity not reported (my back-calculation from precision/recall gives roughly 88%; inference only) |
| Stephen et al. 2019, *J. Healthcare Eng.* ([PMC6458916](https://pmc.ncbi.nlm.nih.gov/articles/PMC6458916)) | **Re-split** all 5,856 images into 3,722 train / 2,134 val; no test set | "93.73%" is *validation* accuracy | **Flag:** not comparable; no official test result |
| Kundu et al. 2021, *PLoS ONE* ([PMC8423280](https://pmc.ncbi.nlm.nih.gov/articles/PMC8423280)) | **5-fold CV on pooled data** | Ensemble acc 98.81%, sens 98.80%, AUC 98.35% | **Flag:** not on official test set; not comparable |
| Kora Venu 2021, SciTePress ([arXiv:2011.05543](https://arxiv.org/abs/2011.05543)) | Weighted ensemble of 5 fine-tuned CNNs; split not stated in abstract | Test acc 98.46%, recall 99.53% | **Flag (unverified):** protocol unclear; a value far above the official-split cluster suggests a re-split |
| Mahmud et al. (CovXNet), Zubair, Sharma, as tabulated by Kundu et al. ([PMC8423280](https://pmc.ncbi.nlm.nih.gov/articles/PMC8423280)) | Mixed / unspecified | 98.10, 96.60, 90.68% | Protocols not verified by me |

### Inferences
- A defensible benchmark sentence: "On the official 624-image test set, the original Kermany et al. model reported 92.8% accuracy (sens 93.2%, spec 90.1%, AUC 0.968). Most 96–99% figures in the literature come from re-split or cross-validated pooled data, or from protocols without a separate validation set." Your 91% accuracy and 0.97 AUC are in line with this. Your gap is a specificity/threshold trade-off: Kermany's operating point is more balanced, and yours is high-sensitivity.
- The 16-image val folder is too small for model selection: 8 normal images means 1 image ≈ 12.5 specificity points. Serious practice is a stratified, patient-aware hold-out (about 10–20%) carved from train. That is probably why your validation scores are 4–9 points above test. Note that patient IDs are encoded in Kaggle filenames for pneumonia images (e.g. "personXXX_"), so split by patient to avoid leakage. This filename convention is from my knowledge and was not verified in this session.

### Gaps
- I did not verify official-test-set numbers for Ayan & Ünver, Mabrouk et al. 2022, Rajaraman et al. 2018, or vision transformer papers. The table therefore has 6–7 rows rather than 8–15; these remain to be checked.
- I did not find the Papers with Code "Pneumonia detection" leaderboard or Kaggle discussion threads about the val folder or the test time window in this session.
- I found no source confirming the "test set from a different time window" critique.
