# Hyperspectral Object Detection — 5-Day Evidence-Driven Experiment Roadmap

**Created:** 2026-09-19  
**Purpose:** Replace the older future-action roadmap with an execution plan that forces every requested technique to be implemented, tested individually, compared fairly, and then combined only when the individual evidence supports it.

---

# 1. Non-negotiable rules

This roadmap has four hard rules.

1. **No untested idea is called an improvement.**
2. **External benchmark numbers are never copied into our project ranking.** External results are used only to justify running an experiment.
3. **Every individual technique must be tested alone before it can enter a combination experiment.**
4. **Every final submission must still use one trained model.** Same-model TTA, multi-scale inference, and cropped/sliced inference are allowed by the organizer. Predictions from different trained models must not be fused.

The organizer clarification explicitly allows:
- one trained model,
- public pretrained backbones if the model/source/license are declared,
- same-model TTA,
- same-model multi-scale inference,
- same-model flipped/scaled/cropped inference.

It prohibits combining outputs of different trained models.

Source:
- https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/727863

---

# 2. Current verified starting point

These are the only model-result numbers that are allowed to be pre-filled because they already exist in the project evidence.

| Experiment | Validation mAP50-95 | Holdout mAP50-95 | Public mAP | Current interpretation |
|---|---:|---:|---:|---|
| YOLO26m, 16-band, 80 epochs, 1024 | 0.69894 | 0.65471 | 0.58967 | Current local/holdout leader |
| RT-DETR-L, 16-band, 50 epochs, 640 | 0.66587 | 0.63706 | 0.60836 | Current public leader |
| RT-DETR-L, 1 epoch | 0.28070 | not measured | 0.24195 | Smoke run only; rejected |

Current localization evidence:

| Model | Holdout mAP50 | Holdout mAP75 | Gap |
|---|---:|---:|---:|
| YOLO26m | 0.95172 | 0.75975 | 0.19196 |
| RT-DETR-L | 0.94216 | 0.75336 | 0.18880 |

The large mAP50-to-mAP75 gap is direct project evidence that **localization quality is currently a major limiter**.

Project evidence:
- `06_SCORE_IMPROVEMENT_AND_FUTURE_ACTIONS(1).md`
- `05_review_and_next_test.md`

---

# 3. Strict validation, explained simply

Think of model development like exams.

- **Training set** = the material the model studies.
- **Validation fold** = practice exam used while choosing settings.
- **3-fold cross-validation** = three different practice exams. A trick must work across different splits, not only one lucky split.
- **Holdout** = final mock exam. Do not keep changing the model after looking at the holdout.
- **Kaggle public score** = partial outside exam. Useful as confirmation, but it must not override stronger local evidence.

A change is trustworthy when:

1. it improves the average across folds,
2. it does not collapse on one fold,
3. it does not destroy a weak class,
4. its mAP75/localization behavior makes sense,
5. after the design is frozen, the holdout moves in the same direction.

This prevents us from saying “one lucky split increased, therefore the method is better.”

---

# 4. Mandatory experiment infrastructure

Before running new model experiments, update the experiment runner so every experiment produces the same evidence package.

## 4.1 Required output for every run

Every experiment must write:

```text
experiment_id
parent_experiment_id
code_hash
config_hash
checkpoint_hash
split_hash
pretrained_weight_name
pretrained_weight_source
pretrained_dataset
pretrained_license
train_runtime
gpu
seed
fold
validation_map50_95
validation_map50
validation_map75
AP_small
AP_medium
AP_large
per_class_AP50_95
per_class_AP50
per_class_AP75
precision_per_class
recall_per_class
false_positives_per_class
false_negatives_per_class
confusion_matrix
worst_present_class
worst_present_class_AP
localization_gap
holdout_map50_95
holdout_map75
public_score
status
decision
```

Append one immutable row to:

```text
results/experiment_ledger.jsonl
```

No result is typed manually if it can be produced programmatically.

---

# 5. V1 — Implement real group-aware 3-fold cross-validation

This is mandatory.

The current runner already has most of the machinery:
- `--groups-file`
- `--cv-folds 3`
- `--cv-fold-index`
- `--design-only`
- split-manifest reuse
- group-leakage assertion

The missing part is making real capture/session grouping a required input whenever that information can be derived.

## 5.1 Group construction order

Use this order:

1. official capture/session/source identifier if present in metadata;
2. deterministic source grouping derived from filenames/folders only if the dataset structure proves the relationship;
3. if no real grouping information exists, fall back to one image per group and label the evidence as `image_id_only`.

Never invent group relationships from visual similarity.

## 5.2 Fold requirements

Each fold should balance as far as possible:
- class presence,
- object count,
- box-area distribution,
- source/capture groups.

No group may occur in more than one of train/validation/holdout.

## 5.3 Commands

```text
--groups-file groups.csv
--cv-folds 3
--cv-fold-index 0
--design-only
```

Repeat for fold `1` and fold `2`.

## 5.4 CV summary

For every experiment report:

```text
mean mAP50-95
standard deviation
worst-fold mAP50-95
mean mAP75
worst-class AP
AP-small
```

### Promotion rule

Small technique:
- mean mAP50-95 gain >= 0.005, OR
- mean mAP75 gain >= 0.005 with no mean mAP50-95 loss,
- worst present-class AP cannot regress by more than 0.03,
- no catastrophic fold regression.

New architecture:
- mean mAP50-95 gain >= 0.01, OR
- hard-class AP/localization improves materially without reducing overall mAP.

The numerical gates above are retained from the existing project roadmap, not invented here.

---

# 6. D1 — Add AP-small / AP-medium / AP-large diagnostics immediately

We previously discussed small objects without having an actual AP-small number. Fix that before making conclusions.

Implement COCO-style size AP on the **original pixel coordinates**:

```text
small:  box area < 32^2
medium: 32^2 <= area < 96^2
large:  area >= 96^2
```

Also output the raw box-area histogram so we can see whether the COCO cutoffs are sensible for this dataset.

Do not rescale the ground-truth box areas before the size category is assigned.

For every current checkpoint, compute:
- AP-small,
- AP-medium,
- AP-large,
- recall-small,
- recall-medium,
- recall-large,
- class × size table.

Run this first on:
- YOLO26m current checkpoint,
- RT-DETR-L current checkpoint.

Only after these values exist should small-object changes be judged.

External metric evidence:
- COCO-style AP-small uses ground-truth area `< 32^2` pixels.
- https://github.com/tensorflow/models/blob/master/research/object_detection/metrics/coco_tools.py

---

# 7. A1 — Missing / visible-but-unlabelled object policy

Do **not** silently turn visible unlabelled objects into background and do **not** silently rewrite the official validation or holdout labels.

Create an annotation-audit experiment.

## 7.1 Candidate discovery

Run the current best model on **training images only**.

A prediction becomes an annotation candidate if:
- it has low IoU with every official GT box,
- confidence is above a threshold selected from validation precision, not an arbitrary number,
- the image/box is saved for review.

Output:

```text
annotation_candidates.json
annotation_candidates/
    image_id_box_id_pseudo_rgb.png
    image_id_box_id_spectral.csv
```

## 7.2 What to do with a visible object

Use three labels:

```text
CONFIRMED_OBJECT
UNCERTAIN
NOT_OBJECT
```

- `CONFIRMED_OBJECT`: add to a **training-copy annotation set only**.
- `UNCERTAIN`: do not use as a negative. If framework support exists, mark as ignore region; otherwise exclude the affected crop from targeted hard-negative mining.
- `NOT_OBJECT`: may remain background.

Never modify official validation/holdout GT for scoring.

## 7.3 A1 experiments

- **A1a:** official annotations only.
- **A1b:** official annotations + confirmed manually reviewed missing boxes.
- **A1c:** A1b + uncertain-region ignore handling.

Compare using the same CV folds.

This directly answers the “if detected, should we add it?” question:
**add only confirmed missing objects to the training-copy labels and prove that doing so improves CV.**

The final test/ranking prediction should still output every detection produced by the selected final model according to its selected confidence/post-processing policy.

---

# 8. N-series — Verify normalization instead of assuming it helps

Current project preprocessing is:

```text
training-only per-band 0.5th / 99.5th percentile
clip
scale to [0,1]
write 8-bit TIFF
```

This is confirmed in `submission01_yolo16M.py`.

No isolated normalization ablation exists yet. Add one.

Use the exact same model, split, seed, geometry, augmentations, and epoch budget.

## N0 — Existing normalization baseline

```text
train-only 0.5 / 99.5 percentile per band
```

## N1 — Train-only per-band z-score

Estimate mean/std from training fold only. Apply the same parameters to validation/holdout/test.

## N2 — Train-only robust min-max

Use training-fold statistics only and scale each band consistently. Do not fit validation or test separately.

## N3 — Spectral-vector SNV

Apply Standard Normal Variate to each 16-band spectral vector after a fixed train-derived clipping stage.

This is specifically aimed at reducing multiplicative/offset effects such as illumination/scatter changes.

## N4 — Area-under-spectrum normalization

Normalize each spectral vector by its spectral area/sum after fixed clipping.

### Normalization decision

Do not declare a normalization winner by prettier spectra.

Rank by:
1. CV mean mAP50-95,
2. mAP75,
3. real-vs-plastic pair AP/confusion,
4. worst class,
5. AP-small.

External evidence says normalization can reduce glare/distance/scatter effects, but the best method depends on the task and deep networks can react differently. Therefore every method above must be tested rather than assumed.

Sources:
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9541333/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13003176/

---

# 9. SP-series — Spectral denoising / profile preprocessing

Q8 requires these to be implemented one at a time.

The control is the winning normalization from the N-series.

## SP0 — No extra spectral denoising

Baseline.

## SP1 — Minimum Noise Fraction (MNF)

Pipeline:

```text
16-band cube
→ fit MNF using training fold only
→ rank components by signal-to-noise
→ remove only noise-dominated components selected on validation
→ reconstruct 16-band cube
→ detector
```

Do not fit MNF using validation, holdout, test, or ranking data.

Measure:
- reconstructed-spectrum error,
- CV mAP,
- mAP75,
- real/plastic pair confusion,
- AP-small.

Evidence:
- MNF is a standard hyperspectral noise-reduction/dimensionality-reduction method.
- https://pubs.usgs.gov/publication/ofr20251038/full
- https://www.mathworks.com/help/images/ref/hypermnf.html

## SP2 — Savitzky-Golay spectral smoothing

Apply smoothing only across the 16-band wavelength axis.

Because there are only 16 bands, test conservative valid windows only. The window/order must be logged.

Compare against SP0.

## SP3 — Multiplicative Scatter Correction (MSC)

Fit the reference spectrum from training-fold data only.

Compare against SP0.

## SP4 — Winning spectral preprocessing + existing train-only spectral augmentation

This is the first interaction test but it is still kept outside the large combination stage because it checks whether denoising and augmentation fight each other.

External evidence:
- SNV, MSC and Savitzky-Golay are established spectral preprocessing methods for scatter/noise correction.
- https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2023.1211617/full

---

# 10. H1 — Spectral augmentation

The runner already contains:
- global gain,
- wavelength-dependent tilt,
- per-band sensor-like noise,
- identical spatial geometry across bands,
- optional class-targeted copies.

The old plan had it implemented but not verified.

Run:

- **H1a:** no spectral augmentation.
- **H1b:** one conservative spectral-augmentation copy.
- **H1c:** class-targeted copy for classes proven weak in current folds.
- **H1d:** winning SP preprocessing + H1b.

No class is targeted simply because it “sounds difficult.” Targeting must come from measured per-class AP/confusion.

---

# 11. S1 — Rename and test 16-band input-stem initialization

Do not call this “patch-embedding initialization” unless the architecture actually has a patch embedding layer.

For convolutional current models call it:

**16-band input-stem initialization**

Current runner already supports:
- `random`
- `rgb_mean`

## S1 experiments

- **S1a:** random 16-band stem.
- **S1b:** `rgb_mean` expansion with `3/16` scale correction.

For ViT-like E1 candidates, apply the same experiment to the actual patch-embedding projection:
- random 16-channel patch projection,
- RGB-weight expansion/mean initialization with activation-scale correction.

Keep this as a mandatory experiment in the ledger.

---

# 12. G1 — Geometry/aspect-ratio experiment

Current project evidence shows RT-DETR used square resizing and geometry is a suspected localization issue.

Run:

- **G1a:** old/native direct square stretch.
- **G1b:** center-pad to square, then resize.
- **G1c:** native aspect-ratio-preserving rectangular training where the architecture supports it.

Labels must be transformed exactly and predictions mapped back to original coordinates before scoring.

Primary evidence:
- mAP75,
- localization gap,
- mAP50-95.

---

# 13. L1 — Localization fine-tuning

Existing runner functionality:

```text
low-learning-rate tail
mosaic off
reduced geometric augmentation
validation-only promotion
```

Run:

- **L1a:** no localization tail.
- **L1b:** 10 epochs low-LR tail.
- **L1c:** 12 epochs low-LR tail.
- **L1d:** 15 epochs low-LR tail.

Do not choose on mAP50 alone.

Primary metric:
- mAP75,
- then mAP50-95.

---

# 14. DF-series — D-FINE / FDR localization experiment

The requested “D-FINE boundary-coordinate optimization” should be implemented using the actual D-FINE mechanism rather than an invented partial interpretation.

D-FINE uses:
- Fine-grained Distribution Refinement (FDR),
- Global Optimal Localization Self-Distillation (GO-LSD).

The official repository reports strong COCO performance and explicitly provides custom-dataset fine-tuning support.

External evidence:
- https://github.com/Peterande/D-FINE
- D-FINE-S COCO: 48.5 AP
- D-FINE-M COCO: 52.3 AP
- D-FINE-S Objects365+COCO: 50.7 AP
- D-FINE-M Objects365+COCO: 55.1 AP

These are **external selection facts only**, not project results.

## DF1 — Full D-FINE-S, 16-band

- adapt first input layer to 16 bands,
- compare random vs RGB-expanded initialization,
- use same folds,
- same input normalization winner,
- same image geometry winner.

## DF2 — Full D-FINE-M, 16-band

Run only after the D-FINE-S implementation is proven correct, but still run it within the individual experiment phase.

## DF3 — FDR localization-head transfer study

Only after full D-FINE is working, test whether the FDR-style regression head can be integrated into the current RT-DETR branch without changing unrelated components.

This experiment must have an explicit parent:
`RT-DETR baseline → RT-DETR + FDR-style regression`.

If integration changes too many architectural components to isolate FDR, record that and rely on the full D-FINE experiment instead. Do not falsely call a whole architecture swap a one-component ablation.

---

# 15. M1 — Multi-scale training

Multi-scale training must now be tested, not left as future work.

Run individually on both major families:

- **M1a:** YOLO baseline, multi-scale = 0.
- **M1b:** YOLO, multi-scale = 0.10.
- **M1c:** YOLO, multi-scale = 0.20.
- **M1d:** best transformer detector, its supported multi-scale training policy.

Keep all other settings identical.

External/historical evidence exists from PBVS and other detection competitions, but the project decision is based only on our CV results.

---

# 16. T-series — Test-Time Augmentation

TTA is inference only. It is not part of training.

Use the exact same checkpoint.

The organizer explicitly permits flipped/scaled/cropped inference from the same trained model.

## T1 — Horizontal flip

```text
normal + horizontal flip
```

## T2 — Multi-scale inference

Use the same checkpoint at a small fixed set of scales chosen before looking at holdout.

## T3 — Flip + multi-scale

Combine only same-checkpoint predictions.

## T4 — Cropped / sliced TTA

Use overlapping crops of the same image with the same checkpoint, then map boxes back and merge.

This overlaps with the small-object experiment and can be implemented through SAHI-style slicing.

External evidence:
- https://github.com/obss/sahi
- SAHI is specifically designed for sliced inference/fine-tuning for small objects.

TTA selection occurs on validation/CV. Holdout is checked only after the TTA policy is fixed.

---

# 17. SN-series — Soft-NMS

Soft-NMS must be used where it is actually compatible: NMS-based detectors such as YOLO/Cascade R-CNN.

It is not a material classifier and should not be presented as a direct Apple-vs-Apple-Plastic solution.

## SN1 — YOLO normal NMS vs Soft-NMS

Same checkpoint and predictions before suppression.

Test:
- normal NMS,
- linear Soft-NMS,
- Gaussian Soft-NMS.

Tune Soft-NMS parameters only on validation folds.

## SN2 — Cascade R-CNN normal NMS vs Soft-NMS

Run after CR1 exists.

Measure:
- overall mAP,
- crowded/overlapping-object recall,
- false positives,
- class confusion.

External evidence:
- Soft-NMS decays overlapping detection confidence rather than immediately deleting boxes.
- https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html

---

# 18. SAM-series — Spectral Angle Mapper for real-vs-plastic pairs

This experiment specifically targets difficult material pairs such as:
- Egg vs Egg Plastic,
- Apple vs Apple Plastic.

SAM compares spectral **shape** through the angle between spectral vectors.

External evidence:
- SAM is a standard hyperspectral similarity method.
- https://www.mathworks.com/help/images/ref/sam.html
- A published hyperspectral food-safety study used spatially averaged spectra with SAM to distinguish contaminant types.
- https://www.sciencedirect.com/science/article/pii/S1537511006004065

## SAM1 — Diagnostic separability test

For every GT box in each training fold:

1. shrink the box inward by a fixed percentage to reduce edge/background contamination;
2. calculate robust median/trimmed-mean 16-band spectrum;
3. create class prototypes from the training fold only;
4. compute SAM angle to every class prototype;
5. inspect the angle distributions for the difficult pairs.

Report:
- same-class angle distribution,
- cross-class angle distribution,
- AUC / pair classification accuracy using training-fold-selected threshold,
- overlap between Apple/Apple Plastic,
- overlap between Egg/Egg Plastic.

No holdout/test information may be used to build prototypes.

## SAM2 — Same-model SAM auxiliary feature

If SAM1 demonstrates useful separation:

```text
ROI 16-band spectrum
→ SAM distances to train-derived class prototypes
→ concatenate / fuse into the detector classification branch
→ one final trained detector
```

Do not run SAM as a second independent classifier whose prediction is simply fused with a detector. Keep it inside the same model/pipeline so the final output still comes from one trained detector.

## SAM3 — SAM + winning spectral preprocessing

Only after SP-series and SAM1 results exist.

---

# 19. PL-series — Pseudo-labelling experiment without waiting on test-data legality

The competition discussion currently contains a request for clarification on DINO teacher/student use, but there is not yet a confirmed organizer reply in our evidence.

Therefore we can test pseudo-labelling **now using training data**, without touching test/ranking data.

## PL1 — Pseudo-label quality audit

1. take a fold's training subset;
2. hide annotations for a controlled subset;
3. generate pseudo-labels using the current best checkpoint trained without that subset;
4. compare pseudo-labels against the hidden known GT.

Measure:
- pseudo-label precision,
- recall,
- class accuracy,
- box IoU,
- precision as confidence threshold varies.

This gives a real threshold curve instead of blindly copying `0.99`.

## PL2 — Missing-annotation pseudo-label augmentation

Use the A1 confirmed-candidate workflow:

```text
official training labels
+ manually confirmed high-confidence missing boxes
→ retrain
→ CV
```

This tests the useful part of pseudo-labelling using competition training data only.

## PL3 — Teacher/student code path

Implement teacher → student training as a separate experiment branch and run it on training-fold data.

Do not use competition test/ranking pseudo-labels unless organizer permission for that exact data usage is confirmed.

The implementation and internal validation are still completed now; only the data source for a possible final pseudo-label expansion remains rule-sensitive.

---

# 20. CR1 — Cascade R-CNN 16-band

Implement the requested Cascade R-CNN instead of leaving it in the roadmap.

Start with a controlled version:

```text
16-band input
→ pretrained backbone with 16-band stem adaptation
→ FPN
→ Cascade R-CNN heads
```

First architecture control:
- Cascade R-CNN + ResNet-50-FPN or the closest stable MMDetection baseline,
- same CV folds,
- same winning normalization,
- same image geometry.

Then E1 is allowed to replace the backbone only after CR1 works.

Primary reason for this experiment is directly matched to our observed mAP75 gap: Cascade R-CNN progressively refines boxes at increasing IoU quality.

Evidence:
- https://openaccess.thecvf.com/content_cvpr_2018/html/Cai_Cascade_R-CNN_Delving_CVPR_2018_paper.html

---

# 21. P-series — Patch training and small-object work

These experiments are no longer optional. They must be tested after D1 has measured AP-small.

## P1 — Higher input resolution

Test a higher resolution against the same architecture/settings.

## P2 — Patch training

Create overlapping training crops.

Rules:
- preserve 16-band alignment,
- transform boxes exactly,
- define minimum visible-box fraction,
- log boxes clipped by crop boundaries,
- prevent duplicate image IDs in evaluation.

## P3 — Sliced inference

Same trained checkpoint on overlapping crops, map predictions back, merge.

This is same-model cropped inference and is explicitly allowed by organizer clarification.

## P4 — Patch training + sliced inference

Run after P2/P3 individually.

## P5 — High-resolution feature level

For an architecture that supports a denser feature pyramid/P2-like level, add it as a separate experiment.

External evidence for sliced small-object detection:
- https://github.com/obss/sahi
- https://doi.org/10.1109/ICIP46576.2022.9897990

---

# 22. E1 — External pretrained model / backbone screen

Q4 requires more than D-FINE.

Every E1 candidate must satisfy:

1. public pretrained weights exist;
2. source is recorded;
3. pretrained dataset is recorded;
4. license is recorded;
5. it has published/official object-detection evidence or is explicitly marked as a pretraining-only transfer experiment;
6. it is adapted to 16 bands using the S1 input-layer procedure;
7. it is compared on the same fixed design fold;
8. external benchmark AP is never inserted as our project AP.

The organizer allows public pretrained backbones when model/source/license are declared.

## E1a — RT-DETRv2

Why test:
- direct successor of RT-DETR,
- improved training strategy,
- official pretrained weights,
- official Objects365 pretrained RT-DETR weights exist.

Sources:
- https://arxiv.org/abs/2407.17140
- https://github.com/lyuwenyu/RT-DETR

## E1b — D-FINE-S

Why test:
- built from RT-DETR family,
- explicit localization refinement,
- small 10M parameter version,
- official custom-dataset fine-tuning support.

Source:
- https://github.com/Peterande/D-FINE

## E1c — D-FINE-M

Why test:
- stronger external detection result than S,
- still much smaller than very large foundation backbones.

Source:
- https://github.com/Peterande/D-FINE

## E1d — DINO detector + Swin backbone

Why test:
- established end-to-end detector,
- official 4/5-scale models,
- strong localization/object-detection transfer.

Official repository reports:
- DINO 4-scale R50: 49.0 AP,
- DINO 4-scale Swin-L: 58.0 AP,
- DINO 5-scale Swin-L: 58.5 AP.

Source:
- https://github.com/IDEA-Research/DINO

## E1e — Co-DINO / Co-DETR

Why test:
- collaborative assignments specifically improve DETR training,
- official released configs/checkpoints,
- strong COCO detection evidence.

Official repository reports:
- Co-DINO R50 around 55 AP class,
- Co-DINO Swin-L around 60+ AP,
- Objects365-pretrained Swin-L variants are available.

Source:
- https://github.com/Sense-X/Co-DETR

## E1f — InternImage-T/S backbone

Why test:
- official object-detection backbone implementation,
- pretrained ImageNet weights,
- official Mask R-CNN detection results,
- deformable convolution may be useful for variable object geometry.

Official repository reports:
- InternImage-T Mask R-CNN 3x: 49.1 box AP,
- InternImage-S Mask R-CNN 3x: 49.7 box AP.

Source:
- https://github.com/OpenGVLab/InternImage

## E1g — Swin-T/S backbone

Why test:
- official object-detection implementation,
- hierarchical multi-scale features,
- stable ImageNet pretrained weights.

Official repo reports:
- Swin-T Mask R-CNN 3x: 46.0 box AP,
- Swin-S Mask R-CNN 3x: 48.5 box AP.

Source:
- https://github.com/SwinTransformer/Swin-Transformer-Object-Detection

## E1h — FocalNet detector/backbone

Why test:
- official object-detection models,
- DINO integration exists,
- strong Object365-pretrained DINO variants exist.

Source:
- https://github.com/microsoft/FocalNet
- https://github.com/FocalNet/FocalNet-DINO

## E1i — ConvNeXt V2 pretrained backbone

Why test:
- official FCMAE self-supervised ImageNet-1K pretrained weights,
- modern convolutional backbone,
- can be adapted through the same first-layer 16-band stem procedure.

This is a **pretraining/backbone transfer experiment**, not a claim that ConvNeXt V2 has already won this detection task.

Source:
- https://github.com/facebookresearch/ConvNeXt-V2

## E1j — DINOv2 ViT-S/14 or ViT-B/14 pretrained backbone

Why test:
- official pretrained self-supervised visual backbones,
- strong transfer-oriented representation,
- exact pretrained backbone weights are public.

This is a **pretraining transfer experiment**. It must use an object-detection head/neck and be judged only by our CV.

Source:
- https://github.com/facebookresearch/dinov2

---

# 23. E1 resource-efficient screening protocol

There are only five days, so every external candidate is tested but not every candidate gets three full expensive runs.

Use successive evidence stages.

## Stage E1-0 — Implementation smoke test

Every E1 candidate must:
- load pretrained weights,
- accept 16 bands,
- perform forward pass,
- train for one short smoke epoch,
- produce valid predictions,
- record GPU memory/runtime.

Failure here is an implementation failure, not a performance conclusion.

## Stage E1-1 — Common design-fold screen

Run every candidate on:
- the same fold,
- same fixed short training budget,
- same normalization,
- same geometry,
- same seed.

Compare against **the current YOLO and RT-DETR models trained with the same shortened budget**, not against their full 80/50-epoch scores.

This prevents unfair budget comparisons.

## Stage E1-2 — Full-budget verification

Take the best three E1 candidates from the common design-fold screen.

Run full 3-fold CV.

Promotion requires the architecture gate.

## Stage E1-3 — Holdout

Only the final E1 winner gets holdout evaluation.

---

# 24. Individual experiment registry

No technique is allowed into the combination stage until it has an entry here.

| ID | Technique | Individual comparison | Must run? |
|---|---|---|---:|
| V1 | Group-aware 3-fold CV | current split vs grouped CV diagnostics | Yes |
| D1 | AP-small diagnostics | YOLO + RT-DETR checkpoints | Yes |
| A1 | Missing-label handling | official vs reviewed/ignore labels | Yes |
| N1 | z-score normalization | N0 vs N1 | Yes |
| N2 | robust min-max | N0 vs N2 | Yes |
| N3 | SNV | N0 vs N3 | Yes |
| N4 | area normalization | N0 vs N4 | Yes |
| SP1 | MNF | SP0 vs SP1 | Yes |
| SP2 | Savitzky-Golay | SP0 vs SP2 | Yes |
| SP3 | MSC | SP0 vs SP3 | Yes |
| H1 | spectral augmentation | off vs on | Yes |
| S1 | 16-band stem init | random vs rgb_mean | Yes |
| G1 | aspect ratio | stretch vs square-pad/native | Yes |
| L1 | localization tail | off vs low-LR tail | Yes |
| DF1 | D-FINE-S | current transformer vs D-FINE-S | Yes |
| DF2 | D-FINE-M | D-FINE-S vs M | Yes |
| M1 | multi-scale training | off vs 0.10/0.20 | Yes |
| T1 | flip TTA | off vs flip | Yes |
| T2 | scale TTA | off vs multi-scale inference | Yes |
| T3 | flip+scale TTA | best single TTA vs combined | Yes |
| T4 | crop/sliced TTA | normal vs crop inference | Yes |
| SN1 | Soft-NMS YOLO | normal NMS vs Soft-NMS | Yes |
| SN2 | Soft-NMS Cascade | normal NMS vs Soft-NMS | Yes |
| SAM1 | SAM diagnostic | spectral pair separability | Yes |
| SAM2 | SAM auxiliary feature | detector vs detector+SAM feature | Yes if SAM1 has measurable separation |
| PL1 | pseudo-label audit | pseudo labels vs hidden known GT | Yes |
| PL2 | confirmed missing-label training | original vs augmented training labels | Yes |
| PL3 | teacher/student path | normal vs KD on training-fold data | Yes |
| CR1 | Cascade R-CNN | current architecture vs Cascade | Yes |
| P1 | higher resolution | baseline vs higher res | Yes |
| P2 | patch training | normal vs patch | Yes |
| P3 | sliced inference | normal vs sliced | Yes |
| P4 | patch + sliced | winning individuals combined | Yes |
| P5 | high-res feature level | base vs extra level | Yes where architecture supports it |
| E1a-j | external model screen | fixed design fold | Yes |

`SAM2` is conditional only on **SAM1 evidence existing** because inserting a demonstrably non-separating feature into the detector would not test the hypothesis requested. The SAM diagnostic itself is mandatory.

`P5` must be run on at least one architecture that actually supports a high-resolution feature level. It must not be silently skipped because the current model does not expose one.

---

# 25. Result table for individual experiments

Populate automatically.

| Rank | ID | CV mean mAP50-95 | Worst fold | mAP75 | AP-small | Worst-class AP | Runtime | Decision |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| | | | | | | | | |

Sort by:
1. CV mean mAP50-95 descending,
2. worst-fold mAP50-95 descending,
3. mAP75 descending,
4. worst-class AP descending,
5. AP-small descending.

Do not create a made-up weighted score.

---

# 26. Combination stage

The combination stage begins only after the individual table has real results.

Define the following result-selected tokens:

```text
ARCH*   = best legal single architecture by verified CV
PRE*    = best normalization/spectral preprocessing
STEM*   = best 16-band input initialization
GEO*    = best geometry/aspect policy
LOC*    = best localization method
AUG*    = best augmentation policy
SCALE*  = best multi-scale training setting
SMALL*  = best small-object technique
CLASS*  = best material/class technique
LABEL*  = best training-label policy
TTA*    = best same-checkpoint TTA
NMS*    = best NMS method on the best NMS-based detector
```

A token can be used only if its individual result is not worse than its control under the promotion rules.

The following 7 sets contain 5 experiments each: **35 combination experiments**.

Every combination gets at least one fixed design-fold run. The best combinations then receive full CV.

---

# 27. Combination Set A — Spectral/input combinations

Use `ARCH*`.

## A-C1
```text
ARCH* + PRE*
```

## A-C2
```text
ARCH* + PRE* + STEM*
```

## A-C3
```text
ARCH* + PRE* + AUG*
```

## A-C4
```text
ARCH* + PRE* + STEM* + AUG*
```

## A-C5
```text
ARCH* + PRE* + CLASS*
```

Goal:
verify whether separately useful spectral/input techniques remain useful together.

---

# 28. Combination Set B — Geometry/localization combinations

## B-C1
```text
ARCH* + GEO*
```

## B-C2
```text
ARCH* + LOC*
```

## B-C3
```text
ARCH* + SCALE*
```

## B-C4
```text
ARCH* + GEO* + LOC*
```

## B-C5
```text
ARCH* + GEO* + LOC* + SCALE*
```

Primary metric:
mAP75 first as a diagnostic, mAP50-95 as the promotion metric.

---

# 29. Combination Set C — Small-object combinations

Use the best architecture where AP-small is measurable and meaningful.

## C-C1
```text
ARCH* + higher resolution winner
```

## C-C2
```text
ARCH* + patch training winner
```

## C-C3
```text
ARCH* + sliced/crop inference winner
```

## C-C4
```text
ARCH* + patch training + sliced inference
```

## C-C5
```text
ARCH* + SMALL* + SCALE*
```

Primary diagnostics:
- AP-small,
- small-object recall,
- overall mAP,
- duplicate-box false positives.

---

# 30. Combination Set D — Inference/post-processing combinations

Two branches are allowed because NMS is not equally meaningful for every architecture.

Use:
- `ARCH_NMS*` = best NMS-based model,
- `ARCH_DETR*` = best end-to-end/DETR-style model.

## D-C1
```text
ARCH* + flip TTA
```

## D-C2
```text
ARCH* + multi-scale TTA
```

## D-C3
```text
ARCH* + TTA*
```

## D-C4
```text
ARCH_NMS* + NMS*
```

## D-C5
```text
ARCH_NMS* + TTA* + NMS*
```

If the overall `ARCH*` is a DETR model, D-C4/D-C5 still run on `ARCH_NMS*`; they are not dropped.

---

# 31. Combination Set E — Material/class and annotation combinations

## E-C1
```text
ARCH* + CLASS*
```

## E-C2
```text
ARCH* + LABEL*
```

## E-C3
```text
ARCH* + CLASS* + AUG*
```

## E-C4
```text
ARCH* + CLASS* + LABEL*
```

## E-C5
```text
ARCH* + CLASS* + LABEL* + AUG*
```

The difficult-pair report must explicitly include:
- Apple vs Apple Plastic confusion,
- Egg vs Egg Plastic confusion.

---

# 32. Combination Set F — Architecture / pretrained-weight combinations

Use the verified E1 ranking.

## F-C1
```text
E1 rank-1 architecture + PRE* + STEM*
```

## F-C2
```text
E1 rank-2 architecture + PRE* + STEM*
```

## F-C3
```text
E1 rank-1 + GEO* + LOC*
```

## F-C4
```text
E1 rank-1 + SCALE* + SMALL*
```

## F-C5
```text
E1 rank-1 + PRE* + CLASS* + TTA*
```

No external benchmark number is used in ranking these.

---

# 33. Combination Set G — Final evidence-selected mixes

Pick winners from Sets A-F.

## G-C1
```text
best A + best B
```

## G-C2
```text
best A + best C
```

## G-C3
```text
best B + best D
```

## G-C4
```text
best A + best B + best D
```

## G-C5
```text
best compatible components from A + B + C + D + E
```

G-C5 is not “turn everything on.”

Every component in it must:
- have passed individually,
- have remained useful in its combination set,
- be compatible with the same single trained model.

---

# 34. Combination screening and verification

Running all 35 combinations for full 3-fold training would waste the five-day window.

Use a fair successive-evidence process without leaving any experiment unexecuted.

## Stage C0 — Every combination runs

All 35 combinations run on the exact same fixed design fold with the exact same shortened budget.

The corresponding baseline must also be trained at the same shortened budget.

Therefore every combination has a real result.

## Stage C1 — Top 15

Sort the 35 by design-fold mAP50-95, then verify:
- mAP75,
- AP-small,
- worst-class AP,
- difficult-pair confusion.

Run top 15 on a second fold.

## Stage C2 — Top 10

Run top 10 on all three folds at the normal full budget.

## Stage C3 — Top 3

Freeze settings.

Evaluate top 3 once on the untouched holdout.

## Stage C4 — Final candidate

Choose one final model/checkpoint/config.

Public Kaggle score is confirmation, not the selector.

---

# 35. Final ranking procedure

Produce three separate rankings.

## 35.1 Individual-technique ranking

Only individual ablations.

## 35.2 Combination ranking

Only combination experiments.

## 35.3 Finalist ranking

Only full 3-fold + holdout finalists.

Finalist sort order:

1. CV mean mAP50-95,
2. worst-fold mAP50-95,
3. holdout mAP50-95 direction,
4. mean mAP75,
5. worst-class AP,
6. AP-small,
7. difficult-pair confusion,
8. runtime/memory only as a final tie-breaker.

Never sort primarily by public leaderboard.

---

# 36. Five-day execution schedule

This is a user deadline, not an assumption about the Kaggle closing date.

## Day 1 — Make measurements trustworthy

Implement/run:
- V1 group-aware 3-fold CV,
- D1 AP-small/AP-medium/AP-large,
- current YOLO/RT-DETR diagnostic rerun,
- A1 annotation candidate audit,
- N0-N4 normalization,
- cheap TTA/Soft-NMS inference tests where checkpoints allow it.

Required end-of-day outputs:
- fixed fold manifests,
- AP-small result for both current models,
- normalization ranking,
- annotation-candidate list,
- updated ledger.

## Day 2 — Spectral/input/localization ablations

Run:
- SP1-SP4,
- H1,
- S1,
- G1,
- L1,
- M1,
- SAM1,
- SAM2 if SAM1 proves separation,
- PL1.

Required end-of-day outputs:
- spectral preprocessing ranking,
- stem result,
- multi-scale result,
- SAM difficult-pair report,
- pseudo-label quality curve.

## Day 3 — Requested architectures and external-model screen

Run:
- CR1 Cascade R-CNN,
- DF1/DF2 D-FINE,
- E1a-j smoke tests,
- E1a-j common design-fold screening,
- P1-P5 small-object experiments,
- PL2/PL3.

Promote top three E1 candidates for full verification.

## Day 4 — Combination sets

Run all 35 shortened-budget combination experiments:
- Sets A-G.

Run second fold for top 15.

Begin full-budget 3-fold runs for top 10.

## Day 5 — Final verification

Finish:
- full 3-fold top 10,
- holdout top 3,
- final sorted tables,
- final config freeze,
- final one-model refit/checkpoint,
- legal same-model inference policy,
- README with pretrained source/license declaration,
- test/ranking CSV audit.

---

# 37. Required implementation modules

Keep the existing runner, but split new functionality so experiments remain auditable.

Suggested structure:

```text
Submission/
  submission01_yolo16M.py

Experiments/
  configs/
  run_experiment.py
  build_groups.py
  build_folds.py

  evaluation/
    evaluate_detection.py
    evaluate_size_ap.py
    evaluate_material_pairs.py
    rank_experiments.py

  preprocessing/
    normalization.py
    mnf.py
    spectral_filters.py
    spectral_augmentation.py

  annotations/
    find_missing_candidates.py
    review_annotations.py
    build_augmented_labels.py

  models/
    input_stem_16band.py
    cascade_rcnn_16band.py
    dfine_16band.py
    external_backbones.py
    sam_auxiliary.py

  inference/
    tta.py
    multiscale.py
    sliced_inference.py
    soft_nms.py

  pseudo_labels/
    generate.py
    evaluate.py
    teacher_student.py

  results/
    experiment_ledger.jsonl
    individual_results.csv
    combination_results.csv
    finalist_results.csv
```

Each experiment config must describe exactly one individual change or one explicitly named combination.

---

# 38. Stop conditions

Do not stop an experiment because an external paper was on RGB instead of hyperspectral. That is exactly what our controlled 16-band experiment is meant to verify.

An experiment may stop only for one of these reasons:

1. implementation cannot produce valid finite predictions;
2. GPU/runtime makes the configured model impossible to execute under the available hardware, in which case run the closest smaller official variant and record the exact failure;
3. it violates the organizer's confirmed rule;
4. it is mathematically incompatible with that architecture, in which case run it on the closest compatible architecture as already specified;
5. a prerequisite diagnostic explicitly disproves the premise, for example SAM1 shows no material-pair separability. The diagnostic result itself counts as the completed experiment.

Every stop must still create a ledger record.

---

# 39. Evidence rules

For every conclusion write:

```text
Observation:
Evidence source:
Controlled change:
CV result:
Worst fold:
mAP75:
AP-small:
Worst class:
Material-pair result:
Decision:
Next experiment:
```

Forbidden wording:

```text
"should improve"
"probably better"
"paper says it is better, so use it"
"newer model, therefore better"
```

Allowed wording:

```text
"External evidence justified testing it."
"Our fixed-fold result was X."
"Our 3-fold mean was Y."
"It passed/failed the predefined gate."
```

---

# 40. External evidence catalogue

These sources justify experiments. They do not count as project results.

## Competition
- Competition overview:  
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026
- Single-model / TTA / pretrained clarification:  
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/727863

## D-FINE
- Official implementation and model zoo:  
  https://github.com/Peterande/D-FINE

## RT-DETRv2
- Paper:  
  https://arxiv.org/abs/2407.17140
- Official repository:  
  https://github.com/lyuwenyu/RT-DETR

## DINO detector
- Official repository:  
  https://github.com/IDEA-Research/DINO

## Co-DETR / Co-DINO
- Official repository:  
  https://github.com/Sense-X/Co-DETR

## InternImage
- Official repository:  
  https://github.com/OpenGVLab/InternImage

## Swin
- Official object-detection repository:  
  https://github.com/SwinTransformer/Swin-Transformer-Object-Detection

## FocalNet
- Official repository:  
  https://github.com/microsoft/FocalNet
- Detection/DINO integration:  
  https://github.com/FocalNet/FocalNet-DINO

## ConvNeXt V2
- Official repository:  
  https://github.com/facebookresearch/ConvNeXt-V2

## DINOv2
- Official repository:  
  https://github.com/facebookresearch/dinov2

## Cascade R-CNN
- CVPR paper:  
  https://openaccess.thecvf.com/content_cvpr_2018/html/Cai_Cascade_R-CNN_Delving_CVPR_2018_paper.html

## Soft-NMS
- ICCV paper:  
  https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html

## Small-object slicing / SAHI
- Official repository:  
  https://github.com/obss/sahi
- Paper:  
  https://doi.org/10.1109/ICIP46576.2022.9897990

## MNF
- USGS PyHAT guide:  
  https://pubs.usgs.gov/publication/ofr20251038/full
- MATLAB reference:  
  https://www.mathworks.com/help/images/ref/hypermnf.html

## Spectral Angle Mapper
- MATLAB reference:  
  https://www.mathworks.com/help/images/ref/sam.html
- Hyperspectral contaminant-classification study:  
  https://www.sciencedirect.com/science/article/pii/S1537511006004065

## Spectral normalization / preprocessing
- Comparison of HSI preprocessing techniques:  
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9541333/
- Review of spectral normalization:  
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13003176/
- MSC/SNV/Savitzky-Golay example:  
  https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2023.1211617/full

---

# 41. Project evidence catalogue

Use these existing project files as the starting evidence:

```text
05_review_and_next_test.md
06_SCORE_IMPROVEMENT_AND_FUTURE_ACTIONS(1).md
01_discussion_insights.md
03_architecture_roadmap.md
04_submission01_README.md
hyperspectral_integrated_top_solutions(1).md
submission01_yolo16M.py
experiment_ledger.jsonl
```

Known implemented features already documented in the latest runner:
- square-padding/aspect control,
- `random` / `rgb_mean` input stem,
- optional 3-fold group CV,
- holdout protection,
- spectral augmentation,
- localization tail,
- YOLO same-checkpoint TTA,
- detailed per-class/localization diagnostics.

The roadmap above turns the remaining items into mandatory measured experiments.

---

# 42. Definition of done

This five-day roadmap is complete only when all of the following exist:

- [ ] Real group-aware 3-fold CV or explicit evidence that only `image_id_only` grouping is possible.
- [ ] AP-small/AP-medium/AP-large for current YOLO and RT-DETR.
- [ ] Missing-annotation audit and controlled label experiment.
- [ ] Normalization ablation results.
- [ ] MNF result.
- [ ] Spectral smoothing/scatter-correction results.
- [ ] Spectral augmentation result.
- [ ] 16-band stem initialization result.
- [ ] Geometry result.
- [ ] Localization-tail result.
- [ ] D-FINE result.
- [ ] Multi-scale training result.
- [ ] TTA results.
- [ ] Soft-NMS results.
- [ ] SAM difficult-pair analysis and, if separable, SAM auxiliary result.
- [ ] Pseudo-label quality audit.
- [ ] Pseudo-label / missing-label training result.
- [ ] Teacher/student implementation result on training-fold data.
- [ ] Cascade R-CNN result.
- [ ] Patch-training result.
- [ ] Sliced inference result.
- [ ] Higher-resolution/small-object result.
- [ ] E1 external-model screen for every listed candidate.
- [ ] 35 combination design-fold results.
- [ ] Top-15 second-fold results.
- [ ] Top-10 full 3-fold results.
- [ ] Top-3 untouched holdout results.
- [ ] Final sorted individual table.
- [ ] Final sorted combination table.
- [ ] Final sorted finalist table.
- [ ] One final legal trained model selected from evidence.
- [ ] Final pretrained model/source/license declaration.
- [ ] Final test/ranking submission audit.

No unchecked item may be described as “implemented and verified.”
