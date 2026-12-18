# 06. Score Improvement and Future Actions

Updated: 2026-09-13

This version replaces the supplied 2026-09-12 draft with verified project evidence, implemented controls, and a time-bounded experiment order.

## Objective

Maximize final mAP@[0.5:0.95] with one trained 16-band model while protecting against public-leaderboard overfitting.

A win cannot be guaranteed. The practical target is to close the measured public gap while keeping a final design that can survive the hidden test and ranking sets.

## Live position

Checked directly on Kaggle on 2026-09-13:

| Item | Value |
|---|---:|
| Current best project public score | 0.60836 |
| Current public rank | 46 |
| Public leader | 0.67943 |
| Gap to leader | 0.07107 |
| Time shown by live Kaggle page | 11 days |
| Public leaderboard coverage | about 51% of test data |

The final ranking also uses the later ranking set. Phase 2 must append ranking-set detections to the test-set CSV.

## Verified experiment evidence

The immutable machine-readable records are in `experiment_ledger.jsonl`.

| Experiment | Val mAP | Holdout mAP | Public mAP | Key weakness | Decision |
|---|---:|---:|---:|---|---|
| RT-DETR-L, 1 epoch | 0.28070 | not measured | 0.24195 | smoke run only | reject |
| YOLO26m, 80 epochs, 1024 | 0.69894 | 0.65471 | 0.58967 | classes 5, 8, 14, 16 | keep as holdout leader |
| RT-DETR-L, 50 epochs, 640 | 0.66587 | 0.63706 | 0.60836 | class 16 AP 0.18608 | keep as public leader |

### Evidence interpretation

Observation: YOLO beats RT-DETR on the same holdout by 0.01765.

Evidence quality: direct saved metrics, identical split hash, checkpoint hashes, and prediction audits.

Hypothesis supported: YOLO currently generalizes better on this local split.

Decision changed: do not replace YOLO with RT-DETR based only on public score.

Smallest next test: remove RT-DETR's known aspect-ratio distortion while keeping every other material factor fixed.

Observation: RT-DETR beats YOLO publicly by 0.01869.

Evidence quality: direct completed Kaggle scores, but only on the public subset.

Hypothesis supported: RT-DETR has a different failure pattern and may match the public distribution better.

Decision changed: keep RT-DETR alive as an independent single-model candidate.

Smallest next test: compare both models across stable folds before final selection.

Observation: holdout mAP50 is high for both models, but mAP75 is much lower.

| Model | Holdout mAP50 | Holdout mAP75 | Gap |
|---|---:|---:|---:|
| YOLO26m | 0.95172 | 0.75975 | 0.19196 |
| RT-DETR-L | 0.94216 | 0.75336 | 0.18880 |

Evidence quality: direct holdout metrics.

Hypothesis supported: localization remains a major score limiter.

Decision changed: prioritize geometry and box refinement before a large custom spectral architecture.

Smallest next test: the Plan C square-padding control.

## Gaps closed in the runner

`Submission/submission01_yolo16M.py` now provides:

1. Explicit aspect-ratio policy.
   - YOLO default: native 512 by 256 input with rectangular training.
   - RT-DETR default: center-pad to square before RT-DETR's square stretch.
   - Labels are transformed into padded coordinates.
   - Predictions are mapped back to original image coordinates before CSV creation.

2. Controlled pretrained stem initialization.
   - `random` preserves the old mismatched-stem behavior.
   - `rgb_mean` expands the RGB stem to 16 bands and applies a 3/16 scale correction.
   - The correction preserves activation scale when all bands contain the same signal.

3. Reproducible validation.
   - Exact split-manifest reuse.
   - Optional 3-fold stratified group CV.
   - Optional `image_id,group_id` CSV.
   - Hard failure if a group leaks across train, validation, and holdout.
   - Clear `image_id_only` warning in the audit when real capture groups are unavailable.

4. Holdout protection.
   - `--design-only` stops after validation.
   - Design runs cannot create a submission.
   - Promotion runs still require holdout mAP50-95 of at least 0.50.

5. Hyperspectral augmentation.
   - Train-only global gain.
   - Small wavelength-dependent tilt.
   - Sensor-like noise scaled per band.
   - Identical spatial geometry across all 16 bands.
   - Optional class-targeted augmentation copies.

6. Localization fine-tuning.
   - Separate low-learning-rate tail.
   - Mosaic disabled.
   - Geometric augmentation reduced.
   - Promotion uses validation only.
   - A weak-class regression larger than 0.03 blocks promotion.

7. Same-checkpoint TTA.
   - Available for YOLO PyTorch checkpoints.
   - It is selected only if validation mAP or mAP75 improves by the configured gate.
   - The selected TTA policy is then checked once on holdout.

8. Stronger diagnostics.
   - mAP50-95, mAP50, and mAP75.
   - Localization gap.
   - Per-class AP50-95, AP50, AP75, precision, and recall.
   - False positives and false negatives per class when the framework exposes its confusion matrix.
   - Raw confusion matrix.

9. Phase 2 support.
   - Optional `--ranking-cubes`.
   - Duplicate IDs across test and ranking sets are rejected.
   - Both sources are written into one validated final CSV.

10. Immutable evidence.
    - Code, split, checkpoint, and submission hashes are recorded.
    - Each material result includes the observation, evidence quality, hypothesis result, decision, and next test.

## Current weak-class facts

| Class | Name | Train instances | YOLO holdout AP | RT-DETR holdout AP | Interpretation |
|---:|---|---:|---:|---:|---|
| 5 | car | 461 | 0.34476 | 0.44529 | not simply rare; likely size or localization |
| 8 | e-bike | 358 | 0.40419 | 0.40287 | shared hard class |
| 14 | people | 864 | 0.41410 | 0.42380 | common but difficult; likely small or crowded |
| 16 | stone_block | 211 | 0.37720 | 0.18608 | catastrophic RT-DETR weakness |

Do not apply generic class balancing first. People is common and still weak. Box size, crowding, and confusion must be measured before choosing class weighting.

## Required experiment gates

### Design gate

Use validation or CV only.

Promote a small change when:

- mean mAP50-95 gain is at least 0.005, or mAP75 improves by at least 0.005 with no mAP50-95 loss;
- worst present-class AP does not fall by more than 0.03;
- no fold has a catastrophic regression;
- the result has a plausible diagnostic explanation.

### Architecture gate

Promote a new architecture when:

- mean mAP50-95 improves by at least 0.01; or
- hard-class AP and mAP75 improve materially without reducing overall mAP.

### Holdout gate

Use holdout only after a design is promoted.

- mAP50-95 must be at least 0.50;
- the direction should agree with validation;
- class 16 and the worst-case class must be reported;
- zero or near-zero class AP blocks final promotion even when aggregate mAP passes.

### Submission gate

Before a Kaggle submission:

- freeze code and checkpoint;
- record their hashes;
- validate all eight CSV columns;
- verify every input image was processed;
- record images with zero detections;
- verify finite scores and positive in-bounds boxes;
- add ranking-set predictions during Phase 2;
- create a decision ledger entry.

## Ranked 11-day experiment queue

Only move to the next row after recording the current result.

| Order | Experiment | One material change | Expected cost | Stop or promote rule |
|---:|---|---|---:|---|
| 1 | D1 RT-DETR low-floor inference | 0.05/100 to 0.001/300 | inference only | submit once after CSV audit |
| 2 | C1 RT-DETR ratio control | native stretch to center square-pad | about 6.6 GPU hours | promote at +0.005 and no holdout reversal |
| 3 | C2 input stem | random 16-band stem to scaled RGB expansion | about 6.6 GPU hours | promote at +0.005 with no class-16 collapse |
| 4 | C3 localization tail | add 10 to 15 low-LR epochs | about 1 to 2 GPU hours | require mAP75 gain and no mAP loss |
| 5 | Y1 YOLO TTA | normal to same-checkpoint TTA | inference only | require +0.002 validation gain |
| 6 | Y2 YOLO multi-scale | 0.0 to 0.20 training range | about 3 to 4 GPU hours | require +0.005 across design folds |
| 7 | H1 spectral augmentation | one conservative train-only spectral copy | model-dependent | require independent confirmation on another fold |
| 8 | CV confirmation | three group-aware folds for finalists | 3 runs per finalist | reject unstable winner |
| 9 | final refit | selected design on all labeled data | one final training run | fixed epochs from CV; one checkpoint only |
| 10 | Phase 2 inference | append ranking detections | inference only | coverage and CSV gate must pass |

### D1 is ready

Notebook:

`Submission/Plan_D_LowConf/hyperspectral_plan_d_rtdetr_low_conf.ipynb`

It reuses the exact Plan B v2 checkpoint and original native preprocessing. It changes only the exported confidence floor and detection limit. The previous 300,000-row smoke submission proves Kaggle accepts this output size. It creates a candidate CSV and evidence record but never submits automatically.

### C1 is ready

Notebook:

`Submission/Plan_C_Ratio/hyperspectral_plan_c_rtdetr_ratio.ipynb`

It keeps RT-DETR-L, 50 epochs, 640 pixels, batch 2, seed 42, the same split logic, and the old random stem. It changes only the input geometry. It writes `evidence_decision.json` with deltas against Plan B v2 and never submits automatically.

### C2 rule

Run only after C1 finishes.

Use the input policy that won C1. Change only:

```text
--stem-init random
to
--stem-init rgb_mean
```

### C3 rule

Run only from the winner of C1 and C2.

Start with:

```text
--localization-epochs 12
--localization-lr0 0.0001
```

The runner promotes the fine-tuned checkpoint only through validation metrics before touching holdout.

### TTA rule

Use only the same YOLO checkpoint:

```text
--checkpoint /path/to/best.pt
--tta
```

Never merge different checkpoints, folds, or architectures.

## Cross-validation design

Preferred input for real group isolation:

```csv
image_id,group_id
1,capture_001
2,capture_001
3,capture_002
```

Run folds with:

```text
--groups-file /path/to/groups.csv
--cv-folds 3
--cv-fold-index 0
--design-only
```

Repeat fold indices 1 and 2.

If capture metadata does not exist, the runner uses one image per group and records `image_id_only`. That is stratified CV, but it does not prove capture leakage is absent.

## Final model decision

Choose one checkpoint from one trained model.

Use this order:

1. CV mean mAP50-95.
2. Worst-fold mAP50-95.
3. Holdout direction.
4. mAP75 and localization gap.
5. Worst-class AP, especially class 16.
6. Complementary failure evidence for hedge planning.
7. Public score only after local evidence.

Do not average YOLO and RT-DETR predictions. If one is selected, the other remains an independent fallback strategy for final-risk planning, not an ensemble component.

## Higher-risk research branches

Only start these if C1 to C3 and YOLO TTA fail to close the gap.

### Cascade R-CNN

Use a 16-band stem, FPN, and cascade box refinement. This directly targets high-IoU box quality. Compare it on the same folds. Soft-NMS is a later post-processing test, not part of the first run.

### Spectral-spatial adapter

Use one model:

```text
16 bands
  to learned spectral projection
  to spatial backbone and multiscale features
  to transformer detection head
```

The first adapter should be small and initialized so its output scale matches the pretrained backbone. It must beat the simpler stem expansion before further complexity is justified.

### Small-object branch

Activate only after AP by size or annotation analysis proves small objects are the failure source. Candidate tests are higher resolution, overlapping crops, and a denser high-resolution feature level. Border duplicates must be handled and reported.

## Rule-sensitive branches

Do not use pseudo-labeling or knowledge distillation in the final plan until the organizer confirms the exact procedure. Do not combine separately trained checkpoints. Same-checkpoint transforms are allowed according to the recorded organizer clarification.

## Remaining blockers

These are not silently treated as solved:

- Raw competition images and XML annotations are not present in this local workspace, so box-size AP and capture grouping could not be measured locally.
- The actual `.pt` checkpoints are not present locally, so existing-checkpoint TTA could not be evaluated here.
- Kaggle command-line authentication currently returns HTTP 401, and the available in-app browser is signed out. Plan C is prepared but not launched.
- Cascade R-CNN and the custom spectral-spatial adapter are research branches, not validated winners.
- Final all-data refitting still needs a guarded implementation after CV selects a fixed configuration and epoch budget.

## Decision ledger template

Every new run must add:

```text
experiment_id:
observation:
evidence_quality:
hypothesis_supported_or_rejected:
decision_changed:
smallest_next_test:
code_hash:
checkpoint_hash:
split_hash:
validation_map50_95:
validation_map75:
holdout_map50_95:
worst_fold:
worst_class:
public_score:
runtime:
```

## Sources

- Competition overview and metric: https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/overview
- Public leaderboard: https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/leaderboard
- Same-model clarification: https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/727863
- Ultralytics training settings: https://docs.ultralytics.com/modes/train
- Ultralytics prediction settings: https://docs.ultralytics.com/modes/predict
- Pinned RT-DETR trainer source: https://github.com/ultralytics/ultralytics/blob/v8.4.147/ultralytics/models/rtdetr/train.py
- PBVS 2022 first-place method: https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Yu_Pseudo-Label_Generation_and_Various_Data_Augmentation_for_Semi-Supervised_Hyperspectral_Object_CVPRW_2022_paper.html
