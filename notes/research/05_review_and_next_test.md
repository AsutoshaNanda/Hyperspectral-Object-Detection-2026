# Review and next test

Checked: 11 September 2026.

## What we found

| Finding | How sure? | What changes | Next check |
|---|---|---|---|
| Saved Plan A one-epoch output ends with an invalid CUDA device error. | Direct saved notebook output. The live session may already be fixed. | Check GPU before preparing images. Keep Kaggle's CUDA PyTorch. | Confirm the next run prints a GPU name and starts an epoch. |
| The original local script made a holdout but never scored it. | Direct code check. | Added optional holdout scoring. | Use `--evaluate-holdout` only after choosing settings on validation. |
| Reruns deleted prepared folders. | Direct code check. | Reruns now stop and ask for a fresh work folder. | Confirm old output survives a rerun. |
| Split balancing can fail and fall back to a random split. | Direct code check. | Print the reason and save exact split IDs and class counts. | Check every class is represented. Missing classes are not zero-score measurements. |
| Three image IDs are excluded by the existing code. | Existing project choice, not independently checked against images today. | Kept them for a comparable split and recorded them in the audit. | Inspect 1227, 1836 and 1855 before changing exclusions. |
| RF-DETR's standard COCO loader converts images to RGB. | Official source checked today. | Do not assume `num_channels=16` alone makes a working pipeline. | Build and test a full 16-band loader before using RF-DETR. |
| RT-DETR's trainer accepts the dataset channel count. | Official source and exact local package checked. | Use it for the separate Plan B smoke test. | Verify one epoch and test-image prediction on Kaggle. |

## What to run now

Plan A: leave the live YOLO run alone.

Plan B: 16-band RT-DETR-L, one epoch, 640 pixels, batch 2.

This checks whether the second model works. One epoch cannot tell us which model is better. Plan B uses square resizing, so it is not an aspect-ratio improvement experiment.

The same seed and split code give the same split only when the input files and exclusions match. Compare the saved split IDs before comparing scores.

## What to test after that

1. Train both candidates with a fair budget and the same split.
2. Compare validation mAP50-95, box accuracy, each class, speed and memory.
3. Keep a different model if it handles failures the first model misses. Final predictions still use one model under the recorded competition rule.
4. Check the holdout once after selecting settings. Repeated tuning on it turns it into another validation set.
5. If small objects are weak, test larger images or patches. Do not assume this is the problem.
6. If classes are confused, inspect material pairs and test mild brightness changes across all bands together.

The current split is image-based. It does not prove related captures stay together. If capture groups exist, build a grouped split before trusting small gains.

User rule overrides older wording: never submit when independent holdout mAP50-95 is below 0.50.

## Useful outside evidence

- [PBVS 2022 winning paper](https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Yu_Pseudo-Label_Generation_and_Various_Data_Augmentation_for_Semi-Supervised_Hyperspectral_Object_CVPRW_2022_paper.html): the closest historical task. Supports testing careful augmentation and a box-refining detector such as Cascade R-CNN. Its semi-supervised result is indirect evidence for our competition. Pseudo-labeling needs rule confirmation here.
- [Same-competition RF-DETR report](https://er-flowscan.er-systems.org/optiscan-hsi/learn-architecture): the author reports 0.58882 with pseudo-RGB and 0.62083 with 16 bands. Promising, but not our controlled reproduction. Keep RF-DETR on the test list; do not treat it as the proven winner.
- [RT-DETR trainer](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/models/rtdetr/train.py): accepts the channel count. Its source warns about deterministic training and mixed-precision failures. Plan B disables both for the first test.
- [RF-DETR loader](https://github.com/roboflow/rf-detr/blob/develop/src/rfdetr/datasets/coco.py): confirms the RGB-loading gap.

The older resource notes contain stronger wording than the evidence supports. Read this review first. The 51% public fraction and single-model rule are carried from earlier notes; current organizer text was not retrievable in this review. No final competition submission is being made.

## Run started

[Open Plan B](https://www.kaggle.com/code/itsasup/hyperspectral-plan-b-rt-detr-16-bands)

Kaggle accepted version 1 and reported `RUNNING` on 11 September 2026. It uses a T4 and a 3,600-second limit. This confirms launch, not successful training. No score is available yet.

Local checks passed: exact band order on a known image, 16-band TIFF reading through Ultralytics, split export, duplicate-ID rejection, rerun protection, and an RT-DETR forward pass with 16 input bands and 18 classes. Script and notebook cells also passed Python syntax checks.

Decision: proceed with the Kaggle one-epoch check. Next gate: confirm a completed epoch, finite losses, a saved checkpoint and predictions for all test images. Do not promote Plan B on this launch status alone.

## YOLO recovery and submission follow-up

The user asked to ensure YOLO runs and is submitted when done. The latest saved Plan A notebook still contains an invalid CUDA device error. The status API returned 404 for that notebook; this does not establish the state of its unsaved interactive session. Chrome could not be inspected because computer-use permission was unavailable.

Decision: preserve that editor and start a separate private recovery notebook using its saved full-training plan: YOLO26m, 16 bands, 80 epochs, 1024 pixels, batch 4, T4, maximum 12 hours, final holdout check. Kaggle accepted version 1.

[YOLO recovery notebook](https://www.kaggle.com/code/itsasup/hyperspectral-plan-a-yolo-recovery)

An active follow-up checks every 10 minutes. It must validate training, checkpoint, per-class results, test coverage and CSV before submitting the full-training result. The user authorized this submission. It must check for duplicate submissions and confirm Kaggle acceptance and evaluation. No submission has been made yet.

Plan B now reports COMPLETE through Kaggle's status API. Its outputs still need full review before treating this as a successful model experiment.

## Plan B submission

Observation: Plan B completed one RT-DETR-L epoch and processed all 1,000 test images. Its validation mAP50-95 was 0.28070. The CSV has 300,000 rows because the model kept 300 predictions per image at the low evaluation threshold.

Evidence quality: direct Kaggle log, saved `results.csv`, `prediction_audit.json`, `run_config.json`, and local CSV validation. The CSV has the required eight columns, sequential unique row IDs, 1,000 image IDs, classes 0 to 17, finite confidence values from 0.02858 to 0.89699, and finite positive boxes inside 512 by 256. SHA-256: `9771ddd1ef87bd2435ab4f61ce0bad57fa3d7251b140ee63ed66279f86e76a4b`.

Decision: this is a working smoke baseline, not evidence that RT-DETR is the best model. The user explicitly requested submission, and no earlier competition submissions existed. Submitted with description `Plan B RT-DETR-L 16-band 1ep smoke v1 sha256 9771ddd1ef87`.

Kaggle result: accepted on 11 September 2026 as submission reference `56169386`. Final public score: `0.24195`.

Decision correction: submitting this one-epoch smoke result broke user's holdout gate. Validation mAP50-95 was `0.28070`, and holdout was not measured. Reject Plan B v1. Do not use it for model selection. All future code and monitoring require independent holdout mAP50-95 `>= 0.50` before `submission.csv` can be created or submitted.

Next test: Plan B v2 uses same 16-band RT-DETR-L family for 50 epochs at 640, evaluates validation and holdout, stores temporary TIFF files outside Kaggle output, uses prediction confidence 0.05 with at most 100 boxes per image, and stops without a submission file if holdout is below 0.50.

## Correction applied

Observation: Plan B v1 public score is `0.24195`, consistent with its weak one-epoch validation score of `0.28070`.

Evidence quality: direct completed Kaggle submission plus saved local validation results.

Hypothesis rejected: one epoch was enough only to test pipeline execution, not model quality. It had no independent holdout result and produced 300 low-threshold predictions for every test image.

Decision change: smoke tests must never create or submit `submission.csv`. Every candidate now runs validation and independent holdout. Hard gate is holdout mAP50-95 `>= 0.50`.

Code change: `submission01_yolo16M.py` always evaluates validation and holdout before prediction. It writes `submission_gate.json`. Failed gate stops before test prediction. Prediction uses separate defaults: confidence `0.05`, at most `100` boxes per image. Temporary TIFF data can use `--cache-dir` outside saved Kaggle output.

Next action: Plan B v2 started in private Kaggle notebook [Hyperspectral Plan B v2 RT-DETR 16 band](https://www.kaggle.com/code/itsasup/hyperspectral-plan-b-v2-rt-detr-16-band). Settings: 50 epochs, 640 pixels, batch 2, 16 bands, T4, 12-hour limit. Initial status: `RUNNING`. Submit only after full evidence passes the 0.50 holdout gate.

YOLO recovery remains under same external gate. Its running notebook contains older embedded code, so monitor must independently read `evaluation.json` and block submission below 0.50.

## YOLO submission

Observation: YOLO recovery completed 80 epochs. Validation mAP50-95 was `0.69894`. Independent holdout mAP50-95 was `0.65471`.

Evidence quality: direct Kaggle output. `evaluation.json` has finite validation and holdout metrics. Holdout mAP50 was `0.95172`; mAP75 was `0.75975`. All 18 classes appeared in holdout. Weakest holdout classes: class 5 `0.34476`, class 16 `0.37720`, class 8 `0.40419`, class 14 `0.41410`.

Gate decision: pass. Holdout `0.65471 >= 0.50`.

CSV evidence: 8,468 rows; expected eight columns; sequential unique IDs; 996 test images with detections; four images without detections; 1,000 images processed; valid classes, confidence, finite values and positive in-bounds boxes. SHA-256: `c168da72ed29542cec81213fc7e4cd5fe771cf8098ebad69802e7359ffb193ce`.

Action: submitted as `YOLO26m 16-band 80ep holdout 0.65471 sha256 c168da72ed29`. Kaggle submission reference: `56171894`. Initial status: `PENDING`. Next action: wait for evaluation. Do not change model choice using this public score alone.

Kaggle result: `COMPLETE`. Public score: `0.58967`.

Decision: YOLO is current strong baseline. Public score does not contradict local holdout `0.65471`, but public leaderboard covers only part of test data. Keep YOLO as benchmark. Compare Plan B v2 against YOLO using independent holdout before deciding next model.

## Plan B v2 result

Observation: RT-DETR-L completed 50 epochs with 16 bands. Validation mAP50-95 was `0.66587`. Independent holdout mAP50-95 was `0.63706`.

Evidence quality: direct Kaggle outputs. `submission_gate.json` records pass at minimum `0.50`. Validation, holdout, checkpoint hash, split/data audit and prediction audit are present and finite.

Decision: Plan B v2 passes submission gate but trails YOLO holdout by `0.01765`. Keep YOLO as current best local model. Plan B remains independent architecture evidence, not ensemble material.

CSV evidence: 11,604 predictions, 1,000 images processed, three images without detections, valid IDs/classes/confidence/boxes. SHA-256: `a49abcd74b1005bfbfc0fe1692d81e60f9c816c90597819b2300c20a05ad9a59`.

Action: submitted as `Plan B v2 RT-DETR-L 16-band 50ep holdout 0.63706 sha256 a49abcd74b10`. Kaggle reference: `56180912`. Initial status: `PENDING`. Next action: record public score only. Do not replace YOLO unless stronger evidence changes local decision.

Kaggle result: `COMPLETE`. Public score: `0.60836`.

Decision: Plan B v2 leads public leaderboard by `0.01869` over YOLO (`0.58967`), but trails YOLO local holdout by `0.01765`. Evidence conflicts. Keep both single-model candidates alive. Do not declare winner from public score alone. Next test must check whether split variation or model-specific class failures explain disagreement, then use cross-validation or a second independent split before final model choice.
