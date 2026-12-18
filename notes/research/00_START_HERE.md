# Start here

We detect objects using 16 spectral bands. A prediction says what the object is, how sure the model is, and where its box is.

## Current work

- **Plan A:** YOLO26m scored 0.65471 on holdout and 0.58967 publicly. It is the holdout leader.
- **Plan B v1:** one-epoch RT-DETR-L scored 0.28070 locally and 0.24195 publicly. Rejected.
- **Plan B v2:** RT-DETR-L scored 0.63706 on holdout and 0.60836 publicly. It is the public-score leader but has a class-16 failure.
- **Plan D:** re-infer the saved RT-DETR checkpoint at the validated 0.001 confidence floor and 300 detections. This is the next run because it needs no retraining.
- **Plan C:** controlled RT-DETR square-padding experiment after Plan D.
- **After Plan C:** test the scaled RGB-to-16-band stem, then localization fine-tuning and validated same-checkpoint TTA.

Hard rule: no new Kaggle submission unless independent holdout mAP50-95 is at least **0.50**.

## Read these files

1. `06_SCORE_IMPROVEMENT_AND_FUTURE_ACTIONS.md`: current evidence, gates, and experiment order.
2. `experiment_ledger.jsonl`: immutable machine-readable results.
3. `../Submission/Plan_D_LowConf/hyperspectral_plan_d_rtdetr_low_conf.ipynb`: next no-retraining run.
4. `../Submission/Plan_C_Ratio/hyperspectral_plan_c_rtdetr_ratio.ipynb`: next controlled training run.
5. `../Submission/04_submission01_README.md`: runner guide.
6. `05_review_and_next_test.md`: earlier review.

The score-improvement file takes priority over older score targets and model rankings. Choose using stable folds, check weak classes and mAP75, and use holdout only for major promotion decisions.
