# Training guide

The actual file is `submission01_yolo16M.py`. Its default model is YOLO26m.

It reads raw PNG mosaics directly and turns each 4 by 4 block into 16 bands. Already-made NPY, NPZ and multi-page TIFF cubes also work. Image size must match the XML boxes after conversion.

## What changed

- Checks GPU access before preparing data.
- Stops on duplicate or missing image IDs.
- Saves split IDs, class counts, settings and package versions.
- Keeps old prepared data safe. Use a fresh work folder for a new run.
- Checks that every test image was processed.
- Can score validation and holdout, including each class.
- Supports a separate RT-DETR experiment.
- Always scores holdout before making `submission.csv`.
- Blocks output when holdout mAP50-95 is below 0.50.
- Uses the same low 0.001 confidence floor and 300-detection limit used by local AP evaluation.
- Can keep temporary TIFF files under `/kaggle/temp` so Kaggle output stays small.
- Center-pads RT-DETR inputs to preserve the original aspect ratio and maps predictions back.
- Supports a controlled activation-scale-preserving RGB-to-16-band stem initialization.
- Supports split-manifest reuse and optional 3-fold group-aware CV.
- Supports train-only spectral gain, tilt and noise copies.
- Supports validation-gated localization fine-tuning and same-checkpoint YOLO TTA.
- Accepts the Phase 2 ranking set through `--ranking-cubes`.

## One-epoch YOLO check

Use Kaggle's GPU environment and keep its existing PyTorch installation. The separate notebook pins Ultralytics to 8.4.147, the version shown in the saved Plan A output.

```bash
python submission01_yolo16M.py \
  --train-cubes /PATH/TO/data_train/data_train/VIS \
  --test-cubes /PATH/TO/data_test/data_test/VIS \
  --train-xml /PATH/TO/data_train/data_train/Annotations/VIS \
  --class-file /PATH/TO/class.txt \
  --sample-submission /PATH/TO/sample_submission_corrected.csv \
  --workdir /kaggle/working/yolo_new_check \
  --epochs 1 --imgsz 640 --batch 4
```

Replace `/PATH/TO` with the mounted data paths. The Plan B notebook already finds the dataset used in Plan A.

## Longer training

Choose the budget after the one-epoch check works. Use a new work folder and increase `--epochs`. Compare models on the same saved split.

Holdout is always scored before a submission file is made. `submission_gate.json` records pass or fail. A class missing from holdout is marked missing.

## Plan B

Plan B v2 runs 50 epochs of 16-band RT-DETR-L at size 640 and batch 2. It evaluates holdout. It creates `submission.csv` only when holdout mAP50-95 is at least 0.50.

RT-DETR and RF-DETR are different models. RF-DETR still needs a tested loader that keeps all 16 bands.

## Plan C

`Plan_C_Ratio/hyperspectral_plan_c_rtdetr_ratio.ipynb` is the next controlled experiment. It changes only RT-DETR input geometry from native stretch to explicit square padding. It keeps the old random 16-band stem so aspect ratio is tested independently.

For design-only CV, use `--cv-fold-index 0 --cv-folds 3 --design-only`, then repeat fold indices 1 and 2. Supply `--groups-file` with exact `image_id,group_id` columns when capture groups are known.

For the next stem test, change only `--stem-init random` to `--stem-init rgb_mean` under the winning input policy.

## Plan D

`Plan_D_LowConf/hyperspectral_plan_d_rtdetr_low_conf.ipynb` reuses the exact Plan B v2 checkpoint. It changes only submission inference from confidence 0.05 and 100 detections to confidence 0.001 and 300 detections, matching the local AP evaluation. It does not retrain or submit automatically.

## Output

- `split_manifest.json`: exact train, validation and holdout IDs.
- `data_audit.json`: counts, excluded IDs and band ranges.
- `run_config.json`: settings and versions.
- `runs/.../weights/best.pt`: trained model.
- `prediction_audit.json`: test coverage and images with no detections.
- `submission_gate.json`: holdout pass or fail.
- `selection.json`: validation-only checkpoint and TTA promotion decisions.
- `inference_geometry.json`: exact padding and original dimensions for every test/ranking image.
- `submission.csv`: created only after gate passes. External submission still needs validation.

Normalization is learned from training images only. The current split is not grouped by capture session. The three exclusions from the previous script are retained and need an image review before changing them.
