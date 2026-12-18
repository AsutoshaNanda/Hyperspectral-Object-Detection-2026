> Update, 11 September 2026: read [the latest review](05_review_and_next_test.md) first. Hard rule: do not submit when independent holdout mAP50-95 is below 0.50. Reported RF-DETR scores are outside results, and its standard loader needs changes for 16 bands.

# Integrated Top Solutions for Hyperspectral Object Detection Challenge 2026

Research updated: 2026-09-11

This is the **single combined file** for the important architectures, techniques, and lessons from similar top competition solutions.

The goal is simple:

> Take the strongest ideas from past hyperspectral/object-detection competitions, keep only the parts useful and legal for our current competition, and arrange them into a practical experiment roadmap.

---

# 1. Quick answer: are these added?

Yes.

| Item | Added? | What it actually is |
|---|---:|---|
| PBVS 2022 winning solution | ✅ | Closest past hyperspectral detection competition solution |
| Cascade R-CNN | ✅ | Object-detection model that improves boxes in stages |
| Soft-NMS | ✅ | Post-processing that reduces duplicate-box confidence instead of immediately deleting boxes |
| Cross-validation | ✅ | Method for testing whether an improvement is reliable |
| RF-DETR | ✅ | Transformer-based object detector; important current 16-band direction |
| Multi-scale training | ✅ | Train the same model using different image sizes |
| Multi-scale inference | ✅ | Run the same trained model at different image sizes |
| TTA | ✅ | Run the same model on flipped/scaled versions of an image |
| Pseudo-labeling | ⚠️ Later | Useful in PBVS, but rule clarification is still needed here |
| Multi-model ensemble | ❌ Do not use | Current organizer says different trained models cannot be combined |

---

# 2. Current competition rules that affect our design

The organizer has explicitly said:

### Allowed

- one trained model
- public pretrained backbones such as ImageNet/COCO weights
- TTA using the same trained model
- multi-scale inference using the same trained model
- combining predictions produced by different transformations of the same trained model

### Not allowed

- YOLO + RF-DETR predictions together
- two separately trained checkpoints voting together
- Weighted Boxes Fusion across different models
- post-NMS fusion across different trained models

So we can test many architectures during development, but the final submission must come from **one trained model**.

Important:

> Cross-validation can train several temporary fold models for evaluation, but do not combine those fold models into the final Kaggle prediction. Use CV to choose the design, then train one final model.

---

# 3. PBVS 2022: closest historical competition

PBVS 2022 had a **hyperspectral object-detection challenge**.

That makes it much more relevant than a normal RGB object-detection competition.

The first-place team was **USTC-IAT-United**.

Their published first-place method achieved **AP 26.35** in that semi-supervised challenge.

---

# 4. PBVS 2022 first-place solution in simple language

Their pipeline was roughly:

```text
Hyperspectral images
        ↓
Cascade R-CNN detector
        ↓
Multi-scale training
        ↓
Generate very confident pseudo-labels
        ↓
Retrain with stronger augmentation
        ↓
Multi-scale test inference
        ↓
Soft-NMS
        ↓
Final detections
```

---

## 4.1 Cascade R-CNN

A normal detector predicts a box once.

Cascade R-CNN improves the same box several times.

```text
rough box
   ↓
better box
   ↓
more accurate box
```

This is useful because our competition score, **mAP@[0.5:0.95]**, rewards precise boxes.

The PBVS report specifically concluded that replacing Faster R-CNN with **Cascade R-CNN was a major reason for the improvement**.

### Our current-comp version

```text
X2Cube
   ↓
16-band hyperspectral cube
   ↓
16-channel input
   ↓
Backbone
   ↓
FPN
   ↓
Cascade R-CNN heads
   ↓
Final boxes/classes/confidences
```

### Backbone

The backbone is the feature extractor:

```text
image → useful features → detector
```

### FPN

**FPN = Feature Pyramid Network**

It helps the detector work with both small and large objects.

### Recommendation

Cascade R-CNN should be a **separate serious architecture experiment**, not combined with RF-DETR or YOLO in the final prediction.

---

# 5. Multi-scale training

PBVS used multi-scale training.

Simple meaning:

The model sees different image sizes during training.

```text
smaller size
normal size
larger size
```

This helps with objects that appear at different sizes.

### Add to our competition?

**Yes. High priority after the basic model works.**

Test:

```text
baseline
vs
baseline + multi-scale training
```

using the same validation split.

---

# 6. Multi-scale inference

This means running the **same trained model** at several input sizes.

```text
same model @ scale A
same model @ scale B
same model @ scale C
        ↓
merge predictions
```

The current organizer explicitly allows this when all predictions come from the same trained model.

### Add?

**Yes.**

Use near the end after choosing the best architecture.

---

# 7. Soft-NMS

## Normal NMS

A detector may predict several overlapping boxes around one object.

**NMS = Non-Maximum Suppression**

Normal NMS usually keeps the strongest box and removes overlapping weaker boxes.

## Soft-NMS

Soft-NMS is less aggressive.

Instead of deleting overlapping boxes immediately, it lowers their confidence.

```text
overlapping box
      ↓
confidence reduced
```

This can help when two real objects are close together.

### PBVS

The PBVS first-place pipeline used **Soft-NMS at test time**.

### Add to our competition?

**Yes, as an experiment.**

Compare:

```text
normal NMS
vs
Soft-NMS
```

Keep Soft-NMS only if local mAP@[0.5:0.95] improves.

Soft-NMS is **not another model**. It is only post-processing.

---

# 8. PBVS pseudo-labeling

Pseudo-labeling means a trained model creates extra labels for unlabeled images.

```text
trained model
    ↓
very confident predictions
    ↓
temporary extra labels
    ↓
retrain
```

PBVS kept predictions above **0.99 confidence**.

### Should we use it now?

**Not yet.**

There is an active organizer discussion around teacher/distillation use, but I have not found a clear organizer statement confirming every form of pseudo-label training on competition test/ranking data.

So:

```text
PBVS idea = useful
Current competition = wait for explicit rule confirmation
```

---

# 9. RF-DETR solution

I am interpreting your “re-detr” as **RF-DETR**.

RF-DETR is a modern Transformer-based object detector.

Simple view:

```text
16-band image
     ↓
RF-DETR
     ↓
class + confidence + box
```

A public technical experiment for this same competition reported:

| Input | Validation mAP50-95 | Public LB |
|---|---:|---:|
| pseudo-RGB | 0.674 | 0.58882 |
| direct 16-band | 0.6978 | 0.62083 |

That is strong evidence that keeping all 16 spectral bands matters.

---

# 10. RF-DETR 16-band solution plan

```text
Raw image
   ↓
X2Cube
   ↓
H × W × 16 cube
   ↓
RF-DETR-Small with 16 input channels
   ↓
Detection
```

Why RF-DETR-Small first?

- lower GPU use
- faster experiments
- easier iteration
- direct current-competition evidence already exists

Track:

- mAP50-95
- mAP50
- mAP75
- per-class AP

The public RF-DETR experiment reported roughly:

```text
mAP50       = 0.9640
mAP50-95    = 0.6978
```

Simple meaning:

> The model usually found the objects, but box precision still had room to improve.

---

# 11. Cross-validation

Cross-validation checks whether an improvement is reliable.

For 3-fold CV:

```text
Train on folds 2+3 → validate on fold 1
Train on folds 1+3 → validate on fold 2
Train on folds 1+2 → validate on fold 3
```

Now we know whether a method works consistently rather than getting lucky once.

### Why important here?

The public leaderboard only shows part of the test set.

So:

```text
public LB improved
```

does not always mean:

```text
final/private model improved
```

---

# 12. How to make folds

If images have capture/session/source groups:

**keep related images in the same fold.**

Otherwise similar images may leak between train and validation.

Also try to balance:

- class frequencies
- number of objects per image
- object sizes

This is called **stratification**.

Simple meaning:

> Make each fold look reasonably similar to the full dataset.

---

# 13. Great Barrier Reef 1st place: Trust CV

Main lesson:

> Keep improving local cross-validation instead of chasing leaderboard noise.

They used:

- 3-fold CV
- object detection
- image patches
- augmentation tuning
- local model selection

### We take

✅ CV  
✅ patches if small objects are weak  
✅ careful augmentation tests  
✅ local validation first  

### We reject

❌ multi-model ensemble

That is illegal here.

---

# 14. Great Barrier Reef 2nd place: resolution + multi-scale

Important lessons:

1. split strategy mattered
2. resolution mattered strongly
3. multi-scale training helped

### We take

✅ test higher resolution  
✅ multi-scale training  
✅ same-model multi-scale inference  
✅ select resolution using CV  

### Caution

Their task was RGB/video.

Do not copy RGB color augmentations blindly into hyperspectral data.

---

# 15. Great Barrier Reef 7th place: single Cascade R-CNN

This solution is very relevant because it used a **single Cascade R-CNN**.

They improved:

- backbone
- FPN
- Cascade detection head
- IoU-based box loss
- augmentation
- multi-scale train/test

They also reported weak-looking public LB performance but much stronger private results.

### We take

✅ Cascade R-CNN  
✅ stronger feature pyramid  
✅ localization-loss experiments  
✅ multi-scale train/test  
✅ private-robustness mindset  

### We do not copy

Tracking post-processing, because this is not a video tracking task.

---

# 16. Global Wheat Detection 2nd place

This competition had:

- noisy boxes
- domain shift
- difficult validation
- leaderboard uncertainty

Main lessons:

✅ inspect suspicious boxes  
✅ validation before complex tricks  
✅ high resolution can matter  
✅ simple strong settings can win  
✅ domain shift matters  

They also used TTA, WBF and pseudo-labeling.

### We take

✅ same-model TTA  
✅ data-quality checks  
✅ pseudo-label concept after rules are confirmed  

### We reject

❌ multi-model WBF

---

# 17. Global Wheat 9th place: smarter folds

A strong Global Wheat solution created folds using information such as:

- number of boxes
- median box area
- image source

### Our adaptation

Balance folds using:

```text
class presence
+ object count
+ object size
+ source/capture group if available
```

---

# 18. Airbus Ship Detection 4th place

The public leaderboard used only a small subset of the hidden data.

Their main lesson:

> Good validation matters more than reacting to public rank.

They also highlighted resolution and small-object detection.

### We take

✅ do not chase tiny LB changes  
✅ preserve resolution  
✅ inspect false positives  
✅ analyze small objects separately  

This is directly relevant to our partial public leaderboard.

---

# 19. Integrated solution candidates

## Solution A: 16-band YOLO26m

Purpose:

**Fast, understandable baseline.**

```text
X2Cube
   ↓
16 bands
   ↓
YOLO26m
   ↓
class + confidence + boxes
```

Use it to verify:

- data
- boxes
- class IDs
- submission
- basic 16-band learning

---

## Solution B: 16-band RF-DETR-Small

Purpose:

**Strong current-competition candidate.**

```text
X2Cube
   ↓
16 bands
   ↓
RF-DETR-Small
   ↓
class + confidence + boxes
```

Then test:

1. base RF-DETR
2. better aspect-ratio handling
3. higher resolution
4. mild spectral augmentation
5. same-model multi-scale inference

Do not combine it with YOLO predictions.

---

## Solution C: PBVS-style 16-band Cascade R-CNN

Purpose:

**Box-precision-focused candidate.**

```text
X2Cube
   ↓
16-band input
   ↓
Backbone
   ↓
FPN
   ↓
Cascade R-CNN
   ↓
several box-refinement stages
   ↓
Soft-NMS
   ↓
final boxes
```

Training:

```text
base training
   +
multi-scale training
   +
carefully chosen augmentation
```

Inference:

```text
same Cascade R-CNN @ scale A
+
same Cascade R-CNN @ scale B
        ↓
same-model merge
        ↓
Soft-NMS
```

This stays within the single-model rule because all predictions come from the same trained Cascade R-CNN.

Pseudo-labeling stays outside the main version until rules are clarified.

---

# 20. Recommended CV setup

Start with **3 folds**.

Why?

It balances:

- reliability
- GPU cost
- speed

Example:

Model A:

```text
0.63
0.64
0.63
```

Model B:

```text
0.59
0.68
0.61
```

Model A is more stable even if average scores are close.

That may generalize better to hidden data.

---

# 21. What decides the winner?

Record:

| Metric | Why |
|---|---|
| CV mean mAP50-95 | Main local score |
| CV variation | Stability |
| Holdout mAP50-95 | Extra hidden local check |
| mAP50 | Does it find objects? |
| mAP75 | Better box-quality signal |
| Per-class AP | Find weak classes |
| Size-based AP | Find small-object problems |
| Public LB | Sanity check only |

---

# 22. Final experiment roadmap

## Stage 0: Data check

Verify:

- X2Cube
- 16 bands
- classes 0–17
- boxes
- image sizes
- submission CSV

---

## Stage 1: YOLO26m 16-band

Create the first trustworthy baseline.

---

## Stage 2: RF-DETR-Small 16-band

Test the strongest known public 16-band direction.

Promote if it clearly beats YOLO locally.

Suggested gate:

**about +0.01 mAP50-95**

or clear improvement on difficult classes.

---

## Stage 3: Cascade R-CNN 16-band

Test the main lesson from the PBVS winner.

Main goal:

**better box localization**

Compare against RF-DETR using the same folds.

---

## Stage 4: Multi-scale training

Apply to the current best model.

```text
best model
vs
best model + multi-scale training
```

Keep only if CV improves.

---

## Stage 5: Soft-NMS

Mostly test on Cascade R-CNN or another NMS-based detector.

```text
normal NMS
vs
Soft-NMS
```

Do not assume it will automatically help.

---

## Stage 6: Same-model multi-scale inference / TTA

Organizer says this is allowed.

Test:

1. normal
2. horizontal flip
3. second scale
4. selected combination

All from the exact same trained checkpoint.

---

## Stage 7: Localization optimization

If:

```text
mAP50 very high
but
mAP50-95 much lower
```

then the model finds objects but boxes are not precise enough.

Focus on:

- aspect ratio
- image resolution
- box regression
- Cascade refinement
- careful low-learning-rate fine-tuning

---

## Stage 8: Weak classes / small objects

Inspect:

- per-class AP
- object sizes
- real-vs-counterfeit confusion

Then test only what the error analysis supports:

- rare-class sampling
- higher resolution
- patches
- gentler augmentation
- spectral augmentation

---

## Stage 9: Pseudo-labeling only after confirmation

If organizer confirms the method/data source is legal:

```text
best model
   ↓
very-high-confidence pseudo-labels
   ↓
retrain one final model
```

PBVS used **>0.99**, but do not copy the threshold blindly.

Validate it.

---

## Stage 10: Final model

Choose only one:

```text
YOLO
OR
RF-DETR
OR
Cascade R-CNN
```

Not:

```text
YOLO + RF-DETR + Cascade
```

Then:

1. choose from CV/holdout
2. freeze settings
3. train one final model
4. optionally use legal same-model TTA/multi-scale
5. generate submission
6. save exact code/checkpoint/config

---

# 23. Current priority

## Priority 1: RF-DETR-Small 16-band

Why:

- direct current-competition evidence
- reported public 0.62083
- direct 16-band input

## Priority 2: PBVS-style Cascade R-CNN 16-band

Why:

- closest historical hyperspectral challenge
- first-place PBVS architecture
- strong localization focus

## Priority 3: YOLO26m 16-band

Why:

- simple
- easier debugging
- strong baseline
- multispectral support exists

---

# 24. Techniques to test on the winning model

After choosing the best architecture:

1. multi-scale training
2. higher resolution/aspect ratio
3. Soft-NMS where applicable
4. same-model multi-scale inference
5. same-model TTA
6. class balancing
7. small-object strategy
8. pseudo-labeling only after confirmation

Test **one change at a time**.

Otherwise we will not know what actually helped.

---

# 25. Main lesson from all top writeups

The repeated pattern is:

```text
Good validation
      +
correct data
      +
strong single detector
      +
high resolution / multi-scale
      +
careful box handling
```

This is more trustworthy than:

```text
many tricks
      +
public leaderboard chasing
```

For this competition:

```text
16 spectral bands
        ↓
strong single model
        ↓
cross-validation
        ↓
localization improvement
        ↓
multi-scale training
        ↓
legal same-model TTA
        ↓
final single model
```

---

# 26. Things we deliberately do NOT copy

## Multi-model ensembles

Not allowed.

Do not use:

- several YOLO models averaged together
- YOLO + Cascade R-CNN
- RF-DETR + YOLO
- different checkpoints with WBF

## Video tracking

Great Barrier Reef benefited from tracking.

Our task is image object detection, so tracking is not part of the plan.

## RGB-only color augmentation

Hyperspectral bands carry spectral information.

Do not blindly copy:

- HSV
- RGBShift
- heavy color manipulation

Spectral augmentation must be handled carefully.

---

# 27. Final recommended order

```text
1. Verify data
2. 16-band YOLO baseline
3. 16-band RF-DETR
4. PBVS-style 16-band Cascade R-CNN
5. Compare with 3-fold CV
6. Choose strongest architecture
7. Add multi-scale training
8. Test Soft-NMS if applicable
9. Test same-model multi-scale/TTA
10. Improve localization/classes/small objects
11. Pseudo-label only if organizer confirms legality
12. Train one final model
```

The three serious model families are:

```text
YOLO26m
RF-DETR-Small
Cascade R-CNN
```

Supporting techniques are:

```text
Cross-validation
Multi-scale training
Multi-scale inference
Soft-NMS
TTA
Localization tuning
```

---

# 28. Sources

## Current competition

https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026

Organizer single-model clarification:

https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/727863

Discussions:

https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion

## PBVS 2022

Challenge report:

https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Rangnekar_Semi-Supervised_Hyperspectral_Object_Detection_Challenge_Results_-_PBVS_2022_CVPRW_2022_paper.html

First-place method:

https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Yu_Pseudo-Label_Generation_and_Various_Data_Augmentation_for_Semi-Supervised_Hyperspectral_Object_CVPRW_2022_paper.html

## Current RF-DETR experiment

https://er-flowscan.er-systems.org/optiscan-hsi/learn-architecture

## Great Barrier Reef

1st place:

https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/writeups/qns-trust-cv-1st-place-solution

2nd place:

https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/writeups/2nd-solution-yolov5

7th place Cascade R-CNN:

https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/writeups/three-man-works-7th-place-solution-cascade-rcnn-tr

## Global Wheat Detection

2nd place:

https://www.kaggle.com/competitions/global-wheat-detection/writeups/overfeat-2nd-place-solution-with-code-mit-complian

9th place validation discussion:

https://www.kaggle.com/competitions/global-wheat-detection/discussion/172569

## Airbus Ship Detection

4th place:

https://www.kaggle.com/competitions/airbus-ship-detection/writeups/attention-heads-few-lessons-learned-4th-place

## Ultralytics multispectral support

https://docs.ultralytics.com/datasets/detect/coco8-multispectral
