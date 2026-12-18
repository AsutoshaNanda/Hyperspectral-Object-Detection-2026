> Update, 11 September 2026: read [the latest review](05_review_and_next_test.md) first. Hard rule: do not submit when independent holdout mAP50-95 is below 0.50. Reported RF-DETR scores are outside results, and its standard loader needs changes for 16 bands.

# 03. Architecture Roadmap — Simple Version

## Main goal

Build the best **single model** we can for the final/private leaderboard.

Do not optimize only for the current 51% public leaderboard.

---

# Very short roadmap

```text
Check data
   ↓
16-band YOLO26m
   ↓
16-band RF-DETR
   ↓
Improve box accuracy
   ↓
Try same-model TTA
   ↓
Fix small-object/class problems if needed
   ↓
Final single model
```

---

# Terms used below

## YOLO26m

A fast object-detection model.

It predicts:

- class
- confidence
- box

The `m` means **medium-sized model**.

We use it first because it is relatively simple and easy to debug.

---

## RF-DETR

A more advanced object detector based on a Transformer.

We try it after YOLO because a public experiment from this same competition already showed a strong result with 16-band RF-DETR.

---

## Backbone

The backbone is the part of the model that first extracts useful image features.

Think of it as:

**image → feature extractor → detector**

---

## Pretrained weights

The model already learned useful visual patterns before our competition.

This gives us a better starting point than random weights.

---

## TTA

**Test-Time Augmentation**

Run the same trained model on slightly different versions of the same test image.

Example:

- normal
- horizontally flipped
- larger scale

Then combine those predictions.

Allowed because it is still one trained model.

---

# S0. Check the data first

Before serious training:

1. load images
2. convert using X2Cube
3. verify there are 16 bands
4. draw the correct boxes on some images
5. verify the 18 class IDs
6. create a sample submission

### Goal

Make sure the pipeline is correct.

Do **not** care about leaderboard score yet.

---

# S1. First real submission

## Model

**YOLO26m using all 16 bands**

This is the first model included in the package.

### Why YOLO first?

Because we need one model that is:

- reasonably strong
- easy to train
- easy to debug
- fast enough for experiments

If this works, we know our data and labels are probably correct.

---

## Input

Use the full:

**height × width × 16-band image**

Do not convert to only RGB for the serious baseline.

---

## Initial settings

- model: YOLO26m
- input size: 1024
- epochs: 120
- pretrained weights: yes
- all 16 bands: yes
- TTA: no
- ensemble: no

### What is an epoch?

One epoch means the model has gone through the training data once.

120 epochs means it can see the training data many times and gradually improve.

---

## Desired S1 result

### Holdout

- below 0.55: investigate problems
- 0.55–0.60: good
- 0.60+: strong

### Public leaderboard

- below 0.45: likely check pipeline
- 0.55–0.60: good first submission
- 0.60+: strong first submission

These are goals, not guaranteed scores.

---

# S2. Try RF-DETR-Small

After YOLO works correctly, test:

**RF-DETR-Small with 16 bands**

### Why?

A public experiment from this same competition reported:

**0.62083 public LB**

using 16-band RF-DETR.

So it is one of the strongest known directions to test next.

### What does Small mean?

It is the smaller RF-DETR version.

Smaller means:

- less GPU memory
- faster experiments
- easier starting point

---

## When do we keep RF-DETR?

Keep it only if it beats YOLO on our own holdout.

Suggested rule:

> RF-DETR should improve holdout mAP by around 0.01 or clearly improve difficult classes.

If not, keep YOLO as the current best.

---

# S3. Improve box accuracy

If the model finds the right objects but boxes are not precise enough, focus on localization.

### Localization

Localization simply means:

> how accurately the predicted box surrounds the object

Possible tests:

- higher image resolution
- gentler cropping
- more careful resizing
- longer low-learning-rate fine-tuning

### Learning rate

The learning rate controls how big each training update is.

Simple idea:

- high learning rate = bigger changes
- low learning rate = smaller, careful changes

---

# S4. Test TTA

Only after we have a strong model.

Test one at a time:

1. horizontal flip
2. different inference scale
3. flip + scale

Use only the same trained model.

Keep TTA only if it improves local validation/holdout.

---

# S5. Small-object experiment

Only do this if small objects are performing badly.

Possible options:

- higher resolution
- patch training
- YOLO P2 model

## What is P2?

P2 is a higher-resolution feature level inside some YOLO models.

Simple meaning:

It can help the detector notice smaller objects.

Do not use it automatically.

Use it only if small objects are actually the problem.

---

# S6. Fix weak classes

Check AP for each of the 18 classes.

### What is per-class AP?

Instead of one overall score, calculate a score separately for each class.

Example:

- class 0 = 0.80
- class 1 = 0.42
- class 2 = 0.70

Then we know exactly which classes are weak.

Possible fixes:

- give rare classes more training examples
- reduce confusing augmentation
- inspect mislabeled examples
- analyze real-vs-counterfeit confusion

---

# S7. Pseudo-labeling

Only later, and only if competition rules clearly allow it.

### Simple meaning

The model predicts labels for unlabeled images.

Very confident predictions become extra training labels.

This can help, but it can also teach the model its own mistakes.

So we use it only after the normal supervised solution is strong.

---

# S8. Final model

Once we know the best architecture:

1. lock preprocessing
2. lock model
3. lock training settings
4. train one final model
5. use TTA only if it helped locally
6. generate final CSV
7. save exact code and checkpoint

---

# Experiment order

| Step | Model/idea | Why |
|---|---|---|
| S0 | Data check | Make sure nothing is broken |
| S1 | 16-band YOLO26m | Strong simple baseline |
| S2 | 16-band RF-DETR | Strong current competition direction |
| S3 | Better box accuracy | Main metric rewards precise boxes |
| S4 | Same-model TTA | Possible extra gain |
| S5 | Small-object work | Only if small objects are weak |
| S6 | Weak-class work | Improve difficult classes |
| S7 | Pseudo-labeling | Advanced later experiment |
| S8 | Final single model | Final/private submission |

---

# Most important rule

Do not say:

> Public score increased, so the model is better.

Instead say:

> Validation improved, holdout improved, and public score did not contradict it.

That is much safer because public LB uses only about 51% of the test data.
