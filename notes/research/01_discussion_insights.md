> Update, 11 September 2026: read [the latest review](05_review_and_next_test.md) first. Hard rule: do not submit when independent holdout mAP50-95 is below 0.50. Reported RF-DETR scores are outside results, and its standard loader needs changes for 16 bands.

# 01. Discussion Insights — Simple Version

## What is this competition?

You are given **hyperspectral images**.

A normal image has 3 color channels:

- Red
- Green
- Blue

These competition images have **16 bands** instead.

Think of it like:

**normal photo = 3 views of color**  
**hyperspectral photo = 16 slightly different views of light**

The model must find each object and predict:

1. **Class** = what object it is
2. **Confidence** = how sure the model is
3. **Box** = where the object is in the image

---

## Main score

The main score is:

**mAP@[0.5:0.95]**

Simple meaning:

The competition checks:

- did you find the correct object?
- did you predict the correct class?
- is your box placed accurately?

A higher score is better.

### What is IoU?

**IoU** measures how much your predicted box overlaps the correct box.

Example:

- IoU = 1.0 means almost perfect box
- IoU = 0.5 means the boxes overlap reasonably
- low IoU means poor box placement

Because Kaggle checks many IoU levels from **0.50 to 0.95**, accurate boxes are very important.

---

## Very important leaderboard point

The current public leaderboard uses only about **51% of the test data**.

That means:

**Public leaderboard = only part of the real test**

So a model can look good on public LB but perform worse on the hidden/private data.

### Our rule

Do not select models only because public LB improves.

Use this order:

1. Local validation score
2. Holdout score
3. Per-class results
4. Public leaderboard

### What is validation?

Validation data is training data that we temporarily hide from the model.

We use it like a practice exam.

### What is holdout?

A holdout is another hidden part of our own training data.

It is an extra check that the model is not simply getting lucky on validation.

---

## Important competition rule

The organizer allows **one trained model** for the final submission.

### Allowed

- one trained model
- flip the same image and run the same model again
- run the same model at different image sizes
- combine predictions from those runs

This is called **TTA**.

### What is TTA?

**TTA = Test-Time Augmentation**

Simple example:

The same model sees:

- normal image
- flipped image

Then we combine its predictions.

It is still the same trained model.

### Not allowed

Using:

- YOLO model + RF-DETR model together
- checkpoint A + checkpoint B together
- several separately trained models voting together

That is called an **ensemble**.

---

## Pretrained models are allowed

A pretrained model already learned basic visual features before this competition.

Example:

A model trained on COCO already understands shapes, edges, and common visual patterns.

We can start from those weights instead of training completely from zero.

For the final submission we should record:

- model name
- pretrained weights used
- source
- license

---

## Important discussion lesson: use all 16 bands

A normal RGB model uses only 3 channels.

But this competition gives us 16 spectral bands for a reason.

A public experiment on this same competition reported:

| Model input | Public score |
|---|---:|
| pseudo-RGB | 0.58882 |
| full 16 bands | 0.62083 |

So one of our main rules is:

> Do not throw away the spectral information unless we are only doing a quick sanity test.

---

## What is pseudo-RGB?

Pseudo-RGB means selecting or combining some hyperspectral bands so the image behaves like a normal 3-channel image.

It is easier to use, but it throws away information.

Useful for:

- checking if the pipeline works

Not ideal for:

- our serious final model

---

## What is X2Cube?

The camera stores spectral information in a special pattern.

**X2Cube** converts that raw pattern into a normal-looking data cube:

`height × width × 16 bands`

Think of it as:

**raw camera format → properly arranged 16-band image**

We should use the competition-compatible X2Cube conversion rather than inventing our own conversion.

---

## Current discussion topics to watch

### DINO teacher / knowledge distillation

**Knowledge distillation** means:

A larger or stronger model teaches another model during training.

Think of:

**teacher model → student model**

There is a competition discussion about whether this is acceptable.

So we should not depend on this method until the organizer clearly confirms the rule.

### Annotation completeness

There is also discussion about whether every visible object is labeled.

Why this matters:

If an object is visible but not labeled, the model may incorrectly learn that it is background.

So we should be careful with aggressive hard-negative training until this is clarified.

---

## What should Submission 1 achieve?

Submission 1 is mainly our strong starting point.

### Local holdout score

| Score | Meaning |
|---|---|
| below 0.55 | Something may be wrong or model is weak |
| 0.55–0.60 | Good starting baseline |
| 0.60+ | Strong first model |

### Public leaderboard

| Score | Meaning |
|---|---|
| below 0.45 | Check preprocessing, classes, boxes |
| 0.55–0.60 | Good first submission |
| 0.60+ | Strong first submission |

These are **targets**, not guaranteed scores.

---

## Most important lessons

1. Use all **16 bands**.
2. Make sure boxes are converted correctly.
3. Trust local validation more than the 51% public leaderboard.
4. Start simple before adding advanced tricks.
5. Improve box accuracy because the metric is strict.
6. Use only one trained model in the final solution.

---

## Sources

- Kaggle competition:
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026

- Discussions:
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion

- Single-model clarification:
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/727863

- Leaderboard:
  https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/leaderboard

- Public 16-band experiment:
  https://er-flowscan.er-systems.org/optiscan-hsi/learn-architecture
