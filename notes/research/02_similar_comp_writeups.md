> Update, 11 September 2026: read [the latest review](05_review_and_next_test.md) first. Hard rule: do not submit when independent holdout mAP50-95 is below 0.50. Reported RF-DETR scores are outside results, and its standard loader needs changes for 16 bands.

# 02. Similar Competition Solutions — Simple Version

This file answers one question:

> What did strong teams in similar object-detection competitions do that may help us here?

We do **not** copy everything.

We only keep ideas that fit this competition and its rules.

---

# 1. PBVS 2022 Hyperspectral Object Detection

This is the most similar past competition I found.

It also used **hyperspectral images**.

## Strong solution idea: Cascade R-CNN

### What is Cascade R-CNN?

It is an object detector that improves boxes in several steps.

Simple idea:

**rough box → better box → more accurate box**

Why useful here:

Our Kaggle metric rewards very accurate boxes.

So a model that improves box placement can help.

---

## They used multi-scale training

### What is multi-scale training?

The model sees images at different sizes during training.

Example:

- smaller image
- normal image
- larger image

This helps the model recognize objects of different sizes.

### Lesson for us

Test it after we have a stable baseline.

---

## They used pseudo-labeling

### What is pseudo-labeling?

The trained model predicts objects on images without labels.

Very confident predictions are then used like extra training labels.

Simple idea:

**model creates extra training examples for itself**

Their strong solution only trusted extremely confident predictions.

### Lesson for us

Potentially useful later.

But first confirm that it is legal under this competition's rules.

---

## They used Soft-NMS

### What is NMS?

A detector may predict several boxes around the same object.

**NMS = Non-Maximum Suppression**

It removes duplicate boxes.

### What is Soft-NMS?

Instead of immediately deleting overlapping boxes, it lowers their confidence.

Sometimes this keeps useful predictions.

### Lesson for us

Only test this after our normal inference works correctly.

---

# 2. Global Wheat Detection

This Kaggle competition had:

- object detection
- noisy labels
- different image conditions
- leaderboard uncertainty

## Main lesson

Strong teams focused heavily on **validation**.

They did not trust every public leaderboard improvement.

### Why this matters here

Our public leaderboard sees only about 51% of the test set.

So we should also use a strong local validation setup.

---

# 3. Great Barrier Reef

This was another Kaggle object-detection competition.

The winning solution emphasized:

**Trust CV**

### What is CV?

**CV = Cross-Validation**

We split the training data several ways.

Example:

- train on 80%
- validate on 20%
- repeat using another 20%

This tells us whether an improvement works consistently.

### Lesson for us

If two models have similar public LB scores, prefer the model that performs better and more consistently locally.

---

## They also used patches

### What is patch training?

Instead of shrinking the whole image, cut it into smaller pieces.

Example:

One large image becomes:

- top-left patch
- top-right patch
- bottom-left patch
- bottom-right patch

Small objects then appear larger to the model.

### Lesson for us

Only try this if our analysis shows small objects are causing poor results.

---

# 4. Airbus Ship Detection

This competition had a leaderboard based on only part of the hidden data.

That is similar to our current situation.

## Main lesson

Do not chase small public leaderboard changes.

A public gain can disappear on private data.

### Lesson for us

A change should normally improve:

1. validation
2. holdout
3. then public LB

---

# 5. Current competition: public RF-DETR experiment

This is especially useful because it is from the **same 2026 competition**.

## What is RF-DETR?

RF-DETR is an object-detection model based on a Transformer.

### What is a Transformer here?

It is a neural-network design that can compare information across different parts of an image.

You do not need to understand the internal math.

For us, the important point is:

> RF-DETR can directly accept all 16 spectral channels.

---

## Reported result

| Version | Validation mAP | Public LB |
|---|---:|---:|
| pseudo-RGB | 0.674 | 0.58882 |
| 16-band | 0.6978 | 0.62083 |

That is strong evidence that using all 16 bands helps.

---

## Interesting result

The experiment reported:

- mAP50 = 0.9640
- mAP50-95 = 0.6978

### Simple meaning

The model usually finds the right objects.

But its boxes are not always extremely precise.

So one likely route to a better score is:

> improve box placement

---

# Final lessons from all similar competitions

| Idea | Simple meaning | Priority |
|---|---|---|
| 16-band input | Use all spectral information | Very high |
| Strong validation | Do not trust public LB alone | Very high |
| Better localization | Make boxes more accurate | Very high |
| Multi-scale training | Train using different image sizes | High |
| TTA | Same model sees flipped/scaled images | Medium |
| Patches | Crop large images for small objects | Only if needed |
| Pseudo-labeling | Model creates extra labels | Later |
| Ensemble | Combine multiple models | Not allowed |

---

# What we should copy first

Not everything.

Our order should be:

1. correct data pipeline
2. direct 16-band model
3. strong validation
4. improve box accuracy
5. test legal same-model TTA
6. only then try more advanced techniques

---

## Sources

- PBVS 2022:
  https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Rangnekar_Semi-Supervised_Hyperspectral_Object_Detection_Challenge_Results_-_PBVS_2022_CVPRW_2022_paper.html

- Global Wheat:
  https://www.kaggle.com/competitions/global-wheat-detection/writeups/overfeat-2nd-place-solution-with-code-mit-complian

- Great Barrier Reef:
  https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/writeups/qns-trust-cv-1st-place-solution

- Airbus:
  https://www.kaggle.com/competitions/airbus-ship-detection/writeups/attention-heads-few-lessons-learned-4th-place

- Current RF-DETR experiment:
  https://er-flowscan.er-systems.org/optiscan-hsi/learn-architecture
