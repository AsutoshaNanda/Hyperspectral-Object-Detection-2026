# Final summary: Hyperspectral Object Detection Challenge 2026 (Track 1)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the files in this repo. A line that uses a different source says so.

## 1. Summary

- **The task:** A special camera took photos of everyday objects. A program must find each object, draw a box around it, and name it.
- **18 object types:** For example apple, banana, egg, toy car, and people. Some types are look-alike pairs: a real apple and a plastic apple, or a real egg, a plastic egg, and a wooden egg.
- **Why the photos are special:** A normal photo has 3 colour layers (red, green, blue). These photos have 16 layers. Each layer records 1 narrow band of light, from 460 to 600 nm. The extra layers can show the material of an object, not only its colour.
- **What I did:** I took a ready-made object detector (RT-DETR-L) and changed it to read 16 layers instead of 3. Then I tested 90 ideas to make it better.
- **Result:** Rank 45 of 309 teams on Kaggle. My final score was 0.611. The 1st team scored 0.686. I worked alone.
- **Main lesson:** I compared ideas on a small practice test of 300 photos. That test did not agree with the real test of 1,000 photos. The idea that won my practice test lost on the real test.

## Words used in this file

| Word | Meaning |
|---|---|
| **Object detector** | A program that finds objects in a photo. For each object, it gives a box, a name, and a confidence. |
| **Model** | The detector after it learns from examples. |
| **Training** | The model looks at labelled photos many times and slowly improves. 1 full pass over all training photos is 1 **round** (an "epoch"). |
| **Confidence** | A number from 0 to 1. It shows how sure the model is about 1 box. |
| **Score (mAP50-95)** | The grade of the competition, from 0 to 1. Higher is better. A box gets credit only if the name is correct and the box is tight around the object. |
| **Practice test** | 300 labelled photos that I kept out of training. I used them to compare ideas myself, because I know their true answers. (Also called the "holdout".) |
| **Real test** | The 1,000 test photos of the competition. Only Kaggle knows the true answers. Kaggle gives the score. |
| **Short test** | A quick 10-round training run that checks 1 change. Its score is compared with the same 10-round run with no change, which scored 0.620. (Also called a "screen".) |
| **Pretrained** | A model that already learned from a big public set of everyday colour photos (COCO). It starts with general knowledge of shapes and edges. |
| **First layer** | The part of the model that reads the photo first. It must accept 16 layers instead of 3. |
| **px** | Pixels. "640 px" means that the photo is resized to 640 x 640 pixels before the model reads it. |
| **Plan A, B, C, D** | My own names for my first 4 recipes. They are not standard names. |

## 2. Final algorithm and model

**The detector: RT-DETR-L**

- RT-DETR means "Real-Time Detection Transformer". "L" means the large size.
- A transformer is a type of model. It looks at the whole photo at once and compares every part of the photo with every other part.
- I used the Ultralytics version of RT-DETR-L.

**My change for 16 layers**

- The normal first layer reads 3 colour layers. I replaced it with a first layer that reads 16 layers.
- The new first layer started with random values.
- All other parts of the model started pretrained on COCO.

**How the photo goes into the model**

The model needs a square photo, but the photos are not square. There are 2 ways to make a square:

- **Stretch:** Pull the photo into a square. Objects become a little wider or taller than they really are. (Plan B v2 used this.)
- **Pad:** Add empty borders until the photo is square. Objects keep their true shape. (Plan C used this.)

**The files that gave my final score**

The competition had 2 phases. The final score is the average of the 2 phases.

| Phase | What the organizers scored | My file | Score |
|---|---|---|---|
| Phase 1 | My best file on the 1,000 test photos, until 25 Sep | **Plan D**: the Plan B v2 model (stretch, 640 px, 50 rounds), with extra low-confidence boxes kept | 0.60486 |
| Phase 2 | 1,000 new "ranking" photos, released on 25 Sep | The best of my 5 Phase 2 files. The organizers did not say which file it was. | 0.61683 |
| **Final** | 0.5 x Phase 1 + 0.5 x Phase 2 | | **0.61085** |

On the real test, my best Phase 2 file was Plan C with flip TTA (0.608). Flip TTA means that the model also looks at a mirror copy of each photo, and the 2 answers are joined. This file probably also gave my Phase 2 score, but that is a guess.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | 1 photo with 16 light layers. The raw PNG file stores the 16 layers as small 4 x 4 pixel blocks. My code turns each block into 1 pixel with 16 values. |
| **Input preparation** | My code scales each layer to the same range. The limits come from the training photos only (the 0.5th and the 99.5th percentile). Then the photo becomes a square of 640 px (1024 px in some runs). |
| **Output** | A list of boxes. Each box has a name (1 of 18), a confidence, and 4 corner numbers x1, y1, x2, y2. |
| **How the score works** | The score checks the overlap between my box and the true box. It checks 10 levels of strictness, from "half overlap" (IoU 0.50) to "almost perfect" (IoU 0.95), and takes the average. So a box that is only roughly right gets little credit. |

## 4. Libraries and frameworks

| Tool | What I used it for |
|---|---|
| Python, PyTorch | The main language and the deep-learning library |
| Ultralytics 8.4.147 | RT-DETR and YOLO detectors, training, and scoring |
| D-FINE and RT-DETRv2 code | 2 other detectors that I tested |
| MMDetection 3.3 and mmcv 2.1 | The Cascade R-CNN detector test |
| NumPy, pandas | Data handling |
| Python XML reader | Read the box labels |
| unittest | Tests for my own code |
| Kaggle notebooks (T4 GPU) | Free training, 30 hours each week |
| vast.ai (2 x RTX 3090) | Rented GPUs after the free Kaggle time ran out |
| MacBook M4 Pro | The last predictions |

## 5. Training pipeline

1. Download 3,000 labelled training photos and 1,000 test photos. Later, download 1,000 "ranking" photos for Phase 2.
2. Remove 3 training photos with wrong labels. This leaves 2,997 photos.
3. Turn each PNG file into a 16-layer photo.
4. Learn the scale limits of each layer from the training photos only.
5. Keep 300 labelled photos aside as the practice test. Use the other photos for training and for progress checks during training.
6. Train RT-DETR-L for 50 rounds. This takes about 6.6 hours on a Kaggle T4 GPU.
7. Score the practice test. The code makes a submission file only if the practice score is 0.50 or more. This rule stops a broken model.
8. Predict boxes on the test photos (and in Phase 2, also on the ranking photos). Keep boxes down to confidence 0.001.
9. Write the CSV file and send it to Kaggle.

## 6. What I tried

I tried 90 experiments in total. The full list is in [docs/4-every-experiment-tried.md](docs/4-every-experiment-tried.md). This section explains the important ones.

### 6.1 Main models

Each model below trained fully (50 to 80 rounds). "Practice" is the score on my 300-photo practice test. "Real" is the score on all 1,000 real test photos.

**Plan A: YOLO26m at 1024 px**
- **What it is:** YOLO is a popular family of fast object detectors. YOLO26m is a recent version, in medium size. I changed its first layer to read 16 layers. It trained for 80 rounds.
- **Why:** A fast and strong first model.
- **Score:** Practice 0.655. Real 0.581.
- **What I learned:** It did well on the practice test but had the lowest real score of my main models.

**Plan B v2: RT-DETR-L, photo stretched to a square, 640 px**
- **What it is:** RT-DETR-L, with each photo stretched to a square. "v2" is my 2nd try. The 1st try trained for only 1 round by mistake.
- **Why:** Compare a 2nd detector type with YOLO.
- **Score:** Practice 0.637. Real 0.603.
- **What I learned:** It had the lowest practice score of my main models, but the best real score of all my trained models.

**Plan D: the Plan B v2 model, with more low-confidence boxes**
- **What it is:** No new training. A detector usually removes boxes with low confidence. Plan D keeps every box down to confidence 0.001, with up to 300 boxes for each photo.
- **Why:** The score does not lose points for extra low-confidence boxes. It can gain points when 1 of those boxes is correct.
- **Score:** Real 0.60486. This file became my official Phase 1 score.
- **What I learned:** A small gain at no cost.

**Plan C: RT-DETR-L, photo padded to a square, 640 px**
- **What it is:** The same detector, but with empty borders added. Objects keep their true shape.
- **Why:** Stretched objects can confuse the detector.
- **Score:** Practice 0.670. Real 0.599. With more low-confidence boxes: 0.604. With flip TTA: 0.608.
- **What I learned:** It beat Plan B v2 on the practice test (0.670 vs 0.637) but lost on the real test (0.599 vs 0.603). This was the first time that my 2 tests disagreed.

**Combo: Plan C + 3 changes that each won a short test**
- **What it is:** Plan C with 3 changes together:
  1. **Better first layer:** The 16-layer first layer starts from the average of the pretrained colour values, not from random values.
  2. **Changed-light copy:** Each training photo gets 1 extra copy with slightly changed light. The brightness changes by up to 5%, the balance between the first and the last light layers changes by up to 3%, and a small random noise is added. The model then depends less on exact light values.
  3. **Bigger photo, 1024 px instead of 640 px:** Small objects get more pixels. 709 of 1,017 objects in my check photos were small.
- **Why:** Each change beat the no-change run in a short test (see 6.2).
- **Score:** Practice **0.672** (my best). Real 0.588.
- **What I learned:** The best practice score, but a lower real score than the simple Plan B v2 (0.603). Wins in short tests did not carry over to the real test.

**Combo trained again on all 2,997 photos**
- **What it is:** The first Combo trained on 1,796 photos. I lost that model when I deleted a rented GPU machine too early. So I trained the Combo recipe again on all 2,997 labelled photos.
- **Score:** Real 0.596. A practice score is not possible, because the 300 practice photos were now part of the training.
- **What I learned:** More training photos helped Combo a little (0.588 to 0.596). It still did not beat Plan B v2.

**Self-training: the model teaches a new model**
- **What it is:** 3 steps.
  1. Combo predicts boxes on the 1,000 test photos. These photos have no labels.
  2. Boxes with confidence 0.5 or more become extra labels ("pseudo-labels"). 971 photos got boxes, about 3.6 boxes for each photo.
  3. A new RT-DETR-L trains on the real labels plus these extra labels.
- **Why:** More training examples. The rules allowed this from 22 Sep.
- **Score:** Practice 0.668. Real 0.579. 2 later versions scored 0.575 and 0.582 on the real test.
- **What I learned:** It did not help. A possible reason (a guess): the extra labels contain the same mistakes as the model that made them.

**D-FINE-S and D-FINE-M**
- **What it is:** D-FINE is a newer detector from the same family as RT-DETR. Its makers designed it for tighter boxes. S is the small size and M is the medium size.
- **Why:** Loose boxes were my main weak point.
- **Score:** Practice 0.670 (S) and 0.672 (M). I did not send them to Kaggle.
- **What I learned:** No gain over RT-DETR-L, so I kept RT-DETR-L.

**RT-DETRv2**
- **What it is:** The next version of RT-DETR.
- **Score:** Unknown. Its own scoring tool gave 0.776, but that number cannot be compared with my practice test. I did not score it on the practice test.

**Cascade R-CNN**
- **What it is:** An older type of detector. It first marks areas that can contain an object. Then it makes each box more exact in 3 steps. It comes from the MMDetection library.
- **Why:** The winner of a similar past competition (PBVS 2022) used it.
- **Score:** Practice 0.652. I did not send it to Kaggle.
- **What I learned:** Lower than RT-DETR-L. It also took many tries to install and run.

### 6.2 Small changes in short tests

Each short test trained Plan C for 10 rounds. The run with no change scored **0.620**. A change passed if it gained 0.005 or more.

| Change | What it means | Score | Result |
|---|---|---|---|
| Changed-light copy | 1 extra copy of each photo with slightly changed light | **0.654** | Pass, best. Used in Combo. |
| Better first layer | Start the 16-layer first layer from the average of the colour values | 0.642 | Pass. Used in Combo. |
| Bigger photo (1024 px) | More pixels for small objects | 0.634 | Pass. Used in Combo. |
| Size changes during training | The photo size changes at random by a small amount in each round | 0.627 | Small pass. Not used. |
| Light-curve smoothing (Savitzky-Golay) | Smooth the 16 values of each pixel to remove noise | 0.626 | Small pass. At 50 rounds: practice 0.660, lower than Combo. |
| Other scaling methods (z-score, robust min-max, SNV, area) | Other ways to bring the 16 layers to the same range | 0.594 to 0.622 | No gain or worse |
| Noise removal (MNF) | Remove noise across the 16 layers | 0.620 | No gain |
| Scatter correction (MSC) | Remove the effect of light scatter | 0.559 | Worse |
| Keep the photo shape (no square) | Neither stretch nor pad | 0.605 | Worse |

### 6.3 Other tests

| Test | What it means | Result |
|---|---|---|
| Flip TTA | The model also looks at a mirror copy of each photo, and the 2 answers are joined | +0.0025 in my own check. Real test: +0.004 for Plan C. I wrote my own version, because the built-in switch did nothing for RT-DETR. |
| Size TTA | The model also looks at the photo at other sizes | +0.0008 in my own check. Too small. |
| Cut the photo into pieces | The model looks at overlapping pieces of the photo, then the answers are joined | -0.112 and -0.070 in my own check. Much worse. |
| Box-tightening extra training | 10 to 15 extra rounds with very small learning steps | After a bug fix: 0.689 to 0.700 on 1 model. No gain on Combo. |
| Real vs plastic, light values only | Can the 16 light values alone tell a real apple from a plastic apple? | 0.708 (apple) and 0.719 (egg) on a 0.5 to 1.0 scale, where 0.5 is a guess and 1.0 is perfect. The light values help only a little. |

### 6.4 Practice test vs real test

This table shows the main problem of the project. The 2 tests put the models in a different order.

| Model | Practice (300 photos) | Real (1,000 photos) |
|---|---|---|
| Plan B v2 (stretch) | 0.637 (5th) | **0.603 (1st)** |
| Plan C (pad) | 0.670 (2nd) | 0.599 (2nd) |
| Combo | **0.672 (1st)** | 0.588 (3rd) |
| Plan A (YOLO26m) | 0.655 (4th) | 0.581 (4th) |
| Self-training | 0.668 (3rd) | 0.579 (5th) |

Plan D (0.605) is not in the table, because it uses the Plan B v2 model with no new training.

A possible reason (a guess): 300 photos are too few. With so few photos, a difference of 0.01 can come from luck. I planned to check every idea on 3 different data splits, but I ran out of time and GPU budget.

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| My 300-photo practice test gave about 0.67 for most models. The real test gave 0.58 to 0.61, in a different order. | Not fixed in time. Next time, use more data splits or a bigger test, and trust the bigger test. |
| A short extra training run dropped the score from 0.689 to 0.031. Cause: a default "warm-up" setting made the learning steps about 1,000 times too big at the start. | Turn off the warm-up settings. The score then went from 0.689 to 0.698. |
| The Ultralytics TTA switch did nothing for RT-DETR. | I wrote my own flip TTA ([code/vastai_phase2/mac_predict_tta.py](code/vastai_phase2/mac_predict_tta.py)). |
| The free Kaggle GPU time ran out on 21 Sep. | I moved to rented vast.ai GPUs (about $29 in total). |
| Kaggle blocked data downloads to Google Colab and vast.ai servers. Uploads from my Mac were very slow. | I downloaded the data on my Mac. Then I used a signed download link or 8 uploads at the same time. |
| I deleted a rented GPU machine before I copied the trained models. | I trained them again (about $4). Now I copy models and logs before I stop a machine. |
| A model trained for only 1 round was sent by mistake (score 0.242). | The code now refuses to make a submission from a quick check run. |
| MMDetection accepts only 1 or 3 colour layers. | My code scales the 16 layers when it loads the photo. |

## 8. My own contribution

This was a solo entry. I wrote all the code, ran all the experiments, and made every submission. All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Final rank | **45 / 309 teams** | My Kaggle profile after the final ranking (screenshot, not in this repo) |
| Provisional rank | 46 / 309 teams | Organizers' table, [discussion 743830](https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/743830) |
| Final score (0.5 x Phase 1 + 0.5 x Phase 2) | 0.61085 | Same table |
| Phase 1 score | 0.60486 (104th of 300 in Phase 1) | Same table |
| Phase 2 score | 0.61683 | Same table |
| 1st place / 10th place final score | 0.68624 / 0.67721 | Same table |
| Experiments tried | 90 | [docs/4-every-experiment-tried.md](docs/4-every-experiment-tried.md) |
| Cloud GPU cost | About $29 | [docs/6-compute-kaggle-vastai.md](docs/6-compute-kaggle-vastai.md) |

**How to read the rank:** 309 teams entered. In the provisional table, only 68 teams sent files in both phases, and only those teams got a rank. So my rank of 45 is among the teams that finished both phases.

## 10. Lessons learned

- Do not trust a small practice test. When it disagrees with a bigger test, trust the bigger test.
- Check an idea on more than 1 data split before you believe a small gain.
- Try 1 big, modern model at a large photo size early. The top teams used bigger models and bigger photos (a guess from their file names).
- My model found most objects, but its boxes were not tight enough. At "half overlap" it scored about 0.95. At "3/4 overlap" it scored only about 0.76 to 0.84.
- Copy trained models and logs to my computer before I stop a cloud machine.
- Read the default settings of a library before an extra training run.
