# Final summary: Hyperspectral Object Detection Challenge 2026 (Track 1)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the files in this repo. A line that uses a different source says so.

## 1. Summary

- **Task:** A special camera took photos of everyday objects. A program must find each object, draw a box around it, and name it. There are 18 object types, for example apple, egg, and toy car. Some are look-alike pairs, such as a real apple and a plastic apple.
- **Why the photos are special:** A normal photo has 3 colour layers (red, green, blue). These photos have 16 layers, 1 for each narrow band of light (460 to 600 nm). The extra layers can show the material of an object.
- **What I did:** I changed a ready-made object detector (RT-DETR-L) to read 16 layers. Then I tested 90 ideas. I worked alone.
- **Result:** Rank 45 of 309 teams. Final score 0.611. The 1st team scored 0.686.
- **Main lesson:** I compared ideas on a 300-photo practice test. The real 1,000-photo test disagreed with it.

## Words used in this file

| Word | Meaning |
|---|---|
| **Object detector** | A program that finds objects in a photo. For each object, it gives a box, a name, and a confidence. |
| **Training round** | 1 full pass of the model over all training photos (an "epoch"). |
| **Confidence** | A number from 0 to 1 that shows how sure the model is about 1 box. |
| **Score** | The competition grade (mAP50-95), from 0 to 1. A box gets credit only if the name is correct and the box is tight. |
| **Practice test** | 300 labelled photos that I kept out of training to compare ideas myself (the "holdout"). |
| **Real test** | The 1,000 competition test photos. Only Kaggle knows the answers and gives the score. |
| **Short test** | A quick 10-round run that checks 1 change. The same run with no change scored 0.620. |
| **Pretrained** | The model already learned shapes and edges from a big public set of colour photos (COCO). |
| **Overfitting** | The model learns the training photos by heart and does worse on new photos. |
| **Plan A, B, C, D** | My own names for my first 4 recipes. |

## 2. Final algorithm and model

- **Detector:** RT-DETR-L (Real-Time Detection Transformer, large size, Ultralytics version). A transformer looks at the whole photo at once and compares all its parts.
- **16-layer change:** I replaced the first layer (the part that reads the photo) with one that reads 16 layers. It started with random values. The rest of the model started pretrained.
- **Square photo:** The model needs a square photo. **Stretch** pulls the photo into a square, so objects change shape a little (Plan B v2). **Pad** adds empty borders, so objects keep their shape (Plan C).

The final score is the average of 2 phases:

| Phase | Photos scored | My file | Score |
|---|---|---|---|
| Phase 1 | 1,000 test photos | **Plan D**: the Plan B v2 model (stretch, 640 px, 50 rounds) that keeps extra low-confidence boxes | 0.60486 |
| Phase 2 | 1,000 new "ranking" photos, released on 25 Sep | The best of my 5 files. The organizers did not say which one. | 0.61683 |
| **Final** | 0.5 x Phase 1 + 0.5 x Phase 2 | | **0.61085** |

My best Phase 2 file on the real test was Plan C with flip TTA (0.608). Flip TTA means that the model also reads a mirror copy of each photo and joins the 2 answers. This file probably gave my Phase 2 score, but that is a guess.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | 1 photo with 16 light layers. The raw PNG stores them as 4 x 4 pixel blocks, and my code turns each block into 1 pixel with 16 values. Each layer is scaled with limits from the training photos only. The photo becomes a 640 x 640 px square (1024 px in some runs). |
| **Output** | A list of boxes. Each box has a name (1 of 18), a confidence, and 4 corner numbers. |

**1 example (made-up numbers).** The output row `17, 1042, 0, 0.93, 120, 85, 210, 170` has the columns `id, image_id, class_id, confidence, x1, y1, x2, y2`. It means: in photo 1042, an apple (class 0), 93% sure, in the box from corner (120, 85) to corner (210, 170). My code checks every row before it writes the file.

## 4. Libraries and frameworks

- Python, PyTorch, Ultralytics 8.4.147 (RT-DETR, YOLO, training, and scoring)
- D-FINE, RT-DETRv2, and MMDetection 3.3 (other detectors that I tested)
- NumPy, pandas, pytest (unit tests)
- GPUs: Kaggle T4 (free, 30 hours each week), vast.ai 2 x RTX 3090 (rented), MacBook M4 Pro (last predictions)

## 5. Training pipeline

1. Download 3,000 labelled training photos, 1,000 test photos, and later 1,000 ranking photos.
2. Remove 3 photos with wrong labels. This leaves 2,997.
3. Turn each PNG into a 16-layer photo and scale each layer.
4. Keep 300 photos aside as the practice test. Train on the rest.
5. Train RT-DETR-L for 50 rounds (about 6.6 hours on a Kaggle T4 GPU).
6. Score the practice test. The code makes a submission only if the score is 0.50 or more, so a broken model cannot go out.
7. Predict boxes, keep boxes down to confidence 0.001, and send the CSV file to Kaggle.

## 6. How I checked the model

**Data split**

- **Practice test:** 300 photos, never used in training.
- **Other 2,697 photos:** 3 parts of about the same size ("folds"), made with a fixed seed (42). Every object type is in every fold. Fold 0 (1,796 training photos, the rest for checks during training) was used for the short tests and for Combo.
- **Weak point:** The files do not say which photos come from the same scene. So the split is by photo, not by scene. Similar photos can be on both sides, and this can make practice scores too high (a guess, not tested).

**How I stopped overfitting**

- **Early stop:** Training stops if the check score does not improve for 25 rounds.
- **Photo changes during training (augmentation):** a mirror flip (50% of the time), a small turn (up to 5 degrees), a small shift (up to 8%), a size change (up to 35%), and "mosaic" (4 photos joined into 1) for 50% of the photos. Mosaic stops in the last 15 rounds.
- **No colour changes:** I turned off the normal colour changes, because they would change the light values that tell the materials apart.
- **Changed-light copy** (in Combo): see section 7.

**Error analysis (where the model fails)**

- **Loose boxes:** At "half overlap" the score was about 0.95. At "3/4 overlap" it was only 0.76 to 0.84. So the model found the objects, but its boxes were not tight.
- **Weak object types** (Plan A, practice test): car 0.345, stone block 0.377, e-bike 0.404, people 0.414.
- **Object size** (fold 0): RT-DETR-L scored 0.669 on small, 0.739 on medium, and 0.728 on large objects. YOLO scored only 0.536 on large objects.
- **Real vs plastic:** The 16 light values alone separate a real apple from a plastic apple only a little (about 0.71, where 0.5 is a guess and 1.0 is perfect).

## 7. What I tried

I tried 90 experiments. The full list is in [docs/4-every-experiment-tried.md](docs/4-every-experiment-tried.md).

"Practice" is my 300-photo test. "Real" is all 1,000 test photos.

| Model | What it is | Practice | Real | What I learned |
|---|---|---|---|---|
| Plan A: YOLO26m | YOLO is a popular family of fast detectors. YOLO26m is a recent medium-size version, at 1024 px. | 0.655 | 0.581 | Weaker than RT-DETR-L on the real test. |
| Plan B v2 | RT-DETR-L, photo stretched to a square, 640 px. | 0.637 | **0.603** | Worst in practice, but my best trained model on the real test. |
| Plan D | The Plan B v2 model with no new training. It keeps all boxes down to confidence 0.001. | - | **0.605** | A small free gain. The score does not punish extra low-confidence boxes. |
| Plan C | RT-DETR-L, photo padded to a square, 640 px. | 0.670 | 0.599 | Beat Plan B v2 in practice, lost on the real test. |
| Combo | Plan C + 3 changes (see below), 1024 px. | **0.672** | 0.588 | Best in practice, but below Plan B v2 and Plan C on the real test. |
| Combo, all photos | Combo trained again on all 2,997 photos. I lost the first model when I deleted a rented machine. | - | 0.596 | More photos helped a little. |
| Self-training | Combo labels the test photos itself (boxes with confidence 0.5 or more). A new model trains on real + these labels. | 0.668 | 0.579 | No help. A guess: the new labels repeat the old mistakes. |
| D-FINE-S / M | A newer detector from the same family, made for tighter boxes. | 0.670 / 0.672 | - | No gain over RT-DETR-L. |
| Cascade R-CNN | An older detector that makes each box more exact in 3 steps. | 0.652 | - | Lower, and hard to install. |

**Combo's 3 changes.** Each 1 beat the no-change run (0.620) in a short test:

1. **Changed-light copy (0.654):** Each training photo gets 1 extra copy with slightly changed light (brightness up to 5%, balance between the first and the last layers up to 3%, and a small noise). The model then depends less on exact light values.
2. **Better first layer (0.642):** The 16-layer first layer starts from the average of the pretrained colour values, not from random values.
3. **Bigger photo (0.634):** 1024 px instead of 640 px, so small objects get more pixels. 709 of 1,017 objects in my check photos were small.

**The key point:** Look at the 5 models with both scores. The practice test put Combo 1st and Plan B v2 last. The real test put Plan B v2 1st and Combo 3rd. A guess: 300 photos are too few, so a difference of 0.01 can come from luck. I planned to check each idea on all 3 folds, but I ran out of time and GPU budget.

**Other tests**

- **9 more short tests** (light smoothing, 4 other scaling methods, noise removal, scatter correction, size changes during training, keep the photo shape): 0.559 to 0.627. Small or no gain, so I did not use them.
- **Flip TTA:** +0.004 on the real test for Plan C. I wrote my own version, because the built-in switch did nothing for RT-DETR.
- **Cut the photo into pieces:** Much worse (-0.07 to -0.11).
- **Extra box-tightening rounds:** 0.689 to 0.700 on 1 model. No gain on Combo.

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The practice test and the real test put the models in a different order. | Not fixed in time. Next time, use all folds and trust the bigger test. |
| An extra training run dropped the score from 0.689 to 0.031. A default "warm-up" setting made the learning steps about 1,000 times too big. | Turn off the warm-up. The score went to 0.698. |
| The free Kaggle GPU time ran out on 21 Sep. Kaggle also blocked downloads to rented servers. | Rent vast.ai GPUs (about $29 in total). Download on my Mac, then send the data with a signed link or 8 uploads at the same time. |
| I deleted a rented machine before I copied the models. | Train again (about $4). Now I copy models and logs first. |
| A model trained for only 1 round was sent by mistake (score 0.242). | The code now refuses a submission from a quick check run. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Random seed | 42 for the training runs and for the fold split. |
| Exact repeat | Not guaranteed. The "deterministic" switch is on only for YOLO. For RT-DETR it is off, so 2 runs can give slightly different scores. |
| Library version | Ultralytics is fixed at 8.4.147 in every script. There is no single `requirements.txt` file. |
| Plans and results | [plan/](plan/) (planned experiments), [results/](results/) and [docs/](docs/) (measured scores). |
| Tests | 88 unit tests in 13 files (pytest). They check the fold split, the 16-layer preparation, the prediction code, and the submission writer. |
| Safety checks | No submission if the practice score is under 0.50 or the run was a quick check. Every output row is checked. |
| How to run | [code/README.md](code/README.md) lists each script. Change the paths to my own folders first. Data and model files are not in the repo. |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Final rank | **45 / 309 teams** | [Screenshot of my Kaggle profile](results/final_rank/kaggle_final_rank.jpeg) after the final ranking |
| Provisional rank | 46 / 309 teams | Organizers' table, [discussion 743830](https://www.kaggle.com/competitions/hyperspectral-object-detection-challenge-2026/discussion/743830) |
| Final score | 0.61085 | Same table |
| Phase 1 / Phase 2 score | 0.60486 (104th of 300 in Phase 1) / 0.61683 | Same table |
| 1st place / 10th place | 0.68624 / 0.67721 | Same table |
| Experiments / GPU cost | 90 / about $29 | [docs/4](docs/4-every-experiment-tried.md), [docs/6](docs/6-compute-kaggle-vastai.md) |

Only 68 of the 309 teams finished both phases and got a rank. My rank of 45 is among those 68.

## 11. Lessons learned

- Do not trust a small practice test. When 2 tests disagree, trust the bigger one.
- Check an idea on all folds before you believe a small gain. Split by scene when the data allows it.
- Try 1 big, modern model at a large photo size early. The top teams used bigger models and photos (a guess from their file names).
- Work on box tightness early. It was my biggest weak point.
- Copy models and logs to my computer before I stop a cloud machine.
