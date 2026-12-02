# Final summary: Hyperspectral Object Detection Challenge 2026 (Track 1)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the files in this repo. A line that uses a different source says so.

## 1. Summary

- **Task:** Find objects in hyperspectral photos and name each object. There are 18 object types, for example apple, toy car, and egg.
- **Hyperspectral photo:** A normal photo has 3 colour layers (red, green, blue). These photos have 16 layers, one for each narrow band of light from 460 to 600 nm.
- **Team:** I worked alone, as team "Asutosha".
- **Final result:** Rank 45 of 309 teams, final score 0.611. The 1st team scored 0.686.
- **Main lesson:** I picked models with a small 300-photo practice test. That test did not agree with the real test.

## 2. Final algorithm and model

- **Model:** RT-DETR-L (Real-Time Detection Transformer, large size). It is an object detector. It looks at the whole photo and gives a list of boxes.
- **Change for 16 layers:** The first layer of the model takes 16 bands instead of 3. That layer started with random values. The rest of the model started from public weights that were trained on the COCO photo set.
- **Best scored file (Phase 1):** "Plan D". It uses the Plan B v2 model (RT-DETR-L, 640 px, photo stretched to a square, 50 rounds of training). It keeps boxes down to confidence 0.001 and up to 300 boxes for each photo.
- **Phase 2 files:** I sent 5 files. The organizers used the best one but did not say which one it was. The 5 files include Plan C (RT-DETR-L with the photo padded to a square) with flip test-time augmentation.
- **Test-time augmentation (TTA):** The model predicts on the photo and on a flipped copy. Then the 2 predictions are joined.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | 1 photo as a 16-layer image cube. The raw PNG stores the 16 bands in 4 x 4 pixel blocks. My code turns each block into 1 pixel with 16 values. |
| **Input preparation** | Each band is scaled with limits from the training photos only (0.5th to 99.5th percentile). The photo is resized to 640 px (or 1024 px in some runs). |
| **Output** | A list of boxes. Each box has a class (1 of 18), a confidence from 0 to 1, and the corners x1, y1, x2, y2. |
| **Score** | mAP from IoU 0.50 to 0.95. IoU is the overlap between my box and the true box (1.0 = perfect). The score is a grade from 0 to 1. It rewards tight boxes. |

## 4. Libraries and frameworks

- Python, PyTorch, Ultralytics 8.4.147 (RT-DETR and YOLO)
- D-FINE and RT-DETRv2 code (other detectors that I tested)
- MMDetection 3.3 and mmcv 2.1 (Cascade R-CNN test)
- NumPy, pandas, the Python XML reader (for the box labels), unittest (unit tests)
- Kaggle notebooks (T4 GPU), vast.ai rented GPUs (2 x RTX 3090), a MacBook M4 Pro for the last predictions

## 5. Training pipeline

1. Download 3,000 labelled training photos, 1,000 test photos, and later 1,000 "ranking" photos.
2. Remove 3 training photos with wrong labels. This leaves 2,997 photos.
3. Turn each PNG mosaic into a 16-band cube.
4. Learn the scale limits of each band from the training photos only.
5. Split the training photos into training, validation, and a 300-photo holdout.
6. Train RT-DETR-L for 50 rounds (about 6.6 hours on a Kaggle T4 GPU).
7. Score the holdout. The code makes a submission file only if the holdout score is 0.50 or more.
8. Predict on the test photos (and in Phase 2 also on the ranking photos). Keep low-confidence boxes.
9. Write the CSV file and send it to Kaggle.

## 6. What I tried

I tried 90 experiments. The full list is in [docs/4-every-experiment-tried.md](docs/4-every-experiment-tried.md).

| What I tried | Result (all 1,000 test photos) | What it taught me |
|---|---|---|
| YOLO26m, 1024 px (Plan A) | 0.581 | A fast detector, but it scored lower than RT-DETR on the real test. |
| RT-DETR-L, photo stretched to square (Plan B v2) | 0.603 | My best trained model on the real test. |
| Same model, keep boxes down to 0.001 confidence (Plan D) | 0.605 | More low-confidence boxes give a small free gain. |
| RT-DETR-L, photo padded to square (Plan C) | 0.599 (0.608 with flip TTA) | It won on my holdout (+0.035) but not on the real test. |
| "Combo": Plan C + better first layer + 1 extra light-changed copy + 1024 px | 0.588 | The best holdout score (0.672) but only 3rd on the real test. |
| Self-training: also train on the model's confident test predictions | 0.579 | It did not help my model. |
| D-FINE-S and D-FINE-M (other detectors) | Holdout 0.670 and 0.672 | Same as RT-DETR. Not sent. |
| Cascade R-CNN (MMDetection) | Holdout 0.652 | Lower than RT-DETR. Not sent. |
| Combo retrained on all 2,997 labelled photos | 0.596 | More training data helped Combo a little. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| My 300-photo holdout gave about 0.67 for most models. The real test gave 0.58 to 0.61, in a different order. | Not fixed in time. Next time, use more folds or a bigger test, and trust the bigger test. |
| A short fine-tune run dropped the score from 0.689 to 0.031. A default warm-up setting used a learning rate 1,000 times too high. | Set the warm-up settings to 0. The score then went from 0.689 to 0.698. |
| The Ultralytics TTA switch did nothing for RT-DETR. | I wrote my own flip TTA ([code/vastai_phase2/mac_predict_tta.py](code/vastai_phase2/mac_predict_tta.py)). |
| Kaggle GPU time ran out on 21 Sep. | I moved to rented vast.ai GPUs (about $29 in total). |
| Kaggle blocked downloads to Colab and vast.ai servers. | I downloaded on my Mac and used a signed link or 8 parallel uploads. |
| I deleted a GPU machine before I copied the trained models. | I retrained them (about $4). Now I copy models and logs before I stop a machine. |
| A 1-epoch test model was sent by mistake (score 0.242). | The code now refuses to write a submission from a smoke test. |
| MMDetection accepts only 1 or 3 colour layers. | I scaled the 16 bands while the photo loads. |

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

Only 68 of the 309 teams sent files in both phases and received a rank.

## 10. Lessons learned

- Do not trust a small practice test. When it disagrees with a bigger test, trust the bigger test.
- Try 1 big, modern model at a large photo size early. The top teams used bigger models and bigger photos (a guess from their file names).
- Box tightness was my weak point (mAP50 about 0.95, mAP75 about 0.76 to 0.84).
- Copy trained models and logs to my computer before I stop a cloud machine.
- Read the default settings of a library before a fine-tune.
