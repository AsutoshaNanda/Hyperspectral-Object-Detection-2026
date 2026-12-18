# Rolling top-10 execution gate

**Frozen:** 2026-09-20  
**Purpose:** Complete the highest-evidence experiments before choosing any later batch. This document controls execution order, not final ranking. No public leaderboard score selects a candidate.

## Verified evidence used

- V1 fold manifests cover all 2,697 development images once across three validation folds. The legacy 300-image holdout is previously inspected.
- Plan-C square padding improved legacy RT-DETR AP50-95 by 0.03540 over native stretching and improved AP-small, AP-medium, and AP-large.
- The full 50-epoch square-pad fold-0 control measured 0.68923 AP50-95, 0.83196 AP75, and a 0.11517 localization gap in 5.559 GPU-hours.
- Same-checkpoint T1 improved AP50-95 by 0.00250 and T2 by 0.00075, below the 0.005 promotion gate. T3 lost 0.00054. They require independent confirmation before promotion and consume no training slot in this batch.
- P3 sliced inference lost 0.11154 AP50-95 and T4 full-plus-sliced lost 0.07007 under the tested fixed policy. That path is removed from this batch.
- SAM1 produced mean AUC 0.70846 for Apple/Apple Plastic and 0.71886 for Egg/Egg Plastic. This supports later controlled auxiliary testing but does not outrank the localization and input experiments below.
- The official D-FINE implementation directly targets localization through FDR and GO-LSD. Its smoke test must pass before training evidence can exist.

## Required matched controls

The remaining full-budget square-pad controls for folds 1 and 2 run first. A separate 10-epoch fold-0 control is required for every 10-epoch candidate screen. Controls do not count as candidate experiments.

## Candidate batch

| ID | Controlled change | Evidence reason | Initial stage |
|---|---|---|---|
| L1b | 10-epoch low-LR localization tail | Fixed-fold localization gap is 0.11517 | Fixed fold 0 from the hash-matched full checkpoint |
| L1c | 12-epoch low-LR localization tail | Same hypothesis, required duration ablation | Fixed fold 0 |
| L1d | 15-epoch low-LR localization tail | Same hypothesis, required duration ablation | Fixed fold 0 |
| S1b | RGB-mean 16-band stem with 3/16 correction | Current winning control uses a random stem | Matched 10-epoch fold-0 screen |
| N1 | Train-only per-band z-score | Direct spectral-input alternative; no project result exists | Matched 10-epoch fold-0 screen |
| H1b | One conservative spectral-augmentation copy | Existing implementation, no verified experiment | Matched 10-epoch fold-0 screen |
| M1d | Transformer multi-scale training at 0.10 | Small objects dominate and localization remains limiting | Matched 10-epoch fold-0 screen |
| P1 | Higher input resolution, 1024 | 709 of 1,017 legacy validation objects are small | Matched 10-epoch fold-0 screen |
| DF1 | Official D-FINE-S 16-band detector | External mechanism matches the measured localization failure | 16-band smoke, then matched 10-epoch screen only if smoke passes |
| E1a | Official RT-DETRv2 16-band detector | Closest official successor to the current strongest family | 16-band smoke, then matched 10-epoch screen only if smoke passes |

## Promotion

Screens use the same fold, seed, geometry, augmentation, batch, and 10-epoch budget as the short control. A screen cannot become a finalist. The best eligible candidates receive full-budget three-fold verification.

Promotion retains the roadmap gates:

- mean AP50-95 gain of at least 0.005, or AP75 gain of at least 0.005 without AP50-95 loss;
- worst present-class AP regression no worse than 0.03;
- no catastrophic fold failure;
- architecture gain at least 0.01, unless hard-class or localization evidence improves materially without overall AP loss.

## Next batch

No rank 11-20 experiment is bound until this batch has real results. N2, N3, SP1-SP3, class-targeted augmentation, A1/PL training, Cascade R-CNN, and the remaining E1 candidates stay eligible. Failed or negative paths are not replaced with cosmetic variants.
