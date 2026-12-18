# Complete execution plan and model-switch handoff

Status: implementation resumed. The latest user instruction prioritizes the top 30 experiments, with ranks 31-60 eligible only if the first group finishes within 1-2 days. See `Experiments/TOP30_EXECUTION.md` for the active order. The full registry is retained as a backlog, not a mandate to exhaust every branch before the deadline. No competition submissions are authorized. Colab overflow using available resources is authorized; paid rental and additional credit purchases have no approved spending limit.

The authoritative requirements remain `Resources/Hyperspectral_5_Day_Experiment_Roadmap.md`. This supplement does not alter its settings, promotion thresholds, single-model rule, required experiment families, or combination formulas. `Experiments/registry.json` preserves all 42 source sections and their source hash. It contains 110 experiment records, including controls and family records, plus 117 staged execution obligations. These are not 227 distinct training jobs: some records are parent summaries or refer to the same experiment at another verification stage. Every concrete training comparison must be expanded into its required folds before dispatch.

## 1. Verified starting evidence

| Artifact | Validation mAP50-95 | Previously inspected holdout mAP50-95 | Public score |
|---|---:|---:|---:|
| Plan-B v2 | 0.6658722521 | 0.6370554682 | 0.60836 |
| Plan-C original confidence policy | 0.7014612380 | 0.6698126824 | 0.60691 |
| Plan-C confidence 0.001, max detections 300 | Not separately recomputed this session | Not separately recomputed this session | 0.61001 |
| Plan-D low-confidence inference | Not recomputed this session | Not recomputed this session | 0.61008 |

Local metrics come from saved evaluation artifacts. Public scores were read from the authenticated Kaggle submissions page and saved in `Experiments/results/source_snapshots/kaggle_submissions_2026-09-19.json`. The remote submitted bytes were not downloaded and matched to local hashes, so filename/description attribution must retain that limitation. Plan-C's checkpoint hash was matched to its saved evaluation hash. Both supplied CSV files passed local column, finite-value, class, confidence, box, and image-coordinate checks. This does not establish prediction quality or final submission eligibility.

Observation: square padding improved the legacy local split, while its public result did not exceed Plan-D. Decision: retain both geometry controls and reopen unconditional geometry promotion until matched CV resolves the disagreement. The 0.00007 public difference between low-confidence C and D does not justify declaring a meaningful winner.

Observation: saved Plan-C confusion matrices are entirely zero despite nonzero detections. Decision: treat those counts as unavailable and recompute from predictions and ground truth. Do not report zero false positives or false negatives.

## 2. Implementation order and five-day schedule

The five days are the requested execution window. They are not a guarantee that the available GPU quota can finish every job. Measure actual runtime and quota first; never reduce required coverage or full budgets silently.

| Phase | Work | Required exit evidence |
|---|---|---|
| Day 1 | Verify compute/data access; finish ledger and evaluator; audit grouping; freeze three folds; D1 on current YOLO, RT-DETR-B and supplemental RT-DETR-C; A1 candidate audit; N0-N4; start compatible inference controls | Hashed data/group/fold manifests, measured size AP, actual normalization results, candidate review package, immutable run records |
| Day 2 | SP0-SP4, H1a-d, S1 stems and applicable patch projections, G1a-c, L1a-d, M1a-d, SAM1 and conditional SAM2/SAM3, PL1 | Controlled per-fold comparisons, class/size/localization results, spectral-pair diagnostic, pseudo-label quality curve |
| Day 3 | CR1; DF1/DF2 then DF3; all E1a-j smoke and equal-budget screens with controls; P1-P5; PL2/PL3; SN2 once CR1 exists | All candidate outcomes including repaired failures, top-three E1 promotion evidence, full-budget three-fold E1 verification queue |
| Day 4 | All 35 A-G combinations in dependency order; top 15 second-fold verification; start top 10 full-budget CV | Real C0 results for all eligible combinations, C1 results, started C2 runs and checkpoint provenance |
| Day 5 | Finish full-budget CV; freeze finalists; top-three holdout once under resolved holdout policy; sort three result tables; select one model; final source/license declaration and test/ranking audit | All 33 source completion requirements supported by artifacts or permitted evidence-backed stop outcomes |

Runtime gate: use actual job timings, GPU availability, concurrent-job limits and remaining quota to make a capacity table before long dispatch. The historical Plan-B runtime is about 6.6 GPU-hours. Multiplying that historical runtime by the 30 required C2 fold runs gives about 198 GPU-hours, before other experiments. This is only a rough capacity warning, not a measured estimate for the new folds, architectures or devices. Preserve the requested runs and budgets; report a resource shortfall rather than pretending the five-day schedule fits.

## 3. Freeze configurations before comparison

1. Preserve original runner and evidence backups. Review the draft modules left by the interrupted turn before executing them.
2. Recover exact existing baseline settings from saved `run_config.json` and training `args.yaml`, including framework version, optimizer, augmentation, batch size, resolution, seed and initialization. Pin versions for matched comparisons; do not upgrade one arm independently. Check official APIs and compatibility when adding a new framework.
3. Make one hashed run configuration for every experiment/fold/stage. Resolve all registry `unresolved_settings` before that run. A prose label such as PRE* is never an executable configuration.
4. Use train-only statistics and the exact shared fold manifest. Fit new preprocessing separately per training fold. Never reuse preprocessing fitted on validation or holdout.
5. Expand each individual detector comparison into folds 0, 1 and 2. E1 and combination screening follow their explicitly shortened staged budgets. Record budgets before results are seen and train their controls at the same budget.
6. Reuse a measurement for overlapping requirements only when checkpoint, code, configuration, split, budget and output requirements are identical. Link both IDs to the same immutable artifact. This applies especially to SP4/H1d, T4/P3, A1b/PL2 and DF1/E1b. Any mismatch requires a separate run.
7. Final inference must use exactly one trained detector. Same-checkpoint flip, scale and crop predictions may be merged. Never fuse different checkpoints or CV models into a submission.

## 4. Decisions required before affected jobs

| Issue | Planned resolution |
|---|---|
| CLI returns 401 | User refreshes local Kaggle authentication without sharing secrets in chat. Browser is signed in and verified as an alternative. Do not create or replace credentials automatically. |
| No local competition images/XML and no available local CUDA/MPS | Run competition measurements on authenticated Kaggle resources, with exact source versions/hashes recorded. Local synthetic tests establish correctness only. |
| Real capture/session grouping | Inspect all official metadata and folder/file structure. Require documented provenance for actual groups. Do not infer groups from numeric adjacency or visual similarity. Use explicit `image_id_only` only after the metadata audit supports that limitation. |
| Holdout already inspected and used for decisions | Preserve its contamination label. Do not call it untouched or promote final models on that claim. Establish whether any eligible never-used labeled data exists. If none exists, report that the literal untouched-holdout requirement cannot be met with present data and obtain an explicit revised evaluation agreement before final selection. Merely reshuffling old training images does not erase prior exposure. |
| Short-budget length, new architecture full budgets and unspecified crop/scale settings | Freeze concrete configurations after hardware smoke tests and before comparative metrics. Record every choice and keep paired controls identical; retain source-fixed 50/80-epoch baselines and 10/12/15-epoch tails. No silent budget substitution. |
| Normalization numeric storage | Preserve signed z-score/SNV values through the model input path. Do not silently turn them back into N0 by uint8 clipping. Distinguish any unavoidable representation change in the comparison. N2 must have a declared robust-statistics definition distinct from N0. |
| MNF component removal and spectral smoothing | Fit training data only. Record noise estimation, reconstruction, component choice and conservative valid window/order. Select only on design validation, with no holdout fitting. |
| Missing-label review | Produce training-only visual/spectral candidates. Use CONFIRMED_OBJECT, UNCERTAIN and NOT_OBJECT. Manual confirmation is a real prerequisite, not a model's assumed label. Preserve official validation/holdout labels. |
| Pseudo-label teacher leakage | Train the teacher without the controlled hidden-label subset. Existing checkpoints that trained on those images cannot be used for an unbiased PL1 audit. Test/ranking pseudo-label expansion remains prohibited without exact organizer permission. |
| YOLO26 suppression behavior | Inspect the pinned checkpoint and inference path. If it is end-to-end rather than NMS-based, do not pretend to compare pre-NMS predictions that are unavailable. Run SN1 on the closest compatible YOLO path/architecture and log the compatibility decision as source section 38 requires. |
| Combination component fails promotion or is incompatible | Do not promote it to fill a named token. Keep the affected obligation visible as blocked pending a valid eligible component. If no component can satisfy it, record the conflict with the source requirements; do not fabricate a winner or mark the combination executed. |
| Undefined catastrophic-fold or material-gain thresholds | Retain all source numerical gates. Freeze any additional operational interpretation before comparison; report per-fold and per-class losses rather than hiding them in averages. |
| Multiple final-stage holdout requests | Reconcile E1 winner holdout and final top-three holdout in one frozen evaluation protocol. No repeated adaptive holdout selection. |

## 5. Required implementation packages after resume

- Execution: durable run queue, prerequisite checks, hashed configurations, resumable jobs, checkpoint integrity, append-only ledger, state transitions and explicit failure/retry evidence.
- Data: metadata/group audit, balanced fixed folds with group isolation, train-only transforms, unchanged official GT, original-coordinate mapping and annotation provenance.
- Evaluation: correct AP50-95/AP50/AP75, strict size ranges plus raw area histogram, class by size, precision/recall, explicit-threshold confusion/FP/FN, worst fold and worst class, material-pair report, runtime and GPU memory.
- Preprocessing: N0-N4, MNF fit/reconstruction, wavelength-only Savitzky-Golay, MSC, spectral augmentation and initialization variants.
- Architectures: current YOLO/RT-DETR adapters, full official D-FINE S/M, isolated FDR feasibility study, Cascade R-CNN and all ten E1 entries with weight/source/dataset/license declarations.
- Training changes: geometry, localization tails, multi-scale training, patches, high-resolution feature level, same-model SAM branch, reviewed-label training and teacher/student path.
- Inference: same-checkpoint flip/scales/crops, coordinate restoration, compatible normal/linear/Gaussian NMS, matching controls and reproducible policies.
- Reporting: separate individual, combination and finalist tables using the source sort orders; evidence-to-decision records; final single-model package and CSV audit.

Acceptance checks must test actual failure risks: group leakage, train-only fit scope, coordinate round trips, class/size boundary behavior, no-detection cases, matching/duplicate detections, stem activation scale, 16-band alignment, finite architecture training/prediction, teacher subset isolation and single-checkpoint inference. Synthetic tests never count as competition experiment results.

## 6. Complete experiment inventory

Every row below is planned. None is marked executed by this plan. Detailed settings, original source text and conditional gates are in `registry.json`.

| ID | Required comparison or diagnostic | Prerequisites / selection |
|---|---|---|
| V1 | Group-aware 3-fold CV | Frozen baseline/configuration as applicable |
| D1-YOLO26m | Current checkpoint size diagnostics: YOLO26m | V1 |
| D1-RT-DETR-L | Current checkpoint size diagnostics: RT-DETR-L | V1 |
| A1-audit | Training-only missing-annotation candidate discovery and review | V1 |
| A1a | Official annotations only | V1 |
| A1b | Official plus confirmed manually reviewed missing boxes | A1-audit, A1a; Only reviewed confirmed boxes enter training-copy labels; validation/holdout GT unchanged |
| A1c | A1b plus uncertain-region ignore handling | A1-audit, A1a; Only reviewed confirmed boxes enter training-copy labels; validation/holdout GT unchanged |
| N0 | Existing normalization baseline | V1 |
| N1 | Training-only per-band z-score | N0 |
| N2 | Training-only robust min-max | N0 |
| N3 | Per-vector SNV after train-derived clipping | N0 |
| N4 | Area-under-spectrum normalization after fixed clipping | N0 |
| SP0 | No extra spectral denoising | N0, N1, N2, N3, N4; Normalization winner chosen from real CV results |
| SP1 | Train-only MNF fit and reconstruction | SP0; Normalization winner chosen from real CV results |
| SP2 | Savitzky-Golay across wavelength axis | SP0; Normalization winner chosen from real CV results |
| SP3 | MSC with train-only reference spectrum | SP0; Normalization winner chosen from real CV results |
| SP4 | Winning spectral preprocessing plus train-only spectral augmentation | SP0, SP1, SP2, SP3, H1b; Normalization winner chosen from real CV results |
| H1a | No spectral augmentation | V1 |
| H1b | One conservative spectral-augmentation copy | H1a |
| H1c | Class-targeted spectral copy for measured weak classes | H1a; Target classes from measured per-class AP/confusion |
| H1d | Winning SP preprocessing plus H1b | SP1, SP2, SP3, H1b |
| S1a | Random 16-band convolutional input stem | V1 |
| S1b | RGB mean 16-band convolutional input stem | S1a |
| S1-ViT-random | Actual ViT patch projection: random | V1; Apply to each ViT-like E1 candidate with an actual patch-embedding projection |
| S1-ViT-rgb_expanded | Actual ViT patch projection: rgb_expanded | V1; Apply to each ViT-like E1 candidate with an actual patch-embedding projection |
| G1a | Native direct square stretch | V1 |
| G1b | Center-pad to square then resize | V1 |
| G1c | Native aspect-preserving rectangular training | V1; Use compatible architecture for rectangular training |
| L1a | Localization fine-tuning: 0 tail epochs | V1 |
| L1b | Localization fine-tuning: 10 tail epochs | V1 |
| L1c | Localization fine-tuning: 12 tail epochs | V1 |
| L1d | Localization fine-tuning: 15 tail epochs | V1 |
| DF1 | Full 16-band D-FINE-S | V1; Measured normalization and geometry winners; full D-FINE correctness before DF2/DF3 |
| DF2 | Full 16-band D-FINE-M | DF1; Measured normalization and geometry winners; full D-FINE correctness before DF2/DF3 |
| DF3 | RT-DETR plus isolated FDR-style regression transfer | DF1; Measured normalization and geometry winners; full D-FINE correctness before DF2/DF3 |
| DF1-random | D-FINE-S 16-band initialization: random | V1 |
| DF1-rgb_expanded | D-FINE-S 16-band initialization: rgb_expanded | V1 |
| M1a | YOLO multi-scale training 0 | V1 |
| M1b | YOLO multi-scale training 0.1 | V1 |
| M1c | YOLO multi-scale training 0.2 | V1 |
| M1d | Best transformer supported multi-scale training policy | V1 |
| T1 | Same-checkpoint horizontal flip TTA | V1; Identical checkpoint; policies selected on validation/CV before holdout |
| T2 | Same-checkpoint multi-scale TTA | V1; Identical checkpoint; policies selected on validation/CV before holdout |
| T3 | Same-checkpoint flip plus multi-scale TTA | T1, T2; Identical checkpoint; policies selected on validation/CV before holdout |
| T4 | Same-checkpoint overlapping crop/sliced TTA | V1; Identical checkpoint; policies selected on validation/CV before holdout |
| SN1 | YOLO NMS comparison | V1 |
| SN1-normal | YOLO normal NMS | V1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SN1-linear | YOLO linear NMS | V1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SN1-gaussian | YOLO gaussian NMS | V1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SN2 | Cascade R-CNN NMS comparison | CR1 |
| SN2-normal | Cascade R-CNN normal NMS | CR1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SN2-linear | Cascade R-CNN linear NMS | CR1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SN2-gaussian | Cascade R-CNN gaussian NMS | CR1; Same checkpoint and pre-suppression predictions; tune only on validation folds |
| SAM1 | Training-fold material-pair spectral separability diagnostic | V1 |
| SAM2 | Same-model SAM auxiliary feature | SAM1; SAM1 demonstrates useful measured separation; never fuse independent classifier predictions |
| SAM3 | SAM plus winning spectral preprocessing | SAM1, SP0, SP1, SP2, SP3; SP-series and SAM1 results must exist |
| PL1 | Hidden known training-GT pseudo-label quality audit | V1 |
| PL2 | Confirmed missing-label training augmentation | A1-audit, A1a; Only manually confirmed training candidates; unchanged official validation/holdout GT |
| PL3 | Teacher/student training-fold code path | V1, PL1; Training-fold data only; test/ranking pseudo-label expansion requires exact organizer permission |
| CR1 | 16-band Cascade R-CNN | V1 |
| P1 | Higher input resolution | D1-YOLO26m, D1-RT-DETR-L; D1 size measurements exist; P5 must run on at least one compatible architecture |
| P2 | Overlapping patch training | D1-YOLO26m, D1-RT-DETR-L; D1 size measurements exist; P5 must run on at least one compatible architecture |
| P3 | Same-checkpoint sliced inference | D1-YOLO26m, D1-RT-DETR-L; D1 size measurements exist; P5 must run on at least one compatible architecture |
| P4 | Patch training plus sliced inference | D1-YOLO26m, D1-RT-DETR-L, P2, P3; D1 size measurements exist; P5 must run on at least one compatible architecture |
| P5 | High-resolution feature level | D1-YOLO26m, D1-RT-DETR-L; D1 size measurements exist; P5 must run on at least one compatible architecture |
| E1a | RT-DETRv2 | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1b | D-FINE-S | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1c | D-FINE-M | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1d | DINO detector + Swin backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1e | Co-DINO / Co-DETR | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1f | InternImage-T/S backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1g | Swin-T/S backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1h | FocalNet detector/backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1i | ConvNeXt V2 pretrained backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| E1j | DINOv2 ViT-S/14 or ViT-B/14 pretrained backbone | V1; Public weights, source, pretrained dataset and license recorded; S1 16-band adaptation; fair E1 stages |
| A-C1 | ARCH* + PRE* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| A-C2 | ARCH* + PRE* + STEM* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| A-C3 | ARCH* + PRE* + AUG* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| A-C4 | ARCH* + PRE* + STEM* + AUG* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| A-C5 | ARCH* + PRE* + CLASS* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| B-C1 | ARCH* + GEO* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| B-C2 | ARCH* + LOC* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| B-C3 | ARCH* + SCALE* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| B-C4 | ARCH* + GEO* + LOC* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| B-C5 | ARCH* + GEO* + LOC* + SCALE* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| C-C1 | ARCH* + higher resolution winner | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| C-C2 | ARCH* + patch training winner | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| C-C3 | ARCH* + sliced/crop inference winner | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| C-C4 | ARCH* + patch training + sliced inference | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| C-C5 | ARCH* + SMALL* + SCALE* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| D-C1 | ARCH* + flip TTA | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| D-C2 | ARCH* + multi-scale TTA | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| D-C3 | ARCH* + TTA* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| D-C4 | ARCH_NMS* + NMS* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| D-C5 | ARCH_NMS* + TTA* + NMS* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| E-C1 | ARCH* + CLASS* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| E-C2 | ARCH* + LABEL* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| E-C3 | ARCH* + CLASS* + AUG* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| E-C4 | ARCH* + CLASS* + LABEL* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| E-C5 | ARCH* + CLASS* + LABEL* + AUG* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| F-C1 | E1 rank-1 architecture + PRE* + STEM* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| F-C2 | E1 rank-2 architecture + PRE* + STEM* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| F-C3 | E1 rank-1 + GEO* + LOC* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| F-C4 | E1 rank-1 + SCALE* + SMALL* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| F-C5 | E1 rank-1 + PRE* + CLASS* + TTA* | Frozen baseline/configuration as applicable; individual-results-complete-and-components-promoted |
| G-C1 | best A + best B | A-C1, A-C2, A-C3, A-C4, A-C5, B-C1, B-C2, B-C3, B-C4, B-C5; individual-results-complete-and-components-promoted |
| G-C2 | best A + best C | A-C1, A-C2, A-C3, A-C4, A-C5, C-C1, C-C2, C-C3, C-C4, C-C5; individual-results-complete-and-components-promoted |
| G-C3 | best B + best D | B-C1, B-C2, B-C3, B-C4, B-C5, D-C1, D-C2, D-C3, D-C4, D-C5; individual-results-complete-and-components-promoted |
| G-C4 | best A + best B + best D | A-C1, A-C2, A-C3, A-C4, A-C5, B-C1, B-C2, B-C3, B-C4, B-C5, D-C1, D-C2, D-C3, D-C4, D-C5; individual-results-complete-and-components-promoted |
| G-C5 | best compatible components from A + B + C + D + E | A-C1, A-C2, A-C3, A-C4, A-C5, B-C1, B-C2, B-C3, B-C4, B-C5, C-C1, C-C2, C-C3, C-C4, C-C5, D-C1, D-C2, D-C3, D-C4, D-C5, E-C1, E-C2, E-C3, E-C4, E-C5; individual-results-complete-and-components-promoted |

## 7. Staged verification obligations

| Stage | Required execution |
|---|---|
| E1-0 | All ten candidates: public pretrained weights loaded, 16-band forward pass, one short smoke epoch, finite valid predictions, GPU memory/runtime |
| E1-1 | All ten candidates plus YOLO and RT-DETR controls: identical fixed design fold and predeclared short budget |
| E1-2 | Best three eligible E1 candidates, full budget, all three folds: nine fold jobs |
| E1-3 | Frozen E1 winner only, within the reconciled holdout protocol |
| C0 | All 35 combinations A-C1 through G-C5, plus every distinct matched baseline at the same short budget |
| C1 | Top 15 combinations on the second fold, retaining localization, size, material-pair and worst-class diagnostics |
| C2 | Top 10 combinations at full budget on all three folds: 30 fold jobs |
| C3 | Top three frozen finalists once on the resolved final holdout |
| C4 | Evidence-selected single model/checkpoint/configuration, legal same-model inference, declarations and submission audit |

Promotion retains the source rules: small changes require mean mAP50-95 gain >=0.005, or mean mAP75 gain >=0.005 without mean mAP loss; worst present-class AP must not regress by more than 0.03; catastrophic fold regression is not hidden. Architecture promotion requires >=0.01 mean mAP gain or the source's material hard-class/localization alternative without overall loss. Public scores are confirmation, never the primary selector.

## 8. Completion gates

- [ ] DONE-01: Real group-aware 3-fold CV or explicit evidence that only `image_id_only` grouping is possible.
- [ ] DONE-02: AP-small/AP-medium/AP-large for current YOLO and RT-DETR.
- [ ] DONE-03: Missing-annotation audit and controlled label experiment.
- [ ] DONE-04: Normalization ablation results.
- [ ] DONE-05: MNF result.
- [ ] DONE-06: Spectral smoothing/scatter-correction results.
- [ ] DONE-07: Spectral augmentation result.
- [ ] DONE-08: 16-band stem initialization result.
- [ ] DONE-09: Geometry result.
- [ ] DONE-10: Localization-tail result.
- [ ] DONE-11: D-FINE result.
- [ ] DONE-12: Multi-scale training result.
- [ ] DONE-13: TTA results.
- [ ] DONE-14: Soft-NMS results.
- [ ] DONE-15: SAM difficult-pair analysis and, if separable, SAM auxiliary result.
- [ ] DONE-16: Pseudo-label quality audit.
- [ ] DONE-17: Pseudo-label / missing-label training result.
- [ ] DONE-18: Teacher/student implementation result on training-fold data.
- [ ] DONE-19: Cascade R-CNN result.
- [ ] DONE-20: Patch-training result.
- [ ] DONE-21: Sliced inference result.
- [ ] DONE-22: Higher-resolution/small-object result.
- [ ] DONE-23: E1 external-model screen for every listed candidate.
- [ ] DONE-24: 35 combination design-fold results.
- [ ] DONE-25: Top-15 second-fold results.
- [ ] DONE-26: Top-10 full 3-fold results.
- [ ] DONE-27: Top-3 untouched holdout results.
- [ ] DONE-28: Final sorted individual table.
- [ ] DONE-29: Final sorted combination table.
- [ ] DONE-30: Final sorted finalist table.
- [ ] DONE-31: One final legal trained model selected from evidence.
- [ ] DONE-32: Final pretrained model/source/license declaration.
- [ ] DONE-33: Final test/ranking submission audit.

## 9. Actual handoff state

Completed this session: read the full roadmap; verified organizer single-model/TTA/pretrained clarification in the browser; observed public scores; audited supplied local Plan-C artifacts; wrote the full pending registry. Registry source-hash/coverage checks: six passed. These are planning checks, not model experiments.

Draft code exists from before the user's model-switch instruction: `audit_existing.py`, `build_folds.py`, `evaluation/evaluate_size_ap.py`, `run_day1_diagnostics.py` and associated tests. Only the historical Plan-C audit has been executed successfully by the primary agent. The other draft implementation must be reviewed and tested after resume. Subagents were interrupted by the account usage limit; their file presence is not completion evidence.

No new competition training or diagnostic notebook was launched in this session. No new submission was made. No automation was created. A blank separate Kaggle notebook was created at `https://www.kaggle.com/code/itsasup/notebookd32917fcba/edit`; it is not an experiment run. Existing HOD Plan C was inspected, not edited.

Next action after model switch and explicit resume: review draft modules, repair any issues, resolve authentication/grouping/holdout prerequisites, freeze the first runnable diagnostic configuration, then execute and collect V1/D1 evidence. Continue through this inventory without confusing planned, implemented, running, measured and verified states.
