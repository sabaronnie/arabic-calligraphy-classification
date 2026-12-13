# Experiment index

Every experiment run on this project, what it asked, what it found, and where the code and
numbers live. Ordered by theme, roughly chronological within each.

**Protocol, fixed before any experiment and never changed:** DuwatBench rev
`11d15cb19b53917977a96bde81f190442e4d424b`, 1,272 rows, 20 mixed-label rows excluded, 1,252
single-style images in 564 groups. Holdout = fold 0 of `StratifiedGroupKFold(5, seed 2026)`,
241 images. Dev = the remaining 1,011, evaluated by 5-fold grouped CV at seeds 0, 1, 2.
Headline metric macro-F1. Manifest sha256
`b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f`.

**Holdout scoring:** 240 of the 241 holdout images are scored. `5_124.jpg` is left out because it is
the same image as dev `1_34.jpg` (found in the manual duplicate review; the two transcriptions
differ only by an alef wasla, so the grouping did not join them). The split itself is unchanged;
`HOLDOUT_EXCLUDE` in `code/lib.py` drops the image at scoring time. Details in README section 3.
Everything scored on the holdout after the one-shot run of Dec 5 is a **second look**: it describes
models and never selects or tunes them.

Status key: **adopted** — in the final model. **rejected** — measured and not adopted.
**diagnostic** — measurement only, no model trained.

---

## 1. Protocol and baselines

### 1.1 Split, groups and leakage check — adopted
Does near-duplicate leakage inflate the score? Grouped splitting keeps duplicates and variants of
the same piece in one fold. A metadata-only baseline (image statistics, no pixels) scores 0.309
against a 0.167 chance level, which already signals that crop shape carries label information.
Code `code/02_explore_duwatbench.ipynb`, `code/03_leakage_inflation_c1.ipynb`,
`code/stage_scripts/03c_leakage_inflation_c1.py` · results `results/duplicate-review.md`,
`claude/protocol_and_frozen_probe_results.md`

### 1.2 Frozen probes — rejected as final, retained as baseline
Linear probes on frozen DINOv2 and CLIP features, to establish what the backbones give without
fine-tuning.
Code `code/stage_scripts/02a_extract_frozen_features.py`,
`code/stage_scripts/02b_linear_probes_metadata_baseline.py`,
`claude/colab_02_features_and_probes_code.md` · results
`claude/protocol_and_frozen_probe_results.md`

### 1.3 Fine-tuning DINOv2 and CLIP — adopted
Last 4 blocks + final layernorm + new head. lr 2e-5 blocks / 1e-3 head, AdamW wd 0.05, OneCycle
pct_start 0.15, 8 epochs, batch 32, inverse-frequency resampling, light augmentation, fp16.
Dev: DINOv2 0.841, CLIP 0.810. Holdout: DINOv2 0.861, CLIP 0.862.
Code `code/stage_scripts/03b_finetune_dinov2_and_clip.py`, `claude/colab_03_finetune_code.md`,
`code/lib.py` · results `claude/finetune_vit_results.md`

### 1.4 Class imbalance treatment — adopted
Three mechanisms, one per stage. Split: stratified by style so every fold carries the 64-image
Nasta'liq class. Training: each unit weighted `1 / (class_count × units_from_source_image)`,
resampled with replacement each epoch; loss is plain unweighted cross-entropy, so the correction
is applied once, in the sampler only. Evaluation: macro-F1, unweighted over six classes.
Code `code/lib.py` lines 116-117 · see §7 for the evidence that imbalance was not the limiting
factor, and §9.5 for the direct comparison on the final recipe (no detectable difference between
balanced sampling, no treatment, class-weighted loss and focal loss)

---

## 2. Configuration search and the final ensemble

### 2.1 Config sweep — adopted
Five configs: `base224`, `d224_b8`, `d224_ep15`, `d448_b4`, `c224_b4`.
Seed-0 gains for last 8 blocks, 15 epochs and 448 px did not hold on three seeds: all tie the
baseline (0.850) within noise (8 blocks +0.003, 15 epochs -0.006, 448 px +0.005, CLIP alone
-0.023). DINOv2-large was worse (0.775, seed 0). Every ensemble that contains CLIP gains about
+0.02 to +0.03 with the interval above zero; that is what led to §2.3.
Code `code/lib.py` (config table), `claude/colab_07_rebuild_prep_and_experiment_lib_code.md`,
`claude/colab_08_extra_configs_ensemble_and_colab_helpers_code.md` · results
`results/accuracy-experiments-results.md`, `claude/old_configs_rerun_results.md`

### 2.1a Augmentation and input preprocessing — all tied
The baseline trains with **light augmentation** (training images only, a fresh random draw each
epoch): brightness, contrast and saturation scaled by 0.8-1.2; random grayscale (p 0.15); a 5x5
blur (p 0.15); Gaussian noise sd 0.02 (p 0.15). No flips, rotations or other geometric changes,
because calligraphy is directional. Exact transforms in README §6; code `light_aug` in `code/lib.py`.
It adds variety, not new images (README §5.4).
Then four alternatives were tested against it, 3 seeds, dev CV, paired group bootstrap:
- Strong augmentation (random-resized crop, channel shuffle, inversion, stronger colour and gamma
  jitter, more blur and noise): 0.850, difference 0.000 (-0.016 to +0.015). Tie.
- Grayscale input at train and test: 0.856, +0.006 (-0.004 to +0.015). Tie.
- Local contrast normalisation: 0.828, seed 0 only, not pursued.
- Line-level crops (one crop per text line, at most 4 per image, log-probabilities averaged per
  image): 0.839, -0.011 (-0.026 to +0.003); with a whole-text crop added 0.843, -0.007. Tie or worse.
Nothing beat the light-augmentation baseline, so it stayed. Never tried: flips, rotations,
perspective warps, pasting text onto new backgrounds, mixup/CutMix, test-time augmentation. The
one augmentation that did change a result is the later blur-augmented retraining (§9.4).
Code `code/lib.py` (`light_aug`, `strong_aug`, configs `strong224`, `gray224`),
`code/lib_slim.py`, `colab_docs/colab_07_and_08_dec6_rebuild_and_extra_configs_notes.md` · results
`results/accuracy-experiments-results.md` (README §5.2 has the summary table)

### 2.2 Crop fixes — rejected
Do manually corrected union-box crops beat the automatic ones? All models tie, largest difference
0.003, every interval straddling zero. Question closed.
Code `code/crop_fixer.html`, `data/crop_fixes.json`,
`code/04_model_and_crop_selection.ipynb` · results `results/crop-fix-results.md`,
`results/model-and-crop-fix-results.md`

### 2.3 Ensemble selection — adopted (final model)
CLIP ViT-B/16 @224 + DINOv2 @448, log-probability average. Chosen on dev: +0.029 over baseline
with the interval clear of zero. Holdout confirms at 0.907 (mean of three per-seed scores) and
0.921 (three seeds merged into one prediction set). Selection was made on dev; the holdout was
used only to confirm. The Dec 13 model comparison (§9.1) and the other final-ensemble checks
(§9.2 to §9.9) are all run on this model.
Code `code/ensemble_analysis.py`, `code/final.py`,
`code/05_main_ensemble_training_and_testing.ipynb` · results
`claude/final_results_and_analysis.md`

---

## 3. Adding external data: HICMA (five attempts, all rejected)

The hypothesis throughout: Naskh is scarce at 103 images, so adding Naskh from another corpus
should help. Every attempt tied or hurt.

### 3.1 Direct merge — rejected
HICMA manuscript line crops added to training.
Code `code/01_explore_hicma.ipynb`, `code/hicma_prep.py`, `code/hicma_exp.py`,
`claude/colab_09_hicma_experiment_code.md` · results `results/hicma-results.md`

### 3.2 Adding HICMA Thuluth — rejected
Naskh recall rose, but Thuluth images were pulled into Naskh and the net was negative.
Code `code/hx_thu_build.py`, `code/hicma_exp2.py` · results `results/hicma-thuluth-results.md`

### 3.3 Source-separability diagnosis — diagnostic
Why does the merge fail? A classifier separates HICMA from DuwatBench at AUC 0.97-1.00 on image
statistics and 0.99-1.00 on DINOv2 features. Binarisation removes part of the appearance gap and
none of the geometric gap. Also found: global Otsu destroys the script in about 17% of DuwatBench
crops (57 of 327 exceed 30% ink).
Code `code/hicma_diag.py` · results `results/hicma-source-diagnosis.md`

### 3.4 Aspect-matched re-cropping — diagnostic
Cutting HICMA lines into chunks whose aspect ratios are drawn from the DuwatBench distribution for
that style. Geometry AUC falls to 0.18-0.32, at or below chance; combined statistics AUC falls to
0.765-0.841 against 0.97-1.00 for raw lines. Exact square cropping made things *worse* (geometry
0.99+), because uniform geometry is itself a perfect tell. Largest movement of any HICMA
intervention, still short of indistinguishable.
Code `code/diag_crop.py` · results `results/hicma-crop-matching-results.md`

### 3.5 Repainted HICMA, trained — rejected
The first version to test the merge properly, with the giveaways removed. Diwani + Naskh +
Thuluth: 0.834, a loss of 0.016 with the interval fully below zero. Diwani + Naskh only: 0.844,
−0.006 with the interval across zero. Baseline reproduced exactly at 0.8499. Naskh recall rose
0.68 → 0.72; Thuluth→Naskh errors rose 24 → 49 when Thuluth HICMA was included.
Code `code/hicma_repaint.py`, `code/hicma_rp.py`, `code/runq3.py`, `code/cm_hicma_repaint.py`,
`claude/colab_11_hicma_repaint_code.md` · results `results/hicma-repaint-results.md`,
`results/hicma-repaint-training-results.md`, figure `figures/confusion-hicma-repaint.png`,
`figures/hicma-repaint-examples.jpg`

**Conclusion across all five.** The gap is not paper, colour, noise or geometry — all were
removed and the merge still failed. HICMA is everyday manuscript hand at roughly half the ink
coverage of DuwatBench; the stroke character is the signal being classified. Nobody in the
literature appears to have reported whether *training* on a merged Arabic calligraphy set helps,
so this is a novel negative result.

### 3.6 Repainted HICMA with CLIP-224

CLIP ViT-B/16 at 224 px was evaluated on the same grouped development folds as §3.5 across seeds 0–2.
The CLIP baseline reached 0.8274 mean macro-F1. Adding repainted Diwani, Naskh and Thuluth (`hx_rp`)
scored 0.8130 (−0.0144, paired 95% CI [−0.0337, +0.0051]). Adding repainted Diwani and Naskh
(`hx_rp_dn`) scored 0.8310 (+0.0036, paired 95% CI [−0.0111, +0.0194]). Both intervals include zero.
With three-style repainting, pooled Naskh→Thuluth errors fell from 47 to 32 while Thuluth→Naskh
errors rose from 43 to 65. The experiment evaluates the individual CLIP model in development cross-validation.
Code `code/18_hicma_training_clip_member.ipynb` · results `results/hicma-repaint-training-clip-results.md`

---

## 4. Post-hoc correction — rejected

### 4.1 Prior correction and per-class thresholds
Fitted on out-of-fold predictions from the other four folds, scored on the held-out fold, across
3 seeds. Prior correction: 0.8489 against 0.8499, within noise, with the optimal strength at or
near zero in most folds. Per-class offsets fitted to maximise macro-F1: 0.8364, worse by 0.0135 —
five or six free parameters overfit 1,011 images. Neither rescued the HICMA run either.
The optimum near zero is the signature of a model whose class prior was already corrected by the
sampler (§1.4): applying it twice does nothing.
Results `results/prediction-adjustment-results.md`

---

## 5. Input geometry — rejected

### 5.1 Letterbox diagnosis — diagnostic
Naskh crops are wide (median aspect 1.70) against near-square Thuluth (1.09), so letterboxing
leaves about 47% of a Naskh input as padding versus 29% for Thuluth. But Naskh recall tracks crop
*shape*, not text size: 0.79 tall, 0.53 near-square, 0.58 moderately wide, 0.80 very wide, with
37% of near-square Naskh called Thuluth. Recall by text-height third is non-monotonic
(0.79, 0.57, 0.68), ruling out lost resolution as the cause.
Results `results/naskh-letterbox-results.md`

### 5.2 Square window crops instead of padding — rejected
Resize each crop so its short side is 224, then cut 224×224 windows along the long side; random
window in training, three averaged at test. 0.842 against 0.850, −0.008, interval −0.026 to
+0.008. Helps wide Naskh substantially (wide 0.81 → 0.90, very wide 0.79 → 0.95) and does nothing
for near-square Naskh, which is where the failure is — a near-square crop becomes a single window
nearly identical to the padded input. Costs Ruq'ah (0.843 → 0.814) and Kufic (0.946 → 0.932).
The gain where it appears is a resolution effect: the downscale factor is uniform at the median
crop but grows with aspect, so the very-wide tail was being starved.
Code `code/cutcrop.py`, `code/runq4.py` · results `results/cutcrop-results.md`

### 5.3 Averaging padded and windowed views — rejected
0.858 against 0.850, +0.008, interval −0.003 to +0.019. A seed-pair control settles it: averaging
two padded seeds gives +0.001, so most of the gain is ensembling rather than view diversity; the
view-specific part is about +0.005 with an interval from −0.008 to +0.016. Not adopted.
Results `results/cutcrop-averaging-results.md`

---

## 6. Stroke-geometry features (Option 1) — rejected

### 6.1 Geometry features alone and fused with the image models
Can explicit measurements of the hand — stroke width and thick-thin contrast, skeleton topology,
stroke direction, curvature proxy, plus a separate layout set, about 40 features — add anything a
fine-tuned ViT doesn't already capture? Gradient-boosted trees on the features alone, then late
fusion `log p = log p_base + w log p_geom` with `w` chosen inside each training split.
- Geometry alone: 0.661 (stroke set) and 0.663 (all features) against 0.167 chance. Real signal.
  Strongest on Thuluth (0.83) and Kufic (0.70), weakest on Naskh (0.53) — the same class.
- Fused with the CLIP + DINOv2-224 ensemble (0.8696): −0.0003 and −0.0018, fixed-weight variants
  +0.0004 and +0.0015. Every interval straddles zero.
- Fused with single DINOv2 (0.8499): +0.004 and +0.005, intervals about −0.007 to +0.017 —
  smaller than what adding CLIP gives on its own (+0.020).
- The inner weight selection mostly chose w between 0 and 0.3, so it found little value either.
- Why: the preview sheet shows the ink/skeleton extractor traces backgrounds, frames, ornaments
  and stains on real DuwatBench images. The features are noisiest exactly where the images are
  hard. A Calliar check puts the extractor at F1 0.995 at 2 px tolerance — but only on clean
  stroke-rendered images, which DuwatBench photographs are not.

Consistent with the HICMA conclusion: features the image models already capture don't help.
Code `code/06_geometry_option1.ipynb` (the all-in-one notebook, on main), with the three scripts it
embeds — `geom_feats.py`, `geom_exp.py`, `geom_calliar_check.py` — also written out verbatim in
`claude/colab_10_geometry_features_code.md` · results `results/geometry-option1-results.md`

**Known caveat to state in the report:** the baseline OOF probabilities for a fold's *training*
images come from models that saw that fold's test images, so the single scalar `w` was selected
slightly optimistically.

---

## 7. Explainability and error analysis

Sections 7.1 to 7.3 describe the Dec 5-12 work on single models (DINOv2-224 and the baseline). The
same analyses were redone on the final ensemble on Dec 13: see §9.7 (explainers, input edits,
ensemble disagreement) and §9.8 (Naskh case study).

### 7.1 Explainer comparison — SHAP adopted for case studies
SHAP, LIME and Grad-CAM compared on 48 dev images by deletion and restoration of the regions each
marks important. SHAP best, LIME second, Grad-CAM third but close on most styles and weak on
Ruq'ah and Thuluth. Grad-CAM is ~200× faster (0.02 s against ~4 s); LIME most consistent across
seeds. **Caveat to state in the write-up:** SHAP and LIME are constructed by measuring deletion
effects, so a deletion-based ranking favours them structurally. Grad-CAM finishing close despite
that is the more interesting half.
Code `colab_docs/explainability-code.md` · results `results/explainability-results.md`

### 7.2 What drives the model — diagnostic
SHAP plus input edits, 3 seeds of DINOv2-224, on the 240 holdout images.
- Letter shapes dominate: wiping the ink drops macro-F1 from 0.89 to 0.35; shuffling patches 0.35.
- **Padding is not a shortcut.** It covers ~46% of a padded input and receives ~5% of the
  attribution, and recolouring it changes almost nothing. This refutes the shape-shortcut
  hypothesis that motivated §5.
- Colour is minor: grayscale 0.87. Fine detail matters: light blur 0.79.
- Ink-only on flat grey costs Naskh recall (0.70 → 0.46), but Naskh uses a finer stroke than
  Thuluth so a threshold-based ink mask preferentially erases it — treat as inconclusive.

Note on protocol: the holdout was examined again here, after the final score was fixed. Nothing
was tuned or selected from it. State this explicitly in the report.
Code `colab_docs/explainability-code.md` · results `results/explainability-results.md`, figures `figures/shap-errors-1.png`,
`figures/shap-errors-2.png`

### 7.3 Naskh case study — diagnostic, and the main error-analysis finding
The baseline retrained per fold so each Naskh image is explained by a model that never saw it.
The 14 persistently misread Naskh images get ~3% Naskh and ~95% Thuluth, against 91% for correct
Naskh. Their SHAP evidence sits less on ink (15% versus 26%), and they are squarer (33% padding
versus 50%).
- Recolouring padding, grayscale and ink-only flip none of them.
- Light blur flips three (1_180 → 96% Naskh, 6_451 → 69%, 6_244 → 44%): Naskh letterform
  skeleton under Thuluth-like surface texture.
- The other eleven read as Thuluth by letter shape.
- **The "Aisha" group (6_233, 6_239, 6_240, 6_244) is immovable under every edit, and belongs to
  one transcription group of 11 images carrying four different style labels.** Those labels
  cannot all be correct. This is a demonstrable dataset defect, found by following the model's
  errors.

Related observation from inspecting the 21 near-square Naskh crops directly: near-square Naskh is
a selection artifact. Naskh is a text hand, so genuine Naskh samples are blocks of lines and come
out wide. For a Naskh-labelled crop to be near-square it generally has to be a single display
word — which is the register Thuluth exists for — or a squarish practice sheet. Shape was a
symptom of content, not a cause, which is why §5.2 could not help.
Code `colab_docs/naskh-explainability-code.md` · results `results/naskh-explainability-results.md`, figure
`figures/naskh-shap-mislabeled.png`

---

## 8. Sources investigated and not used

- **Muharaf** — 19th-21st century handwriting with transcriptions and writer tags but no style
  labels; everyday handwriting rather than calligraphy. Usable only as an out-of-domain confidence
  check, which was run on Dec 13 (§9.13): the public release scored has 22,092 line images.
- **Khayyat & Elrefaei** — 2,653 images, 37 manuscript classes, six styles. Confirmed not
  publicly available.
- **Calliar** — online stroke dataset; the alignment notebook's fitted transform came out as the
  identity, suggesting its images are renderings of its own strokes. No six-way style labels.
- **HattSet-12** — expert-annotated across twelve styles, released late 2026,
  github.com/ugrkilc/HattNet. Not tested; the strongest future-work candidate.
- **Kaoudja nine-style set** — roughly 180-195 images per style, including ~190 Naskh.
- **RuFa** (Kaggle) — 150 Ruq'ah and 149 Nasta'liq; targets classes already at 0.929 and 0.970.

---

## 9. The final ensemble, checked in depth (Dec 13)

Everything in this section is on the final model, CLIP ViT-B/16 @224 + DINOv2-base @448 (3 seeds
each, log-probability average), unless it says otherwise. Development numbers come from the
5-fold grouped cross-validation. Holdout numbers are **second looks on 240 images**: they describe
the model, and nothing was tuned or selected from them.

### 9.1 Model comparison against the final ensemble — adopted evidence
Question: how does the ensemble compare with its own members, a single DINOv2-224, and CNNs trained
under the same recipe (ResNet18, ResNet50, ConvNeXt-Tiny)? Three seeds each (five for ResNet18).
- Development macro-F1 (mean of seeds): ensemble 0.876; DINOv2-448 0.851; DINOv2-224 0.849; CLIP
  0.827; ResNet50 0.664; ResNet18 0.623; ConvNeXt-Tiny 0.592. Against the ensemble the paired 95%
  intervals exclude zero for every model (DINOv2-224 -0.027, DINOv2-448 -0.025, CLIP -0.049).
- Holdout (mean of seeds): ensemble 0.907; DINOv2-448 0.874; CLIP 0.858; DINOv2-224 0.854;
  ResNet50 0.720; ConvNeXt-Tiny 0.692; ResNet18 0.654.
- Raising only the CNN backbone learning rate from 2e-5 to 1e-4 lifts ResNet50 to 0.715 and
  ConvNeXt-Tiny to 0.702 on development, still 13 to 15 points below DINOv2-224. The ranking does not
  change.
- **Caveat, merged seeds.** When the three seeds are averaged into one prediction per image,
  DINOv2-448 alone scores 0.883 against the ensemble's 0.874 on development (+0.009, interval -0.006
  to +0.025) and 0.905 against 0.921 on the holdout (-0.016, interval -0.057 to +0.016). Both include
  zero, so the ensemble cannot be separated from DINOv2-448 alone in that setting. The ensemble is
  slower: 23.6 ms per image for one CLIP plus one DINOv2-448 checkpoint (DINOv2-448 alone 20.4 ms),
  70.7 ms for all six.
Code `code/10_dec13_model_comparison_completed.ipynb` · results `results/model-comparison-results.md`,
`results/model_comparison/` · figures `figures/model_comparison_macroF1.png`,
`figures/model_comparison_confusions.png`

### 9.2 Calibration and abstention — dev-fitted, holdout second look
Temperature scaling fitted on the development out-of-fold predictions only. The answer/abstain
cutoff is the smallest confidence at which the answered predictions reach 95% accuracy on
development.
- Per-seed ensemble: T = 1.3553 (mean of 1.3504, 1.3623, 1.3530), cutoff 0.7686. Development ECE
  4.42% to 1.04%; answers 86.05% of images at 95.02% accuracy. Holdout ECE 4.24% to 2.59%; answers
  88.89% at 95.16%.
- Seed-merged ensemble: T = 1.3258, cutoff 0.7528. Development ECE 4.23% to 1.83%; answers 88.03% at
  95.06%. Holdout ECE 5.61% to 3.62%; answers 90.42% at 94.93%.
- The cutoff transfers: holdout accuracy at the development cutoff stays near the 95% target.
- **The ECE gain is clear on development and not significant on the holdout.** Paired ECE change on
  development -3.39 [-3.73, -1.01] and -2.40 [-3.21, -0.21] points; on the holdout -1.65
  [-2.97, +1.19] and -1.99 [-3.01, +1.25] points, both intervals include zero.
**This is the calibration to quote in the report and to use in the demo.** It replaces the Dec 5 calibration of the single DINOv2 model (T = 1.534, gain on development that
did not carry to the holdout), kept in `claude/final_results_and_analysis.md`.
Code `code/13_calibration_final_ensemble.ipynb` · results `results/calibration-results.md`,
`results/calibration-summary.csv` · figures `figures/calibration_reliability.png`,
`figures/calibration_risk_coverage.png`. An older root notebook that only measured holdout ECE of the
saved probabilities (and fitted nothing) was deleted on Dec 13; it stays in git history.

### 9.3 Robustness grid — diagnostic (holdout, descriptive)
Blur, JPEG, contrast and noise, five levels each, applied to the model inputs of the 240 scored
holdout images. Clean macro-F1 0.921 (six checkpoints averaged). Blur is the weakness: 0.869 at
sigma 2, 0.718 at sigma 3, 0.438 at sigma 6, where 60% of predictions change and the model calls
43% of images Naskh. JPEG quality 10 gives 0.893, 10% contrast 0.898, noise SD 0.30 gives 0.835.
Paired intervals for the change from clean at the strongest setting: blur [-0.585, -0.369], noise
[-0.127, -0.049], JPEG [-0.062, +0.002], contrast [-0.057, +0.005].
Code `code/08_robustness_grid.ipynb`, `code/08_robustness_grid_run.ipynb`, `code/robustness_grid.py`
· results `results/robustness-grid-results.md`, `results/grid_summary.csv`,
`results/grid_per_style.csv`, `results/grid_bootstrap.csv` · figures `figures/robustness_macro_f1.png`,
`figures/robustness_per_style_recall.png`

### 9.4 Blur-augmented second look — diagnostic, final model unchanged
Both members retrained on all development images with stronger blur augmentation (probability 0.5,
strength 0.5 to 4 px), 3 seeds, same recipe otherwise, and compared with the final models on the same
holdout images. Clean macro-F1 0.909 to 0.898 (-0.011, interval -0.038 to +0.012). Blur 3: 0.727 to
0.836 (+0.109, 0.048 to 0.172). Blur 6: 0.426 to 0.703 (+0.277, 0.212 to 0.342). The cost is Naskh
recall at blur 6 (0.84 to 0.65). JPEG, contrast and noise are seed 0 only: JPEG unchanged, noise
better, contrast about a point worse. Retraining noise is about one point, so the clean-image cost is
not distinguishable from zero. The blur-trained models were not adopted; this is a described trade.
Code `code/09_blur_aug_second_look.ipynb`, `code/09_blur_aug_second_look_run.ipynb`,
`code/blur_aug_second_look.py` · results `results/blur-aug-second-look-results.md` and its CSVs ·
figures `figures/blur_aug_second_look_*.png`

### 9.5 Class imbalance on the final recipe — no detectable effect
Development folds, seed 0 only, holdout not scored. Balanced sampling 0.882 macro-F1; untreated
0.888 (+0.006, interval -0.011 to +0.024); class-weighted loss 0.873 (-0.010, -0.028 to +0.010); focal
loss 0.875 (-0.008, -0.025 to +0.009). All intervals include zero. Fair reading: on this recipe the
choice among the four treatments made no detectable difference. One seed moves scores by about a
point, as large as these differences.
Code `code/12_class_imbalance_run.ipynb` · results `results/class-imbalance-results.md` and its CSVs ·
figures `figures/class_imbalance_*.png`

### 9.6 Background-removal audit — diagnostic
Global Otsu thresholding on all 1,252 crops. Median ink fraction 0.19; 284 crops (22.7%) reach 0.30
or more, where the thresholding mostly separates background from background, and 113 reach 0.40.
Damage concentrates in Kufic (35.0%), Thuluth (27.8%) and Diwani (20.5%), against 5 to 6% for
Naskh, Nasta'liq and Ruq'ah. Supports the decision not to binarise (it would hit the busiest styles
hardest and could teach the model background type). The earlier estimate of about 17% (57 of 327)
came from a smaller check.
Code `code/07_background_removal_audit.ipynb` · results `results/bg-removal-audit-results.md`,
`results/bg-removal-audit-damaged-crops.csv`, `results/bg_removal_audit.json` · figure
`figures/duwatbench_before_after.jpg`

### 9.7 Explainability on the final ensemble — diagnostic
All three explainers are applied to the six-checkpoint ensemble as one black box (target: the
ensemble log-odds of the predicted class).
- **Explainer comparison** on 48 development images, 8 per style, in-sample (fine for judging
  explanations, not accuracy). Insertion minus deletion: SHAP 5.92 (5.41 to 6.45), LIME 5.22
  (4.68 to 5.76), Grad-CAM 4.33 (3.57 to 5.09), random -0.09. SHAP leads on five of six styles (LIME is
  slightly ahead on Thuluth; Grad-CAM is weak there, 1.45). Time per image: SHAP 25.9 s, LIME 23.3 s,
  Grad-CAM 0.35 s. **Same caveat as §7.1:** SHAP and LIME are built from deletion effects, so a
  deletion-based score favours them.
- **Stability** on 16 images (Spearman correlation of the 16x16 maps): LIME against another LIME seed
  0.82; across separately trained models LIME 0.81, SHAP 0.75, Grad-CAM 0.56; SHAP against LIME 0.50;
  Grad-CAM of the CLIP member against the DINOv2 member 0.17.
- **What it relies on (240 holdout images, SHAP on every one).** Padding covers 35% of the input and
  receives 3.8% of the attribution; ink-containing patches are 13.6% of patches and receive 32.6%.
  Errors have more concentrated attribution (top 10% of patches carry 0.645 against 0.550) and lower
  confidence (0.854 against 0.959).
- **Input edits** (ensemble macro-F1, original 0.921): padding recoloured black / white / noise
  0.911 / 0.916 / 0.930; grayscale 0.923; centre crop 0.907; ink only on grey 0.893; light blur 0.734;
  ink removed 0.276; patches shuffled 0.333. Letter shapes carry the decision; padding and colour do
  not. Note that removing the ink makes the model call 53% of images Naskh, so a rise in Naskh recall
  under that edit means nothing.
- **Ensemble disagreement (holdout).** Any of the six checkpoints disagrees on 41 of 240 images
  (17.1%); the three CLIP seeds and three DINOv2 seeds disagree on 24 (10.0%). The ensemble is right
  on 192 of 199 images (96.5%) when all agree and 32 of 41 (78.0%) when they do not. Member
  disagreement by style: Ruq'ah 6/15, Naskh 7/19, Diwani 6/27, Nasta'liq 3/17, Kufic 2/17,
  Thuluth 17/145. Two seeds of the same backbone disagree on 5 to 6% of images; CLIP against DINOv2
  on 8 to 12%.
Protocol note: the holdout was examined again here, after the final score was fixed. Nothing was
tuned or selected from it.
Code `code/11_dec13_explainability_run_executed.ipynb` (cells 6 to 8 show outputs but no execution
number, and one duplicate setup cell never ran) · results `results/explainability_final_ensemble/`
· figures `figures/explainability_final_*.png`. The three map files `*.npz` there are small
(about 1.7 MB in total) and are un-ignored in `.gitignore`.

### 9.8 Naskh case study on the final ensemble — diagnostic
Each of the 84 development Naskh images is explained by a copy of the two members trained without
it (fold models, **seed 0 only**).
- 61 of 84 read as Naskh. The 23 errors: 19 Thuluth, 3 Ruq'ah, 1 Nasta'liq.
- Of the 14 images flagged as persistently misread in §7.3, 12 are still wrong. The two that now read
  Naskh are both in the "Aisha" group (6_240, 6_244); 6_233 sits at 0.43 Naskh against 0.55 Thuluth.
  So the Aisha group is not immovable under the final ensemble, unlike the baseline in §7.3. The
  other flagged images still read as Thuluth by letter shape.
- Light blur turns three wrong images to Naskh: 1_180 (to 90% Naskh), 1_266, 6_233. Grayscale and
  recolouring the padding flip none of the earlier-flagged images other than the Aisha ones.
- The ten earlier-flagged images outside the Aisha group sit squarer (33% padding against 49% for
  correctly read Naskh) with less of their Naskh evidence on ink (14% against 27%), as in §7.3.
- Three borderline images (3_226, 4_383, 6_249) are the kind a different seed could change; the
  conclusion should not depend on them.
Code `code/11_dec13_explainability_run_executed.ipynb` (step 5) · results
`results/explainability_final_ensemble/naskh_rows.csv`, `naskh_groups.csv`, `naskh_edits.csv` ·
figures `figures/explainability_final_naskh_*.png`

### 9.9 Embedding map of the final ensemble — diagnostic
t-SNE of the features the ensemble's heads read (CLIP 512-d and DINOv2 1,536-d per checkpoint, each
block standardised and equally weighted), on the 240 holdout images, with the 1,011 development
images as contrast and the pretrained backbones as the "before fine-tuning" view. Perplexity 20, PCA
initialisation, seed 0, as on Dec 5. Silhouette in the full feature space: before fine-tuning CLIP
0.034, DINOv2 -0.011, ensemble 0.020; after, CLIP 0.309, DINOv2 0.101, ensemble 0.200; the 6-d
decision space 0.392. By style (fine-tuned ensemble): Kufic 0.305, Nasta'liq 0.268, Ruq'ah 0.214,
Thuluth 0.211, Diwani 0.115, Naskh 0.067. Among each image's ten nearest holdout neighbours, 37% of
those of Naskh images and 34% of those of Diwani images are Thuluth. The Dec 5 numbers (frozen -0.005,
fine-tuned 0.085) are for one DINOv2-224 model on 286 development images and are not comparable.
Code `code/14_embedding_tsne_clip_dino448.ipynb` · the plots (`tsne_holdout_frozen_vs_finetuned`,
`tsne_dev_and_holdout`, `styles_overlap`), `silhouette.csv`, `neighbourhood_matrix.csv` and
`features.npz` were saved to Drive (`MyDrive/EECE693_results/embeddings/`) and are inside the notebook
outputs; they are not yet separate files in this repository.

### 9.10 Inference demo — run on Colab (Dec 13), development-fitted calibration
`code/15_inference_demo.ipynb` takes any image through CRAFT text detection and automatic crop, the
ensemble, a calibrated confidence, and an answer / warn / abstain decision. It was re-run on Colab
on Dec 13 with all cells executed and the outputs saved in the notebook. **Its calibration is read
from `results/calibration-summary.csv` (§9.2): temperature 1.3553 and answer cutoff 0.7686, both
fitted on development data only; nothing is fitted on the holdout.** A check on 225 holdout images
(the 240 minus the 15 demo images) gives accuracy 93.3%, ECE 4.3% raw and 3.1% calibrated, and the
demo answers 88% of them with 96.0% of its answers right; the other 26 are warned or abstained, and 19
of those are right. These are holdout second-look numbers (nothing was tuned on them). On the 15
demo images the automatic crop is right on 13 (14 with the training crop): answer 10 (10 right),
warn 3 (2 right), abstain 2 (1 right). On all 240 scored holdout images the ensemble gets macro-F1
0.909 with the automatic crop and 0.921 with the training crop, and 32 automatic crops are flagged.
A check of the automatic crop on 100 DuwatBench images outside the holdout gave a median overlap with
the training crop of 0.59 (43% of images at 0.7 or more, 16% under 0.3), and 13 of the 100 crops were
flagged. The demo also scores
a few new images placed in a folder; those outputs are in the notebook only.

### 9.11 Failure modes of the 16 holdout errors (descriptive)
Results `results/failure-modes-holdout.md`, per-error table `results/failure-modes-holdout.csv`, figure
`figures/failure_modes_holdout.png`. Grouped by one reviewer's visual judgement, not an expert's: short word
or name in large display lettering 7, artistic layout or painted background 5, borderline with seeds
disagreeing 3, label looks doubtful 1. 13 of 16 are wrong in all three seeds and 11 are predicted Thuluth.
The abstention column uses the merged-seed calibration (T 1.3258, cutoff 0.7528), not the per-seed one
quoted in §9.2 as the report's calibration, so it catches 5 of 16 only under that choice.

### 9.12 HICMA as an external test set — descriptive
Code `code/16_hicma_external_evaluation.ipynb` (module `code/hicma_external_eval.py`) · results
`results/hicma-external-eval-results.md`, tables and per-image predictions `results/hicma_external_eval/`,
figures `figures/hicma_external_confusion_*.png`. The nine saved final checkpoints were scored on HICMA
line images for the four styles shared with DuwatBench; nothing was trained, calibrated or selected on
HICMA. After the duplicate and text-overlap filter 4,692 lines remain. Final ensemble: macro-F1 0.834
(page-bootstrap interval 0.737 to 0.882), accuracy 0.855. By source: Set1 (all four styles) 0.941,
Set3 (Naskh only) accuracy 0.960, Set2 (almost all Naskh) accuracy 0.642 with 524 of 1,473 Naskh lines
called Thuluth. HICMA's source and style are confounded and only 5 Kufic images survive the filter, so
read the source rows rather than the overall score.

### 9.13 Muharaf out-of-domain confidence audit — descriptive, no accuracy
Code `code/17_muharaf_external_evaluation.ipynb` (module `code/muharaf_ood_eval.py`) · results
`results/muharaf-ood-eval-results.md`, `results/muharaf_ood_eval/` (per-line predictions as a gzipped CSV).
All 22,092 public Muharaf line images were scored; there are no style labels, so no accuracy or F1.
Final ensemble: median confidence 0.800 on Muharaf against 0.997 on the DuwatBench holdout, 57.4% of
lines at or above confidence 0.76, predictions 72.7% Naskh and 26.7% Ruq'ah. Confidence is plain
maximum softmax, not the calibrated confidence of §9.2, and the 0.76 threshold is borrowed from the old
demo; the result shows lower confidence on unfamiliar material, not that the model detects it.

### 9.14 Inference memory and energy

On Dec 13, the six-member CLIP-224 and DINOv2-448 ensemble architecture was benchmarked on a Tesla T4
with fp16 autocast, using random inputs and fresh classification heads. Each batch size had three
20-second measurement runs. Peak PyTorch allocation was **5,034 MB** at batch 64 and **3,288 MB**
at batch 1. GPU board energy was **4.011 J/image** and **4.975 J/image**, respectively. Mean idle
board power was **30.1 W**. Timing and energy exclude loading and preprocessing.

See `code/19_efficiency_memory_energy.ipynb`, `results/efficiency-memory-energy.md`,
`results/efficiency-memory-energy.csv`, and `results/efficiency-memory-energy-repeats.csv`.

### 9.15 Learning curve and label noise — pending, not run
`code/20_learning_curve_label_noise.ipynb` uses the single DINOv2-224 reference model (not the final
ensemble) on the development folds only (5-fold grouped CV, seed 0; holdout untouched). It trains on
25, 50, 75 and 100% of each fold's training images (groups kept whole, nested, drawn style by style),
and with 0, 10 and 20% of training labels flipped to another style, scored on clean test labels.
Results will go to `results/learning-curve-label-noise-results.md` and `.csv`, which do not exist yet.

---

## 10. Open items and things the report must state

**Not done**
- Optional: a hand-labelled random sample of Muharaf lines, if an accuracy-style number is wanted
  (§9.13 has none).
- Ethics and cultural-heritage section; final report; presentation.
- Label-noise estimate. If pursued, review a **random** sample stratified by style, blind to the
  model's predictions, and report a disagreement rate. Do not relabel the model's errors and
  rescore — that raises the score by construction.

**To state in the report** (measured, but easy to lose)
- The holdout was scored once on Dec 5 and then looked at several more times: the final ensemble's
  score, the model comparison, calibration, robustness grid, blur second look, explainability and
  embedding map. All are second looks; nothing was tuned or selected on it.
- Headline numbers: 0.876 macro-F1 in cross-validation on development, 0.907 on the holdout (mean of
  three per-seed scores), 0.921 with the six checkpoints averaged first. The progress report's 0.74 is
  on an older split and is not comparable.
- The ensemble cannot be separated from DINOv2-448 alone when the seeds are merged (§9.1).
- How the CNN backbone learning rate of 1e-4 was chosen is not recorded. State it, and confirm it was
  not chosen from holdout results.
- The Naskh case study on the final ensemble used one seed pair of fold models (§9.8).
- The calibration gain is clear on development and not significant on the holdout (§9.2).  The demo uses the
  same development-fitted calibration (§9.10).
- The imbalance comparison is one seed (§9.5); the blur-trained models are a descriptive second look
  (§9.4).
- SHAP and LIME are favoured by a deletion-based faithfulness test (§7.1, §9.7).

**Housekeeping**
- `HANDOFF_EXPLANATION.md` was deleted from the root on Dec 13 (its content is in the README; it stays in git history).
- Notebook numbering is now one number per experiment (a clean notebook and its executed `_run` copy
  share a number). The embedding map was renumbered `11_` to `14_` and the inference demo `07_` to
  `15_` on Dec 13; the HICMA and Muharaf evaluations were added as `16_` and `17_` (they were
  numbered `09_` and `10_` in Colab, which collided with existing notebooks). The old root notebook `arabic_calligraphy_calibration.ipynb` was deleted (superseded
  by `code/13_calibration_final_ensemble.ipynb`); duplicate root copies of the Naskh-Thuluth
  mislabel write-up and sheet were deleted (the copies in `results/` and `figures/` stay).
- `colab_docs/` now includes `colab_09`, `colab_10`, `colab_13` and `colab_14` as well as the earlier
  documents. The geometry scripts of `colab_10` are also in `code/06_geometry_option1.ipynb` and
  `code/geom_*.py`.
- Merged with `main` on Dec 13; the notebook renumbering (01-06) and the `results/`, `data/`,
  `figures/` reorganisation are reconciled. Maria's and Tracy's branches were cut before this and
  will need the same merge.
