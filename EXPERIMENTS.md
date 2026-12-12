# Experiment index

Every experiment run on this project, what it asked, what it found, and where the code and
numbers live. Ordered by theme, roughly chronological within each.

**Protocol, fixed before any experiment and never changed:** DuwatBench rev
`11d15cb19b53917977a96bde81f190442e4d424b`, 1,272 rows, 20 mixed-label rows excluded, 1,252
single-style images in 564 groups. Holdout = fold 0 of `StratifiedGroupKFold(5, seed 2026)`,
241 images. Dev = the remaining 1,011, evaluated by 5-fold grouped CV at seeds 0, 1, 2.
Headline metric macro-F1. Manifest sha256
`b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f`.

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
factor

---

## 2. Configuration search and the final ensemble

### 2.1 Config sweep — adopted
Five configs: `base224`, `d224_b8`, `d224_ep15`, `d448_b4`, `c224_b4`.
Code `claude/colab_07_rebuild_prep_and_experiment_lib_code.md`,
`claude/colab_08_extra_configs_ensemble_and_colab_helpers_code.md` · results
`claude/old_configs_rerun_results.md`, `claude/accuracy_experiments_results.md`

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
used only to confirm.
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

- **Muharaf** — 1,644 pages, 36,311 lines, 19th-21st century, with transcriptions and writer tags
  but no style labels; everyday handwriting rather than calligraphy. Usable only as an
  out-of-domain abstention check.
- **Khayyat & Elrefaei** — 2,653 images, 37 manuscript classes, six styles. Confirmed not
  publicly available.
- **Calliar** — online stroke dataset; the alignment notebook's fitted transform came out as the
  identity, suggesting its images are renderings of its own strokes. No six-way style labels.
- **HattSet-12** — expert-annotated across twelve styles, released late 2026,
  github.com/ugrkilc/HattNet. Not tested; the strongest future-work candidate.
- **Kaoudja nine-style set** — roughly 180-195 images per style, including ~190 Naskh.
- **RuFa** (Kaggle) — 150 Ruq'ah and 149 Nasta'liq; targets classes already at 0.929 and 0.970.

---

## 9. Open items

- One holdout image is unaccounted for: every holdout confusion matrix sums to 240, not 241.
- Label-noise estimate. If pursued, review a **random** sample stratified by style, blind to the
  model's predictions, and report a disagreement rate. Do not relabel the model's errors and
  rescore — that raises the score by construction.
- `HANDOFF_EXPLANATION.md` is still at the repository root though its content is in the README.
- **`colab_docs/` is missing two step documents.** `colab_09_hicma_experiment_code.md` and
  `colab_10_geometry_features_code.md` exist only in the project docs. Neither loses code — 09's
  scripts are in `code/` (`hicma_prep.py`, `hicma_exp.py`) and 10's are embedded in
  `code/06_geometry_option1.ipynb` — but the explanatory text that went with them is not in the
  repository.
- Merged with `main` on Dec 13; the notebook renumbering (01-06) and the `results/`, `data/`,
  `figures/` reorganisation are now reconciled. Maria's and Tracy's branches were cut before
  this and will need the same merge.
