

Start here: EXPERIMENTS.md indexes every experiment, its result, and where its code and numbers live.
Status of the final model (CLIP 224 + DINOv2 448 ensemble) as of Dec 13: section 13 below.

Folders
- code/            Pipeline (prep.py, lib.py, ensemble_analysis.py, final.py) and the numbered notebooks 01-13
                   (01-06 data and training; 07-13 the Dec 13 checks of the final model, see section 13),
                   crop_fixer.html, and stage_scripts/ = runnable code extracted from the original Colab docs 02-05.
- colab_docs/      The original Colab step documents colab_00 to colab_06 verbatim, plus notes for colab_07/08
                   and the later code documents (colab_09 to colab_14, explainability).
- results/         One write-up per experiment. EXPERIMENTS.md says which belongs to what.
- data/            Inputs and review artefacts: crop_fixes.json, manual_duplicates.csv, pixel_hashes.csv.
- figures/         Confusion matrices, SHAP overlays and example sheets referenced from results/.

Order to rebuild from scratch on a Colab T4
1. code/05_main_ensemble_training_and_testing.ipynb (downloads the dataset, rebuilds groups + frozen split, checks sha256 = MATCH, builds arrays, trains the final ensembles and scores them on the holdout).
2. code/04_model_and_crop_selection.ipynb (dev CV, seeds 0-2, of the baseline, CLIP and DINOv2 448 / 8-block members on original and fixed crops). Two uses: the effect of the crop fixes (`compare_fix`), and the model and ensemble comparison (`ens_table`: each single model and the CLIP+DINOv2 224, CLIP+DINOv2 448 and CLIP+448+8-block ensembles vs the DINOv2 baseline, with paired group-bootstrap CIs, on each crop version).
3. Older stage scripts (frozen probes, HOG/ResNet18, first fine-tune runs, error analysis, robustness) are in code/stage_scripts and only needed to reproduce the Dec 5 tables.

Caveats
- Keep the Colab tab visible while jobs run. Upload the project zip to /content in Colab and run the setup cell, which unzips it to /content/arabic-calligraphy-classification and works from its root. Generated files go to work/ in the project folder, which is erased when the runtime is recycled; copy results out.
- The two incomplete stage scripts (04d one-shot holdout run, 05b old demo) were deleted on Dec 13; the holdout run is `code/final.py` and the demo is `code/15_inference_demo.ipynb`.
- The holdout was scored once on Dec 5; any new model scored on it is a second look.
- The final ensemble training on all dev images and its holdout scoring are written and have been run
  (code/05_main_ensemble_training_and_testing.ipynb, code/final.py).
- Large files are not in git: `.gitignore` excludes `*.npy`, `*.npz`, `*.pt`, `*.zip` and `*.parquet`,
  except the three small explainability map files in `results/explainability_final_ensemble/`. The raw
  per-fold probability arrays of the model comparison are in `EECE693_Model_Comparison_Completed.zip`
  (not committed); `results/model_comparison/predictions/*.csv` hold the same per-image information.
  The embedding-map plots exist only inside `code/14_embedding_tsne_clip_dino448.ipynb` and on Drive.

---

## EECE 693: Arabic calligraphy style classification (DuwatBench) - full handoff explanation

This document explains everything that has been done, why, what the numbers mean, what went wrong, and what is left. The code is in `code/`, the original Colab step documents are in `colab_docs/`.

---

### 1. One-paragraph summary

We classify images of Arabic calligraphy into six styles (Thuluth, Diwani, Naskh, Kufic, Ruq'ah, Nasta'liq) on DuwatBench. The earlier evaluation leaked near-duplicate images between train and test, so we rebuilt it: images that share a transcription, source or file hash are grouped, and every split keeps groups together (1,011 dev images, 241 locked holdout images). On that clean protocol, fine-tuning the last 4 blocks of DINOv2-base gives 0.841 macro-F1 on dev cross-validation and 0.861 on the holdout (CLIP ViT-B/16 gives 0.810 and 0.862). Over Dec 5-6 we tried to improve on that with augmentation, grayscale and contrast-normalised input, line-level crops, more blocks, more epochs, 448 px input and a larger model. None of the single-model changes beat the baseline with confidence. Ensembling CLIP with DINOv2 did: 0.869 to 0.878 macro-F1 on dev against 0.850 for the single baseline (same measure), with the improvement's confidence interval above zero on every variant. (Status at Dec 6. The final ensemble was later scored on the holdout and checked in depth on Dec 13: see section 13.)

### 2. The problem and the data

- Task: single-label classification into six styles from an image of calligraphy.
- Data: MBZUAI/DuwatBench, pinned revision 11d15cb19b53917977a96bde81f190442e4d424b. 1,272 rows; 20 have mixed style labels and are excluded, leaving 1,252.
- Class counts (total): Thuluth 706, Diwani 224, Naskh 103, Kufic 80, Ruq'ah 75, Nasta'liq 64. Majority guess gets 55.4% accuracy on dev, so accuracy alone is misleading and macro-F1 is the main metric.
- Each image has annotated text boxes (xywh), the transcription, and a source URL. 1,051 of 1,272 images have one box; 221 have more (max 27).
- Crop used as the model input: union of all boxes plus an 8% margin (max side 1024 px); three crops covering under 1% of the image fall back to the full image. The crop is letterboxed to a square (224 px, or 448 px for some runs) with a fixed grey-brown pad colour (124, 116, 104).
- Known problem: some crops are misformed (box too tight, text continuing outside). A crop-fixer tool was built so you can correct them (section 9).

### 3. The evaluation protocol (why it matters)

Near-identical images (same transcription written twice, same source page, same or visually identical file) were landing in both train and test in the earlier work, inflating scores. The fix:

1. **Groups.** Union-find over four keys in this order: normalised transcription, source URL, sha256 of the file, dHash of the image. Result: 564 groups (largest 52, 457 singletons). Transcription normalisation removes diacritics and tatweel, unifies alef forms and alef maksura, strips punctuation, collapses whitespace.
2. **Locked holdout.** StratifiedGroupKFold(5, shuffle, seed 2026), fold 0: 241 images, group-disjoint from the rest. 146 Thuluth, 27 Diwani, 19 Naskh, 17 Kufic, 17 Nasta'liq, 15 Ruq'ah.
3. **Dev set.** The other 1,011 images, with 5-fold StratifiedGroupKFold for seeds 0-4 (frozen); seeds 0-2 are used for comparisons.
4. **Freeze.** manifest_frozen.csv with sha256 b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f. After each Colab wipe the whole thing was rebuilt from the dataset and the hash matched exactly (twice), so all results use identical splits.
5. **Decision rule.** One model beats another only if the paired group-bootstrap 95% CI of the macro-F1 difference is above zero; otherwise the simpler or cheaper model wins.

Disclosed deviations: old test-set groups were not excluded from the new holdout (the old split manifest is unavailable); our groups (564) differ slightly from the earlier report (582); 24 holdout images have a dHash neighbour in dev (mostly false matches); one holdout image, 5_124.jpg, is the same image as dev 1_34.jpg (found by the manual duplicate review; their transcriptions differ only by alef wasla, so they were not grouped) and is left out of holdout scoring from Dec 10 on (240 images; `HOLDOUT_EXCLUDE` in lib.py, the split is unchanged); an embedding check found 5 holdout images with cosine ≥ 0.95 to a dev image, and removing them leaves holdout scores unchanged.

### 4. Chronology: what was done, in order

**Stage A - baselines and frozen features (Dec 5).** Extracted frozen features from six backbones (ResNet50, ConvNeXt-Tiny, ViT-B/16 IN-21k, DINOv2-small, DINOv2-base, CLIP ViT-B/16) and fitted logistic regression under grouped CV. Also a metadata-only random forest (size, aspect, colour) to test for shortcuts. Result: self-supervised and CLIP features beat supervised ImageNet ones (DINOv2-base 0.714, CLIP 0.709, ResNet50 0.569); metadata alone gets 0.309, so only a weak shortcut. Code: colab_02.

**Stage B - classical and CNN baselines (Dec 5).** HOG + LinearSVM (0.405) and ResNet18 configs A/B/C re-run on the new protocol (0.60 to 0.62 with layer4 unfrozen). These reproduce the old setup on clean splits. Code: colab_03 section 4.

**Stage C - fine-tuning transformers (Dec 5).** Last 4 blocks + final norm of DINOv2-base and CLIP ViT-B/16, new linear head, 8 epochs, balanced sampling, light augmentation. Dev macro-F1: DINOv2 0.841, CLIP 0.810. This was the big jump (+0.13 over frozen). Code: colab_03 section 5.

**Stage D - error analysis, calibration, robustness, near-duplicate check (Dec 5).** Most errors are Thuluth/Diwani confusions (both ways) and Naskh/Ruq'ah labelled Thuluth. 73 of 1,011 dev images are wrong in all three seeds. Temperature scaling (T = 1.534) improved dev calibration but not holdout calibration. The model is robust to moderate blur, JPEG and contrast changes, but strong blur (-0.105) and heavy noise (-0.060) hurt. Code: colab_04 sections 6-8, 10.

**Stage E - the one-shot holdout scoring (Dec 5).** All final candidates were trained on all 1,011 dev images and scored once on the holdout: DINOv2 0.861 (CI 0.805-0.906), CLIP 0.862, ResNet18 0.671, HOG 0.398, metadata 0.370. DINOv2 and CLIP are tied there. Per-style F1 for DINOv2: Kufic 0.98, Thuluth 0.91, Ruq'ah 0.90, Nasta'liq 0.89, Naskh 0.78, Diwani 0.71. Code: colab_04 section 9 (specification only; see caveat in section 8).

**Stage F - visualisations and demo (Dec 5).** Attention maps, t-SNE of embeddings, a persistent-error contact sheet and a small Gradio demo that abstains when confidence is below 0.76. Code: colab_05 sections 11-14.

**Stage G - accuracy-improvement round 1 (Dec 5, evening).** Seed-0 screen on dev only: 8 blocks 0.851, 15 epochs 0.852, 448 px 0.859, all 12 blocks 0.842, lr 4e-5 0.838, DINOv2-large (4 of 24 blocks) 0.775, against a rerun baseline of 0.832. A CLIP+DINOv2 ensemble reached about 0.87 on seed 0. These were single-seed results, so they needed confirmation. Code: colab_05 section 15.

**Stage H - Colab wipe and rebuild (Dec 5 and Dec 6).** The runtime was recycled twice, losing all intermediate files. The exact grouping recipe was recovered by search until the rebuilt manifest hashed identically (details in colab_06: bilinear dHash, specific alef handling, union order), then the pipeline was rebuilt as `prep.py` and `lib.py` (colab_07/08), and results reproduced to the third decimal.

**Stage I - data-side ideas (Dec 6).** You proposed (1) augmentation for coloured and noisy backgrounds and (2) one data row per crop/line with parent ids so splits stay clean. Both were built and tested with 3 seeds:
- Per-crop table: ids `<image_id>__L<j>` and `<image_id>__U`; every row inherits its parent image's group, holdout flag and folds; at most 4 largest lines per image; each image keeps equal total weight in training; predictions per image are averaged over its crops (log-probabilities), so scoring stays per image.
- Augmentation variants, grayscale, local contrast normalisation (details in section 6).
- Result: nothing beat the baseline (section 5).

**Stage J - confirmation of the round-1 gains and the ensemble (Dec 6).** 8 blocks, 15 epochs, 448 px and CLIP alone, 3 seeds each on the rebuilt machine, plus ensembles with paired bootstrap CIs. The seed-0 gains did not hold; the CLIP+DINOv2 ensemble did (section 5).

**Stage K - crop fixer (Dec 6).** An HTML tool with automatic flagging so you do not need to review all 1,272 crops (section 9).

### 5. Results

#### 5.1 Main table

| Model | Dev macro-F1 | Dev acc | Holdout macro-F1 | Holdout acc |
|---|---|---|---|---|
| DINOv2-base ft (last 4 blocks) | 0.841 | 0.875 | 0.861 | 0.882 |
| CLIP ViT-B/16 ft | 0.810 | 0.862 | 0.862 | 0.898 |
| ResNet18 + layer4 | 0.622 | 0.708 | 0.671 | 0.750 |
| DINOv2-base frozen + LR | 0.714 | 0.800 | not scored | not scored |
| HOG + LinearSVM | 0.405 | 0.539 | 0.398 | 0.552 |
| Metadata random forest | 0.309 | 0.584 | 0.370 | 0.676 |

This table is the Dec 5 single-model state; the final ensemble's numbers are in section 13.

Dev numbers are the mean over 3 seeds x 5 grouped folds (mean of per-fold F1). Holdout numbers are the mean of 3 seeds trained on all dev images. The Dec 6 comparison tables below use a slightly different measure (pooled out-of-fold macro-F1 per seed, averaged over seeds), which gives 0.850 for the same baseline.

#### 5.2 Accuracy experiments (Dec 5-6, dev only, pooled OOF macro-F1 mean of 3 seeds, paired group bootstrap vs baseline)

| Change | Mean macro-F1 | Diff vs baseline (95% CI) | Verdict |
|---|---|---|---|
| Baseline: DINOv2 224 px, last 4 blocks, 8 epochs | 0.850 | - | |
| Grayscale input | 0.856 | +0.006 (-0.004, +0.015) | Tie |
| Strong augmentation | 0.850 | 0.000 (-0.016, +0.015) | Tie |
| Local contrast normalisation (seed 0 only) | 0.828 | not tested | Not pursued |
| Line crops (up to 4 per image) | 0.839 | -0.011 (-0.026, +0.003) | Tie or worse |
| Line crops + whole-text crop | 0.843 | -0.007 (-0.020, +0.007) | Tie |
| Last 8 blocks | 0.853 | +0.003 (-0.011, +0.018) | Tie (seed-0 gain 0.873 was luck) |
| 15 epochs | 0.844 | -0.006 (-0.019, +0.006) | Tie or worse |
| 448 px, batch 16 | 0.855 | +0.005 (-0.012, +0.019) | Tie, 5x slower |
| CLIP alone | 0.827 | -0.023 (-0.048, -0.002) | Worse |
| DINOv2-large, last 4 blocks (seed 0) | 0.775 | not tested | Worse; unfair test |
| Ensemble CLIP + baseline | 0.869 | +0.019 (+0.004, +0.033) | Better |
| Ensemble CLIP + 448 px | 0.878 | +0.028 (+0.012, +0.044) | Better |
| Ensemble CLIP + 448 px + 8 blocks | 0.878 | +0.028 (+0.014, +0.045) | Better |
| Ensemble of all 5 models | 0.875 | +0.025 (+0.013, +0.038) | Better |
| Ensemble of 4 DINOv2 variants, no CLIP | 0.864 | +0.014 (+0.002, +0.024) | Better, smaller |

Per-seed scores for the ensembles with CLIP were 0.863-0.882 on all three seeds. Ensembles are geometric means of the members' probabilities.

#### 5.3 Why the input-side ideas did not help (hypotheses, not tested)
- Train and test images share the same noisy backgrounds, and DINOv2 features are already fairly robust, so simulated noise adds little.
- Only 221 of 1,272 images have more than one text box, so line crops change the input for ~17% of the data; layout carries style information that a single line loses.
- 448 px gave only +0.005, so resolution is not the bottleneck.
- Ensemble gains with near-zero input-side gains point to model-specific errors on genuinely ambiguous pairs and possibly some noisy labels.

#### 5.4 About augmentation and "extra data"
Augmentation here runs on the fly: each epoch every training image is randomly altered, so across 8 epochs a model sees about 8 versions of each image. The set of distinct images stays at about 800 per fold. It adds variety, not new information. Saving augmented copies in the dataset would be equivalent unless built with expensive transforms (for example pasting text onto new backgrounds); if saved, each copy needs a parent id (for example `<image_id>__A3`) that inherits the parent's group and folds so it can never cross a split. That export was proposed, not built.

### 6. Transforms used (exact)

**Preprocessing, all configs:** crop to union of boxes + 8% margin; resize longest side to 224 (448) px, bicubic; letterbox on a (124,116,104) canvas; normalise with ImageNet (DINOv2) or CLIP mean/std. Nothing but this and normalisation at test time.

**Light augmentation (baseline, training only):** brightness, contrast, saturation each scaled by a random factor in 0.8-1.2; random grayscale (p 0.15); 5x5 binomial blur (p 0.15); Gaussian noise sd 0.02 (p 0.15). No flips, rotations or geometric changes (calligraphy is directional).

**Strong augmentation:** random-resized crop keeping 70-100% of the area with mild aspect change; channel shuffle (p 0.5); grayscale (p 0.3); brightness 0.7-1.3, contrast 0.6-1.4, saturation 0.5-1.5; gamma 0.7-1.4; invert (p 0.1); blur (p 0.3); noise sd 0.01-0.08 (p 0.4).

**Gray:** convert to luminance at train and test time. **LCN:** grayscale, subtract a 5 px Gaussian local mean, divide by local std + 0.05, clip to ±3, rescale to 0-255, mid-grey pad.

**Line crops:** one crop per annotated box with an 8% margin; boxes under 8 px skipped; at most the 4 largest per image; optional whole-text crop for images with more than one line; image-level prediction = mean of log-probabilities over its crops.

**Not tried:** flips, rotations, perspective warps, pasting text on new backgrounds, mixup/CutMix, test-time augmentation.

### 7. Training recipe (baseline, for reference)
DINOv2-base (CLS and mean patch token concatenated, 1,536 features) or CLIP ViT-B/16 image embedding (512). Last N transformer blocks plus final norm trainable (N = 4 unless stated) at lr 2e-5; new head Dropout(0.1)+Linear(…→6) at lr 1e-3; AdamW, weight decay 0.05; OneCycle schedule with 15% warm-up; 8 epochs; batch 32 (16 at 448 px); balanced sampling with replacement; fp16; seed 1000*seed + fold. About 45 s per fold on a T4 (DINOv2 224), 40 s (CLIP), 210 s (448 px).

### 8. How reliable are the numbers?
Reliable for ranking, moderately reliable as absolute values (about ±0.03 macro-F1).
- The same recipe on seed 0 gave 0.832, 0.836 and 0.841 on different days (GPU nondeterminism); differences under about 0.01 mean nothing.
- The 3 seeds reshuffle the same 1,011 images, so they are not independent samples; intervals come from bootstrapping groups.
- The holdout has only 241 images (15-27 in each small class); one image moves a class recall by 4-7 points. The holdout scoring higher than dev is probably sampling luck.
- The ensemble members were chosen after looking at dev results, so the top figure is slightly optimistic, though the gain over baseline is consistent on all seeds.
- The Dec 5 holdout cell (colab_04 section 9) is a specification, not the exact text that ran, so it cannot be re-run to the same decimals. The earlier two-model ensemble figure (0.859) was read from a screenshot.
- Some persistent errors may be ambiguous or mislabelled images.
- **The holdout has been looked at once.** Any later model scored on it (for example the ensemble) is a second look and must be labelled as such in the report.

### 9. Tools built
- **crop_fixer.html** (code/): a local page for correcting misformed crops. It auto-flags 184 suspect crops (93 high priority, 91 "maybe") using seven reasons: text may continue outside the crop, more text-like detail outside than inside, little detail inside, very wide, very tall, tiny crop with whole image used, annotation box outside the image. You correct crops and export `crop_fixes.json` (image id to [x0, y0, x1, y1]); apply it with `stage_arrays(res, overrides=...)` in `prep.py`. Not yet tested against the real dataset API from the sandbox.
- **Demo** (colab_05 section 14): Gradio app for the old single DINOv2 model, abstains below calibrated confidence 0.76. The demo for the final ensemble is `code/15_inference_demo.ipynb` (CRAFT crop, ensemble, calibrated confidence, abstain); it has been run on Colab and reads its calibration (T 1.3553, cutoff 0.7686) from `results/calibration-summary.csv`, fitted on development data only (see EXPERIMENTS.md section 9.10).
- **Spreadsheet artifact** from earlier in the project (not updated since Dec 6).

### 10. Problems met and how they were fixed
- **Colab runtime recycled** (Dec 5 and Dec 6): all files lost. Fix: recover the exact grouping recipe until the sha256 matched; rebuild with `prep.py`; save code in project docs. Nothing was saved to Drive; do that next time.
- **Wrong "predicted" label in the persistent-error table:** the first version averaged class indices across seeds; fixed to the majority label (73 images, breakdown in colab_05 section 11).
- **Seed-0 gains that did not replicate** (8 blocks, 15 epochs, 448 px): caught by running 3 seeds with paired bootstrap before trusting them.
- **Browser-driven Colab quirks:** hidden pane throttles Colab and shows false "disconnected" dialogs; code inserted into a cell is limited to 20,000 characters; calls time out at about 45 s, so jobs run in background threads; wrapper indents code (use dedent). Details in colab_07/08 notes.
- **Newer transformers:** CLIPModel.get_image_features returns an object; use the vision model's pooler output and projection.

### 11. What is left (in order)
*Status Dec 13: this list is the Dec 6-10 plan. Items 1-4, 10 and 12 are done; what is left now is in section 13.*

1. [DONE] You finish reviewing flagged crops and send `crop_fixes.json`.
2. [DONE] **Validate `crop_fixes.json` before using it (A5).** Check that every image id exists, every box lies inside its image with x0 < x1 and y0 < y1, and no id appears twice. Count how many fixes fall in dev and how many in the holdout, and record both counts. (crop_fixer.html has not been tested against the real dataset API; see section 9.)
   *Status Dec 9:* `crop_fixes.json` received (184 flagged crops reviewed, 35 edited). File-level checks pass: boxes in order, inside the stated image size, at least 8 px, no duplicates. One edit (naskh38.jpg) has a mixed label and is outside the 1,252-image study, so it is skipped. Checks that need the dataset (ids, image sizes, row index, dev/holdout membership) run in `code/04_model_and_crop_selection.ipynb`, cell 2.
3. [DONE] Rebuild arrays at 224 and 448 px with the fixes; note which fixed images are in the holdout; rerun the baseline and ensemble members on the same seeds.
   *Status Dec 9:* written, not yet run: `code/04_model_and_crop_selection.ipynb` and `code/crop_fixes.py`. Fixed arrays are saved as `img224_fix` and `img448_fix` next to the originals, and the fixed configs are `<config>_fix`, so original and fixed runs coexist and are compared pairwise (`compare_fix`, `ens_table`). `prep.stage_arrays` gained a `tag` argument and a `union_crop` helper; its output is unchanged.
   *Status Dec 10:* run on seeds 0-2; results in `model-and-crop-fix-results.md` (all ties).
4. [DONE] **Leakage-inflation run (C1).** Train the baseline (DINOv2 224, last 4 blocks) on a plain StratifiedKFold over dev that ignores groups, with the same seeds, and compare it with the grouped-CV score. The gap measures how much the old protocol inflated results and gives section 3 a headline number. About 11 min on a T4.
5. [REMOVE] **Ensemble weights and combining rule (B3).** Using the saved out-of-fold predictions (no GPU), compare equal vs tuned member weights and averaging log-probabilities (current) vs probabilities. Tune weights in nested CV (fit on 4 folds, score on the 5th) so the comparison is not optimistic. Keep equal weights unless the paired group-bootstrap CI says otherwise (decision rule, section 3).
6. [REMOVE] **Selection-aware CV for the ensemble (A2).** Repeat the whole choice of ensemble (which members, and the B3 weights if any) inside each outer fold: choose on 4 folds, score on the 5th, rotate. Report this score next to the 0.869-0.878 figures; the difference estimates the optimism noted in section 8. No GPU.
7. **Explain why the ensemble works (B1).** From the out-of-fold predictions: CLIP/DINOv2 disagreement rate, correlation of their errors, and per class the images the ensemble fixes and breaks relative to DINOv2 alone. This tests the hypothesis in section 5.3 and is material for the report's discussion. No GPU.
8. Confirm the final ensemble members (leading choice: CLIP 224 + DINOv2 448, optionally + DINOv2 8 blocks), using steps 5-7.
9. **Lock the final choice before the second look (A1).** Write a short `final_choice.md`: ensemble members, seeds, combining rule and weights, crop version used for the holdout (with or without fixes), and the metrics to be reported. Commit it to git before any holdout scoring; the commit time is the proof that the choice came first.
10. [DONE] Write and run the final-training cell (all 1,011 dev images, 3 seeds); score the holdout without 5_124.jpg (240 images, `lib.data()['hom']`) exactly as locked in step 9 and label it the second look.
11. [DONE] **Finish the incomplete scripts (D2).** Done by deleting them on Dec 13: the holdout run is `code/final.py`, the demo for the final ensemble is `code/15_inference_demo.ipynb` (run on Colab, development-fitted calibration).
12. [DONE] Back up outputs before the next recycle (Drive needs an approval click from you in Colab).
13. Restart report and slides once the final number exists.
14. [DONE] Remove anything unused in stage_scripts (the other nine scripts are complete and kept).

Optional: whole-image + line-crop feature fusion; line crops at 448 px; label review of the 73 persistent errors; more seeds per ensemble member; test-time augmentation; class-prior adjustment for macro-F1; a third model family (SigLIP or EVA-CLIP); LoRA or layer-wise learning rates; extra calligraphy data if licences allow. Hyperparameter tuning with Optuna was postponed by you.

### 12. File map of this package

| Path | What it is |
|---|---|
| README.md | This file: package index, run order and the handoff explanation |
| EXPERIMENTS.md | Index of every experiment: question, result, status, and paths to its code and results |
| code/prep.py | Metadata, groups, frozen split (sha256 check), 224/448 arrays, per-crop table, crop overrides |
| code/lib.py | Fine-tuning, augmentations, line crops, CV queue, bootstrap summaries, ten configs |
| code/ensemble_analysis.py | Ensembles with paired CIs |
| code/final.py | Final training of the ensemble members on all dev images, holdout scoring of the two ensembles, saved weights (load_member / predict_ensemble), confusion matrices, model card (05_main_ensemble_training_and_testing.ipynb section 3) |
| code/04_model_and_crop_selection.ipynb | Notebook: apply crop fixes, quick (seed 0) and full (3 seeds) comparison, Drive backup; it embeds crop_fixes.py (validate crop_fixes.json, fixed configs, fixed-vs-original and ensemble-vs-baseline tables) |
| code/01_explore_hicma.ipynb | Exploration of the HICMA dataset (styles, sources, image shapes, duplicates, page groups, overlap with DuwatBench) |
| data/crop_fixes.json | Your crop corrections (Dec 9) |
| data/manual_duplicates.csv, data/pixel_hashes.csv | Manual duplicate review (Nov 26) converted to image ids; applied by `prep.manual_duplicates()`. Write-up in results/duplicate-review.md |
| results/crop-fix-results.md | Seed-0 results: fixed vs original crops |
| results/accuracy-experiments-results.md | Config sweep, augmentation, grayscale, line-crop and ensemble tables with per-seed numbers and intervals (dev CV) |
| results/model-and-crop-fix-results.md | 3-seed results (Dec 10): fixed vs original crops |
| code/05_main_ensemble_training_and_testing.ipynb | Notebook: data preparation, then final training and holdout test of the two ensembles |
| code/crop_fixer.html | Crop-fixing tool with auto-flagging |
| code/stage_scripts/ | Runnable files extracted from colab_02 to colab_05 (frozen probes, HOG/ResNet18, ViT fine-tune, error analysis, near-duplicate check, robustness, error table, demo) |
| colab_docs/colab_00 ... colab_06 | The original Colab step documents, verbatim |
| colab_docs/colab_07_and_08_... | Notes that went with prep.py, lib.py and the extra configs |
| colab_docs/colab_11_..., explainability-code.md, naskh-explainability-code.md | Later code documents (HICMA repaint, explainability) |
| results/ | One write-up per experiment; see EXPERIMENTS.md for the map |
| figures/ | Confusion matrices and SHAP overlay sheets referenced from results/ |
| code/15_inference_demo.ipynb | Demo of the final ensemble on new images (run on Colab; uses the development-fitted calibration) |
| code/16_hicma_external_evaluation.ipynb, code/hicma_external_eval.py | Final checkpoints scored on HICMA line images for the four shared styles (inference only) |
| code/17_muharaf_external_evaluation.ipynb, code/muharaf_ood_eval.py | Final checkpoints scored on 22,092 Muharaf lines: confidence and predicted-style mix, no labels |
| results/hicma-external-eval-results.md, results/hicma_external_eval/, figures/hicma_external_confusion_*.png | HICMA external results, tables, per-image predictions, confusion matrices |
| code/18_hicma_training_clip_member.ipynb | Repainted HICMA as training data with CLIP-224 instead of DINOv2-224, development folds only (pending, not run; will write results/hicma-repaint-training-clip-results.md) |
| code/19_efficiency_memory_energy.ipynb | Executed Tesla T4 inference memory and energy benchmark for report section V-H, with summary and repeat-level results in results/efficiency-memory-energy* |
| results/muharaf-ood-eval-results.md, results/muharaf_ood_eval/ | Muharaf results; the per-line predictions are a gzipped CSV (pandas reads it directly) |
| results/failure-modes-holdout.md, results/failure-modes-holdout.csv, figures/failure_modes_holdout.png | The 16 holdout errors grouped by failure mode |
| code/07_background_removal_audit.ipynb | Otsu thresholding audit of all crops |
| code/08_robustness_grid.ipynb, code/08_robustness_grid_run.ipynb, code/robustness_grid.py | Blur, JPEG, contrast and noise grid on the holdout |
| code/09_blur_aug_second_look.ipynb, code/09_blur_aug_second_look_run.ipynb, code/blur_aug_second_look.py | Blur-augmented retraining, descriptive second look |
| code/10_dec13_model_comparison_completed.ipynb | Ensemble against its members, CNNs and other seeds (executed) |
| code/11_dec13_explainability_run_executed.ipynb | Explainers, input edits, ensemble disagreement and the Naskh case study on the final ensemble (executed) |
| code/14_embedding_tsne_clip_dino448.ipynb | Embedding map and silhouette scores of the final ensemble (executed) |
| code/12_class_imbalance_run.ipynb | Four imbalance treatments on the final recipe |
| code/13_calibration_final_ensemble.ipynb | Development-fitted temperature scaling and abstain cutoff (executed) |
| results/explainability_final_ensemble/, results/model_comparison/ | CSV outputs and per-image predictions of the two notebooks above |
| results/calibration-results.md, model-comparison-results.md, robustness-grid-results.md, blur-aug-second-look-results.md, class-imbalance-results.md, bg-removal-audit-results.md | Dec 13 write-ups |

---

### 13. Dec 13 update: the final model, checked

**The final model** is CLIP ViT-B/16 @224 + DINOv2-base @448, three seeds each, six checkpoints averaged by log-probability, trained on all 1,011 development images.

**Headline numbers**
- 0.876 macro-F1 in 5-fold grouped cross-validation on the development set (mean of three seeds).
- 0.907 macro-F1 on the 240 scored holdout images (mean of three per-seed scores; 95% interval 0.860 to 0.946), and 0.921 with the six checkpoints averaged first. The holdout is a second look; nothing was tuned or selected on it.
- The 0.74 in the progress report is on an older split and cannot be compared with these.

**What was added on Dec 13** (full results and numbers in EXPERIMENTS.md section 9)
1. Model comparison: the ensemble beats CLIP, DINOv2-224 and the CNNs with intervals clear of zero. With the seeds merged it cannot be separated from DINOv2-448 alone.
2. Calibration: temperature fitted on development only (T 1.3553, answer cutoff 0.7686). Clear gain on development, not significant on the holdout. This is the calibration to use in the report and the demo.
3. Robustness grid: only strong blur hurts. A blur-augmented retraining fixes most of it at a small, not significant cost on clean images; the final model was not changed.
4. Class imbalance: no detectable difference between balanced sampling, no treatment, class-weighted loss and focal loss (one seed).
5. Background-removal audit: Otsu damages 22.7% of crops, which supports not binarising.
6. Explainability on the final ensemble: SHAP, LIME and Grad-CAM compared, holdout SHAP on every image, input edits, and ensemble disagreement. The model reads letter shapes; padding and colour matter little.
7. Naskh case study on the final ensemble: 61 of 84 development Naskh images read correctly; 12 of the 14 earlier-flagged images are still wrong.
8. Embedding map: silhouette 0.020 before fine-tuning and 0.198 after; Naskh and Diwani overlap Thuluth most.
9. Failure modes: the 16 holdout errors grouped by eye (short display-lettering words 7, artistic or painted layouts 5, seeds disagreeing 3, doubtful label 1); descriptive, one reviewer.
10. HICMA as an external test set (four shared styles, 4,692 lines after the overlap filter): final ensemble macro-F1 0.834, accuracy 0.855; Set1 0.941, Set3 (Naskh only) accuracy 0.960, Set2 (almost all Naskh) accuracy 0.642 with 524 of 1,473 Naskh lines called Thuluth. Source and style are confounded, so read the source rows.
11. Muharaf (22,092 handwritten lines, no style labels, so no accuracy or F1): median confidence 0.80 against 0.997 on the DuwatBench holdout; predictions are 72.7% Naskh and 26.7% Ruq'ah. Lower confidence on unfamiliar material, not proof of out-of-domain detection.
12. Inference demo run on Colab with the development-fitted calibration (T 1.3553, cutoff 0.7686): on 225 holdout check images ECE 4.3% raw to 3.1% calibrated, answers 88% with 96.0% right; 13 of 15 demo images right.

**What is left**
- Ethics and cultural-heritage section, final report, presentation.
- Housekeeping: merging `main` into the teammates' branches.

**To state in the report:** the holdout was looked at several times after the one-shot score; the ensemble versus DINOv2-448 caveat; how the CNN learning rate of 1e-4 was chosen (not recorded); the Naskh study used one seed pair; the calibration gain is not significant on the holdout; the imbalance comparison is one seed.
