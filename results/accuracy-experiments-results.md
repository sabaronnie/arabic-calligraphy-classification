# Accuracy-improvement experiments (Dec 5-6): dev CV only

Repo copy of the Project doc `claude/accuracy_experiments_results.md`. Index entries: EXPERIMENTS.md §2.1 (config sweep) and §2.1a (augmentation and input preprocessing). Transforms are described exactly in README §6 and implemented in `code/lib.py` (`light_aug`, `strong_aug`, the `gray` option and the config table).

Holdout NOT touched. Setup: dev images (1,011), grouped 5-fold on the frozen manifest (restored exactly twice after Colab wipes, sha256 b318ae3d... verified, see colab_06 and colab_07), per-fold macro-F1 averaged over the 5 folds. Runner for the Dec 5 table = colab_05 section 15; runner for the Dec 6 tables = colab_07 (lib.py) plus colab_08 (extra configs and ensemble code). DINOv2-base unless noted; head Dropout(0.1)+Linear, head lr 1e-3, AdamW wd 0.05, OneCycle, balanced sampling, light augmentation, fp16.

Noise level: re-running the original DINOv2 224 px / last 4 blocks recipe on seed 0 gave 0.832 on Dec 5 and 0.836 on Dec 6, versus 0.841 in the very first run (GPU nondeterminism and library versions). On the same machine with the same seeds the Dec 6 numbers reproduced to the third decimal after a full rebuild. Differences below about 0.01 are not distinguishable on one seed.

## Dec 5: seed-0 results (5 folds)
| Config | macro-F1 | accuracy | sec/fold |
|---|---|---|---|
| DINOv2 224 px, last 4 blocks, 8 ep (baseline) | 0.832 | 0.867 | 44 |
| CLIP ViT-B/16 224 px, last 4 blocks | 0.823 | 0.862 | 37 |
| DINOv2 224, last 4 blocks, lr 4e-5 | 0.838 | 0.874 | 48 |
| DINOv2 224, all 12 blocks, lr 1e-5 | 0.842 | 0.873 | 85 |
| DINOv2 224, last 8 blocks | 0.851 | 0.876 | 67 |
| DINOv2 224, last 4 blocks, 15 epochs | 0.852 | 0.885 | 88 |
| DINOv2 448 px, last 4 blocks, batch 16 | 0.859 | 0.887 | 212 |
| DINOv2-large 224, last 4 blocks | 0.775 | 0.846 | 119 |
- These seed-0 gains for 448 px, 15 epochs and 8 blocks turned out NOT to hold up on seeds 1-2 (see the Dec 6 confirmation below). DINOv2-large was clearly worse (0.775); with only 4 of 24 blocks trained it is not a fair test of a larger model, and it was not pursued.

## Dec 6: augmentation, input preprocessing and line-level crops (3 seeds, dev CV, code in colab_07)
All at 224 px, last 4 blocks, 8 epochs, seeds 0, 1, 2 on the frozen folds. Macro-F1 of the pooled dev out-of-fold predictions per seed, averaged over the 3 seeds, with a paired group-bootstrap difference against the baseline (resampling the dev groups, same resample for both models).
| Config | seed 0 | seed 1 | seed 2 | mean of 3 | diff vs base | 95% CI |
|---|---|---|---|---|---|---|
| base224 (baseline) | 0.836 | 0.849 | 0.852 | 0.8499 | - | - |
| gray224 (grayscale input at train and test) | 0.844 | 0.844 | 0.866 | 0.8560 | +0.006 | -0.004 to +0.015 |
| strong224 (random-resized crop, channel shuffle, grayscale, strong colour/gamma jitter, invert, blur, noise) | 0.835 | 0.864 | 0.833 | 0.8496 | -0.000 | -0.016 to +0.015 |
| lines224_k4 (line crops, at most 4 per image, per-image log-prob average) | 0.830 | 0.847 | 0.829 | 0.8386 | -0.011 | -0.026 to +0.003 |
| lines224_k4u (line crops + whole-text crop for multi-line images) | 0.837 | 0.841 | 0.837 | 0.8426 | -0.007 | -0.020 to +0.007 |
| lcn224 (local contrast normalisation, 1 channel), seed 0 only | 0.828 | - | - | - | - | - |
Reading: none of these ideas beats the baseline with confidence. Grayscale is nominally ahead (+0.006) with an interval that includes zero. Strong augmentation is exactly level. Line crops are nominally worse, also within noise. Per the protocol rule (A beats B only if the paired CI is above 0), the baseline stays.
Line-crop table facts: 1,252 images, 1,595 line crops, 206 whole-text crops for images with more than one line; 1,051 of 1,272 images have one box, 221 have more (max 27). Per-crop ids = <image_id>__L<j> or __U; crops inherit the parent image's group, holdout flag and folds.

## Dec 6: confirmation of the Dec 5 single-model gains and the CLIP + DINOv2 ensemble (3 seeds, dev CV, code in colab_08)
Same metric as above (pooled dev OOF macro-F1 per seed, mean of 3, paired group bootstrap vs base224, 300 resamples). Ensembles = geometric mean of the members' probabilities per seed.
### Single models
| Config | seed 0 | seed 1 | seed 2 | mean of 3 | diff vs base | 95% CI |
|---|---|---|---|---|---|---|
| base224 | 0.8403 | 0.8524 | 0.8571 | 0.8499 | - | - |
| d224_b8 (last 8 blocks) | 0.8726 | 0.8461 | 0.8411 | 0.8533 | +0.003 | -0.011 to +0.018 |
| d224_ep15 (15 epochs) | 0.8479 | 0.8501 | 0.8343 | 0.8441 | -0.006 | -0.019 to +0.006 |
| d448_b4 (448 px, batch 16) | 0.8553 | 0.8524 | 0.8568 | 0.8548 | +0.005 | -0.012 to +0.019 |
| c224_b4 (CLIP ViT-B/16 alone) | 0.8195 | 0.8141 | 0.8468 | 0.8268 | -0.023 | -0.048 to -0.002 |
Reading: none of the single-model variants beats the baseline. The seed-0 gain of 8 blocks (0.873) came from a lucky seed (seeds 1-2: 0.846, 0.841); 15 epochs is slightly worse; 448 px is a stable +0.005 but within noise and 5x slower. CLIP alone is worse than DINOv2.
### Ensembles
| Ensemble | seed 0 | seed 1 | seed 2 | mean of 3 | diff vs base | 95% CI |
|---|---|---|---|---|---|---|
| CLIP + base224 | 0.8701 | 0.8649 | 0.8723 | 0.8691 | +0.019 | +0.004 to +0.033 |
| CLIP + d224_b8 | 0.8789 | 0.8703 | 0.8720 | 0.8737 | +0.024 | +0.009 to +0.041 |
| CLIP + d224_ep15 | 0.8685 | 0.8712 | 0.8629 | 0.8675 | +0.018 | +0.001 to +0.033 |
| CLIP + d448_b4 | 0.8837 | 0.8744 | 0.8746 | 0.8776 | +0.028 | +0.012 to +0.044 |
| DINOv2 x4 (base, b8, ep15, 448) | 0.8679 | 0.8592 | 0.8649 | 0.8640 | +0.014 | +0.002 to +0.024 |
| all 5 models | 0.8718 | 0.8754 | 0.8772 | 0.8748 | +0.025 | +0.013 to +0.038 |
| CLIP + 448 + b8 | 0.8773 | 0.8815 | 0.8764 | 0.8784 | +0.028 | +0.014 to +0.045 |
Reading: every ensemble that contains CLIP has a paired CI above zero versus the single baseline, on all three seeds, so the gain is real and not a seed artefact: about +0.02 to +0.03 macro-F1 (0.850 -> 0.870-0.878). Two DINOv2 variants alone gain much less (+0.014). The best combos (CLIP + 448, CLIP + 448 + b8, all 5) are within noise of each other (0.875-0.878), so pick by cost, not by the last decimal. Caveat: the combos were chosen after seeing dev results, so the very best figure is slightly optimistic; the choice among them is not a tuned hyperparameter, but the final number must come from the untouched holdout, evaluated once.

## Open items at the time of writing (since done)
- Crop fixes from the crop-fixer HTML: reviewed, no effect (EXPERIMENTS §2.2).
- Final model decided and scored once on the holdout (EXPERIMENTS §2.3).
- Not run: line crops at 448 px, grayscale inside the ensemble, label review, Optuna tuning.
