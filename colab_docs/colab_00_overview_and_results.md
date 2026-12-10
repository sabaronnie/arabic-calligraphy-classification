# Colab documentation: overview, order of steps, results (Dec 5)

Notebook: Untitled10.ipynb (https://colab.research.google.com/drive/1nb6r7t3S5_9QAJWfxect5hC9CvznQJMY), T4 GPU, Python 3.13. IMPORTANT: the notebook holds only ONE code cell that I overwrote for every step, so the notebook itself does not keep the code. The code of each step is stored in the project files colab_01 to colab_04. Nothing is saved to Drive; /content/work is lost when the runtime is deleted (a plain disconnect/reconnect and "Restart session" kept the files, but the runtime has disconnected after idling about 30 minutes).

Reliability of the stored code: colab_02 and colab_03 hold the scripts as run. colab_01 describes the data preparation (script not preserved verbatim). colab_04 was rewritten from the working scripts after the fact (analysis, near-duplicate check, robustness) and, for the one-shot holdout run (section 9), is only a specification of the cell, not the full text. Before anyone relies on colab_04 to reproduce the numbers, re-run it and compare with final_results_and_analysis.md.

## Order of steps (re-run top to bottom to rebuild everything; all seeds are fixed)
1. Data prep (colab_01): download DuwatBench at the pinned revision, decode, hash, normalise transcriptions, make union-box crops. Output: /content/work/duwat.parquet, meta.csv, crops/.
2. Groups, crop overrides, holdout, folds, freeze (colab_01): output manifest_frozen.csv (sha256 b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f), holdout_ids.json, folds.json, crop_overrides.csv, protocol.md, near_dup_check.json.
3. Frozen features + linear probes + metadata baseline (colab_02): feats_*.npy, cv_frozen_probe.csv.
4. HOG+SVM and ResNet18 configs A/B/C under CV (colab_03): cv_neural.csv, oof_*.npy.
5. Fine-tune DINOv2-base and CLIP last 4 blocks (colab_03): cv_vit_ft.csv, oof_dinov2b_ft4_*.npy, oof_clipb16_ft4_*.npy.
6. Out-of-fold error analysis, temperature scaling, abstention (colab_04, section 6): errors_all_seeds.csv, temperature_dinov2b.json (T = 1.534).
7. Near-duplicate embedding check across the holdout boundary (colab_04, section 7): holdout_nn_cosine.csv.
8. Corruption robustness (colab_04, section 8): cv_robustness.csv.
9. One-shot holdout run (colab_04, section 9): holdout_final.json, holdout_probs_*.npy. DONE ONCE; do not run again with new choices.
10. Holdout summary: bootstrap over groups, calibration check, abstention thresholds (colab_04, section 10).
Results of steps 6-10: see final_results_and_analysis.md.

## Fixed settings
- Dataset: MBZUAI/DuwatBench rev 11d15cb19b53917977a96bde81f190442e4d424b, 1,252 single-style images (20 mixed-label excluded).
- Crops: union of annotated boxes (xywh) + 8% margin, max side 1024; 3 crops under 1% of the image area use the full image.
- Groups (union-find on identical normalised transcription, same source URL, identical sha256/dHash): 564 groups, largest 52.
- Holdout: 241 images, StratifiedGroupKFold(5, shuffle, seed 2026) fold 0. Dev: 1,011 images, 5-fold StratifiedGroupKFold with seeds 0-4 frozen, seeds 0-2 used.
- Model input: crop letterboxed to 224x224 (pad colour (124,116,104)).
- Known deviation: old test-set groups are not excluded from the new holdout (old split manifest unavailable).
- Near-duplicate caveat: 24 holdout images have a dHash neighbour (Hamming <= 6) in dev, mostly different-style false matches. The embedding check (step 7) found 5 holdout images with cosine >= 0.95 to a dev image; removing them leaves the holdout scores essentially unchanged.

## Results (dev set, 3 seeds x 5 grouped folds)
| Model | macro-F1 (SD) | balanced acc | accuracy | runs |
|---|---|---|---|---|
| DINOv2-base, last 4 blocks fine-tuned | 0.841 (0.027) | 0.821 | 0.875 | 15 |
| CLIP ViT-B/16, last 4 blocks fine-tuned | 0.810 (0.032) | 0.805 | 0.862 | 15 (14 at first writing; check cv_vit_ft.csv) |
| DINOv2-base frozen + logistic regression | 0.714 (0.046) | 0.714 | 0.800 | 15 |
| CLIP ViT-B/16 frozen probe | 0.709 (0.033) | 0.715 | 0.780 | 15 |
| DINOv2-small frozen probe | 0.689 (0.042) | 0.695 | 0.778 | 15 |
| ViT-B/16 (IN-21k) frozen probe | 0.654 (0.042) | 0.650 | 0.743 | 15 |
| ConvNeXt-Tiny frozen probe | 0.626 (0.046) | 0.629 | 0.726 | 15 |
| ResNet18 config C (balanced sampling, aug) + layer4 | 0.622 (0.037) | 0.645 | 0.708 | 15 |
| ResNet18 config A (class weights, no aug) + layer4 | 0.606 (0.046) | 0.634 | 0.696 | 15 |
| ResNet18 config B (class weights, aug) + layer4 | 0.604 (0.050) | 0.640 | 0.684 | 15 |
| ResNet50 frozen probe | 0.569 (0.043) | 0.576 | 0.686 | 15 |
| HOG (8,100 features) + LinearSVM | 0.405 (0.038) | 0.456 | 0.539 | 15 |
| ResNet18 classifier only (A / B / C) | 0.318 / 0.304 / 0.316 | - | - | 15 |
| Metadata only (size, aspect, colour; random forest) | 0.309 (0.039) | 0.297 | 0.584 | 15 |
Majority-class accuracy on dev: 0.554.

Paired macro-F1 differences (resampling the 15 folds; coarse, folds overlap across seeds):
- DINOv2 ft minus CLIP ft +0.030 [0.018, 0.043]; DINOv2 ft minus its frozen probe +0.127 [0.109, 0.145]; CLIP ft minus its probe +0.101 [0.085, 0.117]; DINOv2 ft minus ResNet18 C +0.219 [0.201, 0.236].
- ResNet18 C vs A +0.017 [-0.007, 0.042]; C vs B +0.019 [-0.004, 0.042]; B vs A -0.002 [-0.017, 0.014] (all ties). Adding layer4: +0.29 (A), +0.31 (C).
- Frozen screen: DINOv2-base vs CLIP +0.005 [-0.021, 0.032] (tie); vs ViT-B/16 +0.060; vs ConvNeXt-Tiny +0.087; vs ResNet50 +0.145.

## Results on the locked holdout (241 images, scored once, 3 seeds each, trained on all 1,011 dev images)
| Model | macro-F1 |
|---|---|
| CLIP ViT-B/16 fine-tuned | 0.862 |
| DINOv2-base fine-tuned | 0.861 (seeds 0.867 / 0.870 / 0.848; group-bootstrap 95% CI [0.805, 0.906]) |
| ResNet18 config C + layer4 | 0.671 |
| HOG + LinearSVM | 0.398 |
| Metadata random forest | 0.370 |
- DINOv2 minus CLIP: -0.001 [-0.037, 0.038] (tie on the holdout; on dev DINOv2 was ahead by 0.030). DINOv2 minus ResNet18: +0.190 [0.125, 0.263].
- Per-style holdout F1 (DINOv2 ft): Kufic 0.980, Thuluth 0.914, Ruq'ah 0.896, Nasta'liq 0.890, Naskh 0.778, Diwani 0.711.
- Calibration: temperature 1.534 cut dev ECE 0.053 -> 0.019 but did not help on the holdout (0.050 -> 0.051). Abstention: at a calibrated confidence >= 0.76 the model answers 80.8% of holdout images with 95.9% accuracy.
- Robustness (seed-0 fold models, clean macro-F1 0.845): only strong blur (sigma 3, -0.105) and heavy noise (sd 0.2, -0.060) hurt noticeably; moderate blur, JPEG and contrast changes cost under 0.03.
Details, caveats and the error analysis are in final_results_and_analysis.md.

## Deviations from the old setup in the ResNet18 re-run
Hue shift and JPEG compression augmentation not reproduced; epochs fixed (8 + 10) instead of early stopping on validation; no checkpoint selection on the scored fold.

## Pitfalls met while driving Colab through the built-in browser
- Browser pane must stay visible, otherwise Colab stops executing cells (page visibility "hidden").
- Re-launching a background thread twice creates duplicate jobs that fight for the 2 CPUs; Runtime > Restart session cleans them without deleting files.
- Newer transformers returns an output object from CLIPModel.get_image_features; use image_embeds / pooler_output.
- df.style is pandas' Styler; use df['style'].
