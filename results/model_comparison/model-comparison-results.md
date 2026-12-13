# Model comparison against the final 2-member ensemble (Part 2, Dec 13)

**Status (Dec 13, afternoon): complete.** Every model now has all its seeds in cross-validation, including the three DINOv2-448 seeds and the three-seed learning-rate check for the CNNs. Colab reported all 30 ensemble fold checkpoints (CLIP and DINOv2-448, seeds 0 to 2, five folds each) saved to Drive. The executed notebook is `code/notebooks/10_dec13_model_comparison_completed.ipynb` (all 11 cells ran). This replaces the first-round numbers, which used one DINOv2-448 seed.

## In plain words
The final ensemble (CLIP ViT-B/16 at 224 px plus DINOv2-base at 448 px, three seeds each) is the best model in cross-validation and on the holdout. Against the CNNs and against single CLIP or DINOv2-224 the gap is clear (every 95% interval excludes zero).

The honest caveat is the ensemble's lead over its own best member, DINOv2-448 alone. Averaging the per-seed scores, the ensemble is ahead by 2.5 points in cross-validation (interval excludes zero) and 3.4 points on the holdout (interval excludes zero). But when the three seeds of each side are merged into one prediction per image, DINOv2-448 alone scores 0.883 against the ensemble's 0.874 in cross-validation (difference +0.009, interval -0.006 to +0.025), and 0.905 against 0.921 on the holdout (difference -0.016, interval -0.057 to +0.016). Both intervals include zero. So with the seeds merged, the ensemble and DINOv2-448 alone cannot be told apart on this data. The ensemble is also slower: one CLIP plus one DINOv2-448 checkpoint takes 23.6 ms per image (DINOv2-448 alone 20.4 ms), and all six checkpoints take 70.7 ms.

A single DINOv2 at 224 px comes next. The CNNs (ResNet50, ConvNeXt-Tiny, ResNet18) are far behind: 21 to 28 points lower in cross-validation under the same recipe.

The CNNs were partly held back by a learning rate chosen for transformers. Raising only the backbone rate from 2e-5 to 1e-4 lifts ResNet50 to 0.715 and ConvNeXt-Tiny to 0.702 (three seeds each), up 5 and 11 points. They are still 13 to 15 points below a single DINOv2-224, so the ranking does not change. Under the shared recipe ConvNeXt-Tiny looks worse than ResNet18; with the higher rate it catches up to ResNet50, so do not read its shared-recipe number as a statement about the architecture. The report should say how the rate 1e-4 was chosen (it must not have been chosen from holdout results).

ResNet18 gives the same result with the final recipe and with the original two-stage recipe (0.623 both, five seeds each), so its weak score is not caused by the recipe.

The hardest styles for the CNNs are Naskh and Nasta'liq. For the ensemble the hardest is Naskh.

## Setup
- Same frozen split and grouped 5 folds as all earlier work (manifest sha256 b318ae3d... MATCH), crop fixes applied, 1,011 development images, 240 scored holdout images.
- Same recipe as the final model: AdamW, backbone 2e-5, head 1e-3, weight decay 0.05, OneCycle (pct_start 0.15), 8 epochs, batch 32 (16 at 448), balanced sampling with replacement, light augmentation, fp16; training seed 1000*seed+fold (cross-validation) and 1000*seed+5 (all-development models).
- Transformers: last 4 blocks plus final norm (CLIP also its projection). CNNs: the last stage (ConvNeXt stages[-1] plus head.norm; ResNet layer4), BatchNorm statistics frozen. Weights: convnext_tiny.fb_in1k, resnet50.tv_in1k, resnet18.tv_in1k.
- "ResNet18 original recipe": head only for 8 epochs at 1e-4, then layer4 at 1e-5 and head at 1e-4 for 10 epochs (dropout 0.25, weight decay 1e-4).
- Ensemble = mean of log-probabilities. Holdout ensemble uses the shared saved weights' probabilities (reproduced: argmax agreement 1.000 for all six checkpoints, macro-F1 0.9205).

## Cross-validation (development, out-of-fold macro-F1; the number to decide with)
Score per seed on the pooled out-of-fold predictions, then averaged over seeds (sd across seeds in brackets). Difference is against the ensemble with a paired group bootstrap (2,000 resamples), on the seeds both sides share.

| Model | Seeds | Macro-F1 (sd) | Balanced acc | Accuracy | Minus ensemble (95% CI) |
|---|---|---|---|---|---|
| Ensemble CLIP + DINOv2-448 | 3 | 0.876 (0.006) | 0.851 | 0.898 | - |
| DINOv2-base 224 | 3 | 0.849 (0.007) | 0.823 | 0.881 | -0.027 (-0.043 to -0.010) |
| DINOv2-base 448 (member) | 3 | 0.851 (0.004) | 0.825 | 0.886 | -0.025 (-0.040 to -0.010) |
| CLIP ViT-B/16 (member) | 3 | 0.827 (0.009) | 0.821 | 0.868 | -0.049 (-0.065 to -0.033) |
| ResNet50, backbone lr 1e-4 (side check) | 3 | 0.715 (0.018) | 0.685 | 0.795 | -0.162 (-0.195 to -0.133) |
| ConvNeXt-Tiny, backbone lr 1e-4 (side check) | 3 | 0.702 (0.014) | 0.710 | 0.775 | -0.174 (-0.209 to -0.138) |
| ResNet50 | 3 | 0.664 (0.019) | 0.661 | 0.756 | -0.212 (-0.246 to -0.179) |
| ResNet18 | 5 | 0.623 (0.009) | 0.654 | 0.704 | -0.251 (-0.286 to -0.216) |
| ResNet18 original recipe | 5 | 0.623 (0.011) | 0.648 | 0.708 | -0.248 (-0.282 to -0.216) |
| ConvNeXt-Tiny | 3 | 0.592 (0.009) | 0.643 | 0.670 | -0.284 (-0.321 to -0.246) |

Other paired differences: ConvNeXt-Tiny minus ResNet50 -0.072 (-0.103 to -0.040); ResNet50 lr 1e-4 minus 2e-5 +0.051 (+0.032 to +0.068); ConvNeXt-Tiny lr 1e-4 minus 2e-5 +0.110 (+0.086 to +0.134); ResNet50 lr 1e-4 minus DINOv2-224 -0.134 (-0.167 to -0.107); ConvNeXt-Tiny lr 1e-4 minus DINOv2-224 -0.147 (-0.180 to -0.114); ResNet18 final minus original recipe +0.000 (-0.010 to +0.010); DINOv2-448 minus DINOv2-224 +0.002 (-0.014 to +0.018); CLIP minus DINOv2-224 -0.022 (-0.044 to +0.000).

## Holdout (240 images, descriptive only; a further look at the holdout, nothing selected from it)

| Model | Seeds | Macro-F1, mean of seeds (sd) | 95% CI | All seeds averaged | Accuracy, all seeds | Minus ensemble (95% CI) |
|---|---|---|---|---|---|---|
| Ensemble CLIP + DINOv2-448 | 3 | 0.907 (0.011) | 0.860 to 0.946 | 0.921 | 0.933 | - |
| DINOv2-base 448 (member) | 3 | 0.874 (0.012) | 0.818 to 0.919 | 0.905 | 0.929 | -0.034 (-0.072 to -0.005) |
| CLIP ViT-B/16 (member) | 3 | 0.858 (0.031) | 0.794 to 0.907 | 0.857 | 0.892 | -0.049 (-0.092 to -0.014) |
| DINOv2-base 224 | 3 | 0.854 (0.007) | 0.797 to 0.903 | 0.875 | 0.892 | -0.053 (-0.085 to -0.023) |
| ResNet50, backbone lr 1e-4 (side check) | 3 | 0.778 (0.007) | 0.702 to 0.835 | 0.783 | 0.850 | -0.129 (-0.192 to -0.076) |
| ConvNeXt-Tiny, backbone lr 1e-4 (side check) | 3 | 0.764 (0.018) | 0.687 to 0.825 | 0.775 | 0.838 | -0.144 (-0.213 to -0.084) |
| ResNet50 | 3 | 0.720 (0.027) | 0.639 to 0.787 | 0.737 | 0.800 | -0.188 (-0.257 to -0.130) |
| ConvNeXt-Tiny | 3 | 0.692 (0.010) | 0.611 to 0.766 | 0.691 | 0.771 | -0.215 (-0.291 to -0.149) |
| ResNet18 | 5 | 0.654 (0.021) | 0.580 to 0.719 | 0.685 | 0.771 | -0.254 (-0.328 to -0.189) |
| ResNet18 original recipe | 5 | 0.650 (0.032) | 0.574 to 0.715 | 0.664 | 0.762 | -0.257 (-0.329 to -0.194) |

## Seeds merged into one prediction per image (the deployed way of using the ensemble)
Here the predictions of all seeds of one model are averaged first, then scored once. Differences are against the ensemble (paired group bootstrap).

| Model | Split | Macro-F1, seeds merged | Accuracy | Minus ensemble (95% CI) | Errors |
|---|---|---|---|---|---|
| Ensemble CLIP + DINOv2-448 | dev | 0.874 | 0.899 | - | 102 |
| DINOv2-base 448 (member) | dev | 0.883 | 0.903 | +0.009 (-0.006 to +0.025) | 98 |
| DINOv2-base 224 | dev | 0.848 | 0.881 | -0.026 (-0.048 to -0.003) | 120 |
| CLIP ViT-B/16 (member) | dev | 0.836 | 0.870 | -0.038 (-0.064 to -0.010) | 131 |
| ResNet50, backbone lr 1e-4 (side check) | dev | 0.731 | 0.809 | -0.143 (-0.180 to -0.107) | 193 |
| ConvNeXt-Tiny, backbone lr 1e-4 (side check) | dev | 0.708 | 0.785 | -0.166 (-0.208 to -0.128) | 217 |
| ResNet50 | dev | 0.687 | 0.773 | -0.187 (-0.230 to -0.146) | 229 |
| ResNet18 | dev | 0.667 | 0.742 | -0.207 (-0.246 to -0.168) | 261 |
| ConvNeXt-Tiny | dev | 0.595 | 0.671 | -0.279 (-0.321 to -0.236) | 333 |
| Ensemble CLIP + DINOv2-448 | holdout | 0.921 | 0.933 | - | 16 |
| DINOv2-base 448 (member) | holdout | 0.905 | 0.929 | -0.016 (-0.057 to +0.016) | 17 |
| DINOv2-base 224 | holdout | 0.875 | 0.892 | -0.046 (-0.090 to -0.002) | 26 |
| CLIP ViT-B/16 (member) | holdout | 0.857 | 0.892 | -0.063 (-0.120 to -0.015) | 26 |
| ResNet50, backbone lr 1e-4 (side check) | holdout | 0.783 | 0.850 | -0.138 (-0.215 to -0.071) | 36 |
| ConvNeXt-Tiny, backbone lr 1e-4 (side check) | holdout | 0.775 | 0.838 | -0.145 (-0.218 to -0.082) | 39 |
| ResNet50 | holdout | 0.737 | 0.800 | -0.183 (-0.262 to -0.112) | 48 |
| ResNet18 | holdout | 0.685 | 0.771 | -0.235 (-0.320 to -0.157) | 55 |
| ConvNeXt-Tiny | holdout | 0.691 | 0.771 | -0.230 (-0.313 to -0.152) | 55 |

## Per style, F1 on development (out-of-fold, mean over seeds)
| Style | Ensemble | DINOv2-224 | CLIP | ConvNeXt-T | ResNet50 | ResNet18 | ResNet18 orig. |
|---|---|---|---|---|---|---|---|
| Diwani | 0.868 | 0.844 | 0.842 | 0.635 | 0.696 | 0.647 | 0.655 |
| Kufic | 0.953 | 0.949 | 0.933 | 0.746 | 0.821 | 0.734 | 0.744 |
| Naskh | 0.777 | 0.744 | 0.722 | 0.438 | 0.494 | 0.495 | 0.484 |
| Nasta'liq | 0.867 | 0.797 | 0.792 | 0.420 | 0.472 | 0.448 | 0.445 |
| Ruq'ah | 0.868 | 0.846 | 0.765 | 0.549 | 0.656 | 0.617 | 0.608 |
| Thuluth | 0.924 | 0.915 | 0.910 | 0.763 | 0.846 | 0.797 | 0.803 |

## Per style, F1 on holdout (mean over seeds)
| Style | Ensemble | DINOv2-224 | CLIP | ConvNeXt-T | ResNet50 | ResNet18 | ResNet18 orig. |
|---|---|---|---|---|---|---|---|
| Diwani | 0.833 | 0.698 | 0.790 | 0.538 | 0.601 | 0.532 | 0.569 |
| Kufic | 1.000 | 0.980 | 0.990 | 0.866 | 0.895 | 0.880 | 0.856 |
| Naskh | 0.761 | 0.736 | 0.706 | 0.553 | 0.555 | 0.516 | 0.482 |
| Nasta'liq | 0.970 | 0.917 | 0.858 | 0.687 | 0.697 | 0.587 | 0.590 |
| Ruq'ah | 0.941 | 0.889 | 0.869 | 0.649 | 0.690 | 0.551 | 0.547 |
| Thuluth | 0.939 | 0.906 | 0.935 | 0.859 | 0.881 | 0.855 | 0.858 |

## Size and speed (Tesla T4, batch 64, fp16, preprocessing not included)
| Model | Parameters (M) | Trained (M) | ms per image |
|---|---|---|---|
| ResNet18 | 11.2 | 8.4 | 0.44 |
| ResNet50 | 23.5 | 15.0 | 1.26 |
| ConvNeXt-Tiny | 27.8 | 15.5 | 1.67 |
| CLIP ViT-B/16 224 | 86.2 | 28.7 | 3.15 |
| DINOv2-base 224 | 86.6 | 28.4 | 3.79 |
| DINOv2-base 448 | 86.6 | 28.4 | 20.42 |
| Ensemble, one CLIP + one DINOv2-448 | 172.8 | 57.1 | 23.6 |
| Ensemble, all six checkpoints | 518.4 | 171.4 | 70.7 |

## Where the outputs are
In this repository:
- `results/model_comparison/`: the summary tables (`dev_summary.csv`, `dev_per_seed.csv`, `dev_paired.csv`, `holdout_summary.csv`, `holdout_paired.csv`, `all_seeds_vs_ensemble.csv`, `per_style.csv`, `size_speed.csv`), the fold assignment (`cv_folds.csv`, `folds/manifest_frozen_with_folds.csv`), and every image's true style, predicted style and six probabilities per model and seed (`predictions/dev_oof_per_image.csv`, `predictions/holdout_per_image.csv`).
- `figures/model_comparison_macroF1.png` and `figures/model_comparison_confusions.png`.
- `code/notebooks/10_dec13_model_comparison_completed.ipynb`: the executed notebook.

On Google Drive (weights are too large for git; 30 ensemble fold checkpoints, 1.71 GB in total): seed-0 fold weights in the shared results folder under `fold_models/`, the final all-development weights under `weights/`, and the seed 1 and 2 fold weights in a separate Drive folder, `EECE693_fold_models_seeds12`. The raw per-fold probability arrays (`oof/`, `holdout_probs/`) are in `EECE693_Model_Comparison_Completed.zip` (not committed, because `.gitignore` excludes `.npy` files); the per-image prediction CSVs above hold the same information.
