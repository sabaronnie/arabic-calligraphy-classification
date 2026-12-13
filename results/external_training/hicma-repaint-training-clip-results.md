# Repainted HICMA as training data, CLIP ViT-B/16 @224 (development cross-validation)

Code `code/notebooks/18_hicma_training_clip_member.ipynb`, run 2026-12-13 (torch 2.14.1+cu130, transformers 5.24.1).

Setup: frozen split, 1,011 development images, 5 grouped folds, seeds 0-2. The holdout was not trained on or scored. CLIP recipe: last 4 blocks, 8 epochs, batch 32. Crops are the original union crops without the manual crop fixes, as in the DINOv2 test, so the baseline need not equal the CLIP-224 score of the Dec 13 model comparison (0.827, with crop fixes). HICMA lines are repainted per fold from training-fold images only, are never test rows, and get half of the sampling mass of each style they cover.

HICMA lines used: 218 Diwani, 255 Naskh, 797 Thuluth (DINOv2 test: 218 Diwani, 255 Naskh, 797 Thuluth).

## Macro-F1

| config | macro-F1 (mean of 3 seeds) | seeds 0 / 1 / 2 | difference vs baseline | 95% interval | reading |
|---|---|---|---|---|---|
| baseline | 0.8274 | 0.8203 / 0.8150 / 0.8468 |  |  | reference |
| hx_rp | 0.8130 | 0.8169 / 0.8144 / 0.8076 | -0.0144 | -0.0337 to +0.0051 | no detectable difference |
| hx_rp_dn | 0.8310 | 0.8437 / 0.8247 / 0.8246 | +0.0036 | -0.0111 to +0.0194 | no detectable difference |

The interval is a paired bootstrap over transcription/source groups (1,000 resamples), with the difference averaged over seeds.

## Per-style recall (mean of 3 seeds)

| style | dev images | baseline | hx_rp | hx_rp_dn |
|---|---|---|---|---|
| Diwani | 197 | 0.883 | 0.868 | 0.834 |
| Kufic | 63 | 0.915 | 0.884 | 0.915 |
| Naskh | 84 | 0.718 | 0.730 | 0.734 |
| Nasta'liq | 47 | 0.766 | 0.780 | 0.801 |
| Ruq'ah | 60 | 0.744 | 0.772 | 0.744 |
| Thuluth | 560 | 0.901 | 0.877 | 0.912 |

## Per-style F1 (mean of 3 seeds)

| style | dev images | baseline | hx_rp | hx_rp_dn |
|---|---|---|---|---|
| Diwani | 197 | 0.839 | 0.818 | 0.819 |
| Kufic | 63 | 0.935 | 0.918 | 0.940 |
| Naskh | 84 | 0.722 | 0.701 | 0.724 |
| Nasta'liq | 47 | 0.793 | 0.778 | 0.813 |
| Ruq'ah | 60 | 0.766 | 0.764 | 0.777 |
| Thuluth | 560 | 0.909 | 0.899 | 0.912 |

## Naskh and Thuluth confusions (3 seeds pooled)

| config | Naskh called Thuluth | Thuluth called Naskh |
|---|---|---|
| baseline | 47 | 43 |
| hx_rp | 32 | 65 |
| hx_rp_dn | 35 | 46 |

## DINOv2-224 reference (Dec 12, not re-run here)

| config | macro-F1 | difference vs baseline | 95% interval |
|---|---|---|---|
| baseline | 0.8499 |  |  |
| hx_rp | 0.8340 | -0.0160 | -0.0294 to -0.0031 |
| hx_rp_dn | 0.8438 | -0.0062 | -0.0189 to +0.0048 |

## Limits

This covers the CLIP-224 member on its own. It does not test DINOv2-448 or the two-model ensemble.
