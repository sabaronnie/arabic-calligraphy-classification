# Geometry features (Option 1): first real run, Dec 12 (colab_10 notebook, T4, completed with no errors)

Setup check: the rebuilt split matched the frozen manifest (sha256 b318ae3d...). Baselines reproduced the earlier project numbers on dev, 3 seeds x 5 grouped folds: base224 0.850, CLIP c224_b4 0.827, ens224 (CLIP + DINOv2 geometric mean) 0.870 (+0.020 vs base224, CI +0.004 to +0.035). The locked holdout was not touched.

## Result
- Geometry features alone (about 40 image-only measurements, gradient-boosted trees): macro-F1 0.661 (stroke set) and 0.663 (all features), against 0.167 for chance. So there is real style signal, strongest for Thuluth (0.83) and Kufic (0.70), weakest for Naskh (0.53).
- Late fusion with the ensemble ens224 (0.8696): fuseS 0.8693 (-0.0003, CI -0.006 to +0.006), fuseA 0.8678 (-0.0018), fixed-weight w=0.5 variants 0.8700 (+0.0004) and 0.8711 (+0.0015, CI -0.010 to +0.013). No improvement, all intervals straddle zero.
- Fusion with the single DINOv2 base224 (0.8499): fuseS 0.8540 (+0.004), fuseA 0.8551 (+0.005), CIs about -0.007 to +0.017. Small, not distinguishable from zero, and smaller than what the CLIP ensemble gives by itself (+0.020).
- Weight chosen inside each training split was mostly 0 to 0.3 for ens224, i.e. the inner selection also found little value.
- Per style (descriptive, 3 seeds, not tested): the w=0.5 fusion raised Nasta'liq from 0.859 to 0.879/0.888 and lowered Kufic from 0.948 to 0.93. Do not present this as a finding without a test; it is one of six styles, looked at after the fact.
- Single features with the largest AUC for the confused pairs are mostly amount-of-ink measures (skeleton length, ink fill, ink fraction), which may reflect text density and crop as much as pen shape.

## Why it likely did not help
The preview of 24 crops (work/geom_preview448.png) shows the ink/skeleton extraction is clean on plain-background images but on many real DuwatBench images it also traces backgrounds, frames, ornaments, textures and stains (gold-on-black plaques, marbled paper, patterned borders). The features are therefore noisy exactly where the images are hard.

## Calliar check (caveat)
On 100 aligned Calliar pairs (67 trusted) the same extractor's skeleton matches the real pen strokes with F1 0.995 at 2 px tolerance (0.994 over all 100). That only shows the extractor is correct on clean, stroke-rendered images; it does not validate it on DuwatBench photographs, where the preview shows it is not clean. Calliar has no style labels and is not used for training.

## What can be claimed
Stroke geometry measured from the image carries style information on its own (0.66), but adds no reliable gain once a good image model or the CLIP+DINOv2 ensemble is used. This is consistent with the earlier HICMA result: extra data or features that the image models already capture do not help. Weights (30 fold models, fp16 fine-tuned layers + heads, 1.75 GB) and all outputs were saved to Drive (EECE693_geometry_option1).

## Open point
A cleaner ink mask (segmenting the calligraphy from background and ornament) could make the geometry features meaningful on real images; untested.

## Note on code location
The [geometry notebook](../../code/notebooks/06_geometry_option1.ipynb) contains the experiment code and saved outputs, including the fold checkpoint helpers. The [geometry scripts](../../code/experiments/geometry/) contain feature extraction, fusion, and the Calliar alignment check.

The fusion weight was chosen using image predictions that were out of fold for each image. Some models that produced those predictions had trained on images from the fold used to evaluate fusion, which can make the estimated gain optimistic.
