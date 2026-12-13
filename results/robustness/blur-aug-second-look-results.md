# Blur-augmented second look: results (Dec 13, 2026)

**Status: a descriptive second look at the 240 scored holdout images. It does not replace the final model, and nothing here was tuned on the holdout.**

## What was done

The two members of the final model, CLIP ViT-B/16 at 224 (last four blocks) and DINOv2-base at 448 (last four blocks), were retrained on all 1,011 dev images with one change: stronger blur augmentation. Each training image is blurred with probability 0.5, with the blur strength drawn between 0.5 and 4 pixels (measured on a 224 input, and doubled for the 448 input so it covers the same fraction of the image). The original light augmentation stays on top, and the optimizer, schedule, sampling and number of epochs are the final recipe unchanged. This was done for seeds 0, 1 and 2, one after another, and each seed's weights and holdout predictions were copied to Drive as soon as that seed finished (folder `EECE693_blur_aug_second_look`).

Each new model was compared with the current final model of the same seed, on the same 240 holdout images, clean and at blur strengths 1, 2, 3, 4 and 6. The same comparison was run for JPEG, contrast and noise on seed 0 only. Before anything was trained, the six current models were reloaded and reproduced their saved holdout predictions exactly (100% agreement for every model), so the baseline is the real final model and not a stand-in.

Training was fast on a Colab T4: about 45 seconds for the CLIP member and about 280 seconds for the DINO member, per seed.

## The short answer

The blur gain is large and shows up in every seed. The cost on clean images is small, about one point for the ensemble, and it is not clearly different from noise on this holdout, but it points downward and it is not evenly spread across seeds. That is the trade, and it is your call.

## Blur, ensemble (both members together), macro-F1, mean of the three seeds

On clean images the score goes from 0.909 to 0.898, a change of minus 0.011 (95% interval from minus 0.038 to plus 0.012, so it includes zero). At the lightest blur (1) it is also 0.909 to 0.898. At blur 2 it goes from 0.858 to 0.875, a plus 0.017 whose interval also includes zero. From blur 3 on the gain is clear: 0.727 to 0.836 at blur 3 (plus 0.109, interval 0.048 to 0.172), 0.634 to 0.788 at blur 4 (plus 0.154, interval 0.091 to 0.225), and 0.426 to 0.703 at blur 6 (plus 0.277, interval 0.212 to 0.342). The intervals come from resampling the holdout's image groups 1,000 times, pairing the two models on the same resample.

Seed by seed for the ensemble, clean goes 0.901 to 0.897 (seed 0), 0.918 to 0.890 (seed 1) and 0.907 to 0.907 (seed 2). So seed 1 is the one that loses almost three points on clean, and seed 2 loses nothing. At blur 3 the three seeds gain 0.122, 0.128 and 0.077. At blur 6 they gain 0.177, 0.352 and 0.301. Every seed improves at blur 3, 4 and 6.

## Each member on its own, mean of the three seeds

CLIP at 224 alone: clean 0.858 to 0.855 (no real change), blur 3 from 0.598 to 0.761, blur 6 from 0.303 to 0.563. DINO at 448 alone: clean 0.874 to 0.887 (slightly up, interval includes zero), blur 3 from 0.724 to 0.847, blur 6 from 0.402 to 0.662. So the clean cost shows up in the ensemble more than in either member. I do not have an explanation for that, and with three seeds and 240 images I would not read more into it.

## Other corruptions (seed 0 only, ensemble)

JPEG compression is unaffected at every quality level (differences of at most 0.006, well inside the noise). Added noise improves: 0.877 to 0.895 at the mildest level and 0.820 to 0.861 at the heaviest, with only the heaviest interval clearly above zero. Lower contrast is about a point worse at some levels (for example 0.888 to 0.876 at contrast 0.3) and the intervals include zero everywhere. So the stronger blur augmentation did not buy robustness to blur at the expense of the other corruptions, but the contrast numbers lean slightly the wrong way and that is one seed only.

## Which styles change (ensemble, mean of three seeds)

At blur 6 the current models fall apart in a specific way: they call 43% of the blurred images Naskh, when only about 8% of the holdout is Naskh, and they call only 22% of them Thuluth, when 60% of the holdout is Thuluth. That is why their Thuluth recall collapses to 0.32 and their Nasta'liq and Ruq'ah recall to 0.31 and 0.24, while their Naskh recall looks good (0.84), because they are guessing Naskh so often. After blur training, at blur 6 Thuluth recall is 0.87, Nasta'liq 0.57 and Ruq'ah 0.58, and the Naskh share of predictions falls to 12%. The price is on Naskh recall, which goes from 0.84 to 0.65 at blur 6 (and from 0.77 to 0.70 at blur 3). Kufic is about the same at blur 6 (0.80 to 0.78). On clean images the per-style recalls are almost identical for the two versions.

## Caveats

- This is a descriptive look at a 240-image holdout; the small classes have only 15 to 27 images each (Diwani 27, Kufic 17, Naskh 19, Nasta'liq 17, Ruq'ah 15, Thuluth 145), so single per-style numbers are noisy.
- The current models are the saved originals; the blur-augmented models are retrained. My dev image ordering and the GPU's non-determinism differ from the original training run, so some of every difference is retraining noise. The spread of the three current seeds on clean (0.901 to 0.918 for the ensemble) shows how big that noise is: about plus or minus one point.
- The blur strength is stated in pixels of a 224 input and doubled at 448, the same scaling as the robustness grid. Other choices would change the numbers a little.
- The original light blur stays in the augmentation, so the images are blurred slightly more often than the new setting alone suggests.
- JPEG, contrast and noise are seed 0 only. Clean and blur use all three seeds.
- The third ensemble member (DINO at 224, eight blocks) is not part of this comparison, only the two-member ensemble above.
- The corruptions are applied to the model-ready letterboxed inputs, not to the original photographs.

## Files

The [notebook](../../code/notebooks/09_blur_aug_second_look_run.ipynb) includes logs from the [experiment script](../../code/experiments/robustness/blur_aug_second_look.py), with figures generated from the saved CSVs.
Results: `results/robustness/blur-aug-second-look-summary.csv` (macro-F1, accuracy and flip rate for every model, seed and condition, plus the mean of seeds), `results/robustness/blur-aug-second-look-paired-bootstrap.csv` (differences with intervals), `results/robustness/blur-aug-second-look-per-style-ensemble.csv` (ensemble per-style recall, F1 and predicted share; mean of seeds for clean and blur, seed 0 for the rest), `results/robustness/blur-aug-second-look-run-info.json`, `results/robustness/blur-aug-second-look-run-log.txt`.
Figures: `figures/blur_aug_second_look_blur_curves.png`, `figures/blur_aug_second_look_other_corruptions.png`, `figures/blur_aug_second_look_per_style_recall.png`.
Drive: `EECE693_blur_aug_second_look/` (six weight files, the per-seed holdout log-probabilities, and the full per-style table).
