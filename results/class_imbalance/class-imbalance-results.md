# Class-imbalance comparison on the final recipe: results (Dec 13, 2026)

**Status: development folds only, seed 0 only. The holdout was not scored. The final model is unchanged.**

## What was compared

The final recipe (CLIP ViT-B/16 at 224 and DINOv2-base at 448, last four blocks each, same crops, augmentation, optimizer, schedule, epochs and frozen grouped folds) was trained three more times without the balanced sampler, so that every training image is seen once per epoch in shuffled order:

- untreated: plain cross-entropy;
- class-weighted loss: each class weighted by n_train / (6 x n_class), counted on the training folds only;
- focal loss with gamma 2 and no class weights.

The fourth arm, balanced sampling, is the fold run's saved out-of-fold predictions and was not retrained. Every arm is scored as the two-member ensemble (mean of log-probabilities) on the 1,011 development images. Recomputing the baseline from the saved predictions gave macro-F1 0.8824, matching the fold run.

## Result

Balanced sampling scores 0.882 macro-F1. Untreated scores 0.888, which is 0.006 higher (95% interval -0.011 to +0.024). Class-weighted loss scores 0.873, 0.010 lower (-0.028 to +0.010). Focal loss scores 0.875, 0.008 lower (-0.025 to +0.009). All three intervals include zero, so this run does not show that any treatment is better or worse than balanced sampling. The intervals come from a paired bootstrap over image groups with 2,000 resamples.

Accuracy is 0.900 for balanced sampling, 0.906 untreated, and 0.896 for both loss-based arms. Balanced accuracy (the average recall over the six styles) is 0.859, 0.859, 0.855 and 0.841 in the order balanced, untreated, class-weighted, focal.

## Per style

Kufic recall is 0.921 in all four arms. Naskh, the hardest style, is 0.726 with balanced sampling, 0.738 untreated, 0.750 class-weighted and 0.690 focal. Ruq'ah is 0.850 with balanced sampling and 0.817 in the other three (two images out of 60). Nasta'liq ranges from 0.809 (focal) to 0.851 (untreated). Thuluth, the largest class, is slightly higher untreated and with focal loss (0.955) than with balanced sampling (0.941).

Of the 18 per-style differences against the baseline, one has an interval that clearly excludes zero: focal loss on Diwani, 0.031 lower (-0.064 to -0.004). With this many comparisons one such result can easily be chance.

## Each member alone

DINOv2-448 alone scored 0.848 with balanced sampling in the fold run (seed 0), against 0.867 untreated, 0.861 class-weighted and 0.858 focal here. CLIP alone scored 0.831, 0.834 and 0.837 in the three new arms. No intervals were computed for single members, so these are only descriptive.

## What to take from it

On this recipe there is no evidence that the balanced sampler is needed, and no evidence that dropping it helps. A fair sentence for the report is that the choice among these four treatments made no detectable difference to the ensemble on the development folds.

## Caveats

- One seed. Retraining the same model with another seed has moved ensemble scores by about a point in this project, which is as large as the differences here.
- The small styles have 47 to 84 images, so one or two images move their recall by a few points.
- The baseline was trained in an earlier Colab session on a different account. The code recipe is the same, but library versions and GPU non-determinism can differ.

## Files

The [notebook](../../code/notebooks/12_class_imbalance_run.ipynb) includes selected text outputs from the training run, with the fold CSV shown in place of the training log. Its charts were recreated from the reported values.

- Notebook: code/notebooks/12_class_imbalance_run.ipynb (see its note on how the outputs were saved)
- Numbers: results/class_imbalance/class-imbalance-summary.csv, -per-style.csv, -members.csv, -cv-folds.csv, -run-info.json
- Charts: figures/class_imbalance_macro_f1.png, figures/class_imbalance_per_style_recall.png
- Google Drive (second Colab account), MyDrive/EECE693_class_imbalance/: 30 fold weight files (weights/, 1.6 GB), fold predictions (oof/), per-image predictions for all four arms (predictions/), the original charts (figures/) and result files (results/). The executed Colab notebook is in the same account's Drive.
