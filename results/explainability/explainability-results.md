# Grad-CAM vs LIME vs SHAP, and what drives the model (Dec 12)

Model explained: DINOv2-base, 224 px, last 8 blocks (d224_b8) from the shared final-ensemble weights, crop-fixed inputs. The saved weights reproduce their stored holdout probabilities (argmax agreement 100 percent, max difference 0.003). Holdout macro-F1 of this member: 0.894 (240 images, 21 errors).

Scope note: explainers were compared on 48 dev images (8 per style; the model trained on all dev, so these are in-sample, which is fine for judging explanation quality). SHAP and the input ablations were then run on the 240 scored holdout images. That is a further look at the holdout, used only to describe the model; nothing was tuned, selected or retrained from it.

## Which explainer is best
Test: remove (deletion) or add back (insertion) the 14x14 patches in order of importance against a blurred baseline, tracking the log-odds of the predicted class. Higher insertion-minus-deletion is better; random order scores about 0.
- SHAP (Partition, blur masker, 600 evaluations): 7.1 (CI 6.4 to 7.7), about 4 s per image
- LIME (64 SLIC superpixels, 600 samples): 5.6 (5.0 to 6.1), about 4 s per image
- Grad-CAM (last block, patch tokens): 4.5 (3.5 to 5.3), 0.02 s per image
- Random: -0.1
Paired differences: SHAP minus Grad-CAM +2.6 (1.6 to 3.6); SHAP minus LIME +1.5 (1.0 to 2.0); Grad-CAM minus LIME -1.1 (-2.2 to -0.1). Grad-CAM was weak for Ruq'ah (0.4) and Thuluth (2.7). Share of attribution on ink: SHAP 0.30, LIME 0.29, Grad-CAM 0.21, versus 0.135 of patches that contain ink.
Stability on 16 images (Spearman correlation of the 16x16 maps): LIME with another LIME seed 0.81; across model seeds LIME 0.66, SHAP 0.57, Grad-CAM 0.25 (SHAP itself is deterministic). Verdict: SHAP for faithfulness (use for case studies), Grad-CAM only as a fast, rough preview.

## What drives the model (holdout, SHAP and ablations)
Ablation macro-F1, mean of 3 seeds of d224_b8, original 0.887:
- padding recoloured black / white / noise: 0.892 / 0.885 / 0.871 (no shortcut through padding)
- only 5 percent of the positive SHAP mass lands on padding although padding covers 46 percent of the area in padded images
- grayscale: 0.874 (colour is a minor cue)
- centre crop of the middle 75 percent: 0.880
- mild blur: 0.789 (fine detail matters; Naskh recall stays 0.70)
- ink removed (strokes inpainted with local paper): 0.353
- patches shuffled (letter shapes destroyed, colour and texture kept): 0.350
- ink only on flat grey: 0.824, but Naskh recall falls 0.70 to 0.46 (crude ink mask loses thin strokes and the paper context Naskh relies on)
SHAP: ink-containing patches are 13 percent of patches and receive about 32 percent of positive attribution; errors have more concentrated attribution (top 10 percent of patches carry 0.68 versus 0.57) and lower confidence (0.80 versus 0.97).

## Errors (holdout, 21)
Thuluth -> Diwani 6, Diwani -> Thuluth 4, Naskh -> Thuluth 6, Nasta'liq -> Thuluth 2, Nasta'liq -> Diwani 1, Ruq'ah -> Thuluth 1, Ruq'ah -> Naskh 1. Overlays: shap-errors-1.png and shap-errors-2.png. Evidence in the errors typically sits on one or two letter groups (a looped letter, a tall stroke) rather than the overall layout; many errors are stylised, decorative, textured or low-contrast images.

## Single-DINOv2 development analysis

In the earlier four-block DINOv2 experiment, **73 of 1,011** development images were misclassified in their out-of-fold predictions across all three seeds. The persistent-error table assigned each image the majority predicted label across seeds. [Table generation code](../../code/baselines_and_checks/05a_persistent_error_table.py)

For one development fold of **286 images**, silhouette rose from **−0.005** with frozen DINOv2 features to **0.085** after fine-tuning. The same fold was used to inspect last-layer attention maps on six correct and eight incorrect predictions. [Final ensemble embedding analysis](../../code/notebooks/14_embedding_tsne_clip_dino448.ipynb)
