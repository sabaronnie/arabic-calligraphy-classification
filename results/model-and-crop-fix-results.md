# Crop fixes: results (Dec 10, 3 seeds)

**Setup.** 34 crops were corrected; 27 of them are dev images. Each model was trained on seeds 0-2, once on the original crops and once on the fixed crops, with the same folds. Scores are dev out-of-fold macro-F1, averaged over the 3 seeds. The 95% CIs are paired group-bootstrap intervals. "Changed images" means the 27 dev images whose crop was fixed. Over 3 seeds that is 81 predictions, so one prediction is worth 1.2 accuracy points.

## 1. Fixed vs original crops

| Model | Original | Fixed | Diff (95% CI) | Verdict | Acc. on changed images |
|---|---|---|---|---|---|
| DINOv2 224 (baseline) | 0.850 | 0.849 | -0.001 (-0.009, +0.008) | tie | 87.7% → 88.9% (+1) |
| DINOv2 224, 8 blocks | 0.854 | 0.853 | -0.001 (-0.015, +0.012) | tie | 82.7% → 85.2% (+2) |
| DINOv2 448 | 0.855 | 0.852 | -0.003 (-0.012, +0.005) | tie | 90.1% → 90.1% (0) |
| CLIP 224 | 0.827 | 0.829 | +0.001 (-0.007, +0.009) | tie | 91.4% → 84.0% (-6) |
| CLIP + DINOv2 224 | 0.870 | 0.867 | -0.002 (-0.008, +0.005) | tie | 92.6% → 88.9% (-3) |
| CLIP + DINOv2 448 | 0.879 | 0.877 | -0.002 (-0.009, +0.005) | tie | 93.8% → 91.4% (-2) |
| CLIP + DINOv2 448 + 8 blocks | 0.878 | 0.878 | -0.001 (-0.008, +0.005) | tie | 87.7% → 88.9% (+1) |

In brackets: change in the number of correct predictions on the changed images.

## 2. Each model vs the DINOv2 baseline, on each crop version

| Model | Original crops | Fixed crops |
|---|---|---|
| CLIP 224 | -0.023 (-0.048, -0.001), worse | -0.021 (-0.041, +0.001), tie |
| DINOv2 448 | +0.005, tie | +0.003, tie |
| DINOv2 224, 8 blocks | +0.004, tie | +0.004, tie |
| CLIP + DINOv2 224 | +0.020 (+0.004, +0.033), better | +0.018 (+0.005, +0.035), better |
| CLIP + DINOv2 448 | +0.029 (+0.014, +0.046), better | +0.028 (+0.012, +0.045), better |
| CLIP + DINOv2 448 + 8 blocks | +0.029 (+0.014, +0.045), better | +0.029 (+0.015, +0.046), better |

## 3. The improvement is not consistent

- **No model improves.** All 7 comparisons are ties. Six of the seven differences are slightly negative, and they range from -0.003 to +0.001.
- **The seed-0 result did not hold.** On seed 0 alone, CLIP looked better with fixed crops (+0.013, CI just above zero). Over 3 seeds the difference is +0.001. It was run-to-run noise.
- **Results on the changed images go both ways:**
  - Better: DINOv2 224 (+1), DINOv2 8 blocks (+2), and the 3-member ensemble (+1).
  - Unchanged: DINOv2 448 (0).
  - Worse: CLIP (-6), CLIP + DINOv2 224 (-3), and CLIP + DINOv2 448 (-2).
  - Most of the losses come from models that include CLIP, while the DINOv2-only models stay level or gain slightly. On 27 images this is a pattern worth noting, not a finding.
- **The fixed images don't drive the overall score.** CLIP loses 6 predictions on the changed images, yet its overall macro-F1 is unchanged. The changed images are 2.7% of dev, too few to move the overall score.
- **The conclusions are the same on both crop versions.** CLIP + DINOv2 ensembles beat the baseline on both, by +0.018 to +0.029. The single-model variants are ties on both. The one verdict that changes is CLIP alone vs the baseline: "worse" on original crops and "tie" on fixed. Both CIs end within 0.001 of zero, so this is a borderline result either way, not a real change.

## 4. Conclusion

Over 3 seeds, the crop fixes make no measurable difference for any model or ensemble, and the earlier seed-0 gain was noise. We still use the **fixed crops** for the final model, because they are the correct ones: each fixed box matches the text in its image, and the original box did not. Since the scores are the same either way, this is a choice for correctness, not for accuracy. Report the original-crop runs as a robustness check.

On the same rule, **CLIP + DINOv2 448** is the final ensemble. Adding the 8-block DINOv2 member adds training cost for no gain (+0.029 either way).
