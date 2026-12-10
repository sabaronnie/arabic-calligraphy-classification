# Crop fixes: first results (Dec 9, seed 0 only)

**Setup.** 34 crops were corrected; 27 of them are dev images. Each model was trained twice on seed 0, once on the original crops and once on the fixed crops, with the same folds. Scores are dev out-of-fold macro-F1. The 95% CIs are paired group-bootstrap intervals. "Changed images" means the 27 dev images whose crop was fixed, so one image is worth 3.7 accuracy points there.

## 1. Fixed vs original crops

| Model | Original | Fixed | Diff (95% CI) | Verdict | Acc. on changed images |
|---|---|---|---|---|---|
| DINOv2 baseline (base224) | 0.840 | 0.841 | +0.001 (-0.014, +0.018) | tie | 85.2% → 88.9% (+1 image) |
| CLIP (c224_b4) | 0.820 | 0.833 | +0.013 (+0.001, +0.028) | fixed better | 92.6% → 88.9% (-1 image) |
| Ensemble CLIP + DINOv2 | 0.870 | 0.868 | -0.002 (-0.010, +0.005) | tie | 92.6% → 96.3% (+1 image) |

## 2. Ensemble vs DINOv2 baseline, on each crop version

| Crops | CLIP alone vs baseline | Ensemble vs baseline |
|---|---|---|
| Original | -0.020 (-0.051, +0.011), tie | +0.030 (+0.008, +0.054), better |
| Fixed | -0.008 (-0.043, +0.022), tie | +0.027 (+0.010, +0.043), better |

## 3. The improvement is not consistent

- **Across models.** Only CLIP passes the decision rule (+0.013). DINOv2 barely moves (+0.001), and the ensemble goes slightly down (-0.002). If the fixes helped in general, all three should move the same way.
- **Across image sets.** CLIP's overall gain does not come from the fixed images: on the 27 changed images it gets one more wrong (92.6% → 88.9%). DINOv2 and the ensemble show the opposite pattern. Each gets one more changed image right (+3.7 points) while its overall score stays flat or drops.
- **The gains are the size of run-to-run noise.** The same recipe has varied by about ±0.01 between runs on seed 0 (handoff section 8). CLIP's +0.013 is about that size, and its CI only just clears zero (lower bound +0.001). On the changed images every difference is a single image.
- **The fixes do not change the main conclusion.** The ensemble beats the DINOv2 baseline on both crop versions (+0.030 and +0.027, both CIs above zero). The fixes narrow CLIP's gap to the baseline from -0.020 to -0.008, but both are still ties.

## 4. Conclusion

On seed 0, fixing the crops gives no consistent gain. The one significant result (CLIP) does not show up on the images that were actually changed, so it is more likely training variation than an effect of the fixes. The ensemble's advantage over the single model holds with or without the fixes.