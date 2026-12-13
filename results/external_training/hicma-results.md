# HICMA as extra training data: results (Dec 10, 3 seeds)

**Setup.** Same frozen DuwatBench split (sha b318ae3d... MATCH), original crops (no crop fixes), DINOv2-base last 4 blocks, 224 px, 8 epochs, 5 grouped folds, seeds 0-2. HICMA rows were added to training only; every score is on DuwatBench dev images in held-out folds; the holdout was not touched. Score = pooled out-of-fold macro-F1, mean of 3 seeds; CIs are paired group bootstraps (frozen groups; groups_manual.csv not loaded).

HICMA data after removing everything that overlaps DuwatBench (same file, dHash <= 4 bits, or same page text as any DuwatBench image; same rule as code/notebooks/01_explore_hicma.ipynb):
- hx_site: 478 website lines (Set1): 218 Diwani, 255 Naskh, 5 Kufic.
- hx_site_ms: the same plus 300 random Naskh manuscript lines (150 from Set2, 150 from Set3) = 778 rows.
- In classes with HICMA rows, HICMA gets 50% of that class's sampling mass; an epoch still draws as many samples as there are DuwatBench training images.

## Overall (dev OOF macro-F1)
- base224 (no HICMA): 0.850 (matches the Dec 6 / Dec 10 baseline)
- hx_site: 0.840, diff -0.010 (95% CI -0.023, +0.002), tie
- hx_site_ms: 0.843, diff -0.007 (-0.021, +0.005), tie

## Per class (F1 / recall), base224 -> hx_site -> hx_site_ms
- Diwani F1 0.839 -> 0.844 -> 0.845; recall 0.860 -> 0.871 -> 0.882
- Kufic F1 0.946 -> 0.946 -> 0.948
- Naskh F1 0.740 -> 0.705 -> 0.710; recall 0.679 -> 0.698 -> 0.710 (recall up, precision down)
- Nasta'liq F1 0.820 -> 0.806 -> 0.805
- Ruq'ah F1 0.843 -> 0.828 -> 0.839
- Thuluth F1 0.912 -> 0.911 -> 0.908; recall 0.928 -> 0.917 -> 0.910

## Reading
HICMA does not improve macro-F1; both runs are ties with a slightly negative centre. It raises Naskh and Diwani recall by 2-4 points but makes the model say Naskh more often (seed 0: Thuluth images called Naskh went 9 -> 14), so Naskh precision falls and Naskh F1 goes down. Ruq'ah, Nasta'liq and Thuluth lose 1-2 points each. HICMA has no Ruq'ah or Nasta'liq and only 5 usable Kufic, so it cannot address the imbalance of the smallest classes. Manuscript lines add nothing over website lines.

Limits: 3 seeds on the same 1,011 images; a change under about 0.01 is within run-to-run noise. Background and line-shape differences between HICMA (single lines, median aspect ~7:1) and DuwatBench were not corrected for. Kufic had only 5 HICMA images, each drawn ~14 times per epoch.

## Not done / follow-ups
Precision / confusion check against HICMA backgrounds, HICMA share 0.25, grayscale input, RuFa for Ruq'ah and Nasta'liq, loss-side reweighting.

The experiment used original union crops and frozen groups. [HICMA preparation](../../code/experiments/external_data/hicma_prep.py) · [Training comparison](../../code/experiments/external_data/hicma_exp.py)
