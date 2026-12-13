# Repainted HICMA as training data: dev cross-validation result (Dec 12)

Question: does adding HICMA website lines (Diwani 218, Naskh 255, Thuluth 797 lines), cut into chunks with DuwatBench-like aspect ratios and repainted onto DuwatBench-style paper (no binarization), help the DINOv2-224 baseline?

Setup: same dev protocol as before (frozen split, holdout never touched, 5 folds x 3 seeds, base224 recipe). For every (seed, fold) job the chunks are cut and repainted again using only DuwatBench images of that job's training folds (aspect pool, paper fields, ink colours, noise level), so no test-fold image is a source. HICMA rows are never test rows and get 50% of the sampling mass of every class they cover. Code: code/experiments/external_data/hicma_rp.py, code/experiments/external_data/runq3.py (+ hicma_repaint.py, hicma_exp2.py, lib_slim.py, prep_slim.py).

Baseline reproduced exactly: macro-F1 0.8499 (seeds 0.8403 / 0.8524 / 0.8571).

| config | macro-F1 | diff vs baseline | 95% CI (paired group bootstrap) |
|---|---|---|---|
| base224 | 0.8499 | | |
| hx_rp (Diwani + Naskh + Thuluth repainted) | 0.8340 | -0.0160 | -0.0294 .. -0.0031 |
| hx_rp_dn (Diwani + Naskh repainted only) | 0.8438 | -0.0062 | -0.0189 .. +0.0048 |
| (earlier) hx_thu, real HICMA lines | 0.8386 | -0.0113 | -0.0244 .. +0.0001 |

Per-style F1 base / hx_rp / hx_rp_dn: Diwani .839/.830/.849, Kufic .946/.940/.945, Naskh .740/.707/.723, Nasta'liq .820/.797/.812, Ruq'ah .843/.823/.818, Thuluth .912/.906/.915.
Naskh recall goes up (0.679 -> 0.718 / 0.710) but Thuluth images get called Naskh much more often with Thuluth HICMA (24 -> 49 of ~1,700 pooled), so Naskh precision drops and F1 falls.

Confusion matrices (dev OOF, 3 seeds pooled): confusion-hicma-repaint.png. Shared weights file (final_ensembles.zip, Dec 10) holds the final all-dev models and their holdout predictions, not dev-CV predictions, so it was not used for this comparison; its holdout confusion matrices are unchanged.

Conclusion: no run beats the baseline; the all-three-styles version is significantly worse. Holdout not scored (no dev gain to justify a third look). Final recommendation unchanged: CLIP+DINOv2 448 ensemble on original crops.
