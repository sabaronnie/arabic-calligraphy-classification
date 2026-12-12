# Averaging the padded and the no-padding model (dev OOF, DuwatBench only, Dec 12)

Mean of log-probabilities of base224 (letterbox) and cut224 (no-padding windows), same seed. Dev macro-F1 over 3 seeds:
- base224 0.8499, cut224 0.8420, average 0.8579 (seeds 0.8552 / 0.8645 / 0.8541).
- average minus base224: +0.0080, 95% CI -0.0027..+0.0194 (not significant). Average minus cut224: +0.0160, CI +0.0040..+0.0286.
- Per-style F1 base / average: Diwani .839/.849, Kufic .946/.948, Naskh .740/.757, Nasta'liq .820/.834, Ruq'ah .843/.841, Thuluth .912/.918. Naskh recall .679 -> .702.
Control (different seeds, so the two models differ only through seed or input): two base224 seeds averaged 0.8510; two cut224 seeds 0.8517; base224 + cut224 across seeds 0.8558. base+cut minus base+base: +0.0048, CI -0.0079..+0.0158 (not significant).
Reading: a small, consistent-looking gain (2 of 3 seeds above base224) that mostly does not come from ensembling alone (two baseline seeds add only +0.001), but the interval includes zero. Holdout not scored.
