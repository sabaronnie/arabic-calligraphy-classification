# Logit adjustment and per-class bias on dev OOF (Dec 12)

Fitted on the OOF predictions of the other 4 folds, applied to the held-out fold (nested, per seed), 3 seeds, paired group bootstrap vs the plain baseline (0.8499).

- Prior correction (logit adjustment, one strength tau in 0..1.5): baseline 0.8489 (-0.0010, CI -0.0054..+0.0030). Fitted tau was 0-0.5 and unstable across folds.
- Per-class biases (grid search maximising macro-F1): baseline 0.8364 (-0.0135, CI -0.0209..-0.0071), i.e. significantly worse (overfits the fold-fitting).
- On the Diwani+Naskh repainted-HICMA run (plain 0.8438): tau 0.8380 (-0.0119 vs baseline), biases 0.8301 (-0.0198).
Conclusion: no gain; the baseline's decision boundaries are already about as good as a post-hoc shift can get. Script: rp_adjust.py (Colab, /content/work).
