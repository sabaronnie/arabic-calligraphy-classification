# No-padding input ("cut crop") vs letterbox, DuwatBench only (Dec 12)

Input: union crop resized so its SHORT side is 224 (aspect kept, long side capped at 6 x 224), 224x224 windows cut along the long axis. Training: one random window per draw. Testing: windows spread evenly over the strip (mean 2.37 per image), mean log-probability. Same recipe, folds, seeds as base224 (5 folds x 3 seeds, dev only, holdout untouched). Code: code/experiments/crops/cutcrop.py, code/runq4.py. No HICMA data.

Macro-F1: base224 0.8499, cut224 0.8420 (-0.0080, paired group-bootstrap 95% CI -0.0257..+0.0084): no gain.
Per-style F1 base / cut: Diwani .839/.844, Kufic .946/.932, Naskh .740/.726, Nasta'liq .820/.820, Ruq'ah .843/.814, Thuluth .912/.916.
Naskh recall .679 -> .718, but precision falls (Thuluth called Naskh 24 -> 33 true Thuluth images per seed-pool of 1,559; Ruq'ah called Naskh 8 -> 21).
Naskh recall by crop aspect base/cut: <=0.8 .79/.82; 0.8-1.25 .53/.51; 1.25-2 .58/.56; 2-3 .81/.90; >3 .79/.95 (n 13-22 per bin). The wide crops gain; the near-square ones, where Naskh is weakest, do not change (a near-square crop is a single window and almost the same input as before).
