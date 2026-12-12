# Naskh and the 224 px letterbox (Dec 12, dev images only, baseline OOF, 3 seeds pooled)

Crop geometry per style (dev, union crops before letterboxing): median aspect (w/h) Diwani 0.91, Kufic 1.00, Naskh 1.58, Nasta'liq 1.56, Ruq'ah 1.84, Thuluth 1.05. Median padding share of the 224x224 input: Naskh 47%, Ruq'ah 47%, Nasta'liq 37%, Diwani 35%, Thuluth 29%, Kufic 27%. Median text height in the 224 input: Naskh 142 px (10th pct 57), Ruq'ah 122, Nasta'liq 144, Diwani 224, Thuluth 213.
Native crops are about 780 px long (Naskh 778 x 400), so every style is shrunk by about 3.5x to fit 224 (scale 0.26-0.29; Nasta'liq 0.38). Naskh is not shrunk more than the others.

Naskh recall by crop aspect (n Naskh in bin is 13-22, so each value is about +-0.12): <=0.8: 0.79; 0.8-1.25: 0.53 (37% called Thuluth); 1.25-2.0: 0.58; 2.0-3.0: 0.81; >3.0: 0.79. By text-height tercile: 0.79 / 0.57 / 0.68 (not monotonic).
Reading: Naskh is hard when its crop has the usual Thuluth layout (squarish to moderately wide), not when its text is smallest. The weak spot looks like layout/look-alike confusion rather than pixel loss, though 224 px does remove stroke-level detail for all styles.
Not tested: an input that keeps the aspect ratio (e.g. 224 x 448 patch grid) or 448 px dev CV.
