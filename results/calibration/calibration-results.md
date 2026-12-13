# CLIP-224 + DINOv2-448 calibration

Development-fitted temperature scaling lowered holdout ECE in both settings. The holdout results are a **second look, descriptive only**. All fitting and cutoff selection used the saved development out-of-fold predictions.

Both paired holdout intervals for the ECE change include zero.

- **Per-seed ensemble.** The mean of the three fitted temperatures was **1.355254**. At the development cutoff of **0.768644804**, the ensemble answered 86.05% at 95.02% accuracy on development and answered 88.89% at 95.16% accuracy on holdout. ECE fell from 4.42% to 1.04% on development and fell from 4.24% to 2.59% on holdout.
- **Seed-merged ensemble.** The temperature was **1.325788**. At the development cutoff of **0.752755169**, the ensemble answered 88.03% at 95.06% accuracy on development and answered 90.42% at 94.93% accuracy on holdout. ECE fell from 4.23% to 1.83% on development and fell from 5.61% to 3.62% on holdout.

## Development-fitted parameters

| Fit | Images or predictions used | Temperature | Applied confidence cutoff |
|---|---:|---:|---:|
| Seed 0 OOF | 1,011 | 1.350415526 | — |
| Seed 1 OOF | 1,011 | 1.362336580 | — |
| Seed 2 OOF | 1,011 | 1.353010406 | — |
| Arithmetic mean applied across seeds | — | 1.355254171 | 0.768644804318 |
| Seed-merged OOF | 1,011 | 1.325788360 | 0.752755169426 |

Full precision for the frozen operating points is in the CSV. The individual-seed rows below use the same mean temperature and shared cutoff as the pooled per-seed row.

## Development out-of-fold

| Ensemble | State | ECE | Brier | NLL | Coverage | Answered accuracy | Answered |
|---|---|---:|---:|---:|---:|---:|---:|
| Per-seed pooled | Before | 4.42% [3.07%, 6.07%] | 0.1598 [0.1288, 0.1919] | 0.3425 [0.2714, 0.4190] | 100.00% [100.00%, 100.00%] | 89.78% [87.76%, 91.73%] | 3,033/3,033 |
| Per-seed pooled | After | 1.04% [1.04%, 2.84%] | 0.1551 [0.1263, 0.1848] | 0.3169 [0.2602, 0.3775] | 86.05% [83.58%, 88.42%] | 95.02% [93.58%, 96.39%] | 2,610/3,033 |
| Seed-merged | Before | 4.23% [3.05%, 6.07%] | 0.1515 [0.1207, 0.1826] | 0.3187 [0.2500, 0.3929] | 100.00% [100.00%, 100.00%] | 89.91% [87.90%, 91.91%] | 1,011/1,011 |
| Seed-merged | After | 1.83% [1.50%, 3.89%] | 0.1470 [0.1186, 0.1762] | 0.2976 [0.2418, 0.3568] | 88.03% [85.45%, 90.39%] | 95.06% [93.58%, 96.53%] | 890/1,011 |
| Seed 0 | Before | 4.37% [3.21%, 6.29%] | 0.1576 [0.1260, 0.1908] | 0.3373 [0.2659, 0.4147] | 100.00% [100.00%, 100.00%] | 90.01% [87.89%, 92.07%] | 1,011/1,011 |
| Seed 0 | After | 1.22% [1.40%, 3.69%] | 0.1530 [0.1238, 0.1836] | 0.3125 [0.2556, 0.3739] | 86.05% [83.18%, 88.72%] | 95.40% [93.95%, 96.82%] | 870/1,011 |
| Seed 1 | Before | 4.77% [3.45%, 6.64%] | 0.1580 [0.1259, 0.1902] | 0.3358 [0.2634, 0.4143] | 100.00% [100.00%, 100.00%] | 89.61% [87.49%, 91.71%] | 1,011/1,011 |
| Seed 1 | After | 1.84% [1.76%, 4.19%] | 0.1527 [0.1229, 0.1826] | 0.3099 [0.2521, 0.3725] | 86.45% [83.91%, 88.92%] | 94.74% [93.12%, 96.31%] | 874/1,011 |
| Seed 2 | Before | 4.73% [3.45%, 7.01%] | 0.1637 [0.1309, 0.1984] | 0.3544 [0.2795, 0.4358] | 100.00% [100.00%, 100.00%] | 89.71% [87.45%, 91.82%] | 1,011/1,011 |
| Seed 2 | After | 1.80% [1.49%, 4.27%] | 0.1595 [0.1294, 0.1916] | 0.3283 [0.2695, 0.3928] | 85.66% [82.79%, 88.41%] | 94.92% [93.23%, 96.48%] | 866/1,011 |

## Holdout second look · descriptive only

| Ensemble | State | ECE | Brier | NLL | Coverage | Answered accuracy | Answered |
|---|---|---:|---:|---:|---:|---:|---:|
| Per-seed pooled | Before | 4.24% [2.00%, 8.30%] | 0.1310 [0.0712, 0.2082] | 0.2683 [0.1483, 0.4340] | 100.00% [100.00%, 100.00%] | 92.08% [87.05%, 95.91%] | 720/720 |
| Per-seed pooled | After | 2.59% [1.76%, 6.20%] | 0.1275 [0.0726, 0.1983] | 0.2490 [0.1526, 0.3799] | 88.89% [83.66%, 93.03%] | 95.16% [91.45%, 97.80%] | 640/720 |
| Seed-merged | Before | 5.61% [3.25%, 10.51%] | 0.1238 [0.0655, 0.1995] | 0.2541 [0.1376, 0.4160] | 100.00% [100.00%, 100.00%] | 93.33% [89.08%, 96.64%] | 240/240 |
| Seed-merged | After | 3.62% [2.82%, 8.87%] | 0.1215 [0.0675, 0.1914] | 0.2375 [0.1424, 0.3672] | 90.42% [85.49%, 94.54%] | 94.93% [90.94%, 97.77%] | 217/240 |
| Seed 0 | Before | 4.38% [2.46%, 9.81%] | 0.1399 [0.0744, 0.2247] | 0.2835 [0.1548, 0.4586] | 100.00% [100.00%, 100.00%] | 90.83% [84.62%, 95.65%] | 240/240 |
| Seed 0 | After | 3.33% [2.49%, 7.98%] | 0.1352 [0.0764, 0.2116] | 0.2626 [0.1602, 0.3990] | 87.50% [81.70%, 92.04%] | 94.76% [90.42%, 97.93%] | 210/240 |
| Seed 1 | Before | 4.15% [2.66%, 9.35%] | 0.1190 [0.0641, 0.1914] | 0.2548 [0.1376, 0.4205] | 100.00% [100.00%, 100.00%] | 93.33% [88.89%, 96.76%] | 240/240 |
| Seed 1 | After | 2.43% [2.34%, 7.98%] | 0.1181 [0.0673, 0.1852] | 0.2362 [0.1431, 0.3650] | 90.42% [85.59%, 94.72%] | 95.39% [91.72%, 97.96%] | 217/240 |
| Seed 2 | Before | 5.07% [2.84%, 10.05%] | 0.1340 [0.0715, 0.2146] | 0.2665 [0.1470, 0.4300] | 100.00% [100.00%, 100.00%] | 92.08% [86.93%, 95.95%] | 240/240 |
| Seed 2 | After | 4.52% [2.73%, 9.05%] | 0.1290 [0.0719, 0.2028] | 0.2482 [0.1493, 0.3806] | 88.75% [82.37%, 93.66%] | 95.31% [91.37%, 98.11%] | 213/240 |

## Before-to-after change in ECE

| Split | Ensemble | ECE change in percentage points (paired 95% interval) |
|---|---|---:|
| Dev OOF | Per-seed pooled | -3.39 [-3.73, -1.01] |
| Dev OOF | Seed-merged | -2.40 [-3.21, -0.21] |
| Holdout | Per-seed pooled | -1.65 [-2.97, +1.19] |
| Holdout | Seed-merged | -1.99 [-3.01, +1.25] |

## Methods

- Used saved `ensemble_clip224+dino448` predictions for seeds 0, 1 and 2. For the merged setting, averaged those three log-probability vectors independently for each image. The rounded probabilities in the CSV were renormalized through softmax, including the T = 1 baseline.
- Minimized mean NLL on all out-of-fold development images within each seed and within the seed-merged setting. Used the mean of the three per-seed temperatures for the individual-seed and pooled per-seed evaluations.
- Evaluated cutoffs of zero and each distinct calibrated development confidence. For each prediction format, chose the smallest candidate with a nonempty answered set and at least 95% accuracy. A prediction is answered when its top-class probability is greater than or equal to the cutoff. The per-seed target applies to pooled image–seed predictions.
- ECE uses top-label confidence and 15 equal-width bins over [0, 1], weighted by bin frequency. Brier is the mean sum of squared errors across the six classes. NLL uses natural logarithms. These three metrics use every scored prediction. Before rows answer every prediction. After rows show coverage and accuracy at the frozen cutoff.
- Brackets give 95% percentile intervals from 10,000 bootstrap draws, clustered by `group` (451 development clusters, 113 holdout clusters). All seed rows for an image travel together. Paired ECE changes reuse each bootstrap draw for both calibration states. Intervals condition on the fitted temperatures and cutoffs. Development operating-point accuracy is measured on the same predictions used to choose the cutoff.
- The reliability figure shows bin mean confidence versus observed accuracy. The risk–coverage figure shows accuracy versus coverage from sweeping the calibrated confidence for illustration. Holdout operating points on that figure use only the frozen development cutoffs.

Source archive SHA-256 `5dbaa0b4169bcad1d87090b4fe066cfe68dbfc725dfcdada26dd51fa6167b97e`.

## Single-DINOv2 baseline

The initial DINOv2-base model used a temperature of **1.534**, fitted on out-of-fold development predictions. Expected calibration error fell from **0.053 to 0.019** on development and went from **0.050 to 0.051** on the original 241-image holdout. With a development-selected confidence threshold of **0.76**, the model answered **80.8%** of holdout images at **95.9% accuracy** among the answers. [Single-model calibration code](../../code/baselines_and_checks/04a_error_analysis_and_calibration.py)
