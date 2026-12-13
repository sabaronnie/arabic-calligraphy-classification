# HICMA with Thuluth added (Dec 10, night): results

Question: if HICMA also supplies Thuluth (the big class), the model cannot use "looks like HICMA" to guess Naskh or Diwani, so it should have to learn the letter shapes. Does that make HICMA useful?

Setup (everything else as the baseline): DuwatBench dev CV, 3 seeds x 5 grouped folds (same frozen split, manifest sha b318ae3d... MATCH), DINOv2-base last 4 blocks, 8 epochs, original union crops, 224 px. HICMA rows are training only, never in a test fold; the holdout was not touched. HICMA website set (Set1) after the overlap filter: Diwani 218, Naskh 255, Thuluth 797 lines (Kufic not used; no Ruq'ah or Nasta'liq exists in HICMA). In each class that has HICMA rows, HICMA gets half of that class's sampling mass; an epoch draws as many samples as the DuwatBench training set (same cost as the baseline).
- hx_thu: the real HICMA lines, letterboxed like DuwatBench crops.
- hx_thu_tile: the same lines stacked 4 (Diwani, Thuluth) or 3 (Naskh) at a time into blocks of similar-width lines (338 blocks: 54 Diwani, 85 Naskh, 199 Thuluth); only real pixels, rescale to a common width within 0.97 to 1.03 for the middle 90%.

Result (pooled dev out-of-fold macro-F1, mean of 3 seeds; paired group bootstrap vs baseline):
- baseline 0.8499 (reproduces the Dec 6 number exactly)
- hx_thu 0.8386, difference -0.0113, 95% CI -0.0244 to +0.0001 (no gain; at best a tie, leaning slightly worse)
- hx_thu_tile 0.8250, difference -0.0249, 95% CI -0.0373 to -0.0133 (clearly worse)

Per style F1 (base / hx_thu / hx_thu_tile): Diwani 0.839 / 0.834 / 0.831; Kufic 0.946 / 0.941 / 0.946; Naskh 0.740 / 0.729 / 0.670; Nasta'liq 0.820 / 0.796 / 0.775; Ruq'ah 0.843 / 0.824 / 0.823; Thuluth 0.912 / 0.908 / 0.904.
Recall: Naskh 0.679 / 0.710 / 0.667; Diwani 0.860 / 0.861 / 0.860; Thuluth 0.928 / 0.911 / 0.904.
Naskh precision: 0.816 / 0.751 / 0.675. Real Thuluth images called Naskh (average per seed, out of about 560): 8.0 / 12.3 / 17.7.

Reading: with real lines HICMA raises Naskh recall (0.679 to 0.710, about 3 more of the 84 Naskh images right per seed) but Thuluth images get called Naskh more often, so Naskh precision and F1 fall. Diwani does not improve at all. Stacking lines hurts more: fewer distinct examples (338 blocks instead of 1,270 lines) and visible seams, and Naskh precision drops further. Adding Thuluth did not make HICMA help. A plausible reason (not tested) is that the model still treats HICMA as its own look (the source classifier separated them at AUC about 1.0 in every version), so what it learns from HICMA Naskh/Thuluth/Diwani does not carry over to DuwatBench. Styles with no HICMA data (Nasta'liq, Ruq'ah) also lost a little (F1 0.820 to 0.796 and 0.843 to 0.824, small counts, within noise).

Untested: re-drawing HICMA ink on DuwatBench-like paper and scale (background swap), and two-stage training (pretrain on HICMA + DuwatBench, then fine-tune on DuwatBench only).

Code: code/prep_slim.py, lib_slim.py, hicma_exp2.py, hx_thu_build.py, runq2.py, hicma_diag.py (+ hicma_prep.py). Colab run order: prep_slim.job_slim() (cwd /content, writes work/img224.npy and checks the manifest sha), hx_thu_build.py, runq2.py base224,hx_thu,hx_thu_tile 0,1,2 (about 45 s per fold on a T4), then summarize/perclass. Colab files (work/oof_*.npy etc.) are on the VM only and are not backed up.
