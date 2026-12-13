# HICMA vs DuwatBench: can a classifier tell the sources apart? (Dec 10, evening)

Purpose: before spending training runs on making HICMA look like DuwatBench, measure how different the two sources look. Nothing here trains or scores a style model; the classifier only predicts "DuwatBench or HICMA". Only Diwani and Naskh images are used. Code: code/experiments/external_data/hicma_diag.py (needs code/experiments/external_data/hicma_prep.py). Runtime: Colab T4, a few minutes after the data download.

Setup. DuwatBench: all single-style Diwani (224) and Naskh (103) union crops (images and style names only; no model scores, so the holdout is not scored). HICMA after the same overlap filter as before: Set1 Diwani 218 and Naskh 255 (website calligraphy), plus 150 random Naskh lines each from Set2 and Set3 (manuscripts). Four "units": Diwani vs Set1, Naskh vs Set1, Naskh vs Set2, Naskh vs Set3. Features: frozen DINOv2-base (CLS + mean patch) with logistic regression, and simple image statistics with boosted trees; 5-fold group CV (groups = HICMA page, DuwatBench transcription), score = out-of-fold AUC (0.5 = indistinguishable, 1.0 = trivially separable). Shuffled-label control: AUC 0.44 to 0.53 in every unit (sane).

Input versions: raw; gray (both sources grayscale); tiled (2 to 4 real HICMA lines of the same style and set stacked vertically, each rescaled to the block's median width, k chosen so the block shape matches DuwatBench: k=4 for all units); tiled_gray.

Result (DINOv2 AUC, raw / gray / tiled / tiled_gray):
- Diwani vs Set1: 0.991 / 0.991 / 1.000 / 1.000
- Naskh vs Set1: 0.980 / 0.985 / 1.000 / 1.000
- Naskh vs Set2: 1.000 / 1.000 / 1.000 / 1.000
- Naskh vs Set3: 1.000 / 1.000 / 1.000 / 1.000
Simple-statistics classifier AUC is 0.97 to 1.00 in every unit and version. Shape-only (aspect, size of the text area) AUC: 0.91 to 0.93 raw for Set1 and falls to 0.62 (Diwani) and 0.70 (Naskh) after tiling, so tiling does remove the shape cue, but the sources stay separable by appearance (appearance-only AUC 0.96 to 1.00 in all versions).

What differs (means, DuwatBench vs HICMA Set1): background brightness 208 vs 249 (Diwani), 206 vs 246 (Naskh); colour cast (warmth) 24 vs 0.3 and 16 vs -0.1 (HICMA Set1 is already grayscale: white paper, black ink); text height inside the 224 canvas 194 px vs 71 px (Diwani) and 141 vs 44 px (Naskh); fine-grain texture in flat areas about 2 to 4 times higher in HICMA (affected by how small the letters are). Set2/Set3 manuscripts are dark, brown/yellow paper (Set2 background 119, Set3 198), very different again.

Conclusions: colour is not the gap (gray changes nothing); shape is part of it but not the main part; tiling lowers the shape cue yet the classifier still separates the sources perfectly, and the stitched blocks are, if anything, easier to spot (visible seams and different line scales; rescale factors for Diwani Set1 ranged 0.68 to 6.7 at the 5th/95th percentile because pooled lines have very different widths). The remaining gap is paper/background tone, ink contrast, texture and scale of the writing. This does not say whether training on HICMA helps accuracy.
