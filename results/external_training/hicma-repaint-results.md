# Repainting HICMA onto DuwatBench-style paper: source-gap results (Dec 12)

**Diagnosis only.** No style model was trained or scored. The holdout was not touched. Only images and the style name were used.

## Question

The crop-matching run (`hicma_crop_matching_results.md`) removed the geometric gap between HICMA and DuwatBench by cutting HICMA lines into chunks with aspect ratios sampled from each style's DuwatBench crop distribution. What was left was appearance: paper tone, colour, noise. This run adds the second half of the idea: keep the matched-aspect chunks, and repaint the HICMA ink onto DuwatBench-style paper so the backgrounds are as messy as DuwatBench's.

## Method

The [repainting script](../../code/experiments/external_data/hicma_repaint.py) uses data staged by [hicma_diag.py](../../code/experiments/external_data/hicma_diag.py) and [hicma_prep.py](../../code/experiments/external_data/hicma_prep.py). Each comparison pairs one DuwatBench style with one HICMA source set (Diwani/Set1, Naskh/Set1, Naskh/Set2, or Naskh/Set3).

1. **Ink lift.** The ink amount at each pixel is how much darker it is than the local paper level (grey closing of a 48 px copy), rescaled to 0..1. The letter shapes are the original HICMA pixels.
2. **Matched-aspect chunks.** The line is cut to its ink rows (+8% margin, as DuwatBench union crops) and into chunks whose widths come from the style's DuwatBench crop-aspect distribution. Each cut snaps to the quietest column within 15% of the target, so letters are not sliced; near-empty chunks are dropped.
3. **Repaint.** Each chunk is brought to long side 224 and the ink edge is re-steepened (smoothstep 0.25..0.75). The ink is painted onto a paper field taken from a DuwatBench crop (ink removed by grey closing) using that crop's own ink colour, then DuwatBench-level grain is added. Output is 224 px, so the letterbox is a no-op.
4. **No test image is its own paper source.** DuwatBench images are split by transcription group into a paper-bank half and an eval half. Paper and ink colours come only from the bank half; the classifier sees only the eval half (Diwani 132 images, Naskh 52). HICMA chunks: Diwani Set1 1,084, Naskh Set1 884, Set2 1,019, Set3 565.

Scores are out-of-fold AUC, grouped 5-fold (HICMA group = page, DuwatBench group = transcription bag): 0.5 means the sources cannot be told apart, 1.0 means trivially separable. DINOv2 = frozen DINOv2-base CLS + mean-patch with logistic regression. Stats = boosted trees on the 13 image statistics of `hicma_diag.py` (and a 14th, edge sharpness).

## Results (round 1, default settings)

DINOv2 AUC, matched chunks with original pixels, then repainted: Diwani/Set1 0.995 then 0.999; Naskh/Set1 0.992 then 0.999; Naskh/Set2 1.000 then 1.000; Naskh/Set3 1.000 then 1.000.

Image-statistics AUC (13 features), same order: Diwani/Set1 0.971 then 0.880; Naskh/Set1 0.968 then 0.854; Naskh/Set2 0.976 then 0.821; Naskh/Set3 0.964 then 0.792.

- Geometry-only AUC is 0.44 to 0.46 (chance), and text height is 192 against 198 (Diwani) and 135 against 148 (Naskh): the shape match from the crop-matching run holds.
- Shuffled-label control (DINOv2, repainted): 0.45 to 0.47.
- After repainting, the best single statistic separates the sources at only 0.70 or less for Diwani and Naskh Set1 (Diwani: ink fraction 0.70, background spread 0.64, brightness 0.64, edge sharpness 0.62; Naskh Set1: edge 0.66, 5th percentile 0.64, contrast 0.63, noise 0.62).
- Means, DuwatBench against repainted HICMA: brightness 160 against 191 (Diwani), 176 against 175 (Naskh); noise 6.5 against 6.4, and 5.5 against 7.6; edge sharpness 0.37 against 0.32, and 0.43 against 0.36; **ink fraction 0.34 against 0.18 (Diwani), 0.27 against 0.22 (Naskh)**. Matched chunks with original pixels had brightness 225 and 220.

## What DINOv2 still keys on (breakdown, repainted, Diwani/Set1 then Naskh/Set1)

Same classifier on transformed copies of both sources: grayscale 0.999 / 0.999; heavy blur (sigma 3 at 224 px, so layout and colour only) 0.996 / 0.986; high-pass (edges and texture only) 0.999 / 0.998. Separation does not depend on colour, paper or noise, and survives when only coarse layout is left, so what remains is composition and letter forms.

## Round 2: correlated grain and paper mottling

Grain blurred (sigma 0.7) and 1.3 times stronger, plus low-frequency mottling (1.5 grey levels). Diwani/Set1: DINOv2 1.000, statistics 0.907 (round 1 was 0.880). Naskh/Set1: DINOv2 0.999, statistics 0.806 (round 1 was 0.854). Breakdown unchanged (Diwani blur 0.997, Naskh 0.986). A mixed result inside the noise of this check; it did not move DINOv2. A rerun with round-1 settings reproduced round 1 exactly (Diwani 0.999 / 0.880; Naskh 0.999 / 0.854).

## Reading

- **Repainting closes the simple-statistics gap.** Statistics AUC falls from about 0.97 to 0.79 to 0.88, in the same range as Otsu binarising in the crop-matching run (0.77 to 0.84), without destroying the script in the roughly 17% of DuwatBench crops that Otsu ruins.
- **It does not close the deep-feature gap.** DINOv2 separates the sources at 0.999 to 1.000 in every version. The breakdown says this is not paper or noise. DuwatBench Diwani crops are ornate artworks with frames, ornaments and heavy textures, and HICMA is plain manuscript line text; HICMA also carries about half the ink (0.18 against 0.34 for Diwani).
- **The stop rule from the plan was reached** (about 0.7 or lower on the combined score, two tuning rounds), so no training run was made. This does not show the augmentation would not help; it shows the sources still look different to a deep model.

## Correction to something said earlier

Earlier in the session it was said that cutting matched chunks would enlarge the HICMA lines and make them softer than DuwatBench. Measured: the Set1 lines are tall (median height 486 px for Diwani, 356 px for Naskh, against the 224 px canvas), so chunks are shrunk, not enlarged. Edge sharpness after repainting is within about 15% of DuwatBench (0.32 against 0.37, 0.36 against 0.43).

## Limits

- Eval halves are small (132 Diwani, 52 Naskh images), so AUCs have wide uncertainty; the gap between rounds 1 and 2 is inside it.
- Paper fields come from DuwatBench crops of the same style, so a faint ghost of DuwatBench letters can remain in the paper. For a training run the bank should exclude holdout and test-fold images.
- Statistics-based and DINOv2-based AUCs diagnose source difference, not whether merging helps accuracy.
- Set2 and Set3 were scored in round 1 only; training would use Set1.

## Options from here

1. Run the training test anyway (repainted matched chunks, Diwani, Naskh and Thuluth, same recipe and 3 seeds against the 0.850 baseline). Needs the baseline pipeline rebuilt first; about an hour in total. It is the only real test, and the diagnosis cannot rule out a gain.
2. Thicken the HICMA strokes to match DuwatBench ink coverage (alters letter shapes, so a bigger step).
3. Stop HICMA and spend the remaining time on the final CLIP + DINOv2 448 ensemble.

## Running it again

Second Colab account, T4. `python hicma_diag.py data`, then `python hicma_repaint.py check '{"tag":"r1"}'`; round 2 adds `"grain_blur":0.7,"grain":1.3,"mottle":1.5`; `"ablate":true` adds the breakdown, `"skip_raw":true` skips the original-pixel version, `"units":[0,1]` limits it to Diwani/Set1 and Naskh/Set1. Colab outputs (`rp_*.npy`, montages, `repaint_*.json`) live only on the VM and are not backed up. The example image is `hicma-repaint-examples.jpg`.
