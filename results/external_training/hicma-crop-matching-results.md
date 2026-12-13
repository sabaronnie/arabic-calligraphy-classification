# Re-cropping HICMA to match DuwatBench geometry: source-gap results (Dec 12)

**Diagnosis only.** No style model was trained or scored. The holdout was not touched.

## Question

Four earlier attempts to merge HICMA into training failed (see `hicma-results.md`,
`hicma-thuluth-results.md`). The source diagnosis (`hicma-source-diagnosis.md`) showed why: a
classifier separates HICMA from DuwatBench almost perfectly, and neither grayscale nor stacking
lines into blocks closed the gap. Binarising both sources removed part of the *appearance* gap
but left the *geometric* gap untouched.

This run asks whether re-cropping the HICMA lines closes the geometric gap.

## Method

Same setup as `hicma_diag.py`: one unit = one DuwatBench style against one HICMA source set, scored
as out-of-fold AUC of a gradient-boosted classifier on 13 image statistics, grouped 5-fold by page
or transcription group. 0.5 means the sources cannot be told apart; 1.0 means trivially separable.
Only images and the style name are used, never a model score.

Because the Colab GPU quota was exhausted, this run used the image-statistics path rather than
DINOv2 features. On the raw lines the two agree closely (statistics give 0.985 / 0.972 / 1.000 /
0.994 against DINOv2's 0.991 / 0.980 / 1.000 / 1.000), so the comparison is like-for-like.

Three presentations of the HICMA lines, each also scored after Otsu binarisation of both sources:

- **raw_lines** — the line as it comes, median aspect about 7:1
- **sqcrop** — the line cut into exact 1:1 squares
- **matched** — the line cut into chunks whose aspect ratios are drawn from the DuwatBench
  crop-aspect distribution for that style

Code: `code/experiments/external_data/diag_crop.py`.

## Results

Combined statistics AUC (all 13 features):

| Unit | raw_lines | sqcrop | matched | matched + binarised |
|---|---|---|---|---|
| Diwani vs Set1 | 0.985 | 0.995 | 0.984 | **0.841** |
| Naskh vs Set1 | 0.972 | 1.000 | 0.984 | **0.765** |
| Naskh vs Set2 | 1.000 | 0.991 | 0.999 | **0.836** |
| Naskh vs Set3 | 0.994 | 0.995 | 0.988 | **0.774** |

Geometry-only AUC (aspect, content fraction, content height):

| Unit | raw_lines | sqcrop | matched |
|---|---|---|---|
| Diwani vs Set1 | 0.930 | 0.990 | **0.324** |
| Naskh vs Set1 | 0.908 | 0.993 | **0.261** |
| Naskh vs Set2 | 0.999 | 0.992 | **0.184** |
| Naskh vs Set3 | 0.979 | 0.997 | **0.278** |

Mean text height in the 224 px letterbox, DuwatBench / HICMA:

| Unit | raw_lines | sqcrop | matched |
|---|---|---|---|
| Diwani vs Set1 | 194 / 71 | 194 / 224 | 194 / 201 |
| Naskh vs Set1 | 141 / 44 | 141 / 224 | 141 / 156 |
| Naskh vs Set2 | 141 / 18 | 141 / 224 | 141 / 147 |
| Naskh vs Set3 | 141 / 34 | 141 / 224 | 141 / 162 |

Sample counts: the 773 usable HICMA lines become 5,449 square chunks or 3,620 matched-aspect
chunks, so matched cropping multiplies the available HICMA material by about five, with no seams,
no stretching and no interpolation.

## Reading

**Exact squares make things worse.** Forcing every chunk to 1:1 raised geometric separability from
0.91–0.98 to 0.99 or above. The reason is that uniform geometry is not matched geometry: DuwatBench
aspect ratios vary, whereas every square chunk has aspect exactly 1.0 and content height exactly
224, which is a perfect tell. Text scale also overshot, going from far too small straight past the
DuwatBench mean.

**Distribution-matched cropping removes the geometric gap entirely.** Geometry AUC falls to
0.18–0.32, at or below chance, meaning geometry carries no usable signal. Text scale lines up to
within about 10 per cent.

**Combined with binarisation, overall separability drops to 0.765–0.841**, against 0.972–1.000 for
the raw lines. This is the largest movement produced by any HICMA intervention so far.

**What remains is appearance.** With geometry neutralised, the residual separability is paper
texture and tone, which Otsu only partly removes. Pushing further would need adaptive thresholding
(for example Sauvola) or a trained ink-segmentation model, since global Otsu destroys the script in
roughly 17 per cent of DuwatBench crops (57 of 327 exceed 30 per cent ink after thresholding, 17
exceed 40 per cent).

## Status and limits

- 0.765–0.841 is a large improvement on 0.97–1.00, but it is not the 0.5–0.6 that would mean the
  sources are genuinely indistinguishable. A classifier still separates them four times in five.
- Nothing here shows that merging HICMA will improve style classification. That still requires a
  training run: matched-aspect HICMA chunks added to training, 5 grouped folds, 3 seeds, scored on
  DuwatBench dev out-of-fold against the 0.850 baseline. Not run, because the Colab GPU quota was
  exhausted.
- The crop positions are sequential along each line with aspect ratios sampled at random
  (`seed=0`); a different seed gives a different chunking.
- Statistics-based AUC, not DINOv2, for the reason given under Method.

## Related

A separate finding from the same session: within DuwatBench itself, crop shape correlates with
style. Thuluth has median aspect 1.02 with 40 per cent squarish and 21 per cent wide; Naskh has
median aspect 1.70 with 20 per cent squarish and 37 per cent wide (103 Naskh and 120 sampled
Thuluth crops). That is a possible layout shortcut in the dataset, consistent with the
metadata-only baseline scoring 0.309 against a 0.167 chance level, and it suggests a follow-up:
square-cropped HICMA Naskh would add examples that contradict the "square means Thuluth"
correlation, which is a shortcut-mitigation experiment rather than a merge.
