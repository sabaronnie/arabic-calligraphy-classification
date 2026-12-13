# Background removal audit on DuwatBench (global Otsu): results

Run on 13 Dec 2026 in a Colab CPU runtime, using the notebook `code/notebooks/07_background_removal_audit.ipynb` (saved in this folder with its outputs). It looks at all 1,252 single-style DuwatBench images (dataset revision 11d15cb19b53917977a96bde81f190442e4d424b), cuts each to its union crop the same way the project's prep code does, shrinks it to at most 512 pixels, and runs global Otsu thresholding. The measurement is the "ink fraction": the share of pixels that Otsu calls ink. Real calligraphy ink covers a modest part of a crop. When the fraction climbs towards a half, Otsu has mostly separated light from dark areas of the background, not the script from the paper. The notebook counts a crop as damaged at 0.30 or more and as ruined at 0.40 or more, and it flips the polarity when the ink share is above one half, so that the dark side is not read as ink when the script is light on a dark background.

## What came out

Across all 1,252 crops the median ink fraction is 0.19, the 90th percentile is 0.39, the lowest is 0.023 and the highest is 0.50. 284 crops, which is 22.7 percent, reach 0.30 or more, so for about one image in four or five the thresholding result is not the script. 113 of them reach 0.40 or more. The polarity flip fired on 428 crops, which tells us how many images are light script on a dark ground or have a large dark area, and the flip is a guess that is only right when the script is the minority colour.

This agrees with the earlier note in the experiment index that global Otsu destroys the script in roughly a sixth of crops (57 of 327 in that smaller check). On the full set the figure is higher, 22.7 percent.

## By style

Thuluth is the worst hit in absolute numbers: 706 crops, median ink fraction 0.214, 27.8 percent damaged, 298 polarity flips. Kufic has the highest damaged share, 35.0 percent of 80 crops, with a median of 0.233 and 31 flips. Diwani has 224 crops, 20.5 percent damaged, median 0.166, 65 flips. The three smaller, calmer styles come out much better: Naskh 103 crops, 5.8 percent damaged, median 0.103; Nasta'liq 64 crops, 6.2 percent, median 0.119; Ruq'ah 75 crops, 5.3 percent, median 0.105.

So the damage is concentrated in Thuluth, Kufic and Diwani, which are the styles with the busiest backgrounds, gold-on-blue or white-on-black panels and decorated or photographed frames. Naskh, Nasta'liq and Ruq'ah are mostly dark ink on plain paper, which Otsu handles. Because any binarisation step would hit the first group much harder, it would also change class balance and could teach a classifier to read background type, not letterforms. This supports the project's earlier decision not to binarise.

## The before/after picture

`figures/duwatbench_before_after.jpg` shows twelve crops, each with the original on the left and the Otsu result on the right, from the cleanest (lowest ink fraction, top) to the most destroyed (bottom). The top rows show Diwani and Nasta'liq crops on paper where Otsu keeps the script. The bottom rows are the failures: Thuluth panels with white script on black, where the thresholding output is a mess of fragments or an inverted block, with ink fractions of 0.499 to 0.500. Several of those originals are collages with a black version and a white version side by side, which Otsu treats as one image.

This picture is a re-rendering. The notebook saves a PNG sheet on the Colab VM, but there is no way to move a binary file from there into this project, so I displayed that sheet in Colab, took three screenshots and stacked them. The look is the same sheet, but it is a JPEG with a little compression.

## Files saved

- `code/notebooks/07_background_removal_audit.ipynb`: the notebook with its outputs filled in (text outputs from the run, plus the picture). The old stored version had its cell source lines without line breaks, which would have run together when opened in Jupyter or Colab, so the line breaks were repaired; the code is otherwise unchanged. The final cell's download calls were not run.
- `results/data_quality/bg_removal_audit.json`: the summary numbers and the per-style table.
- `results/data_quality/bg-removal-audit-damaged-crops.csv`: the 284 crops at or above 0.30, with image id, style, ink fraction and whether the polarity was flipped, ordered from worst to least bad.
- `figures/duwatbench_before_after.jpg`: the picture above.

The full 1,252-row csv (`bg_removal_audit.csv`, 53 KB) was written on the Colab VM but could not be moved here. If you want the complete csv, it can be regenerated in a couple of minutes by running the notebook again.
