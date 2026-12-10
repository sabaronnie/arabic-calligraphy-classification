# Exact split recipe (verified) and the Dec 5 Colab wipe

Colab recycled the runtime on Dec 5 and everything in /content/work was lost (manifest, folds, OOF predictions, saved models). The data prep script had not been stored verbatim, so it was rebuilt and checked against the recorded fingerprint. The rebuilt manifest_frozen.csv is byte-identical to the original: sha256 b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f. So the locked holdout (241 images, StratifiedGroupKFold seed 2026 fold 0) and dev folds (seeds 0-4) are exactly the ones used for every earlier result. Checked: 1,252 single-style images, 564 groups, largest 52, 457 singletons, 65 multi-style groups, holdout 241 (largest group 35), holdout counts Thuluth 146, Diwani 27, Naskh 19, Kufic 17, Nasta'liq 17, Ruq'ah 15, dev counts 560/197/84/63/60/47, seed 0 fold 0 = 286 images.

## What the original data prep actually did (details the earlier spec left open)
- Row order: parquet order of MBZUAI/DuwatBench rev 11d15cb1 (1,272 rows); group ids are union-find roots over the full 1,272-row table, so row order matters.
- sha: sha256 of the raw image bytes.
- dHash: grayscale, resize to (9, 8) with PIL BILINEAR, compare horizontal neighbours, 64 bits as a hex string. (LANCZOS, BICUBIC, BOX, NEAREST, HAMMING give 564/52/457 but 66 or other multi-style counts; only BILINEAR gives 65.)
- Transcription normalisation, applied per line: remove [U+064B-U+0652, U+0670, U+0640] (diacritics and tatweel); map the alef forms U+0623, U+0625, U+0622 to U+0627 (NOT U+0671); map alef maksura U+0649 to U+064A; remove punctuation with re.sub(r'[^\w\s]', '', s); collapse whitespace; drop empty lines; no de-duplication of lines; text_key = '|'.join(sorted(lines)).
- Union order: text_key, source, sha, dhash; empty strings skipped.
- Then the code in colab_01 section 2 and 3 (StratifiedGroupKFold, manifest_provisional.csv written and re-read with keep_default_na=False, sorted by image_id, columns image_id, style, group, holdout, fold_s0..4). The fold columns are written as floats ("3.0") for dev rows and empty for holdout rows; this is part of the byte-identical file.

## Search that found it (for the record)
Wrong variants tried first: unifying U+0671 as well (largest group 58), no alef unification (largest 52 but 570+ groups), other dHash filters. The match required all four details above together.

## Rule for the next wipe
Keep this document. Re-running the recipe plus the colab_01 split code reproduces the manifest; verify the sha256 before using it. Trained weights and OOF predictions are NOT reproducible from here and must be re-run (colab_03, colab_05).
(code/prep.py implements exactly this recipe and was verified to print MATCH on Dec 6.)
