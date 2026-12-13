# Manual duplicate review (Nov 26, 2026)

Source: `progress/code/duwatbench_eda_20261126_162944/duplicate_review_export_1795710673091624000/` (from `DuwatBench_EDA.ipynb`), reviewer Patrick. The copy in `progress/code/duwatbench_manual_review_11d15cb19b53/` holds the same records and decisions.

**Dataset.** MBZUAI/DuwatBench, revision `11d15cb19b53917977a96bde81f190442e4d424b` (the revision the pipeline pins). The review found 20 candidate pairs (exact pixels or pHash distance ≤ 4) and added 1 pair by hand. All 21 have a decision and none are unresolved.

**Ids.** The review used `row_id`, the row position in the dataset. These files convert it to `image_id`, which is what the pipeline uses. All 1,272 `image_id`s are unique, and the row order matches the dataset order used by `crop_fixer.html`; the crop fixes' row numbers give the same image ids.

| File | Content |
|---|---|
| manual_duplicates.csv | The 21 decisions, keyed by `image_id_a`/`image_id_b` (original `row_a`/`row_b` kept). 10 same_image, 2 same_artwork, 9 different_artwork |
| pixel_hashes.csv | The review's pixel hash for all 1,272 images (sha256 of decoded RGB pixels after EXIF rotation; not the file sha256 the pipeline groups by) |

**Use in the pipeline.** `prep.manual_duplicates()` runs in `job_all` after the frozen split:
1. It recomputes the pixel hashes from `duwat.parquet` and checks them against `pixel_hashes.csv` to confirm they are the same pictures. A mismatch on a reviewed image stops the run.
2. It checks each confirmed pair against the frozen split and writes `duplicate_review_report.csv`.
3. It writes `groups_manual.csv`, the frozen groups merged along the confirmed pairs. `lib.data()` uses it for the group bootstrap.

The frozen split itself is not changed.

During split design, grouping images whenever they shared any single transcription line created a connected group of **363 images**. Grouping by the whole normalized transcription kept individual shared phrases from linking otherwise unrelated images. The [preparation code](../../code/prep.py) implements the final grouping rules.

The initial near-duplicate check found five holdout images whose nearest development embedding had cosine similarity of at least 0.95. Excluding those images in a sensitivity check left the initial holdout scores essentially unchanged. [Check code](../../code/baselines_and_checks/04b_near_duplicate_check.py)

**What we know before running it.** Of the 12 confirmed pairs, 9 are already in one group: they share a normalised transcription, or identical pixels, which give identical dHashes. The other 3 are `1_146/5_206`, `1_62/5_115` and `1_34/5_124` (all pHash distance 0). Their transcriptions differ only by alef wasla (ٱ), which the pipeline's text normalisation does not map to ا. They are linked only if their dHashes match, and the Colab run will show this.
