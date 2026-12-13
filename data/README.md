# Data inputs

This folder contains three small inputs used to prepare DuwatBench. The images are loaded separately from the [DuwatBench dataset](https://huggingface.co/datasets/MBZUAI/DuwatBench).

| File | Contents | Used for |
| --- | --- | --- |
| [crop_fixes.json](crop_fixes.json) | Reviewed text boxes in original image pixels, stored as `x0, y0, x1, y1`. | Applying manual crop corrections. |
| [manual_duplicates.csv](manual_duplicates.csv) | 21 reviewed image pairs with decisions about whether they depict the same image, the same artwork, or different artwork. | Auditing related images and split integrity. |
| [pixel_hashes.csv](pixel_hashes.csv) | Pixel fingerprints for 1,272 DuwatBench rows. | Checking that the images being processed match the images used in the duplicate review. |

The [preparation code](../code/prep.py) reads these inputs. The [dataset audit](../results/data_quality/) contains the resulting checks.
