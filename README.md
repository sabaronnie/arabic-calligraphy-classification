# Arabic Calligraphy Style Classification – DuwatBench

## Project Overview
This project classifies Arabic calligraphy images into six styles:
- Thuluth
- Diwani
- Naskh
- Kufic
- Ruq'ah
- Nasta'liq

The project uses the DuwatBench dataset and compares deep learning models, ultimately selecting an ensemble of CLIP and DINOv2.

## Final Model

**Selected ensemble:**
- CLIP ViT-B/16 (224 × 224)
- DINOv2-base (448 × 448)
- Three training seeds per model
- Six checkpoints combined using log-probability averaging

**Final performance:**

| Evaluation | Macro-F1 |
|---|---:|
| Development cross-validation | 0.876 |
| Holdout (240 images) | 0.907 |
| Holdout (six checkpoints averaged) | 0.921 |
| External HICMA evaluation | 0.834 |

The holdout results represent a second evaluation of the dataset and should be reported with this limitation disclosed.

## Project Structure

| Folder | Contents |
| --- | --- |
| [Code](code/README.md) | Notebooks, shared pipeline code, experiment scripts, and baseline checks. |
| [Results](results/README.md) | Findings, metric tables, and predictions grouped by experiment. |
| [Data](data/README.md) | DuwatBench crop coordinates, reviewed duplicate pairs, and image fingerprints. |
| [Figures](figures/) | Confusion matrices, explainability plots, and other result visuals. |

The [experiment index](EXPERIMENTS.md) links each experiment to its code and findings.

## Main notebooks

- [Model and crop selection](code/notebooks/04_model_and_crop_selection.ipynb) compares development configurations.
- [Ensemble training and evaluation](code/notebooks/05_main_ensemble_training_and_testing.ipynb) trains the final model and measures holdout performance.
- [Inference demo](code/notebooks/15_inference_demo.ipynb) shows automatic text cropping, style prediction, and calibrated confidence.

## Main Findings

- Grouped data splitting prevents leakage from near-duplicate images.
- Fine-tuned transformer models significantly outperform traditional CNN and feature-based approaches.
- Combining CLIP and DINOv2 improves performance over most individual models.
- Increasing image resolution alone does not consistently improve performance.
- Crop corrections did not produce significant improvements.
- Strong blur is the main identified robustness weakness.
- Explainability results indicate that the model primarily relies on letter shapes.

## Inference and Calibration

The final inference demo uses temperature scaling fitted on development data only:

- Temperature: `1.3553`
- Confidence cutoff: `0.7686`

Predictions below the confidence cutoff can be rejected rather than assigned a potentially unreliable style.

## Important Notes

- The evaluation uses 1,011 development images and a 240-image scored holdout.
- The dataset contains six imbalanced classes.
- Macro-F1 is the primary evaluation metric.
