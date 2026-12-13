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

- `code/` – Training pipeline, notebooks, inference and evaluation scripts.
- `colab_docs/` – Original Google Colab documentation.
- `data/` – Dataset-related metadata and crop corrections.
- `results/` – Experiment results, predictions and analysis.
- `figures/` – Confusion matrices, explainability plots and visualizations.
- `EXPERIMENTS.md` – Complete index of experiments, findings and corresponding files.

## How to Run

The main environment is Google Colab with a Tesla T4 GPU.

1. Upload the project ZIP to `/content` in Colab.
2. Run the setup cell to extract the project.
3. Open `code/05_main_ensemble_training_and_testing.ipynb`.
4. Run the notebook to prepare the data, train the final ensemble and evaluate it.
5. Use `code/15_inference_demo.ipynb` to test predictions on new images.

For model comparison and crop experiments, use:
`code/04_model_and_crop_selection.ipynb`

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
- The holdout has been evaluated multiple times; this must be disclosed in the final report.

For detailed methodology, experiment comparisons, implementation details and limitations, refer to `EXPERIMENTS.md` and the individual reports in `results/`.
