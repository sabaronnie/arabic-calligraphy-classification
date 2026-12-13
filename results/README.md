# Results

Start with the linked summary in each row. The folder beside it contains any metric tables, per-image predictions, or other saved outputs.

| Experiment | Summary | Files |
| --- | --- | --- |
| Model comparison and training choices | [Initial baselines](model_comparison/initial-baselines.md) · [Model comparison](model_comparison/model-comparison-results.md) · [Training settings](model_comparison/accuracy-experiments-results.md) | [model_comparison](model_comparison/) |
| Data quality | [Duplicate review](data_quality/duplicate-review.md) · [Background removal](data_quality/bg-removal-audit-results.md) | [data_quality](data_quality/) |
| Crops and aspect ratio | [Manual corrections](crops/crop-fix-results.md) · [Square crops](crops/cutcrop-results.md) | [crops](crops/) |
| Class imbalance | [Sampling and loss functions](class_imbalance/class-imbalance-results.md) | [class_imbalance](class_imbalance/) |
| Calibration | [Confidence and abstention](calibration/calibration-results.md) | [calibration](calibration/) |
| Robustness | [Image corruptions](robustness/robustness-grid-results.md) · [Blur augmentation](robustness/blur-aug-second-look-results.md) | [robustness](robustness/) |
| Stroke features | [Geometry and fusion](geometry/geometry-option1-results.md) | [geometry](geometry/) |
| Single-model explainability | [Attributions](explainability/explainability-results.md) · [Naskh errors](explainability/naskh-explainability-results.md) | [explainability](explainability/) |
| Ensemble explainability | [Explainer comparison](explainability_final_ensemble/compare_summary.csv) · [Holdout errors](explainability_final_ensemble/failure-modes-holdout.md) | [explainability_final_ensemble](explainability_final_ensemble/) |
| Additional HICMA training data | [Direct merge](external_training/hicma-results.md) · [Repainting with DINOv2](external_training/hicma-repaint-training-results.md) · [Repainting with CLIP](external_training/hicma-repaint-training-clip-results.md) | [external_training](external_training/) |
| External evaluation | [HICMA](hicma_external_eval/hicma-external-eval-results.md) · [Muharaf](muharaf_ood_eval/muharaf-ood-eval-results.md) | [hicma_external_eval](hicma_external_eval/) · [muharaf_ood_eval](muharaf_ood_eval/) |
| Inference efficiency | [Memory and energy](efficiency/efficiency-memory-energy.md) · [Model size and latency](model_comparison/size_speed.csv) | [efficiency](efficiency/) |

For an overview with links back to the code, see the [experiment index](../EXPERIMENTS.md).
