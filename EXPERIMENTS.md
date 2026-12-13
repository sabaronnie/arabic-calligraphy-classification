# Experiment index

The project classifies six Arabic calligraphy styles on DuwatBench. Model selection used grouped cross-validation on 1,011 development images. Holdout evaluations scored 240 images. Classification results use macro-F1 unless another metric is named.

## Data and evaluation

| Experiment | Summary | Code and results |
| --- | --- | --- |
| DuwatBench data audit | Inspected class balance, image quality, transcriptions, and duplicate groups. | [Notebook](code/notebooks/02_explore_duwatbench.ipynb) · [Duplicate review](results/data_quality/duplicate-review.md) |
| HICMA data audit | Profiled manuscript lines by style and source and checked overlap with DuwatBench. | [Notebook](code/notebooks/01_explore_hicma.ipynb) |
| Calliar stroke audit | Examined stroke trajectories, coverage, and geometry. The stroke-to-image check found that the clean renderings align with their trajectories. | [EDA notebook](code/notebooks/02b-explore_calliar.ipynb) · [Alignment check](code/notebooks/06_geometry_option1.ipynb) |
| Split leakage | Measured how keeping related images in separate folds inflates the DINOv2 score. | [Notebook](code/notebooks/03_leakage_inflation_c1.ipynb) |
| Background removal | Audited Otsu thresholding across DuwatBench. About 23% of crops exceeded the ink-coverage flag for likely damage. | [Notebook](code/notebooks/07_background_removal_audit.ipynb) · [Results](results/data_quality/bg-removal-audit-results.md) |

## Model development

| Experiment | Summary | Code and results |
| --- | --- | --- |
| Baselines and frozen features | Compared metadata, HOG/SVM, ResNet18, and linear probes on frozen CLIP and DINOv2 features. | [Baselines](code/baselines_and_checks/03a_hog_svm_and_resnet18_abc.py) · [Probes](code/baselines_and_checks/02b_linear_probes_metadata_baseline.py) · [Results](results/model_comparison/initial-baselines.md) |
| Backbone fine-tuning | Fine-tuned the last transformer blocks and a classification head on DuwatBench. | [Code](code/baselines_and_checks/03b_finetune_dinov2_and_clip.py) |
| Training and input comparisons | Tested backbone size, resolution, trainable blocks, training length, augmentation, grayscale, contrast normalization, and line-level crops. The alternatives yielded no clear gain over the reference recipe. | [Code](code/lib.py) · [Results](results/model_comparison/accuracy-experiments-results.md) |
| Manual crop corrections | Compared automatic crops with manually corrected crops. No clear overall improvement. | [Notebook](code/notebooks/04_model_and_crop_selection.ipynb) · [Results](results/crops/crop-fix-results.md) |
| Ensemble selection | Selected CLIP-224 plus DINOv2-448. It scored 0.876 on development, 0.907 on the holdout averaged across seeds, and 0.921 on the holdout with all six checkpoints averaged. | [Notebook](code/notebooks/05_main_ensemble_training_and_testing.ipynb) · [Results](results/model_comparison/model-comparison-results.md) |
| Final model comparison | Compared the ensemble, individual backbones, and CNNs, including a higher learning rate for CNNs. The ensemble led the per-seed comparison. With seeds merged, its advantage over DINOv2-448 alone was inconclusive. | [Notebook](code/notebooks/10_dec13_model_comparison_completed.ipynb) · [Results](results/model_comparison/model-comparison-results.md) |
| Class imbalance | Compared balanced sampling, untreated sampling, weighted cross-entropy, and focal loss. No clear difference in the one-seed comparison. | [Notebook](code/notebooks/12_class_imbalance_run.ipynb) · [Results](results/class_imbalance/class-imbalance-results.md) |
| Prediction adjustment | Tested class priors and class-specific score offsets. Neither improved cross-validation. | [Results](results/model_comparison/prediction-adjustment-results.md) |
| Crop geometry | Examined Naskh errors by aspect ratio, compared square windows with letterboxing, and averaged the two views. None yielded a clear overall gain. | [Code](code/experiments/crops/cutcrop.py) · [Letterboxing](results/crops/naskh-letterbox-results.md) · [Windows](results/crops/cutcrop-results.md) · [View averaging](results/crops/cutcrop-averaging-results.md) |
| Stroke geometry and fusion | Image-derived geometry alone reached 0.663 with layout features. Combining it with image predictions gave no clear gain. | [Notebook](code/notebooks/06_geometry_option1.ipynb) · [Results](results/geometry/geometry-option1-results.md) |

## Training with external data

| Experiment | Summary | Code and results |
| --- | --- | --- |
| Direct HICMA addition | Added HICMA manuscript lines to DuwatBench training, with a separate test that also included Thuluth. Overall performance did not improve. | [Code](code/experiments/external_data/hicma_exp.py) · [Direct merge](results/external_training/hicma-results.md) · [Thuluth test](results/external_training/hicma-thuluth-results.md) |
| HICMA source differences | Measured how readily HICMA and DuwatBench could be distinguished. Matching crop aspect ratios reduced source separation. | [Source analysis](results/external_training/hicma-source-diagnosis.md) · [Crop matching](results/external_training/hicma-crop-matching-results.md) |
| Repainted HICMA with DINOv2-224 | Matched manuscript crops to DuwatBench geometry and appearance. Adding all three styles lowered macro-F1, and adding Diwani and Naskh gave no clear gain. | [Code](code/experiments/external_data/runq3.py) · [Repainting](results/external_training/hicma-repaint-results.md) · [Results](results/external_training/hicma-repaint-training-results.md) |
| Repainted HICMA with CLIP-224 | Compared the same HICMA additions against CLIP alone. Neither produced a clear gain. | [Notebook](code/notebooks/18_hicma_training_clip_member.ipynb) · [Results](results/external_training/hicma-repaint-training-clip-results.md) |

## Robustness and model analysis

| Experiment | Summary | Code and results |
| --- | --- | --- |
| Corruption robustness | Tested blur, JPEG compression, contrast loss, and noise. Strong blur caused the largest macro-F1 drop. | [Notebook](code/notebooks/08_robustness_grid_run.ipynb) · [Results](results/robustness/robustness-grid-results.md) |
| Blur augmentation | Retrained both ensemble members with stronger blur augmentation. Macro-F1 improved substantially on heavily blurred images. | [Notebook](code/notebooks/09_blur_aug_second_look_run.ipynb) · [Results](results/robustness/blur-aug-second-look-results.md) |
| Calibration and abstention | Fit temperature and confidence cutoffs on development predictions. Holdout accuracy among answered predictions stayed near 95%, while the holdout calibration improvement was inconclusive. | [Notebook](code/notebooks/13_calibration_final_ensemble.ipynb) · [Results](results/calibration/calibration-results.md) |
| Single-model explainability | Compared SHAP, LIME, and Grad-CAM and tested how edits to ink, padding, and color affect predictions. | [Code](code/experiments/explainability/explainability-code.md) · [Results](results/explainability/explainability-results.md) |
| Ensemble explainability and disagreement | Compared explainers, attribution stability, input ablations, and checkpoint disagreement. Removing ink or shuffling patches sharply reduced performance. | [Notebook](code/notebooks/11_dec13_explainability_run_executed.ipynb) · [Tables](results/explainability_final_ensemble/) |
| Naskh error analysis | Used explanations and input edits to examine recurring Naskh–Thuluth confusions and flag ambiguous labels. | [Single-model code](code/experiments/explainability/naskh-explainability-code.md) · [Single-model results](results/explainability/naskh-explainability-results.md) · [Ensemble tables](results/explainability_final_ensemble/naskh_rows.csv) · [Label review](results/explainability/naskh-thuluth-mislabel-analysis.md) |
| Holdout error review | Reviewed all 16 errors made by the six-checkpoint ensemble. Display lettering and artistic layouts accounted for most errors. | [Results](results/explainability_final_ensemble/failure-modes-holdout.md) |
| Embedding analysis | Compared frozen and fine-tuned features using t-SNE and silhouette scores. Style separation increased after fine-tuning. | [Notebook and plots](code/notebooks/14_embedding_tsne_clip_dino448.ipynb) |

## External evaluation and inference

| Experiment | Summary | Code and results |
| --- | --- | --- |
| HICMA external test | Scored four shared styles on 4,692 lines. Macro-F1 was 0.834 overall, with substantial variation by source. | [Notebook](code/notebooks/16_hicma_external_evaluation.ipynb) · [Results](results/hicma_external_eval/hicma-external-eval-results.md) |
| Muharaf confidence audit | Scored 22,092 unlabeled handwriting lines. Median confidence was 0.800, compared with 0.997 on DuwatBench. | [Notebook](code/notebooks/17_muharaf_external_evaluation.ipynb) · [Results](results/muharaf_ood_eval/muharaf-ood-eval-results.md) |
| End-to-end inference | Evaluated CRAFT automatic cropping with the calibrated ensemble. Holdout macro-F1 was 0.909 with automatic crops and 0.921 with training crops. | [Notebook and results](code/notebooks/15_inference_demo.ipynb) |
| Inference efficiency | Compared model size and latency, and measured peak GPU memory and energy per image for the final ensemble at batch sizes 1 and 64. | [Notebook](code/notebooks/19_efficiency_memory_energy.ipynb) · [Latency](results/model_comparison/size_speed.csv) · [Memory and energy](results/efficiency/efficiency-memory-energy.md) |
