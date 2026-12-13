# Initial DuwatBench baselines

These runs used 1,011 development images and the original 241-image holdout. Transformer and ResNet18 cross-validation used three seeds and five grouped folds. The [final model comparison](model-comparison-results.md) uses the 240-image scored holdout and reports the selected ensemble.

## Development cross-validation

| Model | macro-F1 (SD) | balanced acc | accuracy | runs |
|---|---|---|---|---|
| DINOv2-base, last 4 blocks fine-tuned | 0.841 (0.027) | 0.821 | 0.875 | 15 |
| CLIP ViT-B/16, last 4 blocks fine-tuned | 0.810 (0.032) | 0.805 | 0.862 | 15 |
| DINOv2-base frozen + logistic regression | 0.714 (0.046) | 0.714 | 0.800 | 15 |
| CLIP ViT-B/16 frozen probe | 0.709 (0.033) | 0.715 | 0.780 | 15 |
| DINOv2-small frozen probe | 0.689 (0.042) | 0.695 | 0.778 | 15 |
| ViT-B/16 (IN-21k) frozen probe | 0.654 (0.042) | 0.650 | 0.743 | 15 |
| ConvNeXt-Tiny frozen probe | 0.626 (0.046) | 0.629 | 0.726 | 15 |
| ResNet18 config C (balanced sampling, aug) + layer4 | 0.622 (0.037) | 0.645 | 0.708 | 15 |
| ResNet18 config A (class weights, no aug) + layer4 | 0.606 (0.046) | 0.634 | 0.696 | 15 |
| ResNet18 config B (class weights, aug) + layer4 | 0.604 (0.050) | 0.640 | 0.684 | 15 |
| ResNet50 frozen probe | 0.569 (0.043) | 0.576 | 0.686 | 15 |
| HOG (8,100 features) + LinearSVM | 0.405 (0.038) | 0.456 | 0.539 | 15 |
| ResNet18 classifier only (A / B / C) | 0.318 / 0.304 / 0.316 | - | - | 15 |
| Metadata only (size, aspect, colour; random forest) | 0.309 (0.039) | 0.297 | 0.584 | 15 |

The development majority-class accuracy was 0.554. ResNet18 A used class weights, B added augmentation, and C used balanced sampling with augmentation. An exploratory geometric average of the initial CLIP and DINOv2 out-of-fold predictions reached **0.859 macro-F1**, compared with **0.841** for DINOv2 and **0.813** for CLIP in that comparison.

## Initial holdout evaluation

| Model | macro-F1 |
|---|---|
| CLIP ViT-B/16 fine-tuned | 0.862 |
| DINOv2-base fine-tuned | 0.861 (seeds 0.867 / 0.870 / 0.848; group-bootstrap 95% CI [0.805, 0.906]) |
| ResNet18 config C + layer4 | 0.671 |
| HOG + LinearSVM | 0.398 |
| Metadata random forest | 0.370 |

The paired group-bootstrap interval for the DINOv2 minus CLIP macro-F1 difference was −0.037 to +0.038. DINOv2 per-style F1 was 0.980 for Kufic, 0.914 for Thuluth, 0.896 for Ruq’ah, 0.890 for Nasta’liq, 0.778 for Naskh, and 0.711 for Diwani.

## Code

- [Frozen feature extraction](../../code/baselines_and_checks/02a_extract_frozen_features.py) and [linear probes and metadata baseline](../../code/baselines_and_checks/02b_linear_probes_metadata_baseline.py).
- [HOG/SVM and ResNet18](../../code/baselines_and_checks/03a_hog_svm_and_resnet18_abc.py) and [initial transformer fine-tuning](../../code/baselines_and_checks/03b_finetune_dinov2_and_clip.py).
- [Single-model calibration](../calibration/calibration-results.md#single-dinov2-baseline) and [development error analysis](../explainability/explainability-results.md#single-dinov2-development-analysis).
