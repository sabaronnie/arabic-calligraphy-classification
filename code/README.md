# Code

| Location | Contents |
| --- | --- |
| [notebooks](notebooks/) | Colab notebooks for data audits, training, evaluation, and inference. Saved cell outputs are included where available. |
| [baselines_and_checks](baselines_and_checks/) | The numbered Python scripts for frozen-feature and CNN baselines, early fine-tuning, and checks for leakage, duplicates, robustness, and model errors. Some are extracted notebook stages that use artifacts made by preceding stages. |
| [experiments/crops](experiments/crops/) | Crop review tool, square crop experiment, and its training runner. |
| [experiments/explainability](experiments/explainability/) | Code references for single-model SHAP, LIME, Grad-CAM, and the Naskh case study. |
| [experiments/external_data](experiments/external_data/) | HICMA preparation, source diagnostics and repainting, HICMA training comparisons, and external evaluations on HICMA and Muharaf. |
| [experiments/geometry](experiments/geometry/) | Stroke feature extraction, feature fusion, and the Calliar alignment check. |
| [experiments/robustness](experiments/robustness/) | Image corruption evaluation and blur augmentation training. |

The Python files directly in `code/` are shared by multiple experiments.

| Files | Role |
| --- | --- |
| [prep.py](prep.py), [prep_slim.py](prep_slim.py) | Build the data manifest, grouped split, and image crops. |
| [lib.py](lib.py), [lib_slim.py](lib_slim.py) | Define model configurations, training, and prediction routines. |
| [final.py](final.py), [ensemble_analysis.py](ensemble_analysis.py) | Train and evaluate ensembles and compare their predictions. |
| [jobs.py](jobs.py) | Track background data-preparation and training jobs. |

See the [experiment index](../EXPERIMENTS.md) for the notebook, script, or result for each study.
