# Inference peak GPU memory and energy

Code `code/notebooks/19_efficiency_memory_energy.ipynb`, run 2026-12-13 on a Tesla T4 (driver 580.82.07, torch 2.14.1+cu130, transformers 5.24.1), fp16.

## Lines for report section V-H

- Ensemble of all six checkpoints: peak memory 5034 MB (batch 64), 3288 MB (batch 1); energy 4.01 J per image at batch 64 (2.2 J above idle)
- Idle GPU power: 30.1 W

## All measurements (mean of 3 repeats of 20 s)

| setup | batch | peak allocated MB | peak reserved MB | driver used MB | ms per image | average W | J per image | J above idle | counter J per image | spread of J over repeats |
|---|---|---|---|---|---|---|---|---|---|---|
| Ensemble of all six checkpoints | 64 | 5034 | 5488 | 6099 | 60.31 | 66.5 | 4.011 | 2.197 | 3.992 | 11.6% |
| Ensemble of all six checkpoints | 1 | 3288 | 3307 | 3918 | 77.00 | 64.6 | 4.975 | 2.659 | 4.964 | 4.6% |

Idle GPU power: 28.1 W before the measurements and 32.1 W after; "above idle" uses their mean.

Latency check, ms per image at batch 64 (this run against size_speed.csv): Ensemble of all six checkpoints 60.31 against 70.71.

## Method and caveats

- Peak memory is PyTorch's peak counter (weights, input and activations). It leaves out the CUDA context; "driver used" includes it, along with memory PyTorch has cached.
- Energy is average board power times duration, divided by images. It is whole-GPU power only: CPU, image loading and preprocessing are not included.
- Each forward pass is followed by a GPU synchronisation, so ms per image can be slightly above the earlier timing.
- Inputs are random tensors and heads are untrained; CLIP's text encoder is not loaded. A pipeline that loads the full CLIP model uses more memory.
