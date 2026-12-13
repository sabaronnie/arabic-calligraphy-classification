# HICMA external evaluation of the final models (Dec 13)

Code `code/notebooks/16_hicma_external_evaluation.ipynb` (runs `code/experiments/external_data/hicma_external_eval.py`, Colab T4) · per-image
predictions and tables `results/hicma_external_eval/` · confusion matrices
`figures/hicma_external_confusion_<model>.png`. Inference only: the nine saved final checkpoints
(CLIP 224, DINOv2 448 and DINOv2 224 with 8 blocks, 3 seeds each, trained on all 1,011 DuwatBench
development images) were scored on HICMA line images; nothing was trained, calibrated or selected on HICMA.

**Headline (final ensemble, CLIP 224 + DINOv2 448).** On the 4,692 HICMA lines that remain after the
duplicate and text-overlap filter, macro-F1 is 0.834 (page-bootstrap 95% interval 0.737 to 0.882) and
accuracy 0.855, over the four styles shared with DuwatBench. By HICMA source: Set1, the only source with
all four styles, 0.941 (accuracy 0.940); Set3, Naskh only, accuracy 0.960; Set2, 1,473 Naskh lines and
3 Thuluth lines, accuracy 0.642 with 524 of the 1,473 Naskh lines called Thuluth.

**How to read it.**
- HICMA's source and style are strongly confounded (Set2 and Set3 are almost all Naskh), so the
  all-source score mixes sources that differ in more than style. The source rows are the cleaner
  reading. This matches the earlier source diagnosis (`results/external_training/hicma-source-diagnosis.md`).
- Macro-F1 on Set2 and Set3 is over one or two classes and is not comparable with Set1 or with the
  DuwatBench holdout. Only 5 Kufic images survive the filter, so the Kufic F1 is very noisy.
- The Naskh called Thuluth pattern in Set2 is the same direction as the Naskh-to-Thuluth confusion
  found in the [DuwatBench Naskh analysis](../explainability/naskh-explainability-results.md). Whether it has the same cause was not tested.
- Intervals resample HICMA source pages, not lines.
- Small mismatch in the run's own files: the eligibility table at the bottom lists 1,474 eligible Naskh lines in Set2, while the per-image predictions contain 1,473 (1,476 Set2 lines in total with 3 Thuluth). The counts in this note come from the per-image file; the cause of the one-line difference was not checked.
- The 3-member ensemble that also contains DINOv2 224 (8 blocks) scores 0.857 overall; it is an
  alternative that was not chosen as the final model, and this result does not change that choice.

The text below is the generated summary of the run.

Inference-only evaluation of the frozen DuwatBench shortlist; no weights were fitted or updated.

HICMA's `class` field is the per-image style label; its `label` field is the transcription. The supported shared labels are Diwani, Kufic, Naskh, and Thuluth. HICMA's Muhaquaq spelling is normalized to Muhaqqaq and excluded because DuwatBench has no matching class.

Exact and near-duplicate images plus HICMA pages whose normalized text overlaps DuwatBench are excluded using the project's existing `hicma_overlap` rule. HICMA is scored as supplied: one line-level image per row, letterboxed to 224/448 with the project pad colour. No HICMA training examples, calibration, threshold selection, or model selection are used.

HICMA source and style are highly confounded. Read the all-source score together with `source_style_counts.csv` and the source-specific rows in `metrics.csv`; Set2/Set3 are predominantly Naskh manuscript material. Confidence intervals resample source-page groups, not individual lines.

## Overall and source-level scores

```text
   n  macro_f1  accuracy  balanced_accuracy                     model source                 macro_f1_page_bootstrap_95              styles_scored
4692  0.833858  0.854646           0.917389           CLIP224+DINO448    ALL   [0.7372795533850416, 0.8822467565754128]                        NaN
1275  0.940950  0.940392           0.948779           CLIP224+DINO448   Set1     [0.9200280084534234, 0.95809851507989] Diwani,Kufic,Naskh,Thuluth
1476  0.394690  0.642276           0.654447           CLIP224+DINO448   Set2   [0.3817878028404344, 0.4088297528385237]              Naskh,Thuluth
1941  0.979495  0.959815           0.959815           CLIP224+DINO448   Set3   [0.9727272727272728, 0.9852712970439266]                      Naskh
4692  0.857165  0.824808           0.904260 CLIP224+DINO448+DINO224b8    ALL   [0.8401045598623345, 0.8718254754919722]                        NaN
1275  0.938197  0.939608           0.945130 CLIP224+DINO448+DINO224b8   Set1   [0.9158992921968623, 0.9561499903671693] Diwani,Kufic,Naskh,Thuluth
1476  0.358213  0.551491           0.608961 CLIP224+DINO448+DINO224b8   Set2  [0.3443667522172365, 0.37186755007707406]              Naskh,Thuluth
1941  0.978152  0.957239           0.957239 CLIP224+DINO448+DINO224b8   Set3    [0.9708784514327806, 0.984029672246437]                      Naskh
4692  0.717483  0.877664           0.874579                   c224_b4    ALL   [0.6473610390915213, 0.7778158943058124]                        NaN
1275  0.888616  0.887059           0.887077                   c224_b4   Set1   [0.8615138060132346, 0.9099657543323559] Diwani,Kufic,Naskh,Thuluth
1476  0.440652  0.787263           0.394433                   c224_b4   Set2 [0.43362797900012906, 0.44710500892575866]              Naskh,Thuluth
1941  0.969198  0.940237           0.940237                   c224_b4   Set3   [0.9617222638560622, 0.9756476889655683]                      Naskh
4692  0.805132  0.734015           0.867772                   d224_b8    ALL   [0.7871677458424868, 0.8207619089010653]                        NaN
1275  0.926772  0.928627           0.933046                   d224_b8   Set1   [0.9046424682623241, 0.9448274227638798] Diwani,Kufic,Naskh,Thuluth
1476  0.243367  0.319106           0.492532                   d224_b8   Set2 [0.22746280321191223, 0.25889522362822587]              Naskh,Thuluth
1941  0.959249  0.921690           0.921690                   d224_b8   Set3   [0.9482423434830902, 0.9687911932001393]                      Naskh
4692  0.680303  0.774510           0.905185                   d448_b4    ALL   [0.6148042825144842, 0.7417859147467595]                        NaN
1275  0.947866  0.946667           0.957913                   d448_b4   Set1   [0.9270975711662818, 0.9647043166029042] Diwani,Kufic,Naskh,Thuluth
1476  0.319660  0.462737           0.730821                   d448_b4   Set2  [0.30307328605200945, 0.3364093379991607]              Naskh,Thuluth
1941  0.946540  0.898506           0.898506                   d448_b4   Set3   [0.9348423184228304, 0.9570787736317679]                      Naskh
```

## Per-style scores

```text
                    model   style    n  precision   recall       f1
                  c224_b4  Diwani  218   0.888889 0.697248 0.781491
                  c224_b4   Kufic    5   0.250000 1.000000 0.400000
                  c224_b4   Naskh 3667   0.973700 0.878375 0.923584
                  c224_b4 Thuluth  802   0.653133 0.922693 0.764858
                  d448_b4  Diwani  218   0.872881 0.944954 0.907489
                  d448_b4   Kufic    5   0.208333 1.000000 0.344828
                  d448_b4   Naskh 3667   0.985921 0.725661 0.836004
                  d448_b4 Thuluth  802   0.474471 0.950125 0.632890
                  d224_b8  Diwani  218   0.876190 0.844037 0.859813
                  d224_b8   Kufic    5   1.000000 1.000000 1.000000
                  d224_b8   Naskh 3667   0.978440 0.680665 0.802830
                  d224_b8 Thuluth  802   0.395518 0.946384 0.557883
          CLIP224+DINO448  Diwani  218   0.902326 0.889908 0.896074
          CLIP224+DINO448   Kufic    5   0.714286 1.000000 0.833333
          CLIP224+DINO448   Naskh 3667   0.984829 0.832015 0.901996
          CLIP224+DINO448 Thuluth  802   0.560059 0.947631 0.704030
CLIP224+DINO448+DINO224b8  Diwani  218   0.909091 0.871560 0.889930
CLIP224+DINO448+DINO224b8   Kufic    5   1.000000 1.000000 1.000000
CLIP224+DINO448+DINO224b8   Naskh 3667   0.983452 0.794110 0.878696
CLIP224+DINO448+DINO224b8 Thuluth  802   0.505298 0.951372 0.660035
```

## Label audit

```text
source style_raw style_eval label_disposition  rows
  Set1    Diwani     Diwani            shared   243
  Set1     Kufic      Kufic            shared    27
  Set1  Muhaquaq   Muhaqqaq  HICMA-only style    17
  Set1     Naskh      Naskh            shared   304
  Set1   Thuluth    Thuluth            shared  1007
  Set2     Naskh      Naskh            shared  1477
  Set2   Thuluth    Thuluth            shared     3
  Set3     Naskh      Naskh            shared  1954
```

## Eligibility counts

```text
source style_eval  rows  eligible  overlap_dropped
  Set1     Diwani   243       224               19
  Set1      Kufic    27         5               22
  Set1   Muhaqqaq    17         0                8
  Set1      Naskh   304       274               30
  Set1    Thuluth  1007       809              198
  Set2      Naskh  1477      1474                3
  Set2    Thuluth     3         3                0
  Set3      Naskh  1954      1954                0
```
