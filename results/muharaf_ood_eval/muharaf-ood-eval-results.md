# Muharaf out-of-domain confidence audit (Dec 13)

Code `code/notebooks/17_muharaf_external_evaluation.ipynb` (runs `code/experiments/external_data/muharaf_ood_eval.py`, Colab T4) · per-line
predictions `results/muharaf_ood_eval/per_line_predictions.csv.gz` (read it directly with pandas) and
`results/muharaf_ood_eval/summary.json`. Inference only, on all 22,092 rows of the public Muharaf release
(`aamijar/muharaf-public`, train split, fingerprint b6f832c03a924163), with the saved final checkpoints.

**Headline (final ensemble, CLIP 224 + DINOv2 448).** There are no style labels, so no accuracy or F1 exists.
What can be compared is how sure the model is. The median confidence is 0.800 on Muharaf lines and 0.997 on
the 240 DuwatBench holdout images; the 10% to 90% range is 0.55 to 0.96 on Muharaf and 0.83 to 0.999 on the
holdout. The median normalized entropy is 0.33 against 0.014. 57.4% of Muharaf lines have confidence of at
least 0.76; on the holdout at least 90% do (its 10% quantile is 0.83). The predicted styles are Naskh 16,062
(72.7%), Ruq'ah 5,890 (26.7%) and the other four together 140 (0.6%).

**How to read it.**
- Confidence is plain maximum softmax, not temperature-scaled, so it is not the calibrated confidence of
  `results/calibration/calibration-results.md`. The 0.76 threshold is borrowed from the older single-model demo; it was not
  tuned for these models or on Muharaf and is not the calibrated cutoff 0.7686.
- The lower confidence is consistent with unfamiliar material, but it does not show that the model detects
  out-of-domain input, and it says nothing about whether the predicted styles are right. The model has only
  six classes and no "none of these" option.
- The large Ruq'ah share is notable, because Ruq'ah is the everyday handwriting style and Muharaf is
  handwritten text. That reading is an interpretation and was not checked against any labels.
- A real accuracy number would need a hand-labelled random sample of Muharaf lines; none was made.
- The individual members and the 3-member ensemble were scored too; see the tables below.

The text below is the generated summary of the run.

This inference-only audit scores the saved DuwatBench models on public Muharaf line images. Muharaf supplies image/text annotations but no calligraphy-style labels, so no accuracy or macro-F1 is computed. Maximum softmax and entropy are uncalibrated diagnostics, not proof that a prediction is correct or that the model detects OOD inputs.

The reference, when available, is the same model's saved predictions on the DuwatBench locked holdout. The 0.76 fraction is shown only as a descriptive threshold borrowed from the older DINO demo; it was not tuned for these models or on Muharaf.

```json
[
  {
    "model": "c224_b4",
    "n": 22092,
    "predicted_style_mix": {
      "Diwani": 83,
      "Kufic": 344,
      "Naskh": 12712,
      "Nasta'liq": 362,
      "Ruq'ah": 8525,
      "Thuluth": 66
    },
    "confidence_median": 0.7526072263717651,
    "confidence_q10_q90": [
      0.49451389610767366,
      0.9692903399467468
    ],
    "normalized_entropy_median": 0.418523989320894,
    "fraction_confidence_ge_0_76": 0.4896795219989136,
    "duwat_holdout_confidence_reference": {
      "n": 240,
      "confidence_median": 0.9895765781402588,
      "confidence_q10_q90": [
        0.759470683336258,
        0.9963914394378662
      ],
      "normalized_entropy_median": 0.03818608105360621
    }
  },
  {
    "model": "d448_b4",
    "n": 22092,
    "predicted_style_mix": {
      "Diwani": 70,
      "Kufic": 3,
      "Naskh": 16970,
      "Nasta'liq": 23,
      "Ruq'ah": 4976,
      "Thuluth": 50
    },
    "confidence_median": 0.8721182346343994,
    "confidence_q10_q90": [
      0.5808165431022644,
      0.9875757694244385
    ],
    "normalized_entropy_median": 0.23324943158642886,
    "fraction_confidence_ge_0_76": 0.690068803186674,
    "duwat_holdout_confidence_reference": {
      "n": 240,
      "confidence_median": 0.9985207915306091,
      "confidence_q10_q90": [
        0.8665191292762756,
        0.999907660484314
      ],
      "normalized_entropy_median": 0.006726224283169871
    }
  },
  {
    "model": "d224_b8",
    "n": 22092,
    "predicted_style_mix": {
      "Diwani": 131,
      "Kufic": 18,
      "Naskh": 16102,
      "Nasta'liq": 106,
      "Ruq'ah": 5672,
      "Thuluth": 63
    },
    "confidence_median": 0.8704417943954468,
    "confidence_q10_q90": [
      0.5508327424526215,
      0.9900068938732147
    ],
    "normalized_entropy_median": 0.2589067794091047,
    "fraction_confidence_ge_0_76": 0.674633351439435,
    "duwat_holdout_confidence_reference": {
      "n": 240,
      "confidence_median": 0.9985922574996948,
      "confidence_q10_q90": [
        0.8665839314460755,
        0.9998826503753662
      ],
      "normalized_entropy_median": 0.006598473542250131
    }
  },
  {
    "model": "CLIP224+DINO448",
    "n": 22092,
    "predicted_style_mix": {
      "Diwani": 68,
      "Kufic": 10,
      "Naskh": 16062,
      "Nasta'liq": 19,
      "Ruq'ah": 5890,
      "Thuluth": 43
    },
    "confidence_median": 0.7998849749565125,
    "confidence_q10_q90": [
      0.5501729905605316,
      0.9579897582530975
    ],
    "normalized_entropy_median": 0.3305470172305709,
    "fraction_confidence_ge_0_76": 0.5736013036393265,
    "duwat_holdout_confidence_reference": {
      "n": 240,
      "confidence_median": 0.9966048002243042,
      "confidence_q10_q90": [
        0.8286617040634155,
        0.9993452548980712
      ],
      "normalized_entropy_median": 0.014076997695069749
    }
  },
  {
    "model": "CLIP224+DINO448+DINO224b8",
    "n": 22092,
    "predicted_style_mix": {
      "Diwani": 71,
      "Kufic": 7,
      "Naskh": 16661,
      "Nasta'liq": 5,
      "Ruq'ah": 5303,
      "Thuluth": 45
    },
    "confidence_median": 0.8187888264656067,
    "confidence_q10_q90": [
      0.5561075508594513,
      0.9649384379386902
    ],
    "normalized_entropy_median": 0.31668468182215614,
    "fraction_confidence_ge_0_76": 0.6146568893717183,
    "duwat_holdout_confidence_reference": {
      "n": 240,
      "confidence_median": 0.9975777864456177,
      "confidence_q10_q90": [
        0.8505201697349549,
        0.9996334314346313
      ],
      "normalized_entropy_median": 0.010521430911150334
    }
  }
]
```
