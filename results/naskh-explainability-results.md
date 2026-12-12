# Naskh images called Thuluth: SHAP and edit tests (dev only, Dec 12)

Setup: baseline recipe (base224: DINOv2-base, last 4 blocks, 224 px letterbox, original union crops, seed 0) retrained per fold; each dev Naskh image (84) is explained by the model of the fold that held it out, so no image is explained by a model that trained on it. Holdout not used. SHAP (Partition, blur masker, 600 evaluations) on the log-odds of the predicted class and of Naskh. Edit tests: pad recoloured black, ink removed (inpainted), ink only on grey, grayscale, patch shuffle, 3 px blur.

Groups: 59 Naskh predicted Naskh ("right"); 14 earlier-flagged images (10 plain, 4 "Aisha" 6_233, 6_239, 6_240, 6_244), all 14 again called Thuluth by this independently retrained model; 11 other Naskh errors.

## Numbers (group means)
- P(Naskh): right 0.91; flagged 0.03 (P(Thuluth) 0.95); other errors 0.10 (P(Thuluth) 0.38)
- Padding share of the input: right 0.50; flagged 0.33; Aisha 0.22 (flagged images are squarer)
- Share of positive SHAP on padding: right 0.12; flagged 0.05
- Naskh evidence (SHAP for the Naskh class): total positive 0.027 right vs 0.007 flagged; total negative -0.008 right vs -0.033 flagged. Share of that evidence on ink: 0.26 right vs 0.15 flagged
- Still predicted Naskh after: pad black right 0.97 / flagged 0.00; grayscale 0.98 / 0.00; ink only 0.80 / 0.00; blur 0.95 / 0.20; ink removed 0.69 / 0.50; shuffle 0.71 / 0.30 (Aisha: 0.00 for every edit)
- With a 3 px blur these flip back to Naskh: 1_180 (P 0.96), 6_451 (0.69), 6_244 (0.44), 1_266 (0.20 partly)

## Reading
The flagged images are not close calls: the model finds more evidence against Naskh than for it, and colour, padding and ink isolation do not change it. They are bold, decorative or stylised pieces that read as Thuluth/Diwani by letter shape (compact, high-contrast, squarish layouts). Three of them (1_180, 6_451, 6_244) lose the Thuluth call under a mild blur, so fine surface detail (texture, 3D effect, rendering) is what pushes them; the other nine are called Thuluth for their letterforms. The 4 Aisha images are the strongest label-doubt cases: one word, one transcription group of 11 images carrying four different style labels, and the model is confident (P(Thuluth) 0.93) with no edit changing it.
