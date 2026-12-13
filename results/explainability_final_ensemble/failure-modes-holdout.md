# Failure modes of the final ensemble on the holdout

Model: CLIP ViT-B/16 224 + DINOv2-base 448, last 4 blocks, 3 seeds each. 240 scored holdout images, 16 errors.
Descriptive only: nothing was trained, selected or relabelled from this.

| Failure mode | Errors | True -> predicted | Image ids | Caught by abstention |
|---|---|---|---|---|
| Short word or name in large display lettering | 7 | Naskh->Thuluth 5, Diwani->Thuluth 1, Ruq'ah->Thuluth 1 | 6_321, 4_397, 2_105, 6_360, 7_829, 4_357, 6_535 | 2 of 7 |
| Artistic layout or painted / textured background | 5 | Diwani->Thuluth 3, Thuluth->Diwani 2 | 2_95, 7_811, 6_349, 6_335, 7_864 | 0 of 5 |
| Borderline: seeds disagree | 3 | Thuluth->Diwani 1, Thuluth->Naskh 1, Ruq'ah->Diwani 1 | 6_495, 7_826, ruq55 | 3 of 3 |
| Label looks doubtful | 1 | Nasta'liq->Thuluth 1 | 6_724 | 0 of 1 |
| Total | 16 | 11 predicted Thuluth | | 5 of 16 |

Other counts: 13 of 16 are wrong in all three seeds. In 10 of 16 both backbones are wrong on their own; in the other 6 one backbone had the right style.

How to read this:
- The groups are one reviewer's (Claude's) visual judgement, one group per image. They were not checked by a calligraphy expert, and some images fit two groups (7_829 is both a single word and a painting).
- How common each feature is among the 224 correct images was not counted, so the groups describe the errors and do not show that the feature causes them.
- "Label looks doubtful" lists only the clearest case. Several of the display-lettering pieces labelled Naskh also look close to Thuluth; an earlier dev-only check raised label questions about similar images.
- "Caught by abstention" uses the frozen calibration (T = 1.325788, cutoff 0.752755).
- Thuluth is also the largest class (145 of 240).

Files: results/explainability_final_ensemble/failure-modes-holdout.csv (one row per error), figures/failure_modes_holdout.png.
