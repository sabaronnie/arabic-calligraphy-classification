# Naskh images that get called Thuluth (dev only)

Setup: the 84 dev Naskh images, scored by base224 and cut224 (3 seeds each, so 6 out-of-fold votes per image). Holdout not used.

## Counts
- Called Thuluth in at least 1 of 6 runs: 33 of 84
- At least 3 of 6: 20; at least 4 of 6: 14; all 6: 10
- Called Naskh in all 6 runs: 43; never called Naskh: 13

## The 14 consistently wrong images (id, Thuluth votes of 6, mean P(Thuluth), category, other styles in the same transcription group)
2_138 (6, 1.00, quranic, none), 4_305 (6, 0.99, names of the Prophet, none), 6_239 (6, 0.98, companions, group of 11: Diwani/Naskh/Ruq'ah/Thuluth), 6_308 (6, 0.97, Prophet, none), 7_857 (6, 0.95, invocation, Kufic/Thuluth), 6_451 (6, 0.94, quranic, Diwani/Thuluth), 6_244 (6, 0.93, companions, group of 11), 1_180 (6, 0.91, name, none), 4_393 (6, 0.87, Prophet, Diwani/Thuluth), 6_233 (6, 0.85, companions, group of 11), 6_671 (5, 0.84, non-religious, none), 1_266 (4, 0.67, quranic, none), 1_267 (4, 0.56, quranic, none), 6_240 (4, 0.50, companions, group of 11).

## What stands out
- Four of the 14 (6_239, 6_244, 6_233, 6_240) show the same word, Aisha, and belong to one transcription group of 11 images whose labels span Diwani, Naskh, Ruq'ah and Thuluth. The same word carries four different style labels, so the labels in that group cannot all be right.
- 7 of the 14 sit in a transcription group that also contains another style label (32 of all 84 dev Naskh images do). Same text with different style labels is where label noise is most likely.
- Wrong ones are mostly bold, high-contrast, decorative or stylised pieces (mugs, posters, emblem roundels, gold on black), while correct Naskh is mostly plain, thin, regular lettering. Median aspect 1.23 vs 1.37, median boxes 1 vs 1, so crop shape and box count do not explain it.
- Categories: wrongs lean towards names (companions, Prophet) and quranic; correct ones lean towards non-religious (18) and invocation (10).
- Sources: all 14 wrongs have no source URL; 17 of the 43 always-correct ones are Pinterest and others have URLs.

## Reading
The errors are not random. Some are probably label disagreement (the Aisha group, group-mates with other labels), some are decorative pieces that genuinely look Thuluth-like. A style-expert relabel of these 14 images would show how many are label problems rather than model problems.
