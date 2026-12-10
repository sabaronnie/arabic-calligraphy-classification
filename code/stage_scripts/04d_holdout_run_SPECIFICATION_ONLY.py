# Extracted from colab_docs/colab_04_analysis_robustness_final_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
# NOTE: this is only the specification of the one-shot holdout cell, not the full script.
# per model/seed: P = train_fn(seed)  -> softmax probabilities on the 241 holdout images
# score(): macroF1, balanced accuracy, accuracy -> holdout_final.json (never re-scored: skip if str(seed) already in the file)
# assert len(tr_idx)==1011 and len(ho_idx)==241 and not (set(group[tr_idx]) & set(group[ho_idx]))
# From Dec 10: score only on lib.data()['hom'] (240 images): 5_124.jpg is excluded, it is the same image as dev 1_34.jpg (lib.HOLDOUT_EXCLUDE).
