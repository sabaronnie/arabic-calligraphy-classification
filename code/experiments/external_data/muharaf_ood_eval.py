"""Inference-only out-of-domain confidence audit on public Muharaf line images.

Muharaf has transcription and line-image annotations, but no calligraphy-style
ground truth. Therefore this script reports predicted-style mix, maximum
softmax confidence, and normalized entropy only; it does not claim accuracy,
macro-F1, or calibrated OOD detection. It scores the same frozen shortlist as
code/experiments/external_data/hicma_external_eval.py and never fits or updates model weights.

Run after loading prep.py, lib.py, and final.py into the shared Colab namespace:

    exec(open('code/experiments/external_data/muharaf_ood_eval.py').read(), globals())
    run_muharaf_ood_eval()  # all public line rows; optionally pass max_samples=5000

Requires the saved Duwat-only weights in work/final/weights and the Hugging
Face `datasets` package. The dataset is image-to-text line material, not a
style-labelled calligraphy test set. Results are descriptive and line-level.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image


MUHARAF_MEMBERS = ("c224_b4", "d448_b4", "d224_b8")
MUHARAF_SEEDS = (0, 1, 2)
MUHARAF_ENSEMBLES = {
    "CLIP224+DINO448": ("c224_b4", "d448_b4"),
    "CLIP224+DINO448+DINO224b8": ("c224_b4", "d448_b4", "d224_b8"),
}
MUHARAF_LABELS = ("Diwani", "Kufic", "Naskh", "Nasta'liq", "Ruq'ah", "Thuluth")


def _muharaf_scores(path, ds, indices, batch_size=16):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    trained_on = str(ck.get("trained_on", ""))
    if "DuwatBench" not in trained_on or "HICMA" in trained_on:
        raise ValueError("Only DuwatBench-only saved checkpoints may be scored: " + path)
    if tuple(ck.get("classes", ())) != MUHARAF_LABELS:
        raise ValueError("Unexpected model class order in " + path)
    f, head, cfg, norm, _ = load_member(path)
    pred, conf, entropy, probs_all = [], [], [], []
    res = 448 if cfg["arr"] == "img448" else 224
    for start in range(0, len(indices), batch_size):
        rows = [ds[int(i)] for i in indices[start:start + batch_size]]
        imgs = [r["image"].convert("RGB") for r in rows]
        x_np = np.stack([lb(im, res) for im in imgs])
        x = torch.from_numpy(x_np).to(dev).permute(0, 3, 1, 2).contiguous()
        p = _predict(f, head, x, np.arange(len(x), dtype=np.int64), cfg, norm, bs=batch_size)
        pred.append(p.argmax(1)); conf.append(p.max(1)); entropy.append(-(p * np.log(np.clip(p, 1e-9, 1))).sum(1) / np.log(len(MUHARAF_LABELS)))
        probs_all.append(p)
        del x, x_np
    del f, head
    torch.cuda.empty_cache()
    return np.concatenate(pred), np.concatenate(conf), np.concatenate(entropy), np.concatenate(probs_all)


def _muharaf_in_domain_reference(member, members, output_dir):
    """Use saved, out-of-sample DuwatBench holdout probabilities as a confidence reference."""
    ids_path = FINAL + "/holdout_ids.csv"
    if not os.path.exists(ids_path):
        return None
    ids = pd.read_csv(ids_path)
    if "scored" not in ids:
        return None
    if member is not None:
        p_by_seed = [np.load(FINAL + "/probs/%s_s%d.npy" % (member, s)) for s in MUHARAF_SEEDS]
    else:
        p_by_seed = []
        for m in members:
            p_by_seed.extend(np.load(FINAL + "/probs/%s_s%d.npy" % (m, s)) for s in MUHARAF_SEEDS)
    if any(len(p) != len(ids) for p in p_by_seed):
        return None
    lp = np.mean([np.log(np.clip(p, 1e-9, 1)) for p in p_by_seed], axis=0)
    q = np.exp(lp - lp.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    q = q[ids.scored.astype(bool).to_numpy()]
    return dict(n=int(len(q)), confidence_median=float(np.median(q.max(1))),
                confidence_q10_q90=[float(x) for x in np.percentile(q.max(1), [10, 90])],
                normalized_entropy_median=float(np.median(-(q * np.log(np.clip(q, 1e-9, 1))).sum(1) / np.log(6))))


def run_muharaf_ood_eval(max_samples=None, seed=20261213):
    """Score public Muharaf line images with saved checkpoints; no training or threshold fitting."""
    for required in ("load_member", "_predict", "lb", "FINAL", "W", "dev"):
        if required not in globals():
            raise RuntimeError("Load code/prep.py, code/lib.py, and code/final.py first; missing " + required)
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen shortlist currently uses CUDA inference; run this in the project's Colab GPU runtime.")
    from datasets import load_dataset

    ds = load_dataset("aamijar/muharaf-public", split="train")
    total = len(ds)
    dataset_fingerprint = getattr(ds, "_fingerprint", None)
    if max_samples is None or int(max_samples) >= total:
        indices = np.arange(total, dtype=np.int64)
    else:
        if int(max_samples) < 1:
            raise ValueError("max_samples must be positive or None")
        indices = np.sort(np.random.default_rng(seed).choice(total, int(max_samples), replace=False))

    out_dir = W + "/muharaf_ood_eval"
    os.makedirs(out_dir, exist_ok=True)
    text_rows = []
    for j, ds_i in enumerate(indices):
        row = ds[int(ds_i)]
        text_rows.append(dict(dataset_index=int(ds_i), transcription=str(row.get("text", ""))))
    frame = pd.DataFrame(text_rows)
    frame["transcription_length"] = frame.transcription.str.len()
    predictions = {}
    artifacts = []
    for member in MUHARAF_MEMBERS:
        seed_probs = []
        for s in MUHARAF_SEEDS:
            path = FINAL + "/weights/%s_s%d.pt" % (member, s)
            if not os.path.exists(path):
                raise FileNotFoundError("Missing pre-trained shortlist checkpoint (no retraining is performed): " + path)
            pr, cf, en, probs = _muharaf_scores(path, ds, indices)
            seed_probs.append(probs)
            artifacts.append(dict(member=member, seed=s, checkpoint=os.path.relpath(path)))
        predictions[member] = np.mean([np.log(np.clip(p, 1e-9, 1)) for p in seed_probs], axis=0)
        del seed_probs
    for name, members in MUHARAF_ENSEMBLES.items():
        predictions[name] = np.mean([predictions[m] for m in members], axis=0)

    summaries = []
    for name, lp in predictions.items():
        p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        yhat = np.asarray(MUHARAF_LABELS)[p.argmax(1)]
        conf = p.max(1)
        entropy = -(p * np.log(np.clip(p, 1e-9, 1))).sum(1) / np.log(6)
        frame[name + "_predicted_style"] = yhat
        frame[name + "_max_softmax"] = conf
        frame[name + "_normalized_entropy"] = entropy
        ref = _muharaf_in_domain_reference(name if name in MUHARAF_MEMBERS else None,
                                            MUHARAF_ENSEMBLES.get(name, ()), out_dir)
        summaries.append(dict(model=name, n=int(len(p)), predicted_style_mix={s: int((yhat == s).sum()) for s in MUHARAF_LABELS},
                              confidence_median=float(np.median(conf)), confidence_q10_q90=[float(x) for x in np.percentile(conf, [10, 90])],
                              normalized_entropy_median=float(np.median(entropy)),
                              fraction_confidence_ge_0_76=float(np.mean(conf >= 0.76)),
                              duwat_holdout_confidence_reference=ref))

    frame.to_csv(out_dir + "/per_line_predictions.csv", index=False)
    with open(out_dir + "/summary.json", "w", encoding="utf-8") as f:
        json.dump(dict(dataset="aamijar/muharaf-public", dataset_fingerprint=dataset_fingerprint, rows_available=total, rows_scored=len(indices),
                       sampling=("all rows" if len(indices) == total else "uniform deterministic sample"), seed=seed,
                       warning="No style labels are supplied. These are confidence and prediction-distribution diagnostics only, not classification accuracy, calibrated OOD detection, or evidence of correct style predictions.",
                       checkpoints=artifacts, models=summaries), f, ensure_ascii=False, indent=2)
    report = ["# Muharaf out-of-domain confidence audit", "",
              "This inference-only audit scores the saved DuwatBench models on public Muharaf line images. Muharaf supplies image/text annotations but no calligraphy-style labels, so no accuracy or macro-F1 is computed. Maximum softmax and entropy are uncalibrated diagnostics, not proof that a prediction is correct or that the model detects OOD inputs.",
              "", "The reference, when available, is the same model's saved predictions on the DuwatBench locked holdout. The 0.76 fraction is shown only as a descriptive threshold borrowed from the older DINO demo; it was not tuned for these models or on Muharaf.", "",
              "```json", json.dumps(summaries, ensure_ascii=False, indent=2), "```", ""]
    with open(out_dir + "/summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    return pd.DataFrame(summaries), frame
