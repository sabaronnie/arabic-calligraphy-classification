"""External, inference-only evaluation of the frozen DuwatBench shortlist on HICMA.

Run in the project's Colab runtime after loading prep.py, lib.py, and final.py
into the shared notebook namespace, and after placing the HICMA archive under
/content/hicma (or allowing hicma_prep.hicma_download() to fetch it):

    exec(open('code/prep.py').read(), globals())
    exec(open('code/lib.py').read(), globals())
    exec(open('code/final.py').read(), globals())
    exec(open('code/experiments/external_data/hicma_prep.py').read(), globals())
    exec(open('code/experiments/external_data/hicma_external_eval.py').read(), globals())
    run_hicma_external_eval()

Requires the already-trained weights in work/final/weights/*.pt. This script
never calls fit_full(), optimizer code, or any training function. It evaluates
the three shortlisted members and the two preselected ensembles. HICMA pages
overlapping DuwatBench under the project's existing strict exact/dHash/text
rule are excluded before scoring. All eligible HICMA sources are retained;
metrics are also broken down by source because source and style are strongly
confounded in this corpus.
"""
import os
import json
import urllib.request
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix


HICMA_SHARED = ("Diwani", "Kufic", "Naskh", "Thuluth")
HICMA_ALIASES = {
    "diwani": "Diwani", "kufic": "Kufic", "kufi": "Kufic",
    "naskh": "Naskh", "thuluth": "Thuluth",
    "muhaquaq": "Muhaqqaq", "muhaqaq": "Muhaqqaq", "muhaqqaq": "Muhaqqaq",
}
HICMA_MEMBERS = ("c224_b4", "d448_b4", "d224_b8")
HICMA_SEEDS = (0, 1, 2)
HICMA_GROUP_BOOTSTRAPS = 2000
DUWAT_URL = "https://huggingface.co/datasets/MBZUAI/DuwatBench/resolve/11d15cb19b53917977a96bde81f190442e4d424b/data/train-00000-of-00001.parquet"


def _hicma_canonical(raw):
    return HICMA_ALIASES.get(str(raw).strip().casefold())


def _hicma_metrics(y, pred, labels):
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, labels=list(labels), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def _hicma_group_bootstrap(y, pred, groups, labels, n_boot=HICMA_GROUP_BOOTSTRAPS, seed=20261213):
    """Page-cluster bootstrap CI for macro-F1; line crops from one page stay together."""
    group_names, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(group_names))]
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, len(members), len(members))
        ix = np.concatenate([members[i] for i in draw])
        scores[b] = f1_score(y[ix], pred[ix], labels=list(labels), average="macro", zero_division=0)
    return [float(x) for x in np.percentile(scores, [2.5, 97.5])]


def _hicma_predict_member(path, arrays, batch_size=16):
    """Load a saved member and predict in small GPU batches; does not train or mutate it."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    trained_on = str(ck.get("trained_on", ""))
    if "DuwatBench" not in trained_on or "HICMA" in trained_on:
        raise ValueError("Refusing checkpoint without a DuwatBench-only training record: " + path)
    if tuple(ck.get("classes", ())) != ("Diwani", "Kufic", "Naskh", "Nasta'liq", "Ruq'ah", "Thuluth"):
        raise ValueError("Unexpected checkpoint class order in " + path)

    f, head, cfg, norm, classes = load_member(path)
    arr = arrays[cfg["arr"]]
    outputs = []
    for start in range(0, len(arr), batch_size):
        part = torch.from_numpy(arr[start:start + batch_size]).to(dev).permute(0, 3, 1, 2).contiguous()
        ix = np.arange(len(part), dtype=np.int64)
        outputs.append(_predict(f, head, part, ix, cfg, norm, bs=batch_size))
        del part
    del f, head
    torch.cuda.empty_cache()
    return np.concatenate(outputs, axis=0)


def run_hicma_external_eval():
    """Audit HICMA labels, score frozen Duwat-only shortlist, and write an audit report."""
    for required in ("hicma_table", "hicma_overlap", "lb", "load_member", "_predict", "FINAL", "W", "dev"):
        if required not in globals():
            raise RuntimeError("Load code/prep.py, code/lib.py, code/final.py, then code/experiments/external_data/hicma_prep.py first; missing " + required)
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen shortlist currently uses CUDA inference; run this in the project's Colab GPU runtime.")

    # Reuse the project's published HICMA loader and existing Duwat overlap definition.
    os.makedirs(W, exist_ok=True)
    if not os.path.exists(W + "/duwat.parquet"):
        urllib.request.urlretrieve(DUWAT_URL, W + "/duwat.parquet")
    hicma_download()
    raw = hicma_table()
    raw["style_raw"] = raw["style_raw"].astype(str).str.strip()
    raw["style_eval"] = raw["style_raw"].map(_hicma_canonical)
    raw["label_disposition"] = np.where(raw.style_eval.isin(HICMA_SHARED), "shared", np.where(raw.style_eval.eq("Muhaqqaq"), "HICMA-only style", "unrecognized"))

    unknown = sorted(raw.loc[raw.style_eval.isna(), "style_raw"].unique().tolist())
    if unknown:
        raise ValueError("Unrecognized HICMA style labels; inspect labels before scoring: " + repr(unknown))
    audit = (raw.groupby(["source", "style_raw", "style_eval", "label_disposition"], dropna=False)
             .size().rename("rows").reset_index())
    out_dir = W + "/hicma_external_eval"
    os.makedirs(out_dir, exist_ok=True)
    audit.to_csv(out_dir + "/label_audit.csv", index=False)

    # Filter overlaps against every DuwatBench row, then deduplicate HICMA exact files.
    filtered = hicma_overlap(raw.copy())
    shared = filtered[(~filtered.dw_drop) & filtered.style_eval.isin(HICMA_SHARED)].copy()
    shared = shared.sort_values(["source", "path"]).drop_duplicates("sha", keep="first").reset_index(drop=True)
    if set(shared.style_eval) != set(HICMA_SHARED):
        raise ValueError("One or more shared styles have no eligible HICMA examples: " + repr(sorted(set(HICMA_SHARED) - set(shared.style_eval))))
    if shared.empty:
        raise ValueError("No eligible shared-style HICMA images remain after the DuwatBench overlap filter.")

    counts = (filtered.assign(eligible=(~filtered.dw_drop) & filtered.style_eval.isin(HICMA_SHARED))
              .groupby(["source", "style_eval"], dropna=False)
              .agg(rows=("path", "size"), eligible=("eligible", "sum"), overlap_dropped=("dw_drop", "sum"))
              .reset_index())
    counts.to_csv(out_dir + "/source_style_counts.csv", index=False)

    # HICMA already consists of segmented image/text/style rows: preserve the whole line image,
    # then use the exact longest-side resize + RGB letterbox used by the DuwatBench models.
    arrays = {}
    for res, key in ((224, "img224"), (448, "img448")):
        arrays[key] = np.stack([lb(Image.open(p).convert("RGB"), res) for p in shared.path])
    y = shared.style_eval.to_numpy(dtype=str)
    groups = (shared.source.astype(str) + "/" + shared.page.astype(str)).to_numpy()
    idx_by_source = {s: np.flatnonzero(shared.source.to_numpy() == s) for s in sorted(shared.source.unique())}

    # Refuse to silently score a partial/old shortlist. Every checkpoint is an already-trained
    # DuwatBench member; no HICMA-fitted weights or HICMA-trained variants are accepted.
    member_probs = {}
    manifest = []
    expected_classes = ("Diwani", "Kufic", "Naskh", "Nasta'liq", "Ruq'ah", "Thuluth")
    for member in HICMA_MEMBERS:
        seed_prob = []
        for seed in HICMA_SEEDS:
            path = FINAL + "/weights/%s_s%d.pt" % (member, seed)
            if not os.path.exists(path):
                raise FileNotFoundError("Missing pre-trained shortlist checkpoint (no retraining is performed): " + path)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if tuple(ck.get("classes", ())) != expected_classes:
                raise ValueError("Class-order mismatch in " + path)
            if "DuwatBench" not in str(ck.get("trained_on", "")) or "HICMA" in str(ck.get("trained_on", "")):
                raise ValueError("Only DuwatBench-only final checkpoints may be scored: " + path)
            seed_prob.append(_hicma_predict_member(path, arrays))
            manifest.append(dict(member=member, seed=seed, checkpoint=os.path.relpath(path), trained_on=ck.get("trained_on", ""), config=ck.get("cfg", {}).get("name", member)))
        member_probs[member] = np.mean([np.log(np.clip(p, 1e-9, 1)) for p in seed_prob], axis=0)
        del seed_prob

    # Match the project's final inference rule: mean log-probabilities across all member/seed checkpoints.
    ensembles = {
        "CLIP224+DINO448": ("c224_b4", "d448_b4"),
        "CLIP224+DINO448+DINO224b8": ("c224_b4", "d448_b4", "d224_b8"),
    }
    log_probs = {m: member_probs[m] for m in HICMA_MEMBERS}
    for name, members in ensembles.items():
        log_probs[name] = np.mean([member_probs[m] for m in members], axis=0)
    predictions = {name: np.asarray(expected_classes)[np.argmax(lp, axis=1)] for name, lp in log_probs.items()}

    metric_rows = []
    pred_rows = shared[["path", "source", "page", "style_raw", "style_eval", "sha"]].copy()
    pred_rows["group"] = groups
    for name, pred in predictions.items():
        pred_rows[name + "_pred"] = pred
        p = np.exp(log_probs[name] - log_probs[name].max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        pred_rows[name + "_confidence"] = p.max(axis=1)
        overall = _hicma_metrics(y, pred, HICMA_SHARED)
        overall.update(model=name, source="ALL", macro_f1_page_bootstrap_95=_hicma_group_bootstrap(y, pred, groups, HICMA_SHARED))
        metric_rows.append(overall)
        for source, ix in idx_by_source.items():
            # Source-specific macro-F1 is over styles present in that source; the table also records
            # support so the manuscript-only, Naskh-heavy sources cannot be mistaken for 4-style tests.
            present = tuple(s for s in HICMA_SHARED if np.any(y[ix] == s))
            r = _hicma_metrics(y[ix], pred[ix], present)
            r.update(model=name, source=source, styles_scored=",".join(present),
                     macro_f1_page_bootstrap_95=_hicma_group_bootstrap(y[ix], pred[ix], groups[ix], present))
            metric_rows.append(r)
        # Include predictions into the two Duwat-only labels too; these count as errors
        # for HICMA's four shared classes and should remain visible in the confusion table.
        cm = confusion_matrix(y, pred, labels=list(expected_classes))
        cm_name = "confusion_" + name.replace("+", "_")
        pd.DataFrame(cm, index=["true_" + s for s in expected_classes], columns=["pred_" + s for s in expected_classes]).to_csv(out_dir + "/" + cm_name + ".csv")
        from matplotlib.figure import Figure
        row_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig = Figure(figsize=(7.2, 6.0)); ax = fig.subplots(); ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(expected_classes)):
            for j in range(len(expected_classes)):
                if cm[i, j]:
                    ax.text(j, i, "%d\\n%.0f%%" % (cm[i, j], 100 * row_norm[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if row_norm[i, j] > .6 else "black")
        ax.set_xticks(range(len(expected_classes))); ax.set_xticklabels(expected_classes, rotation=35, ha="right")
        ax.set_yticks(range(len(expected_classes))); ax.set_yticklabels(expected_classes)
        ax.set_xlabel("predicted DuwatBench style"); ax.set_ylabel("true HICMA style")
        ax.set_title("%s on HICMA (n=%d)" % (name, len(y)), fontsize=10); fig.tight_layout()
        fig.savefig(out_dir + "/" + cm_name + ".png", dpi=150)

    pd.DataFrame(manifest).to_csv(out_dir + "/checkpoint_manifest.csv", index=False)
    pred_rows.to_csv(out_dir + "/per_image_predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows).sort_values(["model", "source"])
    metrics.to_csv(out_dir + "/metrics.csv", index=False)
    per_style = []
    for name, pred in predictions.items():
        for style in HICMA_SHARED:
            ix = y == style
            from sklearn.metrics import precision_score
            per_style.append(dict(model=name, style=style, n=int(ix.sum()),
                                  precision=float(precision_score(y, pred, labels=[style], average="micro", zero_division=0)),
                                  recall=float(np.mean(pred[ix] == style)),
                                  f1=float(f1_score(y, pred, labels=list(HICMA_SHARED), average=None, zero_division=0)[HICMA_SHARED.index(style)])))
    pd.DataFrame(per_style).to_csv(out_dir + "/per_style_metrics.csv", index=False)

    report = ["# HICMA external evaluation", "", "Inference-only evaluation of the frozen DuwatBench shortlist; no weights were fitted or updated.",
              "", "HICMA's `class` field is the per-image style label; its `label` field is the transcription. The supported shared labels are Diwani, Kufic, Naskh, and Thuluth. HICMA's Muhaquaq spelling is normalized to Muhaqqaq and excluded because DuwatBench has no matching class.",
              "", "Exact and near-duplicate images plus HICMA pages whose normalized text overlaps DuwatBench are excluded using the project's existing `hicma_overlap` rule. HICMA is scored as supplied: one line-level image per row, letterboxed to 224/448 with the project pad colour. No HICMA training examples, calibration, threshold selection, or model selection are used.",
              "", "HICMA source and style are highly confounded. Read the all-source score together with `source_style_counts.csv` and the source-specific rows in `metrics.csv`; Set2/Set3 are predominantly Naskh manuscript material. Confidence intervals resample source-page groups, not individual lines.",
              "", "## Overall and source-level scores", "", "```text", metrics.to_string(index=False), "```", "", "## Per-style scores", "", "```text", pd.DataFrame(per_style).to_string(index=False), "```",
              "", "## Label audit", "", "```text", audit.to_string(index=False), "```", "", "## Eligibility counts", "", "```text", counts.to_string(index=False), "```", ""]
    with open(out_dir + "/summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    return metrics, pd.DataFrame(per_style), shared
