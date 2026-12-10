# Colab code, step 11+: persistent-error review, attention maps, t-SNE, demo, accuracy experiments (Dec 5, evening)

All of this uses development images only; the locked holdout was not touched again. Scripts run in background threads; progress goes to log files in /content/work. Models are the DINOv2-base recipe of colab_03 section 5.

## 11. Corrected persistent-error table + contact sheet
errors_all_seeds.csv: dev images misclassified by the DINOv2-ft out-of-fold model in all three seeds (73 of 1,011). "pred" is the majority label across the three seeds (the earlier version averaged class indices, which was wrong). Columns: image, style, pred, pred_votes, seeds_predictions. Contact sheet = 160 px tiles (letterboxed 224 inputs) with "true -> pred" above each tile, sorted by true style then predicted style (PIL ImageDraw; a matplotlib version rendered blank, so tiles are pasted into one PIL canvas).
```python
import numpy as np, pandas as pd
from collections import Counter
W='/content/work'
man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
classes = sorted(man['style'].unique()); cidx={c:i for i,c in enumerate(classes)}
y = np.array([cidx[s] for s in man['style']]); devm = man.holdout.values==0
folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
pred = {}
for s in range(3):
    P = np.full((len(man),6), np.nan)
    for k in range(5):
        te = np.where(devm & (folds[s]==k))[0]; P[te] = np.load(W+'/oof_dinov2b_ft4_s%d_f%d.npy' % (s,k))
    pred[s] = P.argmax(1)
rows=[]
for i in np.where(devm)[0]:
    if all(pred[s][i]!=y[i] for s in range(3)):
        c = Counter([pred[s][i] for s in range(3)]).most_common(1)[0]
        rows.append(dict(image=man.image_id.values[i], style=classes[y[i]], pred=classes[c[0]], pred_votes=c[1], seeds_predictions='|'.join(classes[pred[s][i]] for s in range(3))))
pd.DataFrame(rows).to_csv(W+'/errors_all_seeds.csv', index=False)
```

## 12. Attention maps and the fold-0 / final models (background job)
Trains (a) a DINOv2-ft model on dev folds != 0 of seed 0 (725 images) saved as dinov2b_ft4_fold0_s0.pt, predicts its 286 held-out images and draws last-layer CLS-to-patch attention (mean over heads, 16x16 grid, bilinear upsample to 224, jet overlay) for 6 correct (one per style) and 8 wrong examples (fig_attention_examples.png, fold0_s0_preds.csv); (b) the final demo model on all 1,011 dev images with torch/numpy seed 5000, saved as dinov2b_ft4_final_dev_s5000.pt. Saved files hold only the trainable parts: {'blocks': [state_dicts of the last 4 transformer layers], 'ln': final layernorm, 'head': Dropout+Linear(1536,6)}. For attention the saved weights are loaded into AutoModel.from_pretrained('facebook/dinov2-base', attn_implementation='eager') and called with output_attentions=True. Training function = the one in colab_04 section 8 (8 epochs, lr 2e-5 blocks / 1e-3 head, AdamW wd 0.05, OneCycle pct_start 0.15, balanced sampling, light GPU augmentation, batch 32, fp16 autocast).

## 13. t-SNE embedding map
fig_embedding_tsne.png: t-SNE (perplexity 20, PCA init, seed 0) of StandardScaler-ed 1,536-d features (CLS + mean patch token) of the 286 held-out dev images of fold 0 / seed 0: left frozen DINOv2-base, right the fold-0 fine-tuned model. Also prints the silhouette score of the style labels in the full feature space (frozen -0.005, fine-tuned 0.085).

## 14. Demo (demo_app.py)
Self-contained script: loads facebook/dinov2-base, overwrites the last 4 blocks, final layernorm and head from dinov2b_ft4_final_dev_s5000.pt, letterboxes the uploaded crop to 224 (pad (124,116,104), bicubic), divides logits by T = 1.534, answers only if the top calibrated probability >= 0.76, otherwise says "Not sure". Run: `pip install torch transformers gradio pillow; python demo_app.py dinov2b_ft4_final_dev_s5000.pt` (web page) or `python demo_app.py weights.pt image.png` (self-test); add `--share` for a public link. Wiring check in Colab: 40 of 40 training images classified correctly (in-sample, wiring only; not an accuracy claim). The demo model was trained on dev only, so the 0.861 holdout number applies to it (seed 5000 is one of the 3 holdout runs' recipe, seed 0 equivalent).
```python
"""Arabic calligraphy style classifier demo (EECE 693)."""
import sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModel

CLASSES = ["Diwani", "Kufic", "Naskh", "Nasta'liq", "Ruq'ah", "Thuluth"]
TEMP, THRESH = 1.534, 0.76
PAD = (124, 116, 104)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

def load_model(path):
    bb = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    st = torch.load(path, map_location="cpu")
    for layer, s in zip(bb.encoder.layer[-4:], st["blocks"]):
        layer.load_state_dict(s)
    bb.layernorm.load_state_dict(st["ln"])
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(1536, 6))
    head.load_state_dict(st["head"])
    return bb.to(DEV), head.eval().to(DEV)

def letterbox(im, size=224):
    im = im.convert("RGB"); w, h = im.size; s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), PAD)
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return canvas

@torch.no_grad()
def predict(model, im):
    bb, head = model
    a = (np.asarray(letterbox(im), dtype=np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).to(DEV)
    h = bb(pixel_values=x).last_hidden_state
    logits = head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
    p = torch.softmax(logits.float() / TEMP, 1)[0].cpu().numpy()
    return {c: float(v) for c, v in zip(CLASSES, p)}
# verdict(): best label if p >= THRESH, else "Not sure: leaning X ..."; main() = gradio Interface (Image -> Label + Textbox) or CLI self-test
```
Note: the weights file is about 105 MB (zipped) and lives only in Colab /content/work (ephemeral) unless downloaded; the download of eece693_demo.zip from the built-in browser had not landed in Downloads at the time of writing. The verdict() and main() functions of the demo were summarised in a comment in the saved copy of this document, not stored verbatim; rewrite them from that description if the demo is needed.

## 15. Accuracy experiments (dev CV, seed 0 screen then more seeds for finalists) -> cv_improve.csv, oof_<cfg>_s<seed>_f<fold>.npy, imp.log
Generic runner: for each config {name, res, nblk, lrb, bs, ep, seeds}: letterbox cache img<res>.npy (bicubic, pad (124,116,104)), 5 folds, DINOv2-base with the last nblk blocks + final layernorm trainable, head Dropout(0.1)+Linear(1536,6) at lr 1e-3, AdamW wd 0.05, OneCycleLR (pct_start 0.15), balanced sampling with replacement (len(train) draws per epoch), light GPU augmentation, fp16 autocast, torch/numpy seed 1000*seed+fold, no augmentation at test time. Resumable by (cfg, seed, fold). Output row per fold: macroF1, balanced acc, acc, seconds. (This runner was superseded on Dec 6 by lib.py, whose run_one/run_queue implement the same recipe; see the code folder.)
Baseline for comparison (cv_vit_ft.csv, 224 px, last 4 blocks, seed 0 folds 0-4): 0.855, 0.801, 0.851, 0.862, 0.838 (mean 0.841).
- dino_r448_b4 (448 px, batch 16, last 4 blocks): folds 0-3 = 0.889, 0.810, 0.855, 0.899 (about 4 min per fold on the T4). Fold 4 and the mean are pending in cv_improve.csv.
- Queued after it (224 px, seed 0): dino_r224_b8 (8 blocks), dino_r224_b12 (all 12, lr 1e-5), dino_r224_b4_ep15 (15 epochs), dino_r224_b4_lr4 (lr 4e-5).
- Ensemble of saved OOFs (no new training): geometric-mean of DINOv2-ft and CLIP-ft probabilities 0.859 vs DINOv2 0.841 and CLIP 0.813 (3 seeds x 5 folds).
