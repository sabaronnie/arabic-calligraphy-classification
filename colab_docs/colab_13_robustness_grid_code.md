# colab_13: robustness grid code (Dec 13; one-line fix the same day: hid.style -> hid['style'], which would have crashed cell 5)

Notebook: code/08_robustness_grid.ipynb (clean) and code/08_robustness_grid_run.ipynb (executed copy, after the run). Same code as code/robustness_grid.py, cells separated by `# %%` lines. Needs a Colab GPU runtime (T4), about 20-30 minutes. It downloads the shared weights (final_ensembles.zip, Drive id 1VUrtWsg7vbgGh1TyVrU58QCgQlS0lhqR), rebuilds the 240 scored holdout crops at 224 and 448 px exactly as prep.py does (crop fixes applied; fetched from data/crop_fixes.json on the ronniebranch branch), checks that the 9 loaded checkpoints reproduce the saved holdout probabilities, then scores 21 conditions (clean plus blur sigma 1/2/3/4/6, JPEG quality 90/70/50/30/10, contrast 0.7/0.5/0.3/0.2/0.1, noise sd 0.02/0.05/0.10/0.20/0.30). Outputs go to /content/work/robust: grid_summary.csv, grid_per_style.csv, grid_bootstrap.csv, logp_all.npz, run_info.json.

Results: see results/robustness-grid-results.md.

```python
# EECE 693 / DuwatBench: robustness grid for the final ensemble (blur / JPEG / contrast / noise, several levels, per style).
# The cells below are separated by '# %%' lines; run them in order on a Colab GPU runtime (T4, about 20-30 min).
# Scored on the 240 scored holdout images with the saved final models (trained on all 1,011 dev images; weights from
# final_ensembles.zip). This is a further look at the holdout, used only to describe the models: nothing is tuned or selected from it.

# %% 1 setup
import os, sys, io, json, time, subprocess, glob, hashlib, numpy as np, pandas as pd
W = '/content/work'; R = W + '/robust'; DL = '/content/dl'
for d in (W, R, DL): os.makedirs(d, exist_ok=True)
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); return (r.stdout + r.stderr)
print(sh('pip -q install gdown huggingface_hub 2>&1 | tail -1'))
RAW = 'https://raw.githubusercontent.com/sabaronnie/arabic-calligraphy-classification/ronniebranch'
print(sh('curl -sf -o %s/crop_fixes.json %s/data/crop_fixes.json && echo fetched crop_fixes.json || echo MISSING crop_fixes.json' % (W, RAW)))
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
assert torch.cuda.is_available(), 'this notebook needs a GPU runtime'

# %% 2 weights
import gdown
ID = '1VUrtWsg7vbgGh1TyVrU58QCgQlS0lhqR'      # shared Drive file: final_ensembles.zip (weights, holdout probabilities, ids)
if not os.path.exists(DL + '/fe.zip'):
    gdown.download(id=ID, output=DL + '/fe.zip', quiet=True)
print(sh('cd %s && unzip -q -o fe.zip -d fe; du -sh fe.zip' % DL))
FE = os.path.dirname(glob.glob(DL + '/fe/**/weights', recursive=True)[0])
print('weights dir:', FE + '/weights', '| files:', sorted(os.listdir(FE + '/weights')))
print('top level:', sorted(os.listdir(FE)))

# %% 3 data: the scored holdout crops, rebuilt exactly as prep.py does (crop fixes applied), at 224 and 448
from PIL import Image
from huggingface_hub import hf_hub_download
REV = '11d15cb19b53917977a96bde81f190442e4d424b'; PAD = (124, 116, 104)
p = hf_hub_download('MBZUAI/DuwatBench', 'data/train-00000-of-00001.parquet', repo_type='dataset', revision=REV)
raw = pd.read_parquet(p); pos = {v: i for i, v in enumerate(raw['image_id'])}
hid = pd.read_csv(FE + '/holdout_ids.csv', keep_default_na=False)
hid['scored'] = hid['scored'].astype(str).str.lower().isin(['true', '1'])
print('holdout ids', hid.shape, 'scored', int(hid.scored.sum()), '| columns', hid.columns.tolist())
fixes = {}
if os.path.exists(W + '/crop_fixes.json'):
    for k, v in json.load(open(W + '/crop_fixes.json'))['edits'].items(): fixes[k.split('#')[0]] = [float(c) for c in v['crop']]
def clipbox(x, y, w, h, Wd, H, m=0.08):
    x0, y0, x1, y1 = x, y, x + w, y + h; mw, mh = m * (x1 - x0), m * (y1 - y0)
    return max(0, x0 - mw), max(0, y0 - mh), min(Wd, x1 + mw), min(H, y1 + mh)
def union_crop(bx, Wd, H):
    cb = [clipbox(x, y, w, h, Wd, H, 0) for x, y, w, h in bx]
    ux0, uy0, ux1, uy1 = min(c[0] for c in cb), min(c[1] for c in cb), max(c[2] for c in cb), max(c[3] for c in cb)
    mw, mh = 0.08 * (ux1 - ux0), 0.08 * (uy1 - uy0)
    u = (max(0, ux0 - mw), max(0, uy0 - mh), min(Wd, ux1 + mw), min(H, uy1 + mh))
    if (u[2] - u[0]) * (u[3] - u[1]) / (Wd * H) < 0.01: u = (0, 0, Wd, H)
    return u
def cut(im, b):
    x0, y0, x1, y1 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    c = im.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))); s = 1024 / max(c.size)
    if s < 1: c = c.resize((round(c.size[0] * s), round(c.size[1] * s)), Image.LANCZOS)
    return c
def lb(im, res):
    w, h = im.size; s = res / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new('RGB', (res, res), PAD); c.paste(im, ((res - im.size[0]) // 2, (res - im.size[1]) // 2)); return np.asarray(c)
A224, A448, used = [], [], 0
for iid in hid.image_id:
    r = raw.iloc[pos[iid]]; im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'); Wd, H = im.size
    bx = np.array([[float(v) for v in b] for b in r['bboxes']], float).reshape(-1, 4)
    u = union_crop(bx, Wd, H)
    if iid in fixes: u = tuple(fixes[iid]); used += 1
    cu = cut(im, u); A224.append(lb(cu, 224)); A448.append(lb(cu, 448))
A224, A448 = np.stack(A224), np.stack(A448)
print('arrays', A224.shape, A448.shape, '| crop fixes used on holdout images:', used)

# %% 4 models: the 9 saved final checkpoints (3 members x 3 seeds), all kept on the GPU
import torch.nn as nn
from transformers import AutoModel, CLIPModel
dev = 'cuda'
IMN = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
CLP = (torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
def build(cfg):
    if cfg.get('model', 'dino') == 'dino':
        bb = AutoModel.from_pretrained('facebook/dinov2-base').to(dev)
        f = lambda x: (lambda h: torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))(bb(pixel_values=x).last_hidden_state); d = 1536; norm = IMN
    else:
        c = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev); vm = c.vision_model
        bb = c; f = lambda x: c.visual_projection(vm(pixel_values=x).pooler_output); d = 512; norm = CLP
    return bb, f, nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 6)).to(dev), norm
MEMBERS = ['c224_b4', 'd448_b4', 'd224_b8']; SEEDS = (0, 1, 2); MODELS = {}
for m in MEMBERS:
    for s in SEEDS:
        ck = torch.load('%s/weights/%s_s%d.pt' % (FE, m, s), map_location='cpu', weights_only=False)
        bb, f, head, norm = build(ck['cfg'])
        res = bb.load_state_dict({k: v.float() for k, v in ck['trainable'].items()}, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
        head.load_state_dict(ck['head']); bb.eval(); head.eval()
        MODELS[(m, s)] = dict(bb=bb, f=f, head=head, norm=(norm[0].to(dev), norm[1].to(dev)), arr=ck['cfg']['arr'])
        CLASSES = list(ck['classes'])
print('loaded', len(MODELS), 'checkpoints | classes', CLASSES, '| arrays used:', sorted({v['arr'] for v in MODELS.values()}))
def logp_of(M, X, bs=40):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - M['norm'][0]) / M['norm'][1]
            with torch.autocast('cuda', dtype=torch.float16): o = M['head'](M['f'](x))
            out.append(np.log(np.clip(torch.softmax(o.float(), 1).cpu().numpy(), 1e-9, 1)))
    return np.concatenate(out)

# %% 5 clean check: do the rebuilt inputs and loaded models reproduce the saved holdout probabilities?
from sklearn.metrics import f1_score
sc = hid.scored.values; y = np.array([CLASSES.index(s) for s in hid['style']]); groups = hid.group.astype(str).values
ARR = {'img224': A224, 'img448': A448}
t0 = time.time(); agree, maxd = [], []
for (m, s), M in MODELS.items():
    lp = logp_of(M, ARR[M['arr']]); ref = np.load('%s/probs/%s_s%d.npy' % (FE, m, s))
    agree.append(float((lp.argmax(1)[sc] == ref.argmax(1)[sc]).mean())); maxd.append(float(np.abs(np.exp(lp)[sc] - ref[sc]).max()))
print('argmax agreement with saved holdout probabilities, per checkpoint:', np.round(agree, 3).tolist())
print('max abs probability difference:', np.round(maxd, 4).tolist(), '| %.0f s' % (time.time() - t0))
X224, X448, ys, gs, ids, styles = A224[sc], A448[sc], y[sc], groups[sc], hid.image_id.values[sc], hid['style'].values[sc]
ARR = {'img224': X224, 'img448': X448}
print('scored images', len(ys), '| per style', {c: int((ys == i).sum()) for i, c in enumerate(CLASSES)})

# %% 6 the corruptions and the grid
from scipy.ndimage import gaussian_filter
LEVELS = {'blur': (1, 2, 3, 4, 6), 'jpeg': (90, 70, 50, 30, 10), 'contrast': (0.7, 0.5, 0.3, 0.2, 0.1), 'noise': (0.02, 0.05, 0.10, 0.20, 0.30)}
CONDS = [('clean', 0)] + [(k, l) for k, v in LEVELS.items() for l in v]
def corrupt(a, kind, lvl, idx):
    # a: uint8 H x W x 3 model input (224 or 448 px). Blur sigma is given in px of a 224 input and doubled for 448 inputs, so it covers
    # the same share of the picture; JPEG quality, contrast factor and noise sd are the same at both sizes.
    if kind == 'clean': return a
    if kind == 'blur':
        k = lvl * a.shape[0] / 224.0
        return np.clip(gaussian_filter(a.astype(np.float32), (k, k, 0), mode='nearest'), 0, 255).round().astype(np.uint8)
    if kind == 'jpeg':
        b = io.BytesIO(); Image.fromarray(a).save(b, format='JPEG', quality=int(lvl)); b.seek(0); return np.asarray(Image.open(b).convert('RGB'))
    if kind == 'contrast':
        x = a.astype(np.float32); m = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).mean()
        return np.clip(m + lvl * (x - m), 0, 255).round().astype(np.uint8)
    if kind == 'noise':
        rng = np.random.default_rng(7000 + idx); return np.clip(a.astype(np.float32) + lvl * 255.0 * rng.standard_normal(a.shape).astype(np.float32), 0, 255).round().astype(np.uint8)
LP = {}; t0 = time.time()
for kind, lvl in CONDS:
    c224 = np.stack([corrupt(X224[i], kind, lvl, i) for i in range(len(X224))]); c448 = np.stack([corrupt(X448[i], kind, lvl, i) for i in range(len(X448))])
    arr = {'img224': c224, 'img448': c448}
    for (m, s), M in MODELS.items(): LP[(m, s, kind, lvl)] = logp_of(M, arr[M['arr']])
    print('%-9s %-5s done | %.0f s' % (kind, lvl, time.time() - t0), flush=True)
np.savez_compressed(R + '/logp_all.npz', **{'%s_s%d_%s_%s' % k: v.astype(np.float32) for k, v in LP.items()})
print('saved log-probabilities for', len(LP), 'checkpoint x condition runs')

# %% 7 metrics: macro-F1 per model and condition, per-style recall and F1, prediction shares, group bootstrap of the drop
SETS = {'CLIP224+DINO448': ['c224_b4', 'd448_b4'], 'CLIP224+DINO448+DINO224b8': ['c224_b4', 'd448_b4', 'd224_b8'],
        'CLIP224 alone': ['c224_b4'], 'DINO448 alone': ['d448_b4'], 'DINO224b8 alone': ['d224_b8']}
def ens(mem, kind, lvl, seeds=SEEDS): return np.mean([LP[(m, s, kind, lvl)] for m in mem for s in seeds], 0)
rows, prow = [], []
for name, mem in SETS.items():
    base = ens(mem, 'clean', 0).argmax(1)
    for kind, lvl in CONDS:
        P = ens(mem, kind, lvl); pr = P.argmax(1)
        fs = [f1_score(ys, ens(mem, kind, lvl, (s,)).argmax(1), average='macro') for s in SEEDS]
        rows.append(dict(model=name, corruption=kind, level=lvl, macroF1=f1_score(ys, pr, average='macro'), macroF1_seedmean=float(np.mean(fs)),
                         f1_s0=fs[0], f1_s1=fs[1], f1_s2=fs[2], acc=float((pr == ys).mean()), flip_rate=float((pr != base).mean())))
        f1c = f1_score(ys, pr, average=None, labels=range(6), zero_division=0)
        for i, c in enumerate(CLASSES):
            prow.append(dict(model=name, corruption=kind, level=lvl, style=c, n=int((ys == i).sum()), recall=float((pr[ys == i] == i).mean()), f1=float(f1c[i]), pred_share=float((pr == i).mean())))
summ = pd.DataFrame(rows); pst = pd.DataFrame(prow)
c0 = summ[summ.corruption == 'clean'].set_index('model').macroF1
summ['delta_vs_clean'] = [r.macroF1 - c0[r.model] for r in summ.itertuples()]
summ.round(4).to_csv(R + '/grid_summary.csv', index=False); pst.round(4).to_csv(R + '/grid_per_style.csv', index=False)
# paired group bootstrap (1000 resamples of holdout groups) of the macro-F1 change against clean, for the two ensembles
ug, inv = np.unique(gs, return_inverse=True); members_ = [np.where(inv == i)[0] for i in range(len(ug))]
rng = np.random.default_rng(0); boots = [np.concatenate([members_[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(1000)]
brow = []
for name in ('CLIP224+DINO448', 'CLIP224+DINO448+DINO224b8'):
    mem = SETS[name]; pc = ens(mem, 'clean', 0).argmax(1)
    f1c_b = np.array([f1_score(ys[b], pc[b], average='macro') for b in boots])
    for kind, lvl in CONDS[1:]:
        pk = ens(mem, kind, lvl).argmax(1); d = np.array([f1_score(ys[b], pk[b], average='macro') for b in boots]) - f1c_b
        brow.append(dict(model=name, corruption=kind, level=lvl, delta=float(f1_score(ys, pk, average='macro') - f1_score(ys, pc, average='macro')), ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5))))
pd.DataFrame(brow).round(4).to_csv(R + '/grid_bootstrap.csv', index=False)
json.dump(dict(date=time.strftime('%Y-%m-%d %H:%M'), n_scored=int(len(ys)), conds=[list(c) for c in CONDS], torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               agree_clean_vs_saved=agree, maxdiff_clean_vs_saved=maxd, sets=SETS, classes=CLASSES, bootstrap_resamples=1000, noise_seed_base=7000), open(R + '/run_info.json', 'w'), indent=1)
print('HEADLINE: macro-F1 of CLIP224+DINO448 (3 seeds averaged), clean %.3f' % c0['CLIP224+DINO448'])
print(summ[summ.model == 'CLIP224+DINO448'].pivot(index='level', columns='corruption', values='macroF1').round(3).to_string())
print()
for name in ('CLIP224+DINO448', 'DINO448 alone', 'CLIP224 alone'):
    print(name, 'macro-F1 by corruption and level'); print(summ[summ.model == name].assign(k=lambda d: d.corruption + ' ' + d.level.astype(str))[['k', 'macroF1', 'acc', 'flip_rate']].round(3).to_string(index=False)); print()

# %% 8 per-style recall under the strongest and a medium level (ensemble), for reading
e = pst[pst.model == 'CLIP224+DINO448']
for kind, lv in (('clean', 0), ('blur', 3), ('blur', 6), ('jpeg', 30), ('jpeg', 10), ('contrast', 0.3), ('contrast', 0.1), ('noise', 0.10), ('noise', 0.30)):
    d = e[(e.corruption == kind) & (e.level == lv)]
    print('%-9s %-5s recall: ' % (kind, lv) + '  '.join('%s %.2f' % (r.style, r.recall) for r in d.itertuples()) + '   | predicted share: ' + ' '.join('%.2f' % v for v in d.pred_share))
print('files in', R, sorted(os.listdir(R)))
```
