# colab_14: blur-augmented second look, full code (Dec 13)

Notebook: code/09_blur_aug_second_look.ipynb (clean) and code/09_blur_aug_second_look_run.ipynb (executed copy; the outputs under each cell are the run log assigned to cells by marker lines, and the charts were drawn locally from the saved CSVs). Same code as code/blur_aug_second_look.py, cells separated by `# %%` lines. Colab T4 runtime, about 35 minutes in total (about 5 minutes to rebuild the crops and load the models, then about 6 minutes of training per seed with the scoring, then about 3 minutes for the other corruptions and the metrics). It downloads the shared weights (final_ensembles.zip, Drive id 1VUrtWsg7vbgGh1TyVrU58QCgQlS0lhqR), retrains CLIP224 and DINO448 on all 1,011 dev images with extra blur augmentation (probability 0.5, sigma 0.5 to 4 px of a 224 input, doubled at 448) for seeds 0, 1 and 2, and scores them against the current models of the same seeds on the 240 scored holdout images. Weights and holdout log-probabilities go to MyDrive/EECE693_blur_aug_second_look as each seed finishes. The final model is not replaced.

Results: see results/blur-aug-second-look-results.md.

```python
#EECE 693 / DuwatBench: descriptive second look at the 240 scored holdout images. Final CLIP224 and DINO448 retrained on all of dev (seeds 0, 1, 2, one after another) with an extra blur augmentation (p 0.5, sigma 0.5 to 4), compared with the current models of the same seeds on clean and on every blur level (other corruptions: seed 0 only). The final model is not replaced.
# %% 1 setup
import os, sys, io, json, time, subprocess, glob, hashlib, numpy as np, pandas as pd
W = '/content/work'; OUT = W + '/blur_aug'; DL = '/content/dl'
for d in (W, OUT, OUT + '/weights', DL): os.makedirs(d, exist_ok=True)
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); return (r.stdout + r.stderr)
print(sh('pip -q install gdown huggingface_hub 2>&1 | tail -1'))
RAW = 'https://raw.githubusercontent.com/sabaronnie/arabic-calligraphy-classification/ronniebranch'
print(sh('curl -sf -o %s/crop_fixes.json %s/data/crop_fixes.json && echo fetched crop_fixes.json || echo MISSING crop_fixes.json' % (W, RAW)))
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
assert torch.cuda.is_available(), 'this notebook needs a GPU runtime'


# Drive: weights and results are copied to MyDrive/EECE693_blur_aug_second_look as they are produced (the mount may ask for a click in the Colab window)
OUT_DRIVE = None
try:
    if not os.path.isdir('/content/drive/MyDrive'):
        from google.colab import drive; drive.mount('/content/drive')    # in a script run outside the notebook kernel this fails; mount Drive in a notebook cell first
    OUT_DRIVE = '/content/drive/MyDrive/EECE693_blur_aug_second_look'; os.makedirs(OUT_DRIVE + '/weights', exist_ok=True)
    print('Drive ->', OUT_DRIVE)
except Exception as ex: print('WARNING: Drive not available, results stay in', OUT, '|', type(ex).__name__, ex)

# %% 2 weights
import gdown
ID = '1VUrtWsg7vbgGh1TyVrU58QCgQlS0lhqR'      # shared Drive file: final_ensembles.zip (weights, holdout probabilities, ids)
if not os.path.exists(DL + '/fe.zip'):
    gdown.download(id=ID, output=DL + '/fe.zip', quiet=True)
print(sh('cd %s && unzip -q -o fe.zip -d fe; du -sh fe.zip' % DL))
FE = os.path.dirname(glob.glob(DL + '/fe/**/weights', recursive=True)[0])
print('weights dir:', FE + '/weights', '| files:', sorted(os.listdir(FE + '/weights')))
print('top level:', sorted(os.listdir(FE)))

# %% 3 data: every single-style crop (dev + holdout), rebuilt exactly as prep.py does (crop fixes applied), at 224 and 448
import math
from PIL import Image
from huggingface_hub import hf_hub_download
REV = '11d15cb19b53917977a96bde81f190442e4d424b'; PAD = (124, 116, 104)
p = hf_hub_download('MBZUAI/DuwatBench', 'data/train-00000-of-00001.parquet', repo_type='dataset', revision=REV)
raw = pd.read_parquet(p); pos = {v: i for i, v in enumerate(raw['image_id'])}
hid = pd.read_csv(FE + '/holdout_ids.csv', keep_default_na=False)
hid['scored'] = hid['scored'].astype(str).str.lower().isin(['true', '1'])
hold_ids = set(hid.image_id)
single = raw[~raw['style'].str.contains(',')].reset_index(drop=True)
assert len(single) == 1252, len(single)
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
ALL224, ALL448, used = [], [], 0; t0 = time.time()
for i, r in single.iterrows():
    iid = r['image_id']; im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'); Wd, H = im.size
    bx = np.array([[float(v) for v in b] for b in r['bboxes']], float).reshape(-1, 4)
    u = union_crop(bx, Wd, H)
    if iid in fixes: u = tuple(fixes[iid]); used += 1
    cu = cut(im, u); ALL224.append(lb(cu, 224)); ALL448.append(lb(cu, 448))
ALL224, ALL448 = np.stack(ALL224), np.stack(ALL448)
ids_all = single['image_id'].values; styles_all = single['style'].values
is_hold = np.array([i in hold_ids for i in ids_all]); assert is_hold.sum() == 241 and (~is_hold).sum() == 1011, (is_hold.sum(), (~is_hold).sum())
CLASSES = sorted(set(styles_all)); assert len(CLASSES) == 6, CLASSES
row_of = {v: i for i, v in enumerate(ids_all)}
hrows = np.array([row_of[i] for i in hid.image_id])          # holdout rows in holdout_ids.csv order (= order of the saved probabilities)
A224, A448 = ALL224[hrows], ALL448[hrows]
D224, D448 = ALL224[~is_hold], ALL448[~is_hold]; ydev = np.array([CLASSES.index(s) for s in styles_all[~is_hold]])
print('arrays: dev', D224.shape, D448.shape, '| holdout', A224.shape, '| crop fixes used:', used, '| dev per style', np.bincount(ydev).tolist(), '| %.0f s' % (time.time() - t0))
del ALL224, ALL448

# %% 4 model code: build, loading, scoring, and the training recipe of final.py (lib.run_one on all dev images) with an optional extra blur augmentation
import torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel, CLIPModel
from sklearn.metrics import f1_score
dev = 'cuda'
IMN = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
CLP = (torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
def build(cfg):
    nb = cfg.get('nblk', 4)
    if cfg.get('model', 'dino') == 'dino':
        bb = AutoModel.from_pretrained('facebook/dinov2-base').to(dev); layers = bb.encoder.layer; extra = list(bb.layernorm.parameters())
        f = lambda x: (lambda h: torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))(bb(pixel_values=x).last_hidden_state); d = 1536; norm = IMN
    else:
        c = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev); vm = c.vision_model; layers = vm.encoder.layers
        extra = list(vm.post_layernorm.parameters()) + list(c.visual_projection.parameters()); bb = c; f = lambda x: c.visual_projection(vm(pixel_values=x).pooler_output); d = 512; norm = CLP
    for q in bb.parameters(): q.requires_grad = False
    tp = [q for l in layers[-nb:] for q in l.parameters()] + extra
    for q in tp: q.requires_grad = True
    return bb, f, nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 6)).to(dev), tp, norm
def logp_of(M, X, bs=40):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - M['norm'][0]) / M['norm'][1]
            with torch.autocast('cuda', dtype=torch.float16): o = M['head'](M['f'](x))
            out.append(np.log(np.clip(torch.softmax(o.float(), 1).cpu().numpy(), 1e-9, 1)))
    return np.concatenate(out)
def make_M(bb, f, head, norm, arr):
    bb.eval(); head.eval(); return dict(bb=bb, f=f, head=head, norm=(norm[0].to(dev), norm[1].to(dev)), arr=arr)
# -- training augmentation: lib.py's light_aug (unchanged) plus the new random Gaussian blur
_gk = None
def GK():
    global _gk
    if _gk is None:
        k = torch.tensor([1, 4, 6, 4, 1], device=dev, dtype=torch.float32); k = k[:, None] * k[None, :]; _gk = (k / k.sum()).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
    return _gk
def light_aug(x):
    n = x.shape[0]; u = lambda: torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = x * u(); mu = x.mean((1, 2, 3), keepdim=True); x = (x - mu) * u() + mu; g = x.mean(1, keepdim=True); x = (x - g) * u() + g; x = x.clamp(0, 1)
    mk = lambda: (torch.rand(n, 1, 1, 1, device=x.device) < 0.15)
    x = torch.where(mk(), x.mean(1, keepdim=True).expand_as(x), x)
    x = torch.where(mk(), F.conv2d(x, GK(), padding=2, groups=3), x)
    x = torch.where(mk(), x + 0.02 * torch.randn_like(x), x); return x.clamp(0, 1)
def blur_aug(x, p, smin, smax):
    # per-image random Gaussian blur: with probability p, sigma ~ U(smin, smax) in px of a 224 input (doubled for 448 inputs, the same scaling the grid uses);
    # separable convolution, edge replicate padding (the same boundary rule as the grid's scipy blur, mode 'nearest'); images not selected pass through unchanged
    n, _, H, Wd = x.shape; sc = H / 224.0; dv = x.device
    sig = torch.empty(n, device=dv).uniform_(smin, smax) * sc; on = torch.rand(n, device=dv) < p
    Rr = int(math.ceil(3 * smax * sc)); ar = torch.arange(-Rr, Rr + 1, device=dv, dtype=torch.float32)
    k = torch.exp(-0.5 * (ar[None, :] / sig[:, None].clamp(min=1e-3)) ** 2); k = k / k.sum(1, keepdim=True)
    k = torch.where(on[:, None], k, (ar == 0).float()[None, :].expand(n, -1))
    w = k.repeat_interleave(3, 0); xx = x.reshape(1, n * 3, H, Wd)
    xx = F.conv2d(F.pad(xx, (Rr, Rr, 0, 0), mode='replicate'), w.view(n * 3, 1, 1, -1), groups=n * 3)
    xx = F.conv2d(F.pad(xx, (0, 0, Rr, Rr), mode='replicate'), w.view(n * 3, 1, -1, 1), groups=n * 3)
    return xx.view(n, 3, H, Wd)
def fit_dev(cfg, seed, Xdev_u8, ydev, blur=None):
    # final.py's fit_full on all 1,011 dev images (seed 1000*seed+5; balanced sampling with replacement, OneCycle, AdamW, fp16, bb.eval()).
    # blur = None (unchanged recipe) or (p, smin, smax) for the extra blur augmentation. Returns the model pieces and the checkpoint dict.
    X = torch.from_numpy(Xdev_u8).to(dev).permute(0, 3, 1, 2).contiguous(); yt = torch.from_numpy(ydev).to(dev); tr = np.arange(len(ydev))
    cnt = np.bincount(ydev, minlength=6); sw = 1.0 / cnt[ydev]; sw = sw / sw.sum()
    torch.manual_seed(1000 * seed + 5); np.random.seed(1000 * seed + 5)
    bb, f, head, tp, norm = build(cfg); EP = cfg.get('ep', 8); BS = cfg.get('bs', 32)
    opt = torch.optim.AdamW([{'params': tp, 'lr': cfg.get('lrb', 2e-5)}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    steps = EP * int(np.ceil(len(tr) / BS)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.get('lrb', 2e-5), 1e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(); bb.eval(); nm, ns = norm[0].to(dev), norm[1].to(dev)
    for ep in range(EP):
        head.train(); idx = np.random.choice(tr, len(tr), p=sw); tl = 0.0
        for i in range(0, len(idx), BS):
            b = torch.from_numpy(idx[i:i + BS]).to(dev); x = light_aug(X[b].float() / 255)
            if blur: x = blur_aug(x, *blur)
            x = (x - nm) / ns
            with torch.autocast('cuda', dtype=torch.float16): o = head(f(x))
            loss = F.cross_entropy(o.float(), yt[b]); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched.last_epoch < steps - 1: sched.step()
            tl += float(loss) * len(b)
        print('   epoch %d/%d train loss %.3f' % (ep + 1, EP, tl / len(tr)), flush=True)
    ck = dict(cfg=dict(cfg), seed=seed, classes=CLASSES, trainable={n: q.detach().to('cpu', torch.float16).clone() for n, q in bb.named_parameters() if q.requires_grad},
              head={k: v.detach().cpu() for k, v in head.state_dict().items()}, dtype='torch.float16', blur_aug=None if blur is None else dict(p=blur[0], sigma_min=blur[1], sigma_max=blur[2], sigma_units='px of a 224 input, doubled at 448'),
              trained_on='all 1,011 DuwatBench dev images (frozen split), seed %d' % (1000 * seed + 5))
    return bb, f, head, norm, ck
BLUR = (0.5, 0.5, 4.0)
# quick self-test of the blur augmentation against scipy (CPU, no GPU needed): sigma 2 at 224 must match gaussian_filter
from scipy.ndimage import gaussian_filter
_t = torch.rand(2, 3, 224, 224); _o = blur_aug(_t, 1.0, 2.0, 2.0).numpy(); _r = np.stack([gaussian_filter(_t[i].numpy(), (0, 2.0, 2.0), mode='nearest', truncate=3.0) for i in range(2)])
print('blur_aug vs scipy (sigma 2, 224): max abs diff %.5f' % np.abs(_o - _r).max()); assert np.abs(_o - _r).max() < 2e-3
_o2 = blur_aug(_t, 0.0, 0.5, 4.0); assert torch.equal(_o2, _t), 'unselected images must pass through unchanged'

# %% 5 the current (saved) models, seeds 0 to 2; clean check against the saved probabilities
CUR = {}; CFG = {}
for m in ('c224_b4', 'd448_b4'):
    for s in (0, 1, 2):
        ck = torch.load('%s/weights/%s_s%d.pt' % (FE, m, s), map_location='cpu', weights_only=False)
        bb, f, head, tp, norm = build(ck['cfg'])
        res = bb.load_state_dict({k: v.float() for k, v in ck['trainable'].items()}, strict=False); assert not res.unexpected_keys, res.unexpected_keys
        head.load_state_dict(ck['head']); CUR[(m, s)] = make_M(bb, f, head, norm, ck['cfg']['arr'])
        if s == 0: CFG[m] = dict(ck['cfg']); assert list(ck['classes']) == CLASSES, (ck['classes'], CLASSES)
print('configs of the saved models:', CFG)
sc = hid.scored.values; y = np.array([CLASSES.index(s) for s in hid['style']]); groups = hid.group.astype(str).values
agree, maxd = {}, {}
for (m, s), M in CUR.items():
    lp = logp_of(M, {'img224': A224, 'img448': A448}[M['arr']]); ref = np.load('%s/probs/%s_s%d.npy' % (FE, m, s))
    agree[(m, s)] = float((lp.argmax(1)[sc] == ref.argmax(1)[sc]).mean()); maxd[(m, s)] = float(np.abs(np.exp(lp)[sc] - ref[sc]).max())
print('clean check, argmax agreement with the saved holdout probabilities:', {'%s_s%d' % k: round(v, 3) for k, v in agree.items()})
print('max abs probability difference:', {'%s_s%d' % k: round(v, 4) for k, v in maxd.items()})
X224, X448, ys, gs = A224[sc], A448[sc], y[sc], groups[sc]; ARR = {'img224': X224, 'img448': X448}
print('scored holdout images', len(ys), '| per style', {c: int((ys == i).sum()) for i, c in enumerate(CLASSES)})

# %% 6 corruption code and the inputs for clean and the five blur levels (the same corruptions as the main robustness grid)
from scipy.ndimage import gaussian_filter
LEVELS = {'blur': (1, 2, 3, 4, 6), 'jpeg': (90, 70, 50, 30, 10), 'contrast': (0.7, 0.5, 0.3, 0.2, 0.1), 'noise': (0.02, 0.05, 0.10, 0.20, 0.30)}
CONDS_BLUR = [('clean', 0)] + [('blur', l) for l in LEVELS['blur']]
CONDS_OTHER = [(k, l) for k in ('jpeg', 'contrast', 'noise') for l in LEVELS[k]]
def corrupt(a, kind, lvl, idx):
    # a: uint8 H x W x 3 model input. Blur sigma is in px of a 224 input and doubled for 448 inputs; JPEG quality, contrast factor and noise sd are the same at both sizes.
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
def cond_arrays(kind, lvl):
    if kind == 'clean': return {'img224': X224, 'img448': X448}
    return {'img224': np.stack([corrupt(X224[i], kind, lvl, i) for i in range(len(X224))]), 'img448': np.stack([corrupt(X448[i], kind, lvl, i) for i in range(len(X448))])}
t0 = time.time(); COND_ARR = {c: cond_arrays(*c) for c in CONDS_BLUR}; print('clean and blur inputs ready | %.0f s' % (time.time() - t0))

# %% 7 seeds 0, 1, 2 one after another: train the two blur-augmented members, save weights and holdout log-probs to Drive as soon as each seed is done, score current and new models of that seed
SEEDS = (0, 1, 2); MEM = ('c224_b4', 'd448_b4'); DEVARR = {'img224': D224, 'img448': D448}
NEW = {}; TRAIN_S = {}; LP = {}
def load_new(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); bb, f, head, tp, norm = build(ck['cfg'])
    r = bb.load_state_dict({k: v.float() for k, v in ck['trainable'].items()}, strict=False); assert not r.unexpected_keys; head.load_state_dict(ck['head'])
    return make_M(bb, f, head, norm, ck['cfg']['arr'])
def mf(P): return f1_score(ys, P.argmax(1), average='macro')
for seed in SEEDS:
    for m in MEM:
        wp = OUT + '/weights/%s_blurp0.5_s%d.pt' % (m, seed); dp = (OUT_DRIVE + '/weights/%s_blurp0.5_s%d.pt' % (m, seed)) if OUT_DRIVE else None
        if not os.path.exists(wp) and dp and os.path.exists(dp): sh('cp %s %s' % (dp, wp)); print('restored from Drive:', wp)
        if os.path.exists(wp):
            NEW[(m, seed)] = load_new(wp); print('loaded finished', m, 'seed', seed, flush=True); continue
        cfg = dict(CFG[m]); t0 = time.time(); print('training', m, 'seed', seed, 'with blur augmentation', BLUR, flush=True)
        bb, f, head, norm, ck = fit_dev(cfg, seed, DEVARR[cfg['arr']], ydev, blur=BLUR); TRAIN_S['%s_s%d' % (m, seed)] = time.time() - t0
        ck['variant'] = 'blur augmentation p 0.5, sigma 0.5-4 (224-px units), everything else as the final model'; M = make_M(bb, f, head, norm, cfg['arr']); NEW[(m, seed)] = M
        torch.save(ck, wp); print('   saved', wp, '| %.0f MB | %.0f s' % (os.path.getsize(wp) / 2 ** 20, time.time() - t0), flush=True)
        if dp: sh('cp %s %s' % (wp, dp))
        M2 = load_new(wp); a, b_ = logp_of(M, ARR[cfg['arr']]), logp_of(M2, ARR[cfg['arr']])
        print('   reload check: argmax agreement %.3f | clean holdout macro-F1 %.3f' % ((a.argmax(1) == b_.argmax(1)).mean(), mf(a)), flush=True)
        assert (a.argmax(1) == b_.argmax(1)).mean() >= 0.99; del M2; torch.cuda.empty_cache()
    for var, store in (('blurAug', NEW), ('current', CUR)):
        for m in MEM:
            for c in CONDS_BLUR: LP[(var, m, seed) + c] = logp_of(store[(m, seed)], COND_ARR[c][store[(m, seed)]['arr']])
    sd = {'%s_%s_s%d_%s_%s' % (k[0], k[1], k[2], k[3], k[4]): v.astype(np.float32) for k, v in LP.items() if k[2] == seed}
    np.savez_compressed(OUT + '/logp_seed%d.npz' % seed, **sd)
    if OUT_DRIVE: sh('cp %s/logp_seed%d.npz %s/' % (OUT, seed, OUT_DRIVE))
    print('seed %d done and saved (weights + holdout log-probs to Drive). macro-F1 current -> blurAug, clean / blur 1 2 3 4 6:' % seed)
    for name, mem in (('CLIP224', ['c224_b4']), ('DINO448', ['d448_b4']), ('CLIP224+DINO448', list(MEM))):
        cur = [mf(np.mean([LP[('current', m, seed) + c] for m in mem], 0)) for c in CONDS_BLUR]; new = [mf(np.mean([LP[('blurAug', m, seed) + c] for m in mem], 0)) for c in CONDS_BLUR]
        print('   %-16s cur %s | new %s' % (name, ' '.join('%.3f' % v for v in cur), ' '.join('%.3f' % v for v in new)), flush=True)

# %% 8 the other corruptions (JPEG, contrast, noise), seed 0 only, current vs blur-augmented
t0 = time.time()
for c in CONDS_OTHER:
    arr = cond_arrays(*c)
    for var, store in (('blurAug', NEW), ('current', CUR)):
        for m in MEM: LP[(var, m, 0) + c] = logp_of(store[(m, 0)], arr[store[(m, 0)]['arr']])
    print('%-9s %-5s done | %.0f s' % (c[0], c[1], time.time() - t0), flush=True)
np.savez_compressed(OUT + '/logp_all.npz', **{'%s_%s_s%d_%s_%s' % k: v.astype(np.float32) for k, v in LP.items()})
if OUT_DRIVE: sh('cp %s/logp_all.npz %s/' % (OUT, OUT_DRIVE))

# %% 9 metrics: per seed and the mean of the three seeds, per member and for the ensemble (geometric mean of the two members), current vs blur-augmented, with paired group bootstrap
SETS = {'CLIP224': ['c224_b4'], 'DINO448': ['d448_b4'], 'CLIP224+DINO448': list(MEM)}
ALLC = CONDS_BLUR + CONDS_OTHER
def ens(var, mem, c, s): return np.mean([LP[(var, m, s) + c] for m in mem], 0)
def mf1(yt, yp):
    cm = np.bincount(yt * 6 + yp, minlength=36).reshape(6, 6); tp = np.diag(cm).astype(float); d = cm.sum(0) + cm.sum(1); ok = d > 0
    return float(np.mean(2 * tp[ok] / d[ok]))
assert abs(mf1(ys, ens('current', SETS['CLIP224+DINO448'], ('blur', 3), 0).argmax(1)) - mf(ens('current', SETS['CLIP224+DINO448'], ('blur', 3), 0))) < 1e-9
rows, prow = [], []
for var in ('current', 'blurAug'):
    for name, mem in SETS.items():
        for c in ALLC:
            sl = (0, 1, 2) if c in CONDS_BLUR else (0,)
            for s in sl:
                pr = ens(var, mem, c, s).argmax(1); base = ens(var, mem, ('clean', 0), s).argmax(1); f1c = f1_score(ys, pr, average=None, labels=range(6), zero_division=0)
                rows.append(dict(variant=var, model=name, seed=s, corruption=c[0], level=c[1], macroF1=mf1(ys, pr), acc=float((pr == ys).mean()), flip_rate=float((pr != base).mean())))
                for i, cl in enumerate(CLASSES): prow.append(dict(variant=var, model=name, seed=s, corruption=c[0], level=c[1], style=cl, n=int((ys == i).sum()), recall=float((pr[ys == i] == i).mean()), f1=float(f1c[i]), pred_share=float((pr == i).mean())))
summ = pd.DataFrame(rows); pst = pd.DataFrame(prow)
mean_rows = summ[summ.corruption.isin(['clean', 'blur'])].groupby(['variant', 'model', 'corruption', 'level'], as_index=False)[['macroF1', 'acc', 'flip_rate']].mean(); mean_rows['seed'] = 'mean'
summ = pd.concat([summ.assign(seed=summ.seed.astype(str)), mean_rows], ignore_index=True)
summ.round(4).to_csv(OUT + '/second_look_summary.csv', index=False); pst.round(4).to_csv(OUT + '/second_look_per_style.csv', index=False)
ug, inv = np.unique(gs, return_inverse=True); mem_ = [np.where(inv == i)[0] for i in range(len(ug))]
rng = np.random.default_rng(0); boots = [np.concatenate([mem_[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(1000)]
brow = []
for name, mem in SETS.items():
    for c in ALLC:
        sl = (0, 1, 2) if c in CONDS_BLUR else (0,)
        pc = {s: ens('current', mem, c, s).argmax(1) for s in sl}; pn = {s: ens('blurAug', mem, c, s).argmax(1) for s in sl}
        groups_ = [(str(s), (s,)) for s in sl] + ([('mean', sl)] if len(sl) > 1 else [])
        for tag, ss in groups_:
            cur = float(np.mean([mf1(ys, pc[s]) for s in ss])); new = float(np.mean([mf1(ys, pn[s]) for s in ss]))
            d = np.array([np.mean([mf1(ys[b], pn[s][b]) for s in ss]) - np.mean([mf1(ys[b], pc[s][b]) for s in ss]) for b in boots])
            brow.append(dict(model=name, seed=tag, corruption=c[0], level=c[1], current=cur, blurAug=new, diff=new - cur, ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5))))
bt = pd.DataFrame(brow); bt.round(4).to_csv(OUT + '/second_look_paired_bootstrap.csv', index=False)
json.dump(dict(date=time.strftime('%Y-%m-%d %H:%M'), label='DESCRIPTIVE SECOND LOOK at the holdout; the final model is not replaced', n_scored=int(len(ys)), seeds=list(SEEDS), blur_aug=dict(p=BLUR[0], sigma_min=BLUR[1], sigma_max=BLUR[2], units='px of a 224 input, doubled at 448'),
               train_seconds=TRAIN_S, torch=torch.__version__, gpu=torch.cuda.get_device_name(0), clean_agreement_current={'%s_s%d' % k: v for k, v in agree.items()},
               clean_maxdiff_current={'%s_s%d' % k: v for k, v in maxd.items()}, configs=CFG, classes=CLASSES, bootstrap_resamples=1000, noise_seed_base=7000,
               note='clean and blur: seeds 0-2; jpeg, contrast, noise: seed 0 only'), open(OUT + '/run_info.json', 'w'), indent=1)
print('macro-F1 on the 240 scored holdout images. Per seed (s0 s1 s2) and mean of 3 seeds: current | blur-augmented | mean difference [95% group-bootstrap CI]')
for name in SETS:
    print(name)
    for c in CONDS_BLUR:
        g = lambda tag: bt[(bt.model == name) & (bt.seed == tag) & (bt.corruption == c[0]) & (bt.level == c[1])].iloc[0]
        print('   %-5s %-3s cur %s mean %.3f | new %s mean %.3f | %+.3f [%+.3f, %+.3f]' % (c[0], c[1] if c[0] != 'clean' else '', ' '.join('%.3f' % g(str(s)).current for s in SEEDS), g('mean').current,
              ' '.join('%.3f' % g(str(s)).blurAug for s in SEEDS), g('mean').blurAug, g('mean')['diff'], g('mean').ci_lo, g('mean').ci_hi))
print('other corruptions, seed 0, ensemble, current -> blur-augmented:')
for kind in ('jpeg', 'contrast', 'noise'):
    print('  ' + kind + ': ' + ' | '.join('%s %.3f->%.3f' % (l, *bt[(bt.model == 'CLIP224+DINO448') & (bt.seed == '0') & (bt.corruption == kind) & (bt.level == l)][['current', 'blurAug']].iloc[0]) for l in LEVELS[kind]))

# %% 10 per-style recall of the ensemble (mean of three seeds) at clean and blur 3 and 6, then save everything to Drive
e = pst[(pst.model == 'CLIP224+DINO448') & (pst.corruption.isin(['clean', 'blur']))].groupby(['variant', 'corruption', 'level', 'style'], as_index=False).recall.mean()
for var in ('current', 'blurAug'):
    for kind, lv_ in (('clean', 0), ('blur', 3), ('blur', 6)):
        d = e[(e.variant == var) & (e.corruption == kind) & (e.level == lv_)]
        print('%-8s %-5s %-2s recall: ' % (var, kind, lv_) + '  '.join('%s %.2f' % (r.style, r.recall) for r in d.itertuples()))
print(sh('cd %s && ls -la . weights | head -40' % OUT))
if OUT_DRIVE: print(sh('mkdir -p %s && cp -r %s/. %s/ && ls -la %s' % (OUT_DRIVE, OUT, OUT_DRIVE, OUT_DRIVE)))
open(OUT + '/DONE', 'w').write('done')
```
