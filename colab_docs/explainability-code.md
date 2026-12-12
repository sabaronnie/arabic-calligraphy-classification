# Explainability code (Dec 12): Grad-CAM vs LIME vs SHAP, SHAP on holdout, input ablations

Run in Colab (T4) from /content. Needs: work/code/lib_slim.py and prep_slim.py (repo, branch ronniebranch, folder code), work/duwat.parquet, manifest rebuilt with prep_slim.job_slim() (sha b318ae3d... MATCH), work/img224_fixed.npy (union crops with your manual crop fixes applied, 34 overrides), the shared weights unzipped to /content/dl/fe, and `pip install lime`. Files below are the final versions (with the three small bug fixes applied: LIME `top_labels=None` and no `progress_bar`, SHAP map reshape).

## xai_common.py
```python
import os, sys, json, numpy as np, pandas as pd, torch
os.chdir('/content'); sys.path.insert(0, '/content/work/code')
exec(open('work/code/lib_slim.py').read(), globals())
HOLDOUT_EXCLUDE = ['5_124.jpg']; DATA = {}
CLASSES = ['Diwani', 'Kufic', 'Naskh', "Nasta'liq", "Ruq'ah", 'Thuluth']
X = np.load('work/img224_fixed.npy')
D = data(); man = D['man']; y = D['y']
def load_member2(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    bb, f, head, tp, norm = build(ck['cfg'])
    res = bb.load_state_dict({k: v.float() for k, v in ck['trainable'].items()}, strict=False)
    assert not res.unexpected_keys
    head.load_state_dict(ck['head']); bb.eval(); head.eval(); return bb, f, head, ck['cfg'], norm
def predict_np(f, head, imgs, norm, bs=32):
    m, s = norm[0].to(dev), norm[1].to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.as_tensor(np.asarray(imgs[i:i+bs]), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.0
            x = (x - m) / s
            with torch.autocast('cuda', dtype=torch.float16): o = head(f(x))
            out.append(torch.softmax(o.float(), 1).cpu().numpy())
    return np.concatenate(out)
```
Check run: d224_b8_s0 on the 240 scored holdout images reproduces the saved probabilities (argmax agreement 1.0, max abs diff 0.003), holdout macro-F1 0.894.

## xai_compare.py (python xai_compare.py 0 8): the three explainers + deletion/insertion tests on 48 dev images
```python
import time, sys
exec(open('/content/work/xai_common.py').read())
import scipy.ndimage as ndi
from scipy.stats import spearmanr
from scipy.special import logsumexp
from skimage.segmentation import slic
import shap
from lime import lime_image
MS = sys.argv[1] if len(sys.argv) > 1 else '0'
NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 8
bb, f, head, cfg, norm = load_member2('/content/dl/fe/weights/d224_b8_s0.pt')
m_, s_ = norm[0].to(dev), norm[1].to(dev)
def logits_np(imgs, bs=50):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.as_tensor(np.asarray(imgs[i:i+bs]), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.0
            with torch.autocast('cuda', dtype=torch.float16): o = head(f((x - m_) / s_))
            out.append(o.float().cpu().numpy())
    return np.concatenate(out)
def logodds(L, c):
    o = np.delete(L, c, axis=1); return L[:, c] - logsumexp(o, axis=1)
def to16(a): return a.reshape(16, 14, 16, 14).mean((1, 3))
# ---- Grad-CAM on the last transformer block (patch tokens)
HOOK = {}
bb.encoder.layer[-1].register_forward_hook(lambda m, i, o: HOOK.__setitem__('a', o[0] if isinstance(o, tuple) else o))
def gradcam(img, c):
    x = torch.as_tensor(img[None], dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.0
    with torch.enable_grad():
        o = head(f((x - m_) / s_)); a = HOOK['a']
        oth = torch.cat([o[:, :c], o[:, c+1:]], 1); score = o[:, c] - torch.logsumexp(oth, 1)
        g = torch.autograd.grad(score.sum(), a)[0]
    w = g[0, 1:].mean(0); A = a[0, 1:].detach()
    cam = torch.relu((A * w).sum(1)).reshape(16, 16).cpu().numpy(); return cam
def lime_map(img, c, seed=0, ns=600):
    ex = lime_image.LimeImageExplainer(random_state=seed)
    fn = lambda ims: np.tile(logodds(logits_np(ims), c)[:, None], (1, 6))
    seg = lambda im: slic(im, n_segments=64, compactness=10, start_label=0)
    r = ex.explain_instance(img.astype(np.uint8), fn, labels=(c,), top_labels=None, num_samples=ns, batch_size=50, segmentation_fn=seg, random_seed=seed)
    sg = r.segments; w = dict(r.local_exp[c]); pm = np.zeros(sg.shape, np.float32)
    for k, v in w.items(): pm[sg == k] = v
    return to16(pm)
def shap_map(img, c, me=600):
    fn = lambda ims: logodds(logits_np(ims), c)[:, None]
    ex = shap.Explainer(fn, shap.maskers.Image('blur(48,48)', (224, 224, 3)))
    sv = ex(img[None].astype(np.float32), max_evals=me, batch_size=50)
    return to16(np.asarray(sv.values[0]).reshape(224, 224, 3, -1).sum((2, 3)))
def blurred(img): return ndi.gaussian_filter(img.astype(np.float32), (24, 24, 0))
def curves(img, bl, c, score16, rng=None):
    order = np.argsort(-score16.ravel() if rng is None else rng.permutation(256))
    lvls = np.round(np.linspace(0, 256, 11)).astype(int); D_, I_ = [], []
    for k in lvls:
        idx = order[:k]; mask = np.zeros(256, bool); mask[idx] = True; M = np.kron(mask.reshape(16, 16), np.ones((14, 14), bool))[..., None]
        D_.append(np.where(M, bl, img)); I_.append(np.where(M, img, bl))
    lo = logodds(logits_np(np.stack(D_ + I_)), c); return lo[:11], lo[11:]
def auc(v): return float(np.trapezoid(v, dx=1 / 10))
def ink16(img):
    g = img.astype(np.float32).mean(-1); bgm = ndi.median_filter(g[::2, ::2], size=13); bgm = np.kron(bgm, np.ones((2, 2)))
    d = np.abs(g - bgm); th = max(10.0, np.percentile(d, 85)); return to16((d > th).astype(np.float32))
# ---- images: NPER per class from dev
rs = np.random.RandomState(0); devi = np.where(D['devm'])[0]; sel = []
for k in range(6): ii = devi[y[devi] == k]; sel += list(rs.choice(ii, min(NPER, len(ii)), replace=False))
sel = np.array(sel); L0 = logits_np(X[sel]); pred = L0.argmax(1)
print('images', len(sel), 'agree with label', float((pred == y[sel]).mean()), flush=True)
rows = []; maps = {k: [] for k in ('gradcam', 'lime', 'shap', 'ink')}
for n, i in enumerate(sel):
    img = X[i]; c = int(pred[n]); bl = blurred(img); r = dict(i=int(i), image_id=man.image_id[i], style=CLASSES[y[i]], pred=CLASSES[c])
    ms = {}
    t = time.time(); ms['gradcam'] = gradcam(img, c); r['t_gradcam'] = time.time() - t
    t = time.time(); ms['lime'] = lime_map(img, c); r['t_lime'] = time.time() - t
    t = time.time(); ms['shap'] = shap_map(img, c); r['t_shap'] = time.time() - t
    ik = ink16(img)
    for k, v in ms.items():
        d_, i_ = curves(img, bl, c, v); r['del_' + k] = auc(d_); r['ins_' + k] = auc(i_)
        pos = np.clip(v, 0, None); r['ink_' + k] = float((pos * ik).sum() / max(pos.sum(), 1e-9)); maps[k].append(v)
    rd = [curves(img, bl, c, None, np.random.RandomState(j)) for j in range(3)]
    r['del_random'] = float(np.mean([auc(a) for a, b in rd])); r['ins_random'] = float(np.mean([auc(b) for a, b in rd])); r['ink_base'] = float(ik.mean()); maps['ink'].append(ik)
    rows.append(r)
    if n % 6 == 0: print(n, round(r['t_gradcam'], 2), round(r['t_lime'], 1), round(r['t_shap'], 1), flush=True)
    pd.DataFrame(rows).to_csv('/content/work/xai_cmp.csv', index=False)
np.savez('/content/work/xai_maps.npz', sel=sel, pred=pred, **{k: np.stack(v) for k, v in maps.items()})
print('COMPARE DONE', flush=True)
```

## xai_stab.py: stability (same image, other LIME seed; other model seed)
```python
src = open('/content/work/xai_compare.py').read().split('# ---- images')[0]
exec(src)
npz = np.load('/content/work/xai_maps.npz'); sel = npz['sel']; pred = npz['pred']
rs = np.random.RandomState(5); pick = rs.choice(len(sel), 16, replace=False)
res = {k: [] for k in ('lime_seed', 'lime_msd', 'shap_msd', 'gc_msd')}
M0 = {k: npz[k][pick] for k in ('gradcam', 'lime', 'shap')}
lime2 = [lime_map(X[sel[n]], int(pred[n]), seed=7) for n in pick]
for a, b in zip(M0['lime'], lime2): res['lime_seed'].append(spearmanr(a.ravel(), b.ravel())[0])
bb, f, head, cfg, norm = load_member2('/content/dl/fe/weights/d224_b8_s1.pt'); m_, s_ = norm[0].to(dev), norm[1].to(dev)
bb.encoder.layer[-1].register_forward_hook(lambda m, i, o: HOOK.__setitem__('a', o[0] if isinstance(o, tuple) else o))
agree = []
for j, n in enumerate(pick):
    img = X[sel[n]]; c = int(pred[n]); agree.append(int(logits_np(img[None]).argmax() == c))
    res['gc_msd'].append(spearmanr(M0['gradcam'][j].ravel(), gradcam(img, c).ravel())[0])
    res['lime_msd'].append(spearmanr(M0['lime'][j].ravel(), lime_map(img, c).ravel())[0])
    res['shap_msd'].append(spearmanr(M0['shap'][j].ravel(), shap_map(img, c).ravel())[0])
for k, v in res.items():
    if v: print(k, 'mean Spearman', round(float(np.nanmean(v)), 3), 'n', len(v))
print('model seed 1 predicts same class on', sum(agree), 'of 16'); print('STAB DONE')
```

## xai_hold.py: SHAP on the 240 scored holdout images (explanation only)
```python
src = open('/content/work/xai_compare.py').read().split('# ---- images')[0]
exec(src)
from sklearn.metrics import f1_score
hom = np.where(D['hom'])[0]; PADC = np.array([124, 116, 104])
P0 = logits_np(X[hom]); pred = P0.argmax(1); yy = y[hom]
print('holdout acc', float((pred == yy).mean()), 'macroF1', f1_score(yy, pred, average='macro'), flush=True)
def pad16(img): return to16((np.abs(img.astype(int) - PADC).sum(-1) <= 6).astype(np.float32))
rows = []; MP = []; MT = []
for n, i in enumerate(hom):
    img = X[i]; c = int(pred[n]); t_ = int(yy[n]); mp = shap_map(img, c); MP.append(mp)
    mt = shap_map(img, t_) if c != t_ else mp; MT.append(mt)
    ik = ink16(img); pd16 = pad16(img); pos = np.clip(mp, 0, None); tot = max(pos.sum(), 1e-9); flat = np.sort(pos.ravel())[::-1]
    rows.append(dict(i=int(i), image_id=man.image_id[i], style=CLASSES[t_], pred=CLASSES[c], correct=int(c == t_), conf=float(np.exp(P0[n, c]) / np.exp(P0[n]).sum()),
        pad_frac=float(pd16.mean()), pad_attr=float((pos * (pd16 > .5)).sum() / tot), ink_frac=float(ik.mean()), ink_attr=float((pos * ik).sum() / tot),
        pos_sum=float(pos.sum()), neg_sum=float(np.clip(mp, None, 0).sum()), top10=float(flat[:26].sum() / tot),
        true_pos_on_pad=float((np.clip(mt, 0, None) * (pd16 > .5)).sum() / max(np.clip(mt, 0, None).sum(), 1e-9))))
    if n % 20 == 0: print(n, flush=True); pd.DataFrame(rows).to_csv('/content/work/xai_hold.csv', index=False)
pd.DataFrame(rows).to_csv('/content/work/xai_hold.csv', index=False)
np.savez('/content/work/xai_hold_maps.npz', hom=hom, pred=pred, shap_pred=np.stack(MP), shap_true=np.stack(MT)); print('SHAP DONE', flush=True)
```

## xai_ablate.py: what happens to the holdout score when parts of the input are removed (3 seeds of d224_b8)
```python
exec(open('/content/work/xai_common.py').read())
import scipy.ndimage as ndi
from sklearn.metrics import f1_score
PADC = np.array([124, 116, 104]); hom = np.where(D['hom'])[0]; yy = y[hom]
def inkmask(img):
    g = img.astype(np.float32).mean(-1); bg = np.kron(ndi.median_filter(g[::2, ::2], size=13), np.ones((2, 2))); d = np.abs(g - bg)
    return d > max(10.0, np.percentile(d, 85))
def padmask(img): return np.abs(img.astype(int) - PADC).sum(-1) <= 6
def bgfill(img): return np.stack([np.kron(ndi.median_filter(img[::2, ::2, c], size=9), np.ones((2, 2))) for c in range(3)], -1)
def v_orig(img): return img
def v_pad_black(img): o = img.copy(); o[padmask(img)] = 0; return o
def v_pad_white(img): o = img.copy(); o[padmask(img)] = 255; return o
def v_pad_noise(img): o = img.copy(); m = padmask(img); o[m] = np.random.RandomState(0).randint(0, 256, (m.sum(), 3)); return o
def v_ink_removed(img): m = ndi.binary_dilation(inkmask(img), iterations=2); o = img.copy(); b = bgfill(img); o[m] = b[m]; return o
def v_ink_only(img): m = ndi.binary_dilation(inkmask(img), iterations=1); o = np.full_like(img, img.reshape(-1, 3).mean(0).astype(np.uint8)); o[m] = img[m]; return o
def v_gray(img): g = img.astype(np.float32).mean(-1, keepdims=True); return np.repeat(g, 3, -1).astype(np.uint8)
def v_shuffle(img, seed=0):
    p = img.reshape(16, 14, 16, 14, 3).transpose(0, 2, 1, 3, 4).reshape(256, 14, 14, 3); perm = np.random.RandomState(seed).permutation(256)
    return p[perm].reshape(16, 16, 14, 14, 3).transpose(0, 2, 1, 3, 4).reshape(224, 224, 3)
def v_center_crop(img):
    from PIL import Image
    return np.asarray(Image.fromarray(img[28:196, 28:196]).resize((224, 224), Image.BICUBIC))
def v_blur(img): return ndi.gaussian_filter(img.astype(np.float32), (3, 3, 0)).astype(np.uint8)
V = dict(original=v_orig, pad_black=v_pad_black, pad_white=v_pad_white, pad_noise=v_pad_noise, ink_removed=v_ink_removed, ink_only=v_ink_only, grayscale=v_gray, patch_shuffle=v_shuffle, center_crop=v_center_crop, blur3=v_blur)
rows = []
for seed in (0, 1, 2):
    bb, f, head, cfg, norm = load_member2('/content/dl/fe/weights/d224_b8_s%d.pt' % seed)
    for name, fn in V.items():
        Xv = np.stack([fn(X[i]) for i in hom]); P = predict_np(f, head, Xv, norm); p = P.argmax(1)
        rows.append(dict(seed=seed, variant=name, acc=float((p == yy).mean()), macroF1=f1_score(yy, p, average='macro'), naskhRecall=float((p[yy == 2] == 2).mean()), thuluthRecall=float((p[yy == 5] == 5).mean()), predThuluth=float((p == 5).mean()), predNaskh=float((p == 2).mean())))
    del bb, f, head; torch.cuda.empty_cache()
d = pd.DataFrame(rows); d.to_csv('/content/work/xai_ablate.csv', index=False)
print(d.groupby('variant')[['acc', 'macroF1', 'naskhRecall', 'thuluthRecall', 'predThuluth', 'predNaskh']].mean().round(3).to_string())
```

## Overlay sheets (xai_report.py / xai_sheets.py)
Red = SHAP evidence for the predicted class, blue = against, per-image scaling; the 16x16 patch map is upsampled bilinearly to 224 and blended over a dimmed grayscale copy of the input (alpha proportional to the absolute attribution, max 0.75). Tiles are labelled with image id, true style -> predicted style, confidence.
