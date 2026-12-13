"""EECE 693 / DuwatBench: can a classifier tell HICMA from DuwatBench? (diagnosis only, no style model is trained or scored)

Colab, T4. Needs hicma_prep.py (download + overlap filter) in the same folder. Runs per "unit" = one DuwatBench style vs one HICMA source set:
Diwani vs Set1, Naskh vs Set1, Naskh vs Set2, Naskh vs Set3. For each unit and each input version (raw, gray, tiled, tiled_gray) it trains
(a) logistic regression on frozen DINOv2-base features and (b) boosted trees on simple image statistics, with 5-fold group CV, and reports
out-of-fold AUC (0.5 = cannot tell the sources apart, 1.0 = trivially separable). Only images and the style name are used, never a model score.

    exec(open('code/experiments/external_data/hicma_diag.py').read(), globals())
    stage_data()      # download DuwatBench, HICMA, overlap filter, crops  (slow, run as a background process)
    stage_diag()      # features + CV + results json
"""
import os, io, re, json, glob, zipfile, tarfile, subprocess, hashlib, sys, time, urllib.request
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter

W = '/content/work'; HROOT = '/content/hicma'; PAD = (124, 116, 104)
URL = 'https://huggingface.co/datasets/MBZUAI/DuwatBench/resolve/11d15cb19b53917977a96bde81f190442e4d424b/data/train-00000-of-00001.parquet'
STYLES = ('Diwani', 'Naskh')
UNITS = [('Diwani', 'Set1'), ('Naskh', 'Set1'), ('Naskh', 'Set2'), ('Naskh', 'Set3')]
DIAC = re.compile('[ً-ْٰـ]')
os.makedirs(W, exist_ok=True)

def norm_line(s):
    s = DIAC.sub('', s); s = re.sub('[أإآ]', 'ا', s).replace('ى', 'ي')
    s = re.sub(r'[^\w\s]', '', s); return re.sub(r'\s+', ' ', s).strip()

def dhash(im):
    g = np.asarray(im.convert('L').resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return '%016x' % int(''.join('1' if b else '0' for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '/content/work/code', 'hicma_prep.py')).read(), globals())

# ---------------------------------------------------------------- images
def lbx(im, res=224):
    """letterbox to res x res on the pad colour; returns array and the box (x0,y0,x1,y1) that holds real pixels"""
    w, h = im.size; s = res / max(w, h); nw, nh = max(1, round(w * s)), max(1, round(h * s))
    c = Image.new('RGB', (res, res), PAD); x0, y0 = (res - nw) // 2, (res - nh) // 2
    c.paste(im.resize((nw, nh), Image.BICUBIC), (x0, y0)); return np.asarray(c), (x0, y0, x0 + nw, y0 + nh)

def gray_arr(a):
    g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return np.repeat(g[..., None], 3, -1).round().astype(np.uint8)

def union_crop(im, bx):
    Wd, Hd = im.size
    if len(bx) == 0: return im
    x0 = bx[:, 0].min(); y0 = bx[:, 1].min(); x1 = (bx[:, 0] + bx[:, 2]).max(); y1 = (bx[:, 1] + bx[:, 3]).max()
    mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(Wd, x1 + mx), min(Hd, y1 + my)
    if x1 - x0 < 2 or y1 - y0 < 2 or (x1 - x0) * (y1 - y0) < 0.01 * Wd * Hd: return im
    c = im.crop((int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1)))); s = 1024 / max(c.size)
    return c.resize((max(1, round(c.size[0] * s)), max(1, round(c.size[1] * s))), Image.LANCZOS) if s < 1 else c

SCALES = []
def stack(ims):
    """stack lines vertically; each line is rescaled to the block's median width (nothing else is changed)"""
    Wb = int(np.median([im.size[0] for im in ims])); rs = []
    for im in ims:
        SCALES.append(Wb / im.size[0]); rs.append(im.resize((Wb, max(1, round(im.size[1] * Wb / im.size[0]))), Image.BICUBIC))
    out = Image.new('RGB', (Wb, sum(r.size[1] for r in rs))); y = 0
    for r in rs: out.paste(r, (0, y)); y += r.size[1]
    return out

def tile_unit(lines, target_aspect, seed=0):
    """lines = [(PIL, page)] of ONE style and ONE HICMA set. k lines (2-4) of the same page are stacked; page leftovers are pooled within the set."""
    rng = np.random.default_rng(seed); asp = float(np.median([im.size[0] / im.size[1] for im, _ in lines]))
    k = int(np.clip(round(asp / target_aspect), 2, 4)); by = {}
    for im, pg in lines: by.setdefault(pg, []).append(im)
    blocks, left = [], []
    for pg in sorted(by):
        L = by[pg]; rng.shuffle(L); n = len(L) // k * k
        for i in range(0, n, k): blocks.append((stack(L[i:i + k]), pg))
        left += [(im, pg) for im in L[n:]]
    rng.shuffle(left)
    for i in range(0, len(left) // k * k, k):
        ch = left[i:i + k]; blocks.append((stack([c[0] for c in ch]), ch[0][1]))
    return blocks, k, asp

# ---------------------------------------------------------------- stage 1: data
def stage_data(seed=0, per=150):
    p = W + '/duwat.parquet'
    if not os.path.exists(p): urllib.request.urlretrieve(URL, p)
    t = pq.read_table(p).to_pandas(); print('styles in DuwatBench:', t['style'].value_counts().to_dict(), flush=True)
    os.makedirs(W + '/dw', exist_ok=True); rows = []
    for i in range(len(t)):
        r = t.iloc[i]
        if r['style'] not in STYLES: continue
        im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
        bx = np.array([list(map(float, q)) for q in r['bboxes']], float).reshape(-1, 4)
        c = union_crop(im, bx); c.save(W + '/dw/%s.png' % r['image_id'])
        lines = [k for k in (norm_line(x) for x in (r['text'] if r['text'] is not None else [])) if k]
        bag = ' '.join(sorted(' '.join(lines).split()))
        rows.append(dict(image_id=r['image_id'], style=r['style'], source=r['source'] or '', group=('T' + bag) if bag else ('I' + str(r['image_id'])), cw=c.size[0], ch=c.size[1]))
    pd.DataFrame(rows).to_csv(W + '/diag_dw_meta.csv', index=False); print('duwat crops', len(rows), flush=True)
    hicma_download(); m = hicma_table(); m = hicma_overlap(m); m['style'] = m.style_raw.map(STY)
    u = m[(~m.dw_drop) & m['style'].isin(STYLES) & ~m.sha.duplicated()].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed); keep = (u.source == 'Set1').values.copy()
    for s in ('Set2', 'Set3'):
        ix = u.index[(u.source == s) & (u['style'] == 'Naskh')]; keep[rng.choice(ix, min(per, len(ix)), replace=False)] = True
    u = u[keep].reset_index(drop=True); u[['path', 'source', 'style', 'sha', 'page', 'W', 'H']].to_csv(W + '/diag_hicma_sel.csv', index=False)
    print(pd.crosstab([u['style'], u.source], 'rows').to_string(), flush=True); print('pages per unit:', u.groupby(['style', 'source']).page.nunique().to_dict(), flush=True)

# ---------------------------------------------------------------- stage 2: features and CV
FEATS = ['bright', 'p5', 'p95', 'contrast', 'bg_mean', 'bg_std', 'noise', 'ink', 'sat', 'warm', 'aspect', 'content_frac', 'content_h']
GEOM = ['aspect', 'content_frac', 'content_h']

def stats(a, box):
    x0, y0, x1, y1 = box; c = a[y0:y1, x0:x1].astype(np.float32); g = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    p5, p95 = np.percentile(g, [5, 95]); mid = (p5 + p95) / 2; bgm = g > mid
    lo = gaussian_filter(g, 2.0); gy, gx = np.gradient(lo); gr = np.hypot(gx, gy); flat = gr <= np.percentile(gr, 50)
    hf = g - gaussian_filter(g, 1.0)
    return dict(bright=g.mean(), p5=p5, p95=p95, contrast=p95 - p5, bg_mean=g[bgm].mean() if bgm.any() else g.mean(), bg_std=g[bgm].std() if bgm.any() else 0.0,
                noise=hf[flat].std(), ink=(~bgm).mean(), sat=(c.max(-1) - c.min(-1)).mean(), warm=(c[..., 0] - c[..., 2])[bgm].mean() if bgm.any() else 0.0,
                aspect=(x1 - x0) / (y1 - y0), content_frac=(x1 - x0) * (y1 - y0) / 224.0 ** 2, content_h=float(y1 - y0))

_M = {}
def dino(arrs, bs=64):
    import torch
    from transformers import AutoModel
    if 'm' not in _M: _M['m'] = AutoModel.from_pretrained('facebook/dinov2-base').cuda().half().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1); out = []
    with torch.no_grad():
        for i in range(0, len(arrs), bs):
            x = torch.from_numpy(arrs[i:i + bs]).cuda().permute(0, 3, 1, 2).float() / 255; x = ((x - mean) / std).half()
            h = _M['m'](pixel_values=x).last_hidden_state.float(); out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy())
    return np.concatenate(out)

def cv_lr(X, y, g, perm=False, seed=0):
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    if perm: y = np.random.default_rng(seed).permutation(y)
    oof = np.zeros(len(y)); ns = min(5, len(set(g)))
    for tr, te in GroupKFold(ns).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced')); clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof)), float(balanced_accuracy_score(y, oof > 0.5))

def cv_gb(X, y, g):
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    oof = np.zeros(len(y)); ns = min(5, len(set(g)))
    for tr, te in GroupKFold(ns).split(X, y, g):
        clf = GradientBoostingClassifier(n_estimators=150, max_depth=2, subsample=0.8, random_state=0); clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))

def uni_auc(F, y):
    from sklearn.metrics import roc_auc_score
    return {c: float(max(roc_auc_score(y, F[c]), 1 - roc_auc_score(y, F[c]))) for c in FEATS if F[c].std() > 0}

def stage_diag():
    dm = pd.read_csv(W + '/diag_dw_meta.csv'); hs = pd.read_csv(W + '/diag_hicma_sel.csv'); res = {}; info = {}
    for style, src in UNITS:
        d = dm[dm['style'] == style].reset_index(drop=True); h = hs[(hs['style'] == style) & (hs.source == src)].reset_index(drop=True)
        Dim = [Image.open(W + '/dw/%s.png' % i).convert('RGB') for i in d.image_id]; Him = [Image.open(p).convert('RGB') for p in h.path]
        tasp = float(np.median(d.cw / d.ch)); SCALES.clear(); blocks, k, hasp = tile_unit(list(zip(Him, h.page)), tasp)
        sc = np.array(SCALES); bl_asp = [b.size[0] / b.size[1] for b, _ in blocks]
        info[style + '_' + src] = dict(n_duwat=len(d), n_hicma_lines=len(h), n_hicma_pages=int(h.page.nunique()), n_blocks=len(blocks), k=k, duwat_median_aspect=tasp, hicma_line_median_aspect=hasp,
                                      block_median_aspect=float(np.median(bl_asp)), rescale_median=float(np.median(sc)), rescale_p5_p95=[float(np.percentile(sc, 5)), float(np.percentile(sc, 95))])
        print(style, src, info[style + '_' + src], flush=True)
        D = [lbx(i) for i in Dim]; H = [lbx(i) for i in Him]; T = [lbx(b) for b, _ in blocks]
        sets = {'D': D, 'H': H, 'T': T}
        A = {k_: np.stack([a for a, _ in v]) for k_, v in sets.items()}; B = {k_: [b for _, b in v] for k_, v in sets.items()}
        gd = list(d.group); gh = list(h.page); gt = [pg for _, pg in blocks]; out = {}
        for ver, hk, gray in [('raw', 'H', False), ('gray', 'H', True), ('tiled', 'T', False), ('tiled_gray', 'T', True)]:
            ad = gray_arr(A['D']) if gray else A['D']; ah = gray_arr(A[hk]) if gray else A[hk]; bh = B[hk]
            X = np.concatenate([dino(ad), dino(ah)]); y = np.r_[np.zeros(len(ad)), np.ones(len(ah))].astype(int); g = np.array(gd + (gh if hk == 'H' else gt))
            auc, bacc = cv_lr(X, y, g)
            Fs = pd.DataFrame([stats(a, b) for a, b in zip(ad, B['D'])] + [stats(a, b) for a, b in zip(ah, bh)])
            r = dict(n_duwat=len(ad), n_hicma=len(ah), dino_auc=auc, dino_bal_acc=bacc, stats_auc=cv_gb(Fs[FEATS].values, y, g),
                     geometry_auc=cv_gb(Fs[GEOM].values, y, g), appearance_auc=cv_gb(Fs[[f for f in FEATS if f not in GEOM]].values, y, g), uni=uni_auc(Fs, y),
                     means_duwat={c: float(Fs[c][:len(ad)].mean()) for c in FEATS}, means_hicma={c: float(Fs[c][len(ad):].mean()) for c in FEATS})
            if ver == 'raw': r['dino_auc_shuffled_labels'] = cv_lr(X, y, g, perm=True)[0]
            out[ver] = r; print(style, src, ver, 'dino_auc %.3f bal_acc %.3f stats_auc %.3f geom %.3f appear %.3f' % (auc, bacc, r['stats_auc'], r['geometry_auc'], r['appearance_auc']), flush=True)
        res[style + '_' + src] = out
        json.dump(dict(info=info, results=res), open(W + '/diag_results.json', 'w'), indent=1)
        th = lambda a: Image.fromarray(a).resize((128, 128)); rng = np.random.default_rng(1)
        M = Image.new('RGB', (512, 384))
        for ri, k_ in enumerate(('D', 'H', 'T')):
            for ci, j in enumerate(rng.choice(len(A[k_]), 4, replace=False)): M.paste(th(A[k_][j]), (ci * 128, ri * 128))
        M.save(W + '/diag_montage_%s_%s.png' % (style, src))
    print('DONE', flush=True)

if __name__ == '__main__':
    {'data': stage_data, 'diag': stage_diag}[sys.argv[1]]()
