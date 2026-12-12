# Colab 11: HICMA repaint source check (full code, Dec 12)

Notebook: Untitled2 (renamed HICMA_Repaint_Check_Colab) on the second Google account, T4. Cells, in order: download `hicma_prep.py` and `hicma_diag.py` from the repo (branch ronniebranch, folder code) into /content/work/code; `python hicma_diag.py data` as a detached background process; write `hicma_repaint.py` (below) with a base64 line; run `python hicma_repaint.py check '{"tag":"r1"}'`; round 2 with `{"tag":"r2","ablate":true,"skip_raw":true,"units":[0,1],"grain_blur":0.7,"grain":1.3,"mottle":1.5}`. Results and numbers: see `hicma_repaint_results.md`. md5 of the script: 6d8d6bb6bc1b75c32c84bae95433deba (11,918 bytes).

## hicma_repaint.py

```python
"""EECE 693 / DuwatBench: repaint HICMA onto DuwatBench-style paper, then re-run the source check (diagnosis only; no style model is trained or scored).

Needs hicma_diag.py + hicma_prep.py in the same folder and stage_data() already run (work/diag_dw_meta.csv, work/dw/*.png, work/diag_hicma_sel.csv).

Per unit (one DuwatBench style vs one HICMA source set):
  1. ink amount (alpha) is lifted off each HICMA line (ink = darker than the local paper level)
  2. the line is cut to its ink rows (+8 pct margin, as DuwatBench union crops) and into chunks whose aspect ratios are sampled from the
     DuwatBench crop-aspect distribution of that style; cuts snap to the quietest column near the target, so letters are not sliced
  3. each chunk is enlarged to long side 224, the ink edge is re-steepened, and the ink is painted onto a DuwatBench paper field
     (ink removed from a DuwatBench crop by grey closing) with a DuwatBench ink colour and DuwatBench-level grain
  4. DuwatBench images are split by transcription group into a paper-bank half and an eval half; paper and ink colours come only from the bank
     half, the classifier sees only the eval half, so no test image is ever its own paper source
Scores (out-of-fold AUC, 0.5 = cannot tell sources apart): DINOv2 CLS+mean-patch logistic regression, and boosted trees on 13 (and 14) image stats.
Versions: matched_raw (same chunks, original pixels) and repaint.

    python hicma_repaint.py check            # defaults
    python hicma_repaint.py check '{"grain":1.3}'   # parameter overrides
"""
import os, sys, json
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, grey_closing

W = '/content/work'
_here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else W + '/code'
_ns = dict(globals()); _ns['__name__'] = 'hicma_diag'; _ns['__file__'] = os.path.join(_here, 'hicma_diag.py')
exec(open(_ns['__file__']).read(), _ns)
globals().update({k: v for k, v in _ns.items() if k not in ('__name__', '__file__')})

P = dict(sh_lo=0.25, sh_hi=0.75, grain=1.0, omega_lo=0.88, omega_hi=1.0, seed=0, snap=0.15, bank_frac_lo=0.5)
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rs(arr, size):
    """resize a float32 2-D array to size=(w,h)"""
    return np.asarray(Image.fromarray(arr.astype(np.float32)).resize(size, Image.BICUBIC), np.float32)


def ink_alpha(im):
    """soft ink amount 0..1: how much darker a pixel is than the local paper level (grey closing of a 48 px tall copy)"""
    a = np.asarray(im.convert('RGB'), np.float32); g = a @ LUM; h, w = g.shape
    f = max(1, h // 48)
    sm = np.asarray(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize((max(8, w // f), max(8, h // f)), Image.BOX), np.float32)
    k = max(5, int(0.5 * sm.shape[0])) | 1
    bg = gaussian_filter(grey_closing(sm, size=(k, k)), k / 6.0)
    bgf = np.maximum(rs(bg, (w, h)), 1.0)
    a0 = np.clip(1.0 - g / bgf, 0, 1)
    m = a0 > 0.05
    d = float(np.percentile(a0[m], 98)) if m.sum() > 50 else 0.8
    return np.clip(a0 / max(d, 0.3), 0, 1).astype(np.float32)


def tight_rows(al, margin=0.08):
    r = al.mean(1)
    if r.max() <= 0: return 0, al.shape[0]
    ys = np.where(r > 0.05 * r.max())[0]
    if len(ys) < 3: return 0, al.shape[0]
    y0, y1 = int(ys[0]), int(ys[-1]) + 1; m = int(round(margin * (y1 - y0)))
    return max(0, y0 - m), min(al.shape[0], y1 + m)


def chunk_cuts(al, pool, rng, snap):
    """chunks along a line; widths = height * aspect sampled from pool; each cut snaps to the lowest-ink column within +-snap*width"""
    h, w = al.shape; prof = gaussian_filter(al.sum(0).astype(np.float32), 1.5); cuts = []; x = 0; guard = 0
    while x < w - 10 and guard < 80:
        guard += 1; cw = max(8, int(round(h * float(rng.choice(pool))))); x1 = x + cw
        if x1 >= w - 0.35 * cw: x1 = w
        else:
            lo = max(x + 8, int(x1 - snap * cw)); hi = min(w - 8, int(x1 + snap * cw))
            if hi > lo: x1 = lo + int(np.argmin(prof[lo:hi]))
        if x1 - x < 8: break
        cuts.append((x, x1)); x = x1
    return cuts or [(0, w)]


def bg_field(im, side=160):
    """paper field of a DuwatBench crop (ink removed by grey closing), its ink colour (darkest 3 pct) -- both float32"""
    s = side / max(im.size); sm = im.resize((max(8, round(im.size[0] * s)), max(8, round(im.size[1] * s))), Image.BOX)
    a = np.asarray(sm, np.float32); k = max(7, int(0.3 * min(a.shape[:2]))) | 1
    fld = np.stack([gaussian_filter(grey_closing(a[..., c], size=(k, k)), k / 4.0) for c in range(3)], -1)
    g = a @ LUM; ink = a[g <= np.percentile(g, 3)].mean(0)
    return fld.astype(np.float32), ink.astype(np.float32)


def render(al, rgb_unused, bank, noise_pool, rng, p):
    """one chunk alpha (h x cw, native) -> uint8 RGB image of long side 224"""
    h, cw = al.shape; s = 224.0 / max(h, cw); nw, nh = max(8, round(cw * s)), max(8, round(h * s))
    A = smoothstep(rs(al, (nw, nh)), p['sh_lo'], p['sh_hi'])
    fld, ink = bank[int(rng.integers(len(bank)))]
    fh, fw = fld.shape[:2]; f = rng.uniform(p['bank_frac_lo'], 1.0)
    ch, cw2 = max(8, int(fh * f)), max(8, int(fw * f)); y0 = int(rng.integers(0, fh - ch + 1)); x0 = int(rng.integers(0, fw - cw2 + 1))
    bgc = fld[y0:y0 + ch, x0:x0 + cw2]
    if rng.random() < 0.5: bgc = bgc[:, ::-1]
    bgi = np.asarray(Image.fromarray(np.clip(bgc, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC), np.float32)
    om = rng.uniform(p['omega_lo'], p['omega_hi']); a3 = (om * A)[..., None]
    out = bgi * (1 - a3) + (ink * rng.uniform(0.9, 1.1))[None, None, :] * a3
    sig = p['grain'] * float(rng.choice(noise_pool)) / 0.87
    n1 = rng.normal(0, 1, (nh, nw))
    if p.get('grain_blur', 0) > 0:
        n1 = gaussian_filter(n1, p['grain_blur']); n1 = n1 / max(float(n1.std()), 1e-6)
    out = out + sig * n1[..., None] + rng.normal(0, 0.25 * sig, (nh, nw, 3))
    if p.get('mottle', 0) > 0:
        m = gaussian_filter(rng.normal(0, 1, (nh // 8 + 3, nw // 8 + 3)), 1.0)
        m = np.asarray(Image.fromarray((m / max(float(m.std()), 1e-6)).astype(np.float32)).resize((nw, nh), Image.BICUBIC), np.float32)
        out = out + p['mottle'] * m[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def edge_sharp(a, box):
    x0, y0, x1, y1 = box; c = a[y0:y1, x0:x1].astype(np.float32); g = gaussian_filter(c @ LUM, 0.7); gy, gx = np.gradient(g)
    p5, p95 = np.percentile(g, [5, 95])
    return float(np.percentile(np.hypot(gx, gy), 95) / max(p95 - p5, 1.0))


FEATS14 = FEATS + ['edge']


def feats_df(A, B):
    return pd.DataFrame([dict(stats(a, b), edge=edge_sharp(a, b)) for a, b in zip(A, B)])


def uni14(F, y):
    from sklearn.metrics import roc_auc_score
    return {c: float(max(roc_auc_score(y, F[c]), 1 - roc_auc_score(y, F[c]))) for c in FEATS14 if F[c].std() > 0}


def score(AD, BD, AH, BH, gd, gh, shuffle=False):
    X = np.concatenate([dino(AD), dino(AH)]); y = np.r_[np.zeros(len(AD)), np.ones(len(AH))].astype(int); g = np.array(list(gd) + list(gh))
    auc, bacc = cv_lr(X, y, g)
    F = pd.concat([feats_df(AD, BD), feats_df(AH, BH)], ignore_index=True)
    r = dict(n_duwat=len(AD), n_hicma=len(AH), dino_auc=auc, dino_bal_acc=bacc, stats_auc13=cv_gb(F[FEATS].values, y, g), stats_auc14=cv_gb(F[FEATS14].values, y, g),
             geometry_auc=cv_gb(F[GEOM].values, y, g), appearance_auc=cv_gb(F[[f for f in FEATS if f not in GEOM]].values, y, g), uni=uni14(F, y),
             means_duwat={c: float(F[c][:len(AD)].mean()) for c in FEATS14}, means_hicma={c: float(F[c][len(AD):].mean()) for c in FEATS14})
    if shuffle: r['dino_auc_shuffled_labels'] = cv_lr(X, y, g, perm=True)[0]
    return r


def ablate(AD, AH, gd, gh):
    """what does DINOv2 still key on? same classifier on transformed copies of both sources (repaint only)"""
    y = np.r_[np.zeros(len(AD)), np.ones(len(AH))].astype(int); g = np.array(list(gd) + list(gh)); out = {}
    blur = lambda A, s: np.clip(gaussian_filter(A.astype(np.float32), (0, s, s, 0)), 0, 255).astype(np.uint8)
    tf = {'gray': lambda A: gray_arr(A), 'blur3': lambda A: blur(A, 3.0),
          'highpass': lambda A: np.clip(A.astype(np.float32) - gaussian_filter(A.astype(np.float32), (0, 3, 3, 0)) + 128, 0, 255).astype(np.uint8)}
    for k, f in tf.items():
        X = np.concatenate([dino(f(AD)), dino(f(AH))]); out[k] = cv_lr(X, y, g)[0]
    return out


def run_check(over=None):
    p = dict(P); p.update(over or {}); rng = np.random.default_rng(p['seed'])
    dm = pd.read_csv(W + '/diag_dw_meta.csv'); hs = pd.read_csv(W + '/diag_hicma_sel.csv'); res = {}; tag = p.get('tag', 'r1')
    for ui, (style, src) in enumerate(UNITS):
        if 'units' in p and ui not in p['units']: continue
        d = dm[dm['style'] == style].reset_index(drop=True); h = hs[(hs['style'] == style) & (hs.source == src)].reset_index(drop=True)
        pool = (d.cw / d.ch).values
        gs = np.array(sorted(set(d.group))); rg = np.random.default_rng(11).permutation(len(gs)); bank_g = set(gs[rg[:len(gs) // 2]])
        isb = d.group.isin(bank_g).values
        bank = [bg_field(Image.open(W + '/dw/%s.png' % i).convert('RGB')) for i in d.image_id[isb]]
        Dev = [Image.open(W + '/dw/%s.png' % i).convert('RGB') for i in d.image_id[~isb]]; gd = list(d.group[~isb])
        L = [lbx(i) for i in Dev]; AD = np.stack([a for a, _ in L]); BD = [b for _, b in L]
        Fd = feats_df(AD, BD); noise_pool = Fd['noise'].values
        raw, rep, gh = [], [], []
        for pth, pg in zip(h.path, h.page):
            im = Image.open(pth).convert('RGB'); al = ink_alpha(im); y0, y1 = tight_rows(al); al = al[y0:y1]; im = im.crop((0, y0, im.size[0], y1))
            for x0, x1 in chunk_cuts(al, pool, rng, p['snap']):
                if al[:, x0:x1].mean() < 0.02: continue
                raw.append(im.crop((x0, 0, x1, im.size[1]))); rep.append(render(al[:, x0:x1], None, bank, noise_pool, rng, p)); gh.append(pg)
        out = {}
        for name, ims in (('matched_raw', raw), ('repaint', rep)):
            if name == 'matched_raw' and p.get('skip_raw'): continue
            P2 = [lbx(i) for i in ims]; AH = np.stack([a for a, _ in P2]); BH = [b for _, b in P2]
            r = score(AD, BD, AH, BH, gd, gh, shuffle=(name == 'repaint')); out[name] = r
            if name == 'repaint':
                np.save(W + '/rp_%s_%s_%s.npy' % (tag, style, src), AH)
                if p.get('ablate'): r['ablate'] = ablate(AD, AH, gd, gh); print('ABL', style[:5], src, {k: round(v, 3) for k, v in r['ablate'].items()}, flush=True)
            top = sorted(r['uni'].items(), key=lambda kv: -kv[1])[:4]
            print('%-6s %-4s %-11s nD%-4d nH%-5d dino %.3f stats13 %.3f stats14 %.3f geom %.3f appear %.3f h%.0f/%.0f  top:%s' % (style[:5], src, name, r['n_duwat'], r['n_hicma'],
                  r['dino_auc'], r['stats_auc13'], r['stats_auc14'], r['geometry_auc'], r['appearance_auc'], r['means_duwat']['content_h'], r['means_hicma']['content_h'],
                  ' '.join('%s%.2f' % kv for kv in top)), flush=True)
        res[style + '_' + src] = out
        json.dump(dict(params=p, results=res), open(W + '/repaint_%s.json' % tag, 'w'), indent=1)
        th = lambda a: Image.fromarray(a).resize((112, 112)); M = Image.new('RGB', (672, 336)); rr = np.random.default_rng(1)
        AR = np.stack([lbx(i)[0] for i in raw]); AP = np.stack([lbx(i)[0] for i in rep])
        for ri, A_ in enumerate((AD, AR, AP)):
            for ci, j in enumerate(rr.choice(len(A_), 6, replace=False)): M.paste(th(A_[j]), (ci * 112, ri * 112))
        M.save(W + '/repaint_montage_%s_%s_%s.png' % (tag, style, src))
    print('DONE_REPAINT', flush=True)
    return res


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        run_check(json.loads(sys.argv[2]) if len(sys.argv) > 2 else None)
```
