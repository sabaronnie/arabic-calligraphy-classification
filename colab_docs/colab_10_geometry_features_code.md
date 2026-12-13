# colab_10: stroke-geometry features from the image (Option 1), Dec 12: one all-in-one notebook and its code

Notebook file: EECE693_geometry_option1_all_in_one.ipynb (in this repository: code/06_geometry_option1.ipynb) (Python 3 runtime, T4 GPU, about 45-65 min). If a cell fails with UndefVarError / boot.jl the runtime is Julia: Runtime > Change runtime type > Python 3. Part 1 rebuilds data, the frozen split (checks sha b318ae3d...), then the baselines base224 (DINOv2) and c224_b4 (CLIP, config as in colab_08) and their geometric-mean ensemble ens224 (the Dec 6 'CLIP+base' ensemble, dev macro-F1 0.869 vs 0.850 for base224 alone). prep.py and lib.py are the same code as in colab_07 with these changes: run_queue re-raises errors; run_one now calls save_trained (below) after each fold model; load_trained reloads one. Part 2 is geom_feats.py + geom_exp.py; geom_run(448, base='ens224') is the headline comparison, base='base224' the second. Part 3 reuses the Calliar alignment notebook (06_calliar_image_stroke_alignment.ipynb) cells and adds geom_calliar_check.py.

Saving: the first cell mounts Google Drive; weights (30 fold models, only the fine-tuned layers + head, fp16, about 1.7 GB), the geometry models (joblib), all oof_*.npy, features, tables, logs and code are synced to MyDrive/EECE693_geometry_option1 as they are produced; a rerun restores finished work from Drive. The last cell writes info/run_info.json (versions, configs, split sha, settings), environment.txt, weights_manifest.csv (size, sha256) and a README with reload instructions. The weights are cross-validation fold models, not a final model trained on all development data; the holdout is never trained on or scored.

Status when this document was written (Dec 12): the new files had been run only on SYNTHETIC images and fake baseline predictions; nothing had yet been run on DuwatBench or Calliar. The results since then are in results/geometry-option1-results.md (rejected: no gain over the image models). Design: geometry features (stroke width and thick-thin contrast, skeleton topology, stroke direction, curvature proxy; plus a separate layout set) are measured from the union crop; geometry-only and late fusion log p = log p_base + w log p_geom (w chosen inside each training split) are scored on the frozen dev folds only. Caveat to state in the report: baseline OOF probabilities of a fold's training images come from models that saw its test images, so the w selection (one scalar) is slightly optimistic. Stronger ensembles exist (CLIP + 448 px DINOv2, 0.878) but need about an hour of extra GPU time, so ens224 (CLIP + base224) was used.

The three scripts below are the files code/geom_feats.py, code/geom_exp.py and code/geom_calliar_check.py, copied in full.

## lib.py additions (weights saving / loading; the rest of lib.py is as in colab_07)
```python
WEIGHTS_DIR = W + '/weights'     # the notebook points it at Google Drive; None = do not save
SAVE_FP32 = False                # fp16 storage by default
def save_trained(bb, head, cfg, seed, k, te_img):
    """Stores only what training changed (last blocks + final norm [+ CLIP projection] and the head); the frozen rest comes from the hub
    checkpoint named in cfg (facebook/dinov2-base or openai/clip-vit-base-patch16). Reload with load_trained(path)."""
    if not WEIGHTS_DIR: return None
    try:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        cast = (lambda p: p.detach().float().cpu()) if SAVE_FP32 else (lambda p: p.detach().half().cpu())
        D = data(); path = WEIGHTS_DIR + '/%s_s%d_f%d.pt' % (cfg['name'], seed, k)
        torch.save(dict(cfg=dict(cfg), seed=seed, fold=k, backbone_trainable={n: cast(p) for n, p in bb.named_parameters() if p.requires_grad},
                        head={n: v.detach().float().cpu() for n, v in head.state_dict().items()}, test_image_idx=np.asarray(te_img),
                        classes=list(D['classes']), dtype='fp32' if SAVE_FP32 else 'fp16', hub_commit=getattr(getattr(bb, 'config', None), '_commit_hash', None),
                        manifest_sha256=hashlib.sha256(open(W + '/manifest_frozen.csv', 'rb').read()).hexdigest(), torch=torch.__version__), path + '.tmp')
        os.replace(path + '.tmp', path); return path
    except Exception as e:
        print('WARNING: could not save weights for', cfg['name'], seed, k, '->', type(e).__name__, e, flush=True); return None

def load_trained(path):
    """Rebuild a fold model: pretrained backbone from the hub + the saved fine-tuned weights. Returns (bb, f, head, norm, checkpoint).
    f(x) gives the features, head(f(x)) the logits; inputs are prep(batch, cfg, False, norm) as in training."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    bb, f, head, tp, norm = build(ck['cfg']); sd = bb.state_dict()
    with torch.no_grad():
        for n, v in ck['backbone_trainable'].items(): sd[n].copy_(v.to(sd[n].dtype))
        head.load_state_dict({n: v.to(dev) for n, v in ck['head'].items()})
    bb.eval(); head.eval(); return bb, f, head, norm, ck
# in run_one, just before 'del bb, f, head, opt, tp': save_trained(bb, head, cfg, seed, k, te_img)
```

## geom_feats.py
```python
"""EECE 693 / DuwatBench: stroke-geometry features measured from the IMAGE ALONE (Option 1).

Idea: thick-thin contrast, stroke direction, curvature, branching and similar measurements describe the "hand" of a style
and need no pen strokes at test time. The same extractor is checked against Calliar's real strokes (geom_calliar_check.py).

Needs (all produced by prep.py): work/duwat.parquet, work/meta.csv, work/manifest_frozen.csv.
Needs scikit-image, scipy, Pillow, pandas, pyarrow (all preinstalled on Colab). CPU only, no GPU.

Use in Colab (can be exec'd in the same namespace as prep.py / lib.py; every name here is prefixed or distinctive):
    exec(open('code/geom_feats.py').read(), globals())
    geom_build(448)      # about 3-8 min. Writes work/geom448.npy (1252 x n_features), work/geom_names.json, work/geom_preview448.png
Open geom_preview448.png and LOOK at it: red = detected skeleton. If many crops show a mask that is clearly wrong
(texture, frame, shadow taken as ink), say so in the report; the features are only as good as this mask.

The crop is the same union crop the DINOv2 baseline sees (union of annotated boxes + 8% margin), resized so its longer side is `res`.
"""
import os, io, json, time
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import color as _sk_color, filters as _sk_filters, morphology as _sk_morph, measure as _sk_measure

GWORK = globals().get('W', '/content/work')

GEOM_STROKE = (['w_med', 'w_mean', 'w_cv', 'w_p90_p10', 'w_p95_p50', 'w_local_cv', 'w_h', 'w_d1', 'w_v', 'w_d2',
                'skel_len', 'end_rate', 'branch_rate', 'ncc_rate', 'largest_cc_share', 'small_cc_share', 'small_cc_rate', 'euler_rate']
               + ['ori%d' % i for i in range(8)] + ['ori_entropy', 'ori_R', 'ori_cos2', 'ori_sin2', 'axis_share', 'curv_proxy'])
GEOM_LAYOUT = ['ink_fill', 'ink_frac_crop', 'log_aspect', 'pca_angle', 'pca_elong', 'base_peak', 'base_pos', 'band_frac']
GEOM_NAMES = GEOM_STROKE + GEOM_LAYOUT


def _g_remove_small(mask, min_size):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0: return mask
    keep = np.bincount(lab.ravel()) >= min_size; keep[0] = False
    return keep[lab]


def ink_mask(rgb):
    """Ink = pixels whose colour is far from the background colour (median colour of a thin frame around the crop), Otsu threshold
    on that colour distance. Works for dark-on-light, light-on-dark and coloured ink alike. Returns (bool mask, info dict)."""
    h, w = rgb.shape[:2]
    lab = _sk_color.rgb2lab(rgb)
    b = max(2, int(round(0.03 * min(h, w))))
    frame = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(frame, axis=0)
    d = ndi.gaussian_filter(np.sqrt(((lab - bg) ** 2).sum(-1)), 0.7)
    thr = max(float(_sk_filters.threshold_otsu(d)), 10.0) if d.max() > d.min() else 1e9
    ink = _g_remove_small(d > thr, max(6, int(4e-5 * h * w)))
    return ink, dict(thr=thr, bg=bg)


def geom_features(rgb):
    """rgb uint8 HxWx3 -> (feature vector in GEOM_NAMES order, ink mask, skeleton mask in image coordinates). NaN where undefined."""
    f = dict.fromkeys(GEOM_NAMES, np.nan)
    ink, _ = ink_mask(rgb)
    skel_full = np.zeros_like(ink)
    pack = lambda: np.array([f[n] for n in GEOM_NAMES], np.float32)
    ys, xs = np.nonzero(ink)
    if len(ys) < 80: return pack(), ink, skel_full
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bh, bw = int(y1 - y0), int(x1 - x0)
    m = ink[y0:y1, x0:x1]
    U = float(np.sqrt(bh * bw)); S = float(max(bh, bw))          # size units: geometric-mean side and longer side of the ink box
    skel = _sk_morph.skeletonize(m); ns = int(skel.sum())
    skel_full[y0:y1, x0:x1] = skel
    if ns < 20: return pack(), ink, skel_full
    dt = ndi.distance_transform_edt(m)
    wd = 2.0 * dt[skel]                                           # stroke width measured along the skeleton (pixels)
    # --- composition ---
    f['ink_fill'] = m.mean(); f['ink_frac_crop'] = ink.mean(); f['log_aspect'] = np.log(bw / bh)
    # --- stroke width: level and thick-thin contrast ---
    mw = float(np.median(wd))
    p10, p50, p90, p95 = np.percentile(wd, [10, 50, 90, 95])
    f['w_med'] = mw / U; f['w_mean'] = wd.mean() / U; f['w_cv'] = wd.std() / wd.mean()
    f['w_p90_p10'] = np.log(p90 / max(p10, 1.0)); f['w_p95_p50'] = np.log(p95 / max(p50, 1.0))
    k = int(max(5, round(0.03 * S))) | 1
    wm = np.where(skel, 2.0 * dt, 0.0).astype(np.float32); cnt = ndi.uniform_filter(skel.astype(np.float32), k)
    mu = ndi.uniform_filter(wm, k) / np.maximum(cnt, 1e-6)
    var = ndi.uniform_filter(wm ** 2, k) / np.maximum(cnt, 1e-6) - mu ** 2
    okp = skel & (cnt * k * k >= 5)
    if okp.any(): f['w_local_cv'] = float((np.sqrt(np.maximum(var, 0)) / np.maximum(mu, 1e-6))[okp].mean())   # width change along a stroke
    # --- skeleton topology ---
    k8 = np.ones((3, 3), int)
    nbs = (ndi.convolve(skel.astype(int), k8, mode='constant') - 1)[skel]
    f['skel_len'] = ns / U
    f['end_rate'] = 100.0 * (nbs == 1).sum() / ns            # stroke ends per 100 skeleton pixels
    f['branch_rate'] = 100.0 * (nbs >= 3).sum() / ns         # approximate branch / crossing pixels per 100 skeleton pixels
    lab, ncomp = ndi.label(m, structure=k8); areas = np.bincount(lab.ravel())[1:]
    small = areas < 0.02 * areas.max()
    f['ncc_rate'] = ncomp / (ns / 1000.0)
    f['largest_cc_share'] = areas.max() / areas.sum()
    f['small_cc_share'] = areas[small].sum() / areas.sum()   # dots, diacritics, ornaments
    f['small_cc_rate'] = small.sum() / (ns / 100.0)
    f['euler_rate'] = _sk_measure.euler_number(m, connectivity=2) / (ns / 1000.0)    # components minus loops, per 1000 skeleton pixels
    # --- stroke direction (structure tensor of the ink mask, read on the skeleton) ---
    sg1, sg2 = max(1.0, 0.006 * S), max(1.5, 0.010 * S)
    I = ndi.gaussian_filter(m.astype(np.float32), sg1)
    gy, gx = np.gradient(I)
    Jxx, Jyy, Jxy = (ndi.gaussian_filter(a, sg2) for a in (gx * gx, gy * gy, gx * gy))
    t = np.mod(0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2, np.pi)     # stroke tangent in [0, pi): 0 = horizontal, pi/2 = vertical
    tt = t[skel]
    b8 = np.floor(((tt + np.pi / 16) % np.pi) / (np.pi / 8)).astype(int) % 8
    h8 = np.bincount(b8, minlength=8) / ns
    for i in range(8): f['ori%d' % i] = h8[i]                              # share of skeleton in 8 direction bins (0, 22.5, 45, ... degrees)
    pp = h8[h8 > 0]; f['ori_entropy'] = -(pp * np.log(pp)).sum() / np.log(8)
    c2, s2 = np.cos(2 * tt), np.sin(2 * tt)
    f['ori_cos2'] = c2.mean(); f['ori_sin2'] = s2.mean(); f['ori_R'] = np.hypot(c2.mean(), s2.mean())
    off = np.abs(((tt + np.pi / 4) % (np.pi / 2)) - np.pi / 4)
    f['axis_share'] = float((off < np.deg2rad(12)).mean())                 # share of near-horizontal or near-vertical strokes (Kufic-like)
    b4 = np.floor(((tt + np.pi / 8) % np.pi) / (np.pi / 4)).astype(int) % 4
    for i, nm in enumerate(['w_h', 'w_d1', 'w_v', 'w_d2']):                # width of strokes in each direction, relative to the median (nib-angle signature)
        sel = b4 == i
        f[nm] = float(np.log(np.median(wd[sel]) / mw)) if sel.sum() >= 15 else 0.0
    # --- curvature proxy: how fast the stroke direction changes along the strokes ---
    gy1, gx1 = np.gradient(np.cos(2 * t)); gy2, gx2 = np.gradient(np.sin(2 * t))
    f['curv_proxy'] = float(np.sqrt(gx1 ** 2 + gy1 ** 2 + gx2 ** 2 + gy2 ** 2)[skel].mean() * S)
    # --- layout (kept apart from the stroke set on purpose) ---
    pts = np.c_[xs - xs.mean(), -(ys - ys.mean())]
    ev, evec = np.linalg.eigh(np.cov(pts.T)); v = evec[:, 1]
    ang = float(np.degrees(np.arctan2(v[1], v[0])))
    ang = ang - 180 if ang > 90 else (ang + 180 if ang <= -90 else ang)
    f['pca_angle'] = ang; f['pca_elong'] = 0.5 * np.log(max(ev[1], 1e-9) / max(ev[0], 1e-9))
    prof = ndi.gaussian_filter1d(m.sum(1).astype(np.float32), max(1.0, 0.02 * bh))
    f['base_peak'] = float(prof.max() / prof.mean()); f['base_pos'] = float((np.argmax(prof) + 0.5) / bh); f['band_frac'] = float((prof > 0.5 * prof.max()).mean())
    return pack(), ink, skel_full


# ---- same union crop as prep.py (no crop overrides, as in the baseline) ----
def _g_clipbox(x, y, w, h, Wd, H, m=0.08):
    x0, y0, x1, y1 = x, y, x + w, y + h; mw, mh = m * (x1 - x0), m * (y1 - y0)
    return max(0, x0 - mw), max(0, y0 - mh), min(Wd, x1 + mw), min(H, y1 + mh)


def _g_union_crop(im, bx, res):
    Wd, H = im.size
    if len(bx):
        cb = [_g_clipbox(x, y, w, h, Wd, H, 0) for x, y, w, h in bx]
        ux0, uy0, ux1, uy1 = min(c[0] for c in cb), min(c[1] for c in cb), max(c[2] for c in cb), max(c[3] for c in cb)
        mw, mh = 0.08 * (ux1 - ux0), 0.08 * (uy1 - uy0)
        u = (max(0, ux0 - mw), max(0, uy0 - mh), min(Wd, ux1 + mw), min(H, uy1 + mh))
        if (u[2] - u[0]) * (u[3] - u[1]) / (Wd * H) < 0.01: u = (0, 0, Wd, H)
    else:
        u = (0, 0, Wd, H)
    x0, y0, x1, y1 = int(np.floor(u[0])), int(np.floor(u[1])), int(np.ceil(u[2])), int(np.ceil(u[3]))
    c = im.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))); s = 1024 / max(c.size)
    if s < 1: c = c.resize((round(c.size[0] * s), round(c.size[1] * s)), Image.LANCZOS)
    s = res / max(c.size)
    return c.resize((max(1, round(c.size[0] * s)), max(1, round(c.size[1] * s))), Image.BICUBIC)


def geom_build(res=448, n_preview=24):
    import pyarrow.parquet as pq
    man = pd.read_csv(GWORK + '/manifest_frozen.csv', keep_default_na=False)
    meta = pd.read_csv(GWORK + '/meta.csv', keep_default_na=False).set_index('image_id')
    t = pq.read_table(GWORK + '/duwat.parquet').to_pandas(); pos = {v: i for i, v in enumerate(t['image_id'])}
    X = np.full((len(man), len(GEOM_NAMES)), np.nan, np.float32)
    pick = set(np.random.default_rng(0).choice(len(man), min(n_preview, len(man)), replace=False).tolist()); prev = {}
    t0 = time.time()
    for i, iid in enumerate(man['image_id']):
        try:
            im = Image.open(io.BytesIO(t.iloc[pos[iid]]['image']['bytes'])).convert('RGB')
            rgb = np.asarray(_g_union_crop(im, np.array(json.loads(meta.loc[iid, 'boxes']), float).reshape(-1, 4), res))
            vec, ink, skel = geom_features(rgb); X[i] = vec
            if i in pick: prev[i] = (rgb, skel, man['style'][i])
        except Exception as e:
            print('feature failure', iid, type(e).__name__, e)
        if i % 100 == 0: print('geom', i, '/', len(man), round(time.time() - t0), 's', flush=True)
    np.save(GWORK + '/geom%d.npy' % res, X); json.dump(GEOM_NAMES, open(GWORK + '/geom_names.json', 'w'))
    bad = np.isnan(X).any(1)
    print('saved', X.shape, '| rows with any NaN:', int(bad.sum()), '| ink_frac_crop quantiles 5/50/95%:',
          np.round(np.nanpercentile(X[:, GEOM_NAMES.index('ink_frac_crop')], [5, 50, 95]), 3))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        cols = 6; rows = int(np.ceil(len(prev) / cols)); fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 2.4 * rows))
        for ax in np.atleast_1d(axs).ravel(): ax.axis('off')
        for ax, (i, (rgb, skel, sty)) in zip(np.atleast_1d(axs).ravel(), sorted(prev.items())):
            ov = rgb.copy(); ov[ndi.binary_dilation(skel, iterations=1)] = (255, 0, 0); ax.imshow(ov); ax.set_title(sty, fontsize=8)
        plt.tight_layout(); plt.savefig(GWORK + '/geom_preview%d.png' % res, dpi=90); plt.close()
        print('preview written:', GWORK + '/geom_preview%d.png' % res)
    except Exception as e:
        print('preview failed:', e)
    return X
```

## geom_exp.py
```python
"""EECE 693 / DuwatBench: do image-derived stroke-geometry features add anything to the DINOv2 baseline? (Option 1)

Needs: work/geom<res>.npy + work/geom_names.json (from geom_feats.py: geom_build(res)), work/manifest_frozen.csv, and for the fusion part
the baseline out-of-fold files work/oof_<base>_s{0,1,2}_f{0..4}.npy (base224 from run_queue, ens224 = geometric mean of base224 and c224_b4, built in the notebook).
Does not need torch or a GPU. Standalone: it only reads the frozen manifest, so lib.py does not have to be loaded.

    exec(open('code/geom_exp.py').read(), globals())
    geom_run(448)                     # about 5-10 min on 2 CPUs

What it does, on the SAME frozen dev folds (3 seeds x 5 grouped folds; the holdout is never touched):
  geomS / geomA     geometry features only (S = stroke features only, A = stroke + layout features), gradient-boosted trees, class-balanced.
  fuseS_<base> / fuseA_<base>     late fusion with the baseline (base224 = single DINOv2, ens224 = CLIP + DINOv2 ensemble): log p_final = log p_dino + w * log p_geom. w is picked INSIDE each training split
                    (geometry probabilities come from an inner grouped 4-fold; w from a fixed grid, ties go to the smaller w), so the test fold never picks w.
  fuseS_w05_<base> / fuseA_w05_<base>   same with w fixed at 0.5 (no selection at all).
Outputs: work/oof_<name>_s<seed>_f<fold>.npy in the same format as lib.py (so lib.summarize works too), work/geom_results_<base>.csv, printed tables.
Call geom_run(448, base='ens224') for the headline comparison and geom_run(448, base='base224') for the single-model one; files never overwrite each other.
Reading it: fuse* is only interesting if its CI for the difference to the baseline (diff_vs_base column) excludes 0. geom-only should be compared with the metadata-only baseline (0.31).
Known mild optimism: the baseline OOF probabilities of the TRAINING images of a fold come from models that saw that fold's test images, so w-selection
is not perfectly clean (one scalar, grid of 7 values). Say this in the report.
"""
import os, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

GX_W = globals().get('W', '/content/work')
GX_WS = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5)


def gx_mf1(y, p, k=6):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    return float(np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0).mean())


def gx_f1_each(y, p, k=6):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def gx_load(res):
    man = pd.read_csv(GX_W + '/manifest_frozen.csv', keep_default_na=False)
    classes = sorted(man['style'].unique()); cidx = {c: i for i, c in enumerate(classes)}
    D = dict(man=man, classes=classes, y=np.array([cidx[s] for s in man['style']]), devm=man['holdout'].astype(int).values == 0,
             g=man['group'].values, folds={s: pd.to_numeric(man['fold_s%d' % s], errors='coerce').fillna(-1).astype(int).values for s in range(5)})
    D['X'] = np.load(GX_W + '/geom%d.npy' % res); D['names'] = json.load(open(GX_W + '/geom_names.json'))
    assert len(D['X']) == len(man), 'geom file and manifest differ in length: rebuild with geom_build()'
    return D


def gx_oof(D, name, seed, must_exist=True):
    P = np.full((len(D['man']), 6), np.nan)
    for k in range(5):
        te = np.where(D['devm'] & (D['folds'][seed] == k))[0]; fp = GX_W + '/oof_%s_s%d_f%d.npy' % (name, seed, k)
        if not os.path.exists(fp):
            if must_exist: raise FileNotFoundError(fp)
            return None
        P[te] = np.load(fp)
    return P


def gx_fit_predict(Xtr, ytr, Xte, seed=0, ret_model=False):
    cnt = np.bincount(ytr, minlength=6); sw = 1.0 / np.maximum(cnt[ytr], 1); sw = sw / sw.mean()
    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=150, min_samples_leaf=10, l2_regularization=1.0,
                                         early_stopping=False, random_state=seed)
    clf.fit(Xtr, ytr, sample_weight=sw)
    P = np.full((len(Xte), 6), 1e-6); P[:, clf.classes_] = clf.predict_proba(Xte)
    P = P / P.sum(1, keepdims=True)
    return (P, clf) if ret_model else P


def gx_logp(P): return np.log(np.clip(P, 1e-3, 1.0))


def gx_fuse(lb, lg, w):
    z = lb + w * lg; z = z - z.max(1, keepdims=True); P = np.exp(z); return P / P.sum(1, keepdims=True)


def gx_pick_w(lb, lg, y, ws=GX_WS):
    best, bw = -1.0, 0.0
    for w in ws:                                        # ascending: a larger w must be strictly better to win
        s = gx_mf1(y, (lb + w * lg).argmax(1))
        if s > best + 1e-9: best, bw = s, w
    return bw


def geom_cv(res=448, seeds=(0, 1, 2), base='base224', inner=4, force=False):
    D = gx_load(res); X, y, devm, g, names = D['X'], D['y'], D['devm'], D['g'], D['names']
    layout = {'ink_fill', 'ink_frac_crop', 'log_aspect', 'pca_angle', 'pca_elong', 'base_peak', 'base_pos', 'band_frac'}
    SETS = {'S': [j for j, n in enumerate(names) if n not in layout], 'A': list(range(len(names)))}   # S = stroke features only, A = + layout
    have_base = all(gx_oof(D, base, s, must_exist=False) is not None for s in seeds)
    if not have_base:
        print('Baseline OOF files for %r not found -> geometry-only results only. For fusion first run: '
              "run_queue([(CFGS['%s'], s) for s in (0,1,2)]) (lib.py loaded), then call geom_cv() again." % (base, base))
    out_names = ['geom' + s for s in SETS] + (['fuse%s_%s' % (s, base) for s in SETS] + ['fuse%s_w05_%s' % (s, base) for s in SETS] if have_base else [])
    t0 = time.time(); chosen = []
    for seed in seeds:
        Pb_all = gx_oof(D, base, seed) if have_base else None
        for k in range(5):
            if not force and all(os.path.exists(GX_W + '/oof_%s_s%d_f%d.npy' % (n, seed, k)) for n in out_names): continue
            te = np.where(devm & (D['folds'][seed] == k))[0]; tr = np.where(devm & (D['folds'][seed] != k) & (D['folds'][seed] >= 0))[0]
            for sname, cols in SETS.items():
                Xtr, Xte = X[tr][:, cols], X[te][:, cols]
                Pg, clf = gx_fit_predict(Xtr, y[tr], Xte, seed=seed, ret_model=True)
                np.save(GX_W + '/oof_geom%s_s%d_f%d.npy' % (sname, seed, k), Pg)
                import joblib; os.makedirs(GX_W + '/geom_models', exist_ok=True)       # the fitted geometry classifier of this fold (inner CV models are not kept)
                joblib.dump(dict(model=clf, columns=[names[j] for j in cols], classes=D['classes'], seed=seed, fold=k, feature_set=sname, res=res),
                            GX_W + '/geom_models/geom%s_s%d_f%d.joblib' % (sname, seed, k))
                if not have_base: continue
                inner_oof = np.zeros((len(tr), 6))
                sg = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=100 * seed + k)
                for a, b in sg.split(Xtr, y[tr], g[tr]): inner_oof[b] = gx_fit_predict(Xtr[a], y[tr][a], Xtr[b], seed=seed)
                w = gx_pick_w(gx_logp(Pb_all[tr]), gx_logp(inner_oof), y[tr]); chosen.append((sname, seed, k, w))
                lb_te, lg_te = gx_logp(Pb_all[te]), gx_logp(Pg)
                np.save(GX_W + '/oof_fuse%s_%s_s%d_f%d.npy' % (sname, base, seed, k), gx_fuse(lb_te, lg_te, w))
                np.save(GX_W + '/oof_fuse%s_w05_%s_s%d_f%d.npy' % (sname, base, seed, k), gx_fuse(lb_te, lg_te, 0.5))
            print('seed', seed, 'fold', k, 'done', round(time.time() - t0), 's', flush=True)
    if chosen: print('chosen w per fold (S/A, seed, fold, w):', chosen)
    return out_names


def geom_summary(names, base='base224', res=448, seeds=(0, 1, 2), nboot=1000):
    D = gx_load(res); y, devm = D['y'], D['devm']; idx = np.where(devm)[0]; yy = y[idx]
    ug, inv = np.unique(D['g'][idx], return_inverse=True); members = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0); boots = [np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(nboot)]
    pred = {}
    for nm in [base] + [n for n in names if n != base]:
        ps = {}
        for s in seeds:
            P = gx_oof(D, nm, s, must_exist=False)
            if P is not None: ps[s] = P[idx].argmax(1)
        if ps: pred[nm] = ps
    if base not in pred: print('no baseline OOF -> only geometry-only macro-F1 can be shown');
    rows = []
    for nm, ps in pred.items():
        m = np.mean([gx_mf1(yy, p) for p in ps.values()])
        r = dict(config=nm, seeds=len(ps), macroF1=m, diff_vs_base=np.nan, ci_lo=np.nan, ci_hi=np.nan)
        if nm != base and base in pred:
            sd = [s for s in ps if s in pred[base]]
            d = [np.mean([gx_mf1(yy[b], ps[s][b]) - gx_mf1(yy[b], pred[base][s][b]) for s in sd]) for b in boots]
            r.update(diff_vs_base=m - np.mean([gx_mf1(yy, pred[base][s]) for s in sd]), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5))
        rows.append(r)
    res_df = pd.DataFrame(rows).round(4); res_df.to_csv(GX_W + '/geom_results_%s.csv' % base, index=False)
    pc = {nm: np.mean([gx_f1_each(yy, p) for p in ps.values()], 0) for nm, ps in pred.items()}
    pcd = pd.DataFrame(pc, index=D['classes']).round(3)
    return res_df, pcd


def geom_pair_auc(res=448, pairs=(('Diwani', 'Thuluth'), ('Naskh', 'Thuluth'), ('Naskh', 'Diwani'), ("Ruq'ah", 'Thuluth')), top=6):
    """Descriptive only: for the style pairs the DINOv2 model confuses, which single geometry feature separates them best?
    AUC = P(feature of a style-A image > feature of a style-B image) on the dev set; 0.5 = no information. Not cross-validated, not a result."""
    from scipy.stats import rankdata
    D = gx_load(res); X, devm, man = D['X'], D['devm'], D['man']; out = {}
    for a, b in pairs:
        ia = np.where(devm & (man['style'].values == a))[0]; ib = np.where(devm & (man['style'].values == b))[0]; rows = []
        for j, n in enumerate(D['names']):
            xa, xb = X[ia, j], X[ib, j]; xa, xb = xa[~np.isnan(xa)], xb[~np.isnan(xb)]
            if len(xa) < 10 or len(xb) < 10: continue
            r = rankdata(np.concatenate([xa, xb])); auc = (r[:len(xa)].sum() - len(xa) * (len(xa) + 1) / 2) / (len(xa) * len(xb))
            rows.append((n, round(float(auc), 3)))
        rows.sort(key=lambda q: -abs(q[1] - 0.5)); out['%s > %s' % (a, b)] = rows[:top]
    return out


def geom_run(res=448, seeds=(0, 1, 2), base='base224'):
    names = geom_cv(res, seeds, base)
    df, pcd = geom_summary(names, base, res, seeds)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False)); print(); print('per-style F1 (mean over seeds):'); print(pcd.to_string())
    pcd.to_csv(GX_W + '/geom_perclass_%s.csv' % base)
    print(); print('single features that separate the confused pairs (descriptive, AUC; 0.5 = nothing):')
    pa_ = geom_pair_auc(res)
    for k_, v in pa_.items(): print(' ', k_, v)
    json.dump(pa_, open(GX_W + '/geom_pair_auc.json', 'w'), indent=1)
    return df
```

## geom_calliar_check.py
```python
"""EECE 693 / Calliar: how faithful is the image-only skeleton extractor to the REAL pen strokes? (validation of Option 1)

Run it in the Colab session of the Calliar alignment notebook (06_calliar_image_stroke_alignment.ipynb), AFTER its last cell, so the variables
`registered`, `pairs`, `transform_points` already exist. Upload geom_feats.py to /content first. Does not train anything; about 1-2 min on CPU.

    exec(open('/content/geom_feats.py').read(), globals())
    exec(open('/content/geom_calliar_check.py').read(), globals())
    calliar_extractor_check()

For each registered Calliar pair the SAME ink_mask + skeletonize used for DuwatBench is run on the image, and the skeleton is compared with the
annotated stroke trajectories (transformed with the notebook's fitted registration):
  precision@tau = share of skeleton pixels within tau px of an annotated stroke   (drops when the image has ink that was not annotated)
  recall@tau    = share of annotated stroke points within tau px of a skeleton pixel (this is the number that says "the extractor finds what the calligrapher drew")
Only pairs with a good fit (aligned distance < trusted_thr, i.e. the identity-like registrations) go into the headline numbers; all are saved.
Limits to state in the report: Calliar is clean tablet output (DuwatBench states it is not real-world imagery), so this checks the extractor on easy images only;
stroke annotations may cover only annotated primitives; the registration was fitted on the same images.
"""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize as _cc_skeletonize

assert 'ink_mask' in globals(), "run first: exec(open('/content/geom_feats.py').read(), globals())"
assert 'registered' in globals(), 'run the alignment notebook through its last cell first (needs `registered`, `pairs`, `transform_points`)'


def _cc_densify(xy, step=1.0):
    xy = np.asarray(xy, float)
    if len(xy) < 2: return xy
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if cum[-1] < 1e-9: return xy[:1]
    tq = np.r_[np.arange(0, cum[-1], step), cum[-1]]
    return np.c_[np.interp(tq, cum, xy[:, 0]), np.interp(tq, cum, xy[:, 1])]


def calliar_extractor_check(taus=(2.0, 4.0, 8.0), trusted_thr=1e-3, n_overlay=6, out_dir=None):
    import matplotlib.pyplot as plt
    from pathlib import Path
    out_dir = Path(out_dir) if out_dir else Path(globals()['OUT_DIR']) if 'OUT_DIR' in globals() else Path('.')
    rows, store = [], {}
    for n, (rr, st) in registered.items():
        sid = pairs[n][0]
        try:
            img = np.asarray(rr['image'].convert('RGB')); ink, _ = ink_mask(img); sk = _cc_skeletonize(ink)
            ys, xs = np.nonzero(sk)
            tr = transform_points(rr['raw_points'], rr['params'], rr['center'], rr['src_center'])
            pst = np.vstack([_cc_densify(p) for p in tr])
            if len(xs) < 10: raise ValueError('empty skeleton')
            psk = np.c_[xs, ys].astype(float)
            d_sk = cKDTree(pst).query(psk)[0]; d_st = cKDTree(psk).query(pst)[0]
            r = dict(sample_id=sid, aligned_dist=rr['aligned_score'], trusted=rr['aligned_score'] < trusted_thr, ink_frac=ink.mean(),
                     med_dist_skel_to_stroke=np.median(d_sk), med_dist_stroke_to_skel=np.median(d_st))
            for tau in taus:
                p, q = (d_sk <= tau).mean(), (d_st <= tau).mean()
                r['prec@%g' % tau], r['rec@%g' % tau] = p, q; r['f1@%g' % tau] = 2 * p * q / max(p + q, 1e-9)
            rows.append(r); store[sid] = (img, psk, pst)
        except Exception as e:
            rows.append(dict(sample_id=sid, error='%s: %s' % (type(e).__name__, e)))
    df = pd.DataFrame(rows); df.to_csv(out_dir / 'extractor_vs_strokes.csv', index=False)
    ok = df.dropna(subset=['f1@%g' % taus[0]]) if 'f1@%g' % taus[0] in df else df.iloc[0:0]
    cols = [c for c in df.columns if c.startswith(('prec@', 'rec@', 'f1@', 'med_dist'))]
    print('pairs checked: %d | trusted (aligned distance < %g): %d | errors: %d' % (len(ok), trusted_thr, int(ok.trusted.sum()), len(df) - len(ok)))
    print('median over TRUSTED pairs:'); print(ok[ok.trusted][cols].median().round(3).to_string())
    print('median over ALL pairs:'); print(ok[cols].median().round(3).to_string())
    key = 'f1@%g' % taus[min(1, len(taus) - 1)]; srt = ok[ok.trusted].sort_values(key) if ok.trusted.any() else ok.sort_values(key)
    show = list(srt.sample_id.tail(n_overlay // 2)) + list(srt.sample_id.head(n_overlay - n_overlay // 2))
    fig, axs = plt.subplots(2, int(np.ceil(len(show) / 2)), figsize=(5 * int(np.ceil(len(show) / 2)), 8))
    for ax, sid in zip(np.atleast_1d(axs).ravel(), show):
        img, psk, pst = store[sid]; ax.imshow(img); ax.scatter(pst[:, 0], pst[:, 1], s=2, c='red', label='annotated strokes'); ax.scatter(psk[:, 0], psk[:, 1], s=1, c='cyan', label='image skeleton')
        ax.set_title('%s | %s=%.2f' % (str(sid)[:22], key, float(ok.set_index('sample_id').loc[sid, key])), fontsize=8); ax.axis('off')
    plt.suptitle('Extractor vs real strokes: best (first row) and worst (second row) trusted pairs; red = annotated strokes, cyan = skeleton'); plt.tight_layout()
    plt.savefig(out_dir / 'extractor_vs_strokes_overlays.png', dpi=100); plt.show()
    print('saved', out_dir / 'extractor_vs_strokes.csv', 'and', out_dir / 'extractor_vs_strokes_overlays.png')
    return df
```
