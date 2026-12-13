"""EECE 693 / DuwatBench: stroke-geometry features measured from the IMAGE ALONE (Option 1).

Idea: thick-thin contrast, stroke direction, curvature, branching and similar measurements describe the "hand" of a style
and need no pen strokes at test time. The same extractor is checked against Calliar's real strokes (geom_calliar_check.py).

Needs (all produced by prep.py): work/duwat.parquet, work/meta.csv, work/manifest_frozen.csv.
Needs scikit-image, scipy, Pillow, pandas, pyarrow (all preinstalled on Colab). CPU only, no GPU.

Use in Colab (can be exec'd in the same namespace as prep.py / lib.py; every name here is prefixed or distinctive):
    exec(open('code/experiments/geometry/geom_feats.py').read(), globals())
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
