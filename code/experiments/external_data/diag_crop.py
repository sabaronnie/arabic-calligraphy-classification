"""EECE 693 / DuwatBench: does re-cropping HICMA close the source gap? (diagnosis only, no style model is trained)

Companion to code/hicma_diag.py. Needs stage_data() from that file to have run first, so that
work/diag_dw_meta.csv, work/dw/*.png and work/diag_hicma_sel.csv exist.

Three ways of presenting the HICMA lines are compared against the DuwatBench crops of the same style:
  raw_lines  - the line as it comes (median aspect about 7:1)
  sqcrop     - the line cut into exact 1:1 squares
  matched    - the line cut into chunks whose aspect ratios are drawn from the DuwatBench
               crop-aspect distribution for that style
Each is also scored after Otsu binarisation (ink black on white, both sources).

Reported per unit (one DuwatBench style vs one HICMA source set), as out-of-fold AUC of a
gradient-boosted classifier on 13 image statistics, grouped 5-fold by page / transcription group:
  s  = all 13 features        0.5 = the sources cannot be told apart, 1.0 = trivially separable
  g  = geometry only          (aspect, content_frac, content_h)
  a  = appearance only        (brightness, contrast, background, noise, ink, saturation, warmth)
  h  = mean content height in the 224 px letterbox, DuwatBench / HICMA

    exec(open('code/experiments/external_data/hicma_diag.py').read(), globals())   # or: python code/experiments/external_data/diag_crop.py
    python code/experiments/external_data/diag_crop.py
"""
import os, sys, json
import numpy as np, pandas as pd
from PIL import Image as PI

W = '/content/work'
_here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else W + '/code'
_src = open(os.path.join(_here, 'hicma_diag.py')).read()
_ns = dict(globals()); _ns['__name__'] = 'hicma_diag'; _ns['__file__'] = os.path.join(_here, 'hicma_diag.py')
exec(_src, _ns)
globals().update({k: v for k, v in _ns.items() if k not in ('__name__', '__file__')})


def otsu(gr):
    hist = np.bincount(gr.ravel(), minlength=256).astype(float)
    p = hist / hist.sum(); om = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    den = om * (1 - om)
    return int(np.argmax(np.divide((mt * om - mu) ** 2, den, out=np.zeros_like(den), where=den > 0)))


def binar(a, box):
    """Otsu inside the content box; ink -> black, paper -> white; outside the box is white."""
    x0, y0, x1, y1 = box
    out = np.full(a.shape, 255, np.uint8)
    c = a[y0:y1, x0:x1].astype(np.float32)
    gr = (0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]).astype(np.uint8)
    ink = gr < otsu(gr)
    if ink.mean() > 0.5: ink = ~ink          # ink is the minority class
    out[y0:y1, x0:x1] = np.where(ink[..., None], 0, 255).astype(np.uint8)
    return out


def square_chunks(im):
    """Cut a line into exact 1:1 squares (uniform geometry -- this makes the source MORE separable)."""
    w, h = im.size
    if w <= h * 1.25: return [im]
    n = max(1, int(round(w / h)))
    step = (w - h) / (n - 1) if n > 1 else 0
    return [im.crop((int(round(i * step)), 0, min(w, int(round(i * step)) + h), h)) for i in range(n)]


def matched_chunks(im, asp_pool, rng):
    """Cut a line into chunks whose aspect ratios are sampled from asp_pool (the DuwatBench
    crop aspects for this style), so HICMA geometry matches DuwatBench in distribution."""
    w, h = im.size; out = []; x = 0; guard = 0
    while x < w - 10 and guard < 40:
        guard += 1
        a = float(rng.choice(asp_pool)); cw = max(8, int(round(h * a)))
        if cw > w: cw = w
        x1 = min(w, x + cw)
        if x1 - x < 8: break
        out.append(im.crop((x, 0, x1, h))); x = x1
    return out if out else [im]


def run(seed=0):
    rng = np.random.default_rng(seed)
    dm = pd.read_csv(W + '/diag_dw_meta.csv'); hs = pd.read_csv(W + '/diag_hicma_sel.csv')
    res = {}
    for style, src in UNITS:
        d = dm[dm['style'] == style].reset_index(drop=True)
        h = hs[(hs['style'] == style) & (hs.source == src)].reset_index(drop=True)
        pool = (d.cw / d.ch).values
        Dim = [PI.open(W + '/dw/%s.png' % i).convert('RGB') for i in d.image_id]
        lines, glin = [], []
        sq, gsq, mt, gmt = [], [], [], []
        for p, pg in zip(h.path, h.page):
            im = PI.open(p).convert('RGB')
            lines.append(im); glin.append(pg)
            for c in square_chunks(im): sq.append(c); gsq.append(pg)
            for c in matched_chunks(im, pool, rng): mt.append(c); gmt.append(pg)

        D = [lbx(i) for i in Dim]
        AD = np.stack([a for a, _ in D]); BD = [b for _, b in D]
        bd = np.stack([binar(a, b) for a, b in zip(AD, BD)])

        out = {}
        for name, ims, grp in (('raw_lines', lines, glin), ('sqcrop', sq, gsq), ('matched', mt, gmt)):
            P = [lbx(i) for i in ims]
            AH = np.stack([a for a, _ in P]); BH = [b for _, b in P]
            bh = np.stack([binar(a, b) for a, b in zip(AH, BH)])
            y = np.r_[np.zeros(len(AD)), np.ones(len(AH))].astype(int)
            g = np.array(list(d.group) + grp)
            for suffix, ad, ah in (('', AD, AH), ('_bin', bd, bh)):
                Fs = pd.DataFrame([stats(a, b) for a, b in zip(ad, BD)] + [stats(a, b) for a, b in zip(ah, BH)])
                r = dict(n_duwat=int(len(ad)), n_hicma=int(len(ah)),
                         stats_auc=cv_gb(Fs[FEATS].values, y, g),
                         geometry_auc=cv_gb(Fs[GEOM].values, y, g),
                         appearance_auc=cv_gb(Fs[[f for f in FEATS if f not in GEOM]].values, y, g),
                         content_h_duwat=float(Fs['content_h'][:len(ad)].mean()),
                         content_h_hicma=float(Fs['content_h'][len(ad):].mean()))
                out[name + suffix] = r
                print('%-6s %-5s %-12s n%-5d s%.3f g%.3f a%.3f  h%.0f/%.0f'
                      % (style[:5], src, name + suffix, r['n_hicma'], r['stats_auc'],
                         r['geometry_auc'], r['appearance_auc'],
                         r['content_h_duwat'], r['content_h_hicma']), flush=True)
        res[style + '_' + src] = out
        json.dump(res, open(W + '/diag_crop_results.json', 'w'), indent=1)
    print('DONE_CROP', flush=True)
    return res


if __name__ == '__main__':
    run(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
