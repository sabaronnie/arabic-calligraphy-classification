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
