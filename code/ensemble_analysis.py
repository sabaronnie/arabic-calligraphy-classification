"""CLIP + DINOv2 ensemble analysis (dev out-of-fold, 3 seeds, paired group bootstrap vs base224).

Needs lib.py loaded and oof_*.npy for base224, d224_b8, d224_ep15, c224_b4, d448_b4, seeds 0-2.
Runs in a background thread (a long call would hit the notebook-driver timeout); result in /content/work/summary4.txt.
    exec(open('/content/work/ensemble_analysis.py').read(), globals())
"""
import threading, numpy as np, pandas as pd, traceback
from sklearn.metrics import f1_score
def job_ens():
    try:
        D = data(); y = D['y']; idx = np.where(D['devm'])[0]; yy = y[idx]; g = D['man'].group.values[idx]
        ug, inv = np.unique(g, return_inverse=True); members = [np.where(inv == i)[0] for i in range(len(ug))]
        rng = np.random.default_rng(1); boots = [np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(300)]
        names = ['base224','d224_b8','d224_ep15','c224_b4','d448_b4']
        L = {n: {s: np.log(np.clip(load_oof(n, s)[idx], 1e-9, 1)) for s in (0,1,2)} for n in names}
        specs = {n: [n] for n in names}
        specs.update({'CLIP+base': ['c224_b4','base224'], 'CLIP+b8': ['c224_b4','d224_b8'], 'CLIP+ep15': ['c224_b4','d224_ep15'], 'CLIP+448': ['c224_b4','d448_b4'],
                      'DINO4 (base,b8,ep15,448)': ['base224','d224_b8','d224_ep15','d448_b4'], 'all5': names, 'CLIP+448+b8': ['c224_b4','d448_b4','d224_b8']})
        pred = {k: {s: np.mean([L[n][s] for n in v], 0).argmax(1) for s in (0,1,2)} for k, v in specs.items()}
        rows = []
        for k in specs:
            f = [f1_score(yy, pred[k][s], average='macro') for s in (0,1,2)]
            if k == 'base224': rows.append(dict(config=k, s0=f[0], s1=f[1], s2=f[2], mean=np.mean(f), diff=np.nan, lo=np.nan, hi=np.nan)); continue
            d = [np.mean([f1_score(yy[b], pred[k][s][b], average='macro') - f1_score(yy[b], pred['base224'][s][b], average='macro') for s in (0,1,2)]) for b in boots]
            rows.append(dict(config=k, s0=f[0], s1=f[1], s2=f[2], mean=np.mean(f), diff=np.mean(f) - np.mean([f1_score(yy, pred['base224'][s], average='macro') for s in (0,1,2)]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
        open('/content/work/summary4.txt','w').write(pd.DataFrame(rows).round(4).to_string(index=False))
    except Exception:
        open('/content/work/summary4.txt','w').write(traceback.format_exc())
threading.Thread(target=job_ens, daemon=True).start()
