"""EECE 693 / DuwatBench: do image-derived stroke-geometry features add anything to the DINOv2 baseline? (Option 1)

Needs: work/geom<res>.npy + work/geom_names.json (from geom_feats.py: geom_build(res)), work/manifest_frozen.csv, and for the fusion part
the baseline out-of-fold files work/oof_<base>_s{0,1,2}_f{0..4}.npy (base224 from run_queue, ens224 = geometric mean of base224 and c224_b4, built in the notebook).
Does not need torch or a GPU. Standalone: it only reads the frozen manifest, so lib.py does not have to be loaded.

    exec(open('code/experiments/geometry/geom_exp.py').read(), globals())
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
