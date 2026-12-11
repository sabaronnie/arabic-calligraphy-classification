"""EECE 693 / DuwatBench: final training of the ensemble members on all dev images, holdout scoring of the two
candidate ensembles, saved weights and confusion matrices.

Data: the arrays built by prep.py (crop fixes applied) and the frozen split; holdout scored on lib.data()['hom']
(240 images: 5_124.jpg is left out, it is the same image as dev 1_34.jpg per the manual duplicate review).
The training recipe is lib.run_one's (same configs, augmentation, schedule, balanced sampling) on all 1,011 dev
images, seed 1000*seed + 5 (5 = "all folds"). THIS IS A SECOND LOOK AT THE HOLDOUT (the first was Dec 5).

    exec(open('code/lib.py').read(), globals()); exec(open('code/final.py').read(), globals())
    start('final', job_final)     # ~25 min on a T4; resumable (finished members are skipped)
    wait(); show_final()

Outputs, in work/final/:
  weights/<member>_s<seed>.pt   trainable weights only (last N blocks + final norm [+ CLIP projection] + head),
                                fp16 by default, plus the config; load_member() rebuilds the full model from the
                                public pretrained backbone (facebook/dinov2-base, openai/clip-vit-base-patch16)
  probs/<member>_s<seed>.npy    softmax on the 241 holdout images (order: holdout_ids.csv)
  holdout_metrics.csv           per member / ensemble, per seed and all-seed: macro-F1, balanced acc, acc
  holdout_summary.json          headline numbers, bootstrap CIs, paired 3- vs 2-member difference
  confusion/*.csv, *.png        holdout confusion matrices (ensembles and members), dev out-of-fold for the ensembles
  MODEL_CARD.md                 what is in the folder and how to load it
work/final_ensembles.zip        everything above, one file to download or copy to Drive
"""
import os, json, time, shutil, numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix
FINAL = W + '/final'
ENSEMBLES = {'CLIP224+DINO448+DINO224b8': ['c224_b4', 'd448_b4', 'd224_b8'],
             'CLIP224+DINO448': ['c224_b4', 'd448_b4']}
SEEDS = (0, 1, 2)
SAVE_DTYPE = torch.float16          # torch.float32 doubles the size (~1.4 GB for all 9 checkpoints instead of ~0.7 GB)
for _d in ('weights', 'probs', 'confusion'): os.makedirs(FINAL + '/' + _d, exist_ok=True)

def _LF(*a):
    with open(W + '/final.log', 'a') as fh: print(time.strftime('%H:%M:%S'), *a, file=fh, flush=True)

def _split():
    D = data(); man = D['man']
    tr = np.where(D['devm'])[0]; te = np.where(man.holdout.values == 1)[0]; hom = D['hom'][te]
    assert len(tr) == 1011 and len(te) == 241 and hom.sum() == 240, (len(tr), len(te), hom.sum())
    fg = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False).set_index('image_id').group.astype(str).reindex(man.image_id).values
    leak = set(fg[tr]) & set(fg[te])          # the frozen split: groups never cross dev/holdout
    assert not leak, 'frozen split broken: dev and holdout share groups %s' % sorted(leak)[:10]
    return D, tr, te, hom

def manual_group_overlap():
    """Scored holdout images whose group, merged along the manual duplicate review (groups_manual.csv), also holds a dev image."""
    D, tr, te, hom = _split(); g = D['man'].group.values.astype(str); devg = set(g[tr])
    return sorted(D['man'].image_id.values[te][hom & np.isin(g[te], list(devg))])

def _trainable_state(bb):
    return {n: p.detach().to('cpu', SAVE_DTYPE).clone() for n, p in bb.named_parameters() if p.requires_grad}

def _predict(f, head, X, idx, cfg, norm, bs=64):
    head.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            xin = prep(X[torch.from_numpy(idx[i:i + bs]).to(dev)], cfg, False, norm)
            with torch.autocast('cuda', dtype=torch.float16): ps.append(torch.softmax(head(f(xin)).float(), 1).cpu().numpy())
    return np.concatenate(ps)

def fit_full(cfg, seed):
    """lib.run_one's recipe, unit='image', trained on all dev images. Returns holdout softmax (241 x 6) and the checkpoint dict."""
    D, tr, te, hom = _split(); y = D['y']; X = gpu_arr(cfg['arr']); yt = torch.from_numpy(y).to(dev)
    cnt = np.bincount(y[tr], minlength=6); sw = 1.0 / cnt[y[tr]]; sw = sw / sw.sum()
    torch.manual_seed(1000 * seed + 5); np.random.seed(1000 * seed + 5)
    bb, f, head, tp, norm = build(cfg); EP = cfg.get('ep', 8); BS = cfg.get('bs', 32)
    opt = torch.optim.AdamW([{'params': tp, 'lr': cfg.get('lrb', 2e-5)}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    steps = EP * int(np.ceil(len(tr) / BS)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.get('lrb', 2e-5), 1e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(); bb.eval()
    for ep in range(EP):
        head.train(); idx = np.random.choice(tr, len(tr), p=sw)
        for i in range(0, len(idx), BS):
            b = torch.from_numpy(idx[i:i + BS]).to(dev); xin = prep(X[b], cfg, True, norm)
            with torch.autocast('cuda', dtype=torch.float16): o = head(f(xin))
            loss = F.cross_entropy(o.float(), yt[b]); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched.last_epoch < steps - 1: sched.step()
    P = _predict(f, head, X, te, cfg, norm)
    ck = dict(cfg=cfg, seed=seed, classes=D['classes'], trainable=_trainable_state(bb),
              head={k: v.detach().cpu() for k, v in head.state_dict().items()}, dtype=str(SAVE_DTYPE),
              backbone='facebook/dinov2-base' if cfg.get('model', 'dino') == 'dino' else 'openai/clip-vit-base-patch16',
              input=dict(res=448 if '448' in cfg['arr'] else 224, crop='union of text boxes + 8% margin (crop fixes applied), longest side resized (bicubic), letterboxed',
                         pad_rgb=[124, 116, 104], normalise='ImageNet mean/std' if cfg.get('model', 'dino') == 'dino' else 'CLIP mean/std'),
              trained_on='all 1,011 DuwatBench dev images (frozen split sha b318ae3d...), seed %d' % (1000 * seed + 5))
    del bb, f, head, opt, tp; torch.cuda.empty_cache()
    return P, ck

def load_member(path):
    """Rebuild a saved member: pretrained backbone + saved trainable weights + head. Returns (f, head, cfg, norm, classes)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    bb, f, head, tp, norm = build(ck['cfg'])
    res = bb.load_state_dict({k: v.float() for k, v in ck['trainable'].items()}, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    head.load_state_dict(ck['head']); bb.eval(); head.eval()
    return f, head, ck['cfg'], norm, ck['classes']

def predict_ensemble(paths, arrays):
    """Ensemble prediction from saved checkpoints: mean of log-probabilities over all checkpoints.
    arrays: {'img224': uint8 N x 224 x 224 x 3, 'img448': ...} built with prep.stage_arrays' preprocessing."""
    lp = []
    for p in paths:
        f, head, cfg, norm, classes = load_member(p)
        X = torch.from_numpy(arrays[cfg['arr']]).to(dev).permute(0, 3, 1, 2).contiguous()
        lp.append(np.log(np.clip(_predict(f, head, X, np.arange(len(X)), cfg, norm), 1e-9, 1)))
        del f, head; torch.cuda.empty_cache()
    return np.mean(lp, 0), classes

def job_final():
    D, tr, te, hom = _split(); man = D['man']
    man.iloc[te][['image_id', 'style', 'group', 'holdout']].assign(scored=hom).to_csv(FINAL + '/holdout_ids.csv', index=False)
    members = sorted({m for v in ENSEMBLES.values() for m in v})
    for seed in SEEDS:
        for m in members:
            wp, pp = FINAL + '/weights/%s_s%d.pt' % (m, seed), FINAL + '/probs/%s_s%d.npy' % (m, seed)
            if os.path.exists(wp) and os.path.exists(pp): _LF('skip (done)', m, seed); continue
            t0 = time.time(); P, ck = fit_full(CFGS[m], seed)
            torch.save(ck, wp); np.save(pp, P)
            f1 = f1_score(D['y'][te][hom], P[hom].argmax(1), average='macro')
            _LF('done %s seed %d | holdout macro-F1 %.3f | %.0f s | %.0f MB' % (m, seed, f1, time.time() - t0, os.path.getsize(wp) / 2 ** 20))
            if seed == SEEDS[0]:   # check that the saved file reproduces the predictions
                fr, hr, cfg, norm, _ = load_member(wp); P2 = _predict(fr, hr, gpu_arr(cfg['arr']), te, cfg, norm); del fr, hr; torch.cuda.empty_cache()
                agree = (P2.argmax(1) == P.argmax(1)).mean()
                _LF('  reload check %s: argmax agreement %.3f, max |dp| %.4f' % (m, agree, np.abs(P2 - P).max()))
                assert agree >= 0.99, 'reloaded %s disagrees with the trained model' % m
    score_final(); _LF('FINAL DONE')

def _metrics(y, p):
    return dict(macroF1=f1_score(y, p, average='macro'), balacc=balanced_accuracy_score(y, p), acc=accuracy_score(y, p))

def _cm_save(name, y, p, classes, title):
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    pd.DataFrame(cm, index=['true ' + c for c in classes], columns=['pred ' + c for c in classes]).to_csv(FINAL + '/confusion/%s.csv' % name)
    from matplotlib.figure import Figure     # no pyplot: safe in a background thread
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig = Figure(figsize=(6.2, 5.4)); ax = fig.subplots(); ax.imshow(rn, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]: ax.text(j, i, '%d\n%.0f%%' % (cm[i, j], 100 * rn[i, j]), ha='center', va='center', fontsize=8, color='white' if rn[i, j] > .6 else 'black')
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=35, ha='right'); ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title, fontsize=10); fig.tight_layout()
    fig.savefig(FINAL + '/confusion/%s.png' % name, dpi=150)
    return cm

def _boot(y, preds, groups, nboot=1000, seed=0):
    """Group bootstrap over holdout groups: CI of macro-F1 for each prediction vector, and of the difference preds[0]-preds[1]."""
    ug, inv = np.unique(groups, return_inverse=True); mem = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed); out = []
    for _ in range(nboot):
        b = np.concatenate([mem[j] for j in rng.integers(0, len(ug), len(ug))])
        out.append([f1_score(y[b], p[b], average='macro') for p in preds])
    out = np.array(out); ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return [ci(out[:, i]) for i in range(len(preds))], (ci(out[:, 0] - out[:, 1]) if len(preds) > 1 else None)

def score_final():
    D, tr, te, hom = _split(); classes = D['classes']; yh = D['y'][te][hom]; gh = D['man'].group.values[te][hom]
    members = sorted({m for v in ENSEMBLES.values() for m in v})
    LP = {(m, s): np.log(np.clip(np.load(FINAL + '/probs/%s_s%d.npy' % (m, s)), 1e-9, 1))[hom] for m in members for s in SEEDS}
    rows, allseed = [], {}
    for name, mem in [(m, [m]) for m in members] + list(ENSEMBLES.items()):
        kind = 'ensemble' if name in ENSEMBLES else 'member'
        per = [_metrics(yh, np.mean([LP[(m, s)] for m in mem], 0).argmax(1)) for s in SEEDS]
        for s, r in zip(SEEDS, per): rows.append(dict(model=name, kind=kind, seeds=str(s), **r))
        rows.append(dict(model=name, kind=kind, seeds='mean of %d' % len(SEEDS), **{k: np.mean([r[k] for r in per]) for k in per[0]}))
        pa = np.mean([LP[(m, s)] for m in mem for s in SEEDS], 0).argmax(1); allseed[name] = pa   # the saved model: all checkpoints averaged
        rows.append(dict(model=name, kind=kind, seeds='all %d averaged' % len(SEEDS), **_metrics(yh, pa)))
        _cm_save('holdout_' + name.replace('+', '_'), yh, pa, classes,
                 '%s %s, holdout (n=%d, second look)\nall %d seeds averaged; macro-F1 %.3f' % (kind, name, len(yh), len(SEEDS), f1_score(yh, pa, average='macro')))
    met = pd.DataFrame(rows); met.to_csv(FINAL + '/holdout_metrics.csv', index=False)
    e3, e2 = list(ENSEMBLES)
    (ci3, ci2), cid = _boot(yh, [allseed[e3], allseed[e2]], gh)
    per_class = {e: dict(zip(classes, f1_score(yh, allseed[e], average=None, labels=range(len(classes))).round(3).tolist())) for e in ENSEMBLES}
    # dev out-of-fold confusion matrices for the two ensembles (from CV out-of-fold files work/oof_<config>_s<seed>_f<fold>.npy, if present)
    dev_oof = {}
    idx = np.where(D['devm'])[0]
    for e, mem in ENSEMBLES.items():
        if all(os.path.exists(W + '/oof_%s_s%d_f%d.npy' % (m, s, k)) for m in mem for s in SEEDS for k in range(5)):
            pd_ = np.mean([np.log(np.clip(load_oof(m, s)[idx], 1e-9, 1)) for m in mem for s in SEEDS], 0).argmax(1)
            _cm_save('dev_oof_' + e.replace('+', '_'), D['y'][idx], pd_, classes, '%s, dev out-of-fold (n=%d)\n3 seeds averaged; macro-F1 %.3f' % (e, len(idx), f1_score(D['y'][idx], pd_, average='macro')))
            dev_oof[e] = float(f1_score(D['y'][idx], pd_, average='macro'))
    m = met.set_index(['model', 'seeds'])
    summ = dict(note='SECOND LOOK at the holdout (first: Dec 5). Scored on 240 of 241 holdout images (5_124.jpg excluded: same image as dev 1_34.jpg). '
                     'Members trained on all 1,011 dev images, crop fixes applied, 3 seeds; ensemble = mean of log-probabilities.',
                n_holdout_scored=int(len(yh)), classes=classes,
                holdout_images_sharing_manual_group_with_dev=manual_group_overlap(),
                ensembles={e: dict(members=ENSEMBLES[e],
                                   macroF1_mean_of_seeds=float(m.loc[(e, 'mean of %d' % len(SEEDS)), 'macroF1']),
                                   macroF1_all_seeds_averaged=float(m.loc[(e, 'all %d averaged' % len(SEEDS)), 'macroF1']),
                                   macroF1_all_seeds_ci95=ci, acc_all_seeds_averaged=float(m.loc[(e, 'all %d averaged' % len(SEEDS)), 'acc']),
                                   per_class_F1=per_class[e], dev_oof_macroF1_3seeds=dev_oof.get(e),
                                   weights=['weights/%s_s%d.pt' % (mm, s) for mm in ENSEMBLES[e] for s in SEEDS])
                           for e, ci in [(e3, ci3), (e2, ci2)]},
                diff_3member_minus_2member=dict(macroF1=float(f1_score(yh, allseed[e3], average='macro') - f1_score(yh, allseed[e2], average='macro')), ci95=cid,
                                                rule='better only if the CI is above zero; otherwise the simpler (2-member) ensemble wins'))
    json.dump(summ, open(FINAL + '/holdout_summary.json', 'w'), indent=1)
    open(FINAL + '/MODEL_CARD.md', 'w').write(MODEL_CARD)
    if os.path.exists(W + '/final_ensembles.zip'): os.remove(W + '/final_ensembles.zip')
    shutil.make_archive(W + '/final_ensembles', 'zip', FINAL)
    _LF('scored; zip %.0f MB' % (os.path.getsize(W + '/final_ensembles.zip') / 2 ** 20))
    return summ

def show_final():
    from IPython.display import display, Image as IPImage
    s = json.load(open(FINAL + '/holdout_summary.json')); print(s['note'])
    ov = s['holdout_images_sharing_manual_group_with_dev']
    print('scored holdout images in a manual-review group that also holds a dev image: %d %s\n' % (len(ov), ov[:10]))
    met = pd.read_csv(FINAL + '/holdout_metrics.csv')
    display(met[~met.seeds.str.fullmatch(r'\d')].round(3))
    for e, v in s['ensembles'].items():
        print('%-28s all-seed macro-F1 %.3f (95%% CI %.3f-%.3f) | mean of seeds %.3f | dev OOF %s | per class %s' % (e, v['macroF1_all_seeds_averaged'], *v['macroF1_all_seeds_ci95'],
              v['macroF1_mean_of_seeds'], 'n/a' if v['dev_oof_macroF1_3seeds'] is None else '%.3f' % v['dev_oof_macroF1_3seeds'], v['per_class_F1']))
    d = s['diff_3member_minus_2member']; print('3-member minus 2-member: %+.3f (95%% CI %+.3f, %+.3f) -> %s' % (d['macroF1'], *d['ci95'], 'better' if d['ci95'][0] > 0 else 'tie or worse: keep the 2-member ensemble'))
    for e in ENSEMBLES:
        for pre in ('holdout_', 'dev_oof_'):
            p = FINAL + '/confusion/%s%s.png' % (pre, e.replace('+', '_'))
            if os.path.exists(p): display(IPImage(p, width=430))

MODEL_CARD = """# DuwatBench style classifier: final ensembles (EECE 693)

Classes (index order): Diwani, Kufic, Naskh, Nasta'liq, Ruq'ah, Thuluth.

Members, trained on all 1,011 dev images of the frozen split with the crop fixes applied, seeds 0-2:
- c224_b4: CLIP ViT-B/16 (openai/clip-vit-base-patch16), 224 px, last 4 blocks + post-norm + projection fine-tuned
- d448_b4: DINOv2-base (facebook/dinov2-base), 448 px, last 4 blocks + final norm fine-tuned
- d224_b8: DINOv2-base, 224 px, last 8 blocks + final norm fine-tuned

Ensembles (mean of log-probabilities over every checkpoint listed):
- CLIP224+DINO448+DINO224b8: c224_b4, d448_b4, d224_b8 x seeds 0-2 (9 files)
- CLIP224+DINO448: c224_b4, d448_b4 x seeds 0-2 (6 files)

Each weights/<member>_s<seed>.pt holds only the fine-tuned parameters (fp16) and the linear head, plus the config
and preprocessing. Load with code/final.py (repo) after exec'ing code/lib.py:
    f, head, cfg, norm, classes = load_member('weights/d448_b4_s0.pt')
    logp, classes = predict_ensemble([...paths...], {'img224': X224, 'img448': X448})
Input: crop to the union of the text boxes + 8% margin, resize the longest side to 224 or 448 px (bicubic),
letterbox on RGB (124, 116, 104), uint8 N x H x W x 3 (prep.stage_arrays does exactly this).

Holdout: second look (first on Dec 5); 240 of 241 images scored (5_124.jpg excluded, duplicate of dev 1_34.jpg).
Results: holdout_summary.json, holdout_metrics.csv, confusion/ (counts in .csv, row-normalised plots in .png).
"""
