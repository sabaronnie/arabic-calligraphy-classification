"""EECE 693 / DuwatBench: experiments with HICMA rows added to TRAINING only (lib.py + hicma_prep.py must be loaded; hicma_build() run).

    exec(open('code/experiments/external_data/hicma_exp.py').read(), globals())
    run_queue([(CFGS[n], s) for s in (0, 1, 2) for n in ['base224', 'hx_site', 'hx_site_ms']])
    summarize(['base224', 'hx_site', 'hx_site_ms'], 'base224'); perclass(['base224', 'hx_site', 'hx_site_ms'])
Design: the 5 grouped folds and the DuwatBench test images are unchanged; HICMA rows are never in a test set. Sampling is class-balanced as before;
in every class that has HICMA rows, HICMA gets a share XRHO (0.5) of that class's sampling mass and DuwatBench train images the rest.
An epoch draws as many samples as there are DuwatBench training images, so training cost equals the baseline.
"""
from sklearn.metrics import recall_score
XRHO = 0.5
def _extra(cfg):
    D = data()
    if 'hx' not in D:
        u = pd.read_csv(W + '/hicma_use.csv', keep_default_na=False); cidx = {c: i for i, c in enumerate(D['classes'])}
        D['hx'] = dict(u=u, y=np.array([cidx[s] for s in u['style']]), X=torch.from_numpy(np.load(W + '/hicma224.npy')).to(dev).permute(0, 3, 1, 2).contiguous())
    return D['hx']
def _xarr(cfg):
    D = data(); key = cfg['arr'] + '+hx'
    if key not in D['arr']: D['arr'][key] = torch.cat([gpu_arr(cfg['arr']), _extra(cfg)['X']], 0)
    return D['arr'][key]
def run_one_x(cfg, seed, k):
    D = data(); man = D['man']; y = D['y']; devm = D['devm']; fo = D['folds'][seed]; N = len(man); hx = _extra(cfg)
    te_img = np.where(devm & (fo == k))[0]; tr_img = np.where(devm & (fo != k) & (fo >= 0))[0]
    sel = np.where(hx['u'][cfg['extra']].astype(bool).values)[0]; ex = N + sel; yall = np.concatenate([y, hx['y']])
    X = _xarr(cfg); yt = torch.from_numpy(yall).to(dev)
    tr = np.concatenate([tr_img, ex]); cnt = np.bincount(y[tr_img], minlength=6); cex = np.bincount(hx['y'][sel], minlength=6)
    rho = np.where(cex > 0, cfg.get('xrho', XRHO), 0.0)
    sw = np.concatenate([(1 - rho[y[tr_img]]) / cnt[y[tr_img]], rho[hx['y'][sel]] / cex[hx['y'][sel]]]); sw = sw / sw.sum()
    torch.manual_seed(1000 * seed + k); np.random.seed(1000 * seed + k)
    bb, f, head, tp, norm = build(cfg); EP = cfg.get('ep', 8); BS = cfg.get('bs', 32); ND = len(tr_img)
    opt = torch.optim.AdamW([{'params': tp, 'lr': cfg.get('lrb', 2e-5)}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    steps = EP * int(np.ceil(ND / BS)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.get('lrb', 2e-5), 1e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(); bb.eval()
    for ep in range(EP):
        head.train(); idx = np.random.choice(tr, ND, p=sw)
        for i in range(0, ND, BS):
            b = torch.from_numpy(idx[i:i + BS]).to(dev); xin = prep(X[b], cfg, True, norm)
            with torch.autocast('cuda', dtype=torch.float16): o = head(f(xin))
            loss = F.cross_entropy(o.float(), yt[b]); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched.last_epoch < steps - 1: sched.step()
    head.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(te_img), 64):
            xin = prep(X[torch.from_numpy(te_img[i:i + 64]).to(dev)], cfg, False, norm)
            with torch.autocast('cuda', dtype=torch.float16): ps.append(torch.softmax(head(f(xin)).float(), 1).cpu().numpy())
    P = np.concatenate(ps); del bb, f, head, opt, tp; torch.cuda.empty_cache()
    return P, te_img, te_img, P
_run_one_orig = run_one
def run_one(cfg, seed, k): return run_one_x(cfg, seed, k) if cfg.get('extra') else _run_one_orig(cfg, seed, k)
CFGS['hx_site'] = dict(BASE, name='hx_site', extra='sel_site')       # + website HICMA: Naskh, Diwani, Kufic
CFGS['hx_site_ms'] = dict(BASE, name='hx_site_ms', extra='sel_ms')   # + the same plus 150 + 150 random Naskh manuscript lines (Set2, Set3)

def perclass(names, seeds=(0, 1, 2)):
    D = data(); y = D['y']; idx = np.where(D['devm'])[0]; rows = []; cl = D['classes']
    for nm in names:
        for s in seeds:
            if not all(os.path.exists(W + '/oof_%s_s%d_f%d.npy' % (nm, s, k)) for k in range(5)): continue
            p = load_oof(nm, s)[idx].argmax(1)
            f1 = f1_score(y[idx], p, average=None, labels=range(6)); rc = recall_score(y[idx], p, average=None, labels=range(6))
            rows.append(dict(config=nm, seed=s, **{'F1 ' + c: f1[i] for i, c in enumerate(cl)}, **{'R ' + c: rc[i] for i, c in enumerate(cl)}))
    return pd.DataFrame(rows).groupby('config').mean().drop(columns='seed').round(3).T
