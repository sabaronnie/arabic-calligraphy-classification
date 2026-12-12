"""EECE 693 / DuwatBench: REPAINTED HICMA as extra TRAINING data (Dec 12). No binarization. Needs lib_slim.py and hicma_exp2.py already exec'd in the same namespace,
hicma_repaint.py/hicma_diag.py/hicma_prep.py in /content/work/code, work/img224.npy + meta.csv + manifest_frozen.csv, and the HICMA download.

HICMA website lines (Set1; Diwani, Naskh, Thuluth; same overlap filter as before) are turned into ink-alpha maps once (build_alpha -> work/rp_alpha.pkl).
For EVERY (seed, fold) job the chunks are cut and painted again, using only DuwatBench images of the TRAINING folds of that job:
  chunk widths = line height x aspect sampled from the training-fold crops of that style, cuts snapped to the quietest column,
  paper = ink-removed DuwatBench crop of that style, ink colour and grain level from DuwatBench (hicma_repaint.render, default parameters).
So no test-fold image (and no holdout image) is ever a paper, ink-colour, noise or aspect source. HICMA rows are never test rows. Sampling: as in hicma_exp2
(HICMA gets XRHO of the sampling mass of every class that has HICMA rows; an epoch draws as many samples as there are DuwatBench training images).
"""
import pickle, gc
from PIL import Image
RPN = {}; exec(open('/content/work/code/hicma_repaint.py').read(), RPN)
_PS = {}; exec(open('/content/work/code/prep_slim.py').read(), _PS)
ALP = '/content/work/rp_alpha.pkl'
RPC = {}
RPSTY = ('Diwani', 'Naskh', 'Thuluth')

def build_alpha(maxh=256):
    """ink alpha of every usable HICMA Set1 line (Diwani/Naskh/Thuluth), cut to its ink rows, stored uint8 at height <= maxh"""
    RPN['hicma_download'](); m = RPN['hicma_table'](); m = RPN['hicma_overlap'](m); m['style'] = m.style_raw.map(RPN['STY'])
    u = m[(~m.dw_drop) & m['style'].isin(RPSTY) & (m.source == 'Set1') & ~m.sha.duplicated()].sort_values(['style', 'page', 'path']).reset_index(drop=True)
    print(u.groupby('style').size().to_dict(), flush=True); out = []
    for i, r in u.iterrows():
        im = Image.open(r.path).convert('RGB'); al = RPN['ink_alpha'](im); y0, y1 = RPN['tight_rows'](al); al = al[y0:y1]; h, w = al.shape
        if h > maxh: al = RPN['rs'](al, (max(8, round(w * maxh / h)), maxh))
        out.append(dict(style=r['style'], page=r['page'], al=(np.clip(al, 0, 1) * 255).round().astype(np.uint8)))
        if i % 100 == 0: print('alpha', i, len(u), flush=True)
    pickle.dump(out, open(ALP, 'wb')); print('ALPHA DONE', len(out), flush=True)

def _dw():
    """per DuwatBench image of the HICMA styles: paper field + ink colour, crop aspect, noise level (computed once, from the 224 union crops)"""
    if 'bank' in RPC: return RPC
    D = data(); man = D['man']; A = np.load(W + '/img224.npy', mmap_mode='r'); meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    bank, asp, noise = {}, np.zeros(len(man)), np.zeros(len(man))
    for i in range(len(man)):
        if man['style'][i] not in RPSTY: continue
        mt = meta.loc[man.image_id[i]]; bx = np.array(json.loads(mt.boxes), float).reshape(-1, 4); u = _PS['union_crop'](bx, float(mt.W), float(mt.H))
        cw, ch = u[2] - u[0], u[3] - u[1]; s = 224.0 / max(cw, ch); nw, nh = max(1, round(cw * s)), max(1, round(ch * s)); x0, y0 = (224 - nw) // 2, (224 - nh) // 2
        a = np.asarray(A[i]); bank[i] = RPN['bg_field'](Image.fromarray(a[y0:y0 + nh, x0:x0 + nw])); asp[i] = cw / ch
        noise[i] = RPN['stats'](a, (x0, y0, x0 + nw, y0 + nh))['noise']
    RPC.update(bank=bank, asp=asp, noise=noise); return RPC

def build_rp(seed, k, styles=RPSTY, p=None):
    D = data(); R = _dw(); man = D['man']; fo = D['folds'][seed]; tr_img = np.where(D['devm'] & (fo != k) & (fo >= 0))[0]
    if 'alpha' not in RPC: RPC['alpha'] = pickle.load(open(ALP, 'rb'))
    p = dict(RPN['P'], **(p or {})); rng = np.random.default_rng(1000 * seed + k + 7); cidx = {c: i for i, c in enumerate(D['classes'])}; X, ys = [], []
    for st in styles:
        ti = [i for i in tr_img if man['style'][i] == st]; pool = R['asp'][ti]; bank = [R['bank'][i] for i in ti]; npool = R['noise'][ti]
        for ln in RPC['alpha']:
            if ln['style'] != st: continue
            al = ln['al'].astype(np.float32) / 255
            for x0, x1 in RPN['chunk_cuts'](al, pool, rng, p['snap']):
                if al[:, x0:x1].mean() < 0.02: continue
                X.append(RPN['lbx'](RPN['render'](al[:, x0:x1], None, bank, npool, rng, p))[0]); ys.append(cidx[st])
    return np.stack(X), np.array(ys)

def run_one_rp(cfg, seed, k):
    D = data(); man = D['man']; y = D['y']; devm = D['devm']; fo = D['folds'][seed]; N = len(man)
    te_img = np.where(devm & (fo == k))[0]; tr_img = np.where(devm & (fo != k) & (fo >= 0))[0]
    t0 = time.time(); HX, hy = build_rp(seed, k, cfg['rp']); print('rendered', HX.shape, np.bincount(hy, minlength=6).tolist(), round(time.time() - t0), 's', flush=True)
    if seed == 0 and k == 0 and not os.path.exists(W + '/rp_sample_%s.png' % cfg['name']):
        ii = np.random.default_rng(3).choice(len(HX), 24, replace=False); Image.fromarray(np.concatenate([np.concatenate(list(HX[ii[r * 6:(r + 1) * 6]]), 1) for r in range(4)], 0)).resize((1008, 672)).save(W + '/rp_sample_%s.png' % cfg['name'])
    X = torch.cat([gpu_arr(cfg['arr']), torch.from_numpy(HX).to(dev).permute(0, 3, 1, 2).contiguous()], 0); ex = N + np.arange(len(HX)); yall = np.concatenate([y, hy]); yt = torch.from_numpy(yall).to(dev)
    tr = np.concatenate([tr_img, ex]); cnt = np.bincount(y[tr_img], minlength=6); cex = np.bincount(hy, minlength=6); rho = np.where(cex > 0, cfg.get('xrho', XRHO), 0.0)
    sw = np.concatenate([(1 - rho[y[tr_img]]) / cnt[y[tr_img]], rho[hy] / cex[hy]]); sw = sw / sw.sum()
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
    P = np.concatenate(ps); del bb, f, head, opt, tp, X, yt; gc.collect(); torch.cuda.empty_cache()
    return P, te_img, te_img, P

_run_one_prev = run_one
def run_one(cfg, seed, k): return run_one_rp(cfg, seed, k) if cfg.get('rp') else _run_one_prev(cfg, seed, k)
CFGS['hx_rp'] = dict(BASE, name='hx_rp', rp=('Diwani', 'Naskh', 'Thuluth'))      # repainted HICMA lines: Diwani, Naskh, Thuluth
CFGS['hx_rp_dn'] = dict(BASE, name='hx_rp_dn', rp=('Diwani', 'Naskh'))            # repainted HICMA lines: Diwani and Naskh only
