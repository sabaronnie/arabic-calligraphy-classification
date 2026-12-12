"""EECE 693 / DuwatBench: no-padding input ("cut crop", Dec 12). Needs lib_slim.py in the same namespace and work/cut_strips.pkl (build_strips).
Baseline input: the union crop is shrunk to long side 224 and padded to a square (letterbox; Naskh ~47% padding).
Cut crop: the union crop is resized so its SHORT side is 224 (aspect kept, long side capped at 6 x 224), and the model sees 224 x 224 WINDOWS cut from it along the long axis.
  training: every draw takes one window at a random offset (class-balanced image sampling and everything else as base224)
  testing : non-overlapping windows spread evenly over the strip (ceil(long/224), at least 1); image probability = softmax of the mean log-probability over its windows
No padding anywhere; stroke detail is about 2x finer than in the letterbox for a 2:1 crop.
"""
import pickle
CUT = '/content/work/cut_strips.pkl'
def build_strips(res=224, maxwin=6):
    exec(open('/content/work/code/prep_slim.py').read(), globals())
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False); meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    t = pq.read_table(W + '/duwat.parquet').to_pandas(); pos = {v: i for i, v in enumerate(t['image_id'])}; S = []
    for i, r in man.iterrows():
        iid = r['image_id']; im = Image.open(io.BytesIO(t.iloc[pos[iid]]['image']['bytes'])).convert('RGB'); Wd, H = im.size
        bx = np.array(json.loads(meta.loc[iid, 'boxes']), float).reshape(-1, 4); c = cut(im, union_crop(bx, Wd, H)); w, h = c.size
        s = res / min(w, h); nw, nh = max(res, round(w * s)), max(res, round(h * s))
        if max(nw, nh) > maxwin * res:
            f = maxwin * res / max(nw, nh); nw, nh = max(res, round(nw * f)), max(res, round(nh * f))
            if min(nw, nh) < res: nw, nh = (max(nw, res), res) if nw >= nh else (res, max(nh, res))
        S.append(np.asarray(c.resize((nw, nh), Image.BICUBIC)))
        if i % 200 == 0: print('strips', i, flush=True)
    pickle.dump(S, open(CUT, 'wb')); print('STRIPS DONE', len(S), 'windows at test: mean', np.mean([max(1, int(np.ceil(max(a.shape[:2]) / res))) for a in S]), flush=True)

_CS = {}
def _strips():
    if 'S' not in _CS: _CS['S'] = pickle.load(open(CUT, 'rb'))
    return _CS['S']
def _win(a, off, res=224): return a[:, off:off + res] if a.shape[1] >= a.shape[0] else a[off:off + res]
def _test_wins(a, res=224):
    L = max(a.shape[:2]); n = max(1, int(np.ceil(L / res))); offs = np.unique(np.linspace(0, L - res, n).round().astype(int)) if L > res else [0]
    return [_win(a, int(o)) for o in offs]

def run_one_cut(cfg, seed, k):
    D = data(); man = D['man']; y = D['y']; devm = D['devm']; fo = D['folds'][seed]; S = _strips()
    te_img = np.where(devm & (fo == k))[0]; tr_img = np.where(devm & (fo != k) & (fo >= 0))[0]
    cnt = np.bincount(y[tr_img], minlength=6); sw = 1.0 / cnt[y[tr_img]]; sw = sw / sw.sum()
    torch.manual_seed(1000 * seed + k); np.random.seed(1000 * seed + k)
    bb, f, head, tp, norm = build(cfg); EP = cfg.get('ep', 8); BS = cfg.get('bs', 32); ND = len(tr_img)
    opt = torch.optim.AdamW([{'params': tp, 'lr': cfg.get('lrb', 2e-5)}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    steps = EP * int(np.ceil(ND / BS)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.get('lrb', 2e-5), 1e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(); bb.eval()
    for ep in range(EP):
        head.train(); idx = np.random.choice(tr_img, ND, p=sw)
        for i in range(0, ND, BS):
            b = idx[i:i + BS]; xs = []
            for j in b:
                a = S[j]; L = max(a.shape[:2]); off = int(np.random.randint(0, L - 224 + 1)) if L > 224 else 0; xs.append(_win(a, off))
            xb = torch.from_numpy(np.stack(xs)).to(dev).permute(0, 3, 1, 2).contiguous(); yb = torch.from_numpy(y[b]).to(dev); xin = prep(xb, cfg, True, norm)
            with torch.autocast('cuda', dtype=torch.float16): o = head(f(xin))
            loss = F.cross_entropy(o.float(), yb); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched.last_epoch < steps - 1: sched.step()
    head.eval(); W_, own = [], []
    for n, j in enumerate(te_img):
        ws = _test_wins(S[j]); W_ += ws; own += [n] * len(ws)
    own = np.array(own); lp = []
    with torch.no_grad():
        for i in range(0, len(W_), 64):
            xb = torch.from_numpy(np.stack(W_[i:i + 64])).to(dev).permute(0, 3, 1, 2).contiguous(); xin = prep(xb, cfg, False, norm)
            with torch.autocast('cuda', dtype=torch.float16): lp.append(torch.log_softmax(head(f(xin)).float(), 1).cpu().numpy())
    lp = np.concatenate(lp); agg = np.zeros((len(te_img), 6)); np.add.at(agg, own, lp); agg /= np.bincount(own, minlength=len(te_img))[:, None]
    agg = agg - agg.max(1, keepdims=True); P = np.exp(agg); P /= P.sum(1, keepdims=True)
    del bb, f, head, opt, tp; torch.cuda.empty_cache()
    return P, te_img, te_img, P

_run_one_prev2 = run_one
def run_one(cfg, seed, k): return run_one_cut(cfg, seed, k) if cfg.get('cut') else _run_one_prev2(cfg, seed, k)
CFGS['cut224'] = dict(BASE, name='cut224', cut=True)
