# Colab 12: repainted-HICMA training, no-padding (cut crop) training, confusion-matrix figure (full code, Dec 12)

Run in Colab (T4) from /content with work/code/{lib_slim.py, prep_slim.py, hicma_exp2.py, hicma_repaint.py, hicma_diag.py, hicma_prep.py} from the repo (branch ronniebranch, folder code), the frozen manifest rebuilt with prep_slim.job_slim() (sha b318ae3d... MATCH) and work/img224.npy. Queue runners are run as `python work/code/runq3.py hx_rp,hx_rp_dn 0,1,2` and `python work/code/runq4.py build` then `python work/code/runq4.py cut224 0,1,2`. Results: hicma_repaint_training_results.md, cutcrop_results.md, cutcrop_averaging_results.md.

NOT SAVED (lost when the Colab runtime was recycled on Dec 12 around 21:50, written only on the VM): prep_all.py, rp_report.py, rp_adjust.py (logit adjustment / per-class bias), rp_letterbox.py (Naskh letterbox geometry), cut_report.py, avg_report.py, avg_control.py, naskh_thuluth.py (the mislabel listing). Their numbers are recorded in the results docs; the code is not. The OOF predictions they read are also gone.

## hicma_rp.py (repainted HICMA as extra training data; configs hx_rp, hx_rp_dn)
```python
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
```

## runq3.py
```python
import os, sys
os.chdir('/content')
exec(open('/content/work/code/lib_slim.py').read(), globals())
exec(open('/content/work/code/hicma_exp2.py').read(), globals())
exec(open('/content/work/code/hicma_rp.py').read(), globals())
names = sys.argv[1].split(','); seeds = [int(s) for s in sys.argv[2].split(',')]
run_queue([(CFGS[n], s) for s in seeds for n in names])
```

## cutcrop.py (no-padding windows; config cut224)
```python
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
```

## runq4.py
```python
import os, sys
os.chdir('/content')
exec(open('/content/work/code/lib_slim.py').read(), globals())
exec(open('/content/work/code/cutcrop.py').read(), globals())
if sys.argv[1] == 'build': build_strips()
else:
    names = sys.argv[1].split(','); seeds = [int(x) for x in sys.argv[2].split(',')]
    run_queue([(CFGS[n], sd) for sd in seeds for n in names])
```

## cm.py (confusion matrices figure for baseline / hx_rp / hx_rp_dn)
```python
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
cl=["Diwani","Kufic","Naskh","Nasta'liq","Ruq'ah","Thuluth"]
R={"Baseline (no HICMA)":[[508,1,0,2,4,76],[0,175,2,0,1,11],[6,3,171,8,6,58],[14,0,5,109,0,13],[4,0,8,3,142,23],[88,2,24,3,4,1559]],
"+ repainted HICMA (Diwani, Naskh, Thuluth)":[[512,0,0,5,3,71],[1,173,6,0,0,9],[10,3,181,3,3,52],[16,0,9,106,1,9],[9,0,15,6,137,13],[95,3,49,5,9,1519]],
"+ repainted HICMA (Diwani, Naskh only)":[[510,0,0,5,7,69],[2,173,4,0,1,9],[9,3,179,4,4,53],[11,0,7,108,1,14],[3,0,13,6,137,21],[75,1,40,2,5,1557]]}
f1={"Baseline (no HICMA)":0.8499,"+ repainted HICMA (Diwani, Naskh, Thuluth)":0.8340,"+ repainted HICMA (Diwani, Naskh only)":0.8438}
fig,ax=plt.subplots(1,3,figsize=(21,8.2))
for a,(n,m) in zip(ax,R.items()):
    m=np.array(m); r=m/m.sum(1,keepdims=True)
    a.imshow(r,cmap='Blues',vmin=0,vmax=1)
    for i in range(6):
        for j in range(6):
            a.text(j,i,f"{r[i,j]*100:.0f}%\n({m[i,j]})",ha='center',va='center',fontsize=9,color='white' if r[i,j]>0.55 else 'black')
    a.set_xticks(range(6)); a.set_xticklabels(cl,rotation=35,ha='right'); a.set_yticks(range(6)); a.set_yticklabels(cl)
    a.set_xlabel('Predicted'); a.set_ylabel('True'); a.set_title(f"{n}\nmacro-F1 {f1[n]:.4f}",fontsize=11)
fig.suptitle("Out-of-fold confusion matrices on the 1,011 dev images (3 seeds pooled; rows add to 100%, counts in brackets)",fontsize=13,y=0.985)
plt.tight_layout(rect=(0,0,1,0.94)); plt.savefig('/mnt/user-data/outputs/confusion_hicma_repaint.png',dpi=110,bbox_inches='tight')
```
