"""EECE 693 / DuwatBench: experiment library (fine-tuning, augmentation variants, line crops, CV runner, summaries).

Load after prep.py has produced work/manifest_frozen.csv and the arrays (paths relative to the repo root):
    exec(open('code/lib.py').read(), globals())
Run a resumable queue in a background thread (results -> cv_exp.csv, probabilities -> oof_<name>_s<seed>_f<fold>.npy;
progress in exp.log); wait() blocks until it has finished:
    jobs = [(CFGS[n], s) for s in (0, 1, 2) for n in ['base224']]
    start('train', run_queue, jobs)
    wait()
Then summarize(names, 'base224') gives pooled dev macro-F1 and the paired group-bootstrap difference vs the base config.
"""
import os, time, json, traceback, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.ops import roi_align
from sklearn.metrics import f1_score, balanced_accuracy_score
W = 'work'; dev = 'cuda'   # W: generated files, relative to the repo root
exec(open('code/jobs.py').read(), globals())   # start(): background jobs; wait(): blocks until they have finished
IMN = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
CLP = (torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1), torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1))
_gk = None
def GK():
    global _gk
    if _gk is None:
        k = torch.tensor([1, 4, 6, 4, 1], device=dev, dtype=torch.float32); k = k[:, None] * k[None, :]; _gk = (k / k.sum()).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
    return _gk
def lum(x): return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)

def light_aug(x):
    n = x.shape[0]; u = lambda: torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = x * u(); mu = x.mean((1, 2, 3), keepdim=True); x = (x - mu) * u() + mu; g = x.mean(1, keepdim=True); x = (x - g) * u() + g; x = x.clamp(0, 1)
    mk = lambda: (torch.rand(n, 1, 1, 1, device=dev) < 0.15)
    x = torch.where(mk(), x.mean(1, keepdim=True).expand_as(x), x)
    x = torch.where(mk(), F.conv2d(x, GK(), padding=2, groups=3), x)
    x = torch.where(mk(), x + 0.02 * torch.randn_like(x), x); return x.clamp(0, 1)

def rrc(x, smin=0.7, ratio=0.15):
    n, _, H, Wd = x.shape
    s = torch.empty(n, device=dev).uniform_(smin, 1.0); r = torch.exp(torch.empty(n, device=dev).uniform_(-ratio, ratio))
    w = (s * r).sqrt().clamp(max=1.0) * Wd; h = (s / r).sqrt().clamp(max=1.0) * H
    x0 = torch.rand(n, device=dev) * (Wd - w); y0 = torch.rand(n, device=dev) * (H - h)
    boxes = torch.stack([torch.arange(n, device=dev, dtype=torch.float32), x0, y0, x0 + w, y0 + h], 1)
    return roi_align(x, boxes, output_size=(H, Wd), spatial_scale=1.0, sampling_ratio=2, aligned=True)

def strong_aug(x):
    n = x.shape[0]; u = lambda a, b: torch.empty(n, 1, 1, 1, device=dev).uniform_(a, b); mk = lambda p: (torch.rand(n, 1, 1, 1, device=dev) < p)
    x = rrc(x)
    perm = torch.stack([torch.randperm(3, device=dev) for _ in range(n)])
    x = torch.where(mk(0.5), torch.gather(x, 1, perm.view(n, 3, 1, 1).expand_as(x)), x)
    x = torch.where(mk(0.3), lum(x), x)
    x = x * u(0.7, 1.3); mu = x.mean((1, 2, 3), keepdim=True); x = (x - mu) * u(0.6, 1.4) + mu; g = x.mean(1, keepdim=True); x = (x - g) * u(0.5, 1.5) + g; x = x.clamp(1e-4, 1)
    x = x ** u(0.7, 1.4)
    x = torch.where(mk(0.1), 1 - x, x)
    x = torch.where(mk(0.3), F.conv2d(x, GK(), padding=2, groups=3), x)
    x = torch.where(mk(0.4), x + u(0.01, 0.08) * torch.randn_like(x), x); return x.clamp(0, 1)

def prep(xb, cfg, train, norm):
    x = xb.float() / 255
    if x.dim() == 3: x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    x = x.contiguous()
    if train:
        a = cfg.get('aug', 'light')
        if a == 'light': x = light_aug(x)
        elif a == 'strong': x = strong_aug(x)
    if cfg.get('gray'): x = lum(x)
    return (x - norm[0].to(dev)) / norm[1].to(dev)

# Holdout images left out of holdout scoring (the frozen split itself is unchanged; they are still never trained on).
HOLDOUT_EXCLUDE = {'5_124.jpg': 'same image as dev 1_34.jpg (manual duplicate review, LEAK: holdout vs dev); alef wasla kept them in different groups'}
DATA = {}
def data():
    if DATA: return DATA
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False)
    if os.path.exists(W + '/groups_manual.csv'):   # frozen groups merged along the manual duplicate review (prep.manual_duplicates)
        gm = pd.read_csv(W + '/groups_manual.csv', keep_default_na=False).set_index('image_id').group_manual.astype(str)
        man['group'] = man.image_id.map(gm).fillna(man.group.astype(str))
    classes = sorted(man['style'].unique()); cidx = {c: i for i, c in enumerate(classes)}
    DATA.update(man=man, classes=classes, y=np.array([cidx[s] for s in man['style']]), devm=man.holdout.values == 0,
        hom=(man.holdout.values == 1) & ~man.image_id.isin(list(HOLDOUT_EXCLUDE)).values,   # holdout scoring mask: 240 images
        folds={s: pd.to_numeric(man['fold_s%d' % s], errors='coerce').fillna(-1).astype(int).values for s in range(5)}, arr={})
    if os.path.exists(W + '/lines.csv'): DATA['lines'] = pd.read_csv(W + '/lines.csv')
    return DATA
def gpu_arr(name):
    D = data()
    if name not in D['arr']:
        t = torch.from_numpy(np.load(W + '/%s.npy' % name)).to(dev)
        D['arr'][name] = t.permute(0, 3, 1, 2).contiguous() if t.dim() == 4 else t
    return D['arr'][name]
def lines_sel(Ld, cfg):
    s = (Ld.kind.values == 'line') & (Ld['rank'].values < cfg.get('K', 4))
    if cfg.get('use_union'): s = s | ((Ld.kind.values == 'union') & (Ld.n_lines.values > 1))
    return s

def build(cfg):
    from transformers import AutoModel, CLIPModel
    nb = cfg.get('nblk', 4)
    if cfg.get('model', 'dino') == 'dino':
        bb = AutoModel.from_pretrained('facebook/dinov2-base').to(dev); layers = bb.encoder.layer; extra = list(bb.layernorm.parameters())
        f = lambda x: (lambda h: torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))(bb(pixel_values=x).last_hidden_state); d = 1536; norm = IMN
    else:
        c = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev); vm = c.vision_model; layers = vm.encoder.layers
        extra = list(vm.post_layernorm.parameters()) + list(c.visual_projection.parameters()); bb = c; f = lambda x: c.visual_projection(vm(pixel_values=x).pooler_output); d = 512; norm = CLP
    for p in bb.parameters(): p.requires_grad = False
    tp = [p for l in layers[-nb:] for p in l.parameters()] + extra
    for p in tp: p.requires_grad = True
    return bb, f, nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 6)).to(dev), tp, norm

def run_one(cfg, seed, k):
    D = data(); man = D['man']; y = D['y']; devm = D['devm']; fo = D['folds'][seed]
    te_img = np.where(devm & (fo == k))[0]; tr_img = np.where(devm & (fo != k) & (fo >= 0))[0]
    X = gpu_arr(cfg['arr'])
    if cfg.get('unit', 'image') == 'image':
        img_of = np.arange(len(man)); tr = tr_img; te = te_img
    else:
        Ld = D['lines']; sel = lines_sel(Ld, cfg); img_of = Ld.image_idx.values
        tr = np.where(sel & np.isin(img_of, tr_img))[0]; te = np.where(sel & np.isin(img_of, te_img))[0]
    yl = y[img_of]; yt = torch.from_numpy(yl).to(dev)
    nl = np.bincount(img_of[tr], minlength=len(man)); cnt = np.bincount(y[tr_img], minlength=6)
    sw = 1.0 / (cnt[yl[tr]] * nl[img_of[tr]]); sw = sw / sw.sum()
    torch.manual_seed(1000 * seed + k); np.random.seed(1000 * seed + k)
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
    head.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            xin = prep(X[torch.from_numpy(te[i:i + 64]).to(dev)], cfg, False, norm)
            with torch.autocast('cuda', dtype=torch.float16): ps.append(torch.softmax(head(f(xin)).float(), 1).cpu().numpy())
    Pi = np.concatenate(ps); lp = np.log(np.clip(Pi, 1e-9, 1))
    agg = np.zeros((len(man), 6)); c = np.zeros(len(man)); np.add.at(agg, img_of[te], lp); np.add.at(c, img_of[te], 1)
    a = agg[te_img] / c[te_img, None]; a = a - a.max(1, keepdims=True); P = np.exp(a); P /= P.sum(1, keepdims=True)
    del bb, f, head, opt, tp; torch.cuda.empty_cache()
    return P, te_img, te, Pi

def run_queue(jobs, out_csv=None, logname='exp.log'):
    out_csv = out_csv or W + '/cv_exp.csv'; D = data(); y = D['y']
    def Lg(*a):
        with open(W + '/' + logname, 'a') as fh: print(*a, file=fh, flush=True)
    try:
        done = set()
        if os.path.exists(out_csv):
            d0 = pd.read_csv(out_csv); done = set(zip(d0.config, d0.seed, d0.fold))
        for cfg, seed in jobs:
            for k in range(5):
                if (cfg['name'], seed, k) in done: continue
                t0 = time.time(); P, te_img, te, Pi = run_one(cfg, seed, k); yy = y[te_img]; p = P.argmax(1)
                np.save(W + '/oof_%s_s%d_f%d.npy' % (cfg['name'], seed, k), P)
                if cfg.get('unit') == 'line': np.save(W + '/oofc_%s_s%d_f%d.npy' % (cfg['name'], seed, k), Pi)
                pd.DataFrame([dict(config=cfg['name'], seed=seed, fold=k, macroF1=f1_score(yy, p, average='macro'), balacc=balanced_accuracy_score(yy, p), acc=(p == yy).mean(), secs=round(time.time() - t0, 1))]).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
                Lg('done', cfg['name'], seed, k, round(f1_score(yy, p, average='macro'), 3), round(time.time() - t0))
        Lg('QUEUE DONE')
    except Exception: Lg(traceback.format_exc()); raise

def load_oof(name, seed):
    D = data(); N = len(D['man']); P = np.full((N, 6), np.nan)
    for k in range(5):
        te = np.where(D['devm'] & (D['folds'][seed] == k))[0]; P[te] = np.load(W + '/oof_%s_s%d_f%d.npy' % (name, seed, k))
    return P
def summarize(names, base, seeds=(0, 1, 2), nboot=1000):
    D = data(); y = D['y']; idx = np.where(D['devm'])[0]; g = D['man'].group.values[idx]
    ug, inv = np.unique(g, return_inverse=True); members = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0); boots = [np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(nboot)]
    res = {}
    for nm in names:
        av = [s for s in seeds if all(os.path.exists(W + '/oof_%s_s%d_f%d.npy' % (nm, s, k)) for k in range(5))]
        res[nm] = {s: load_oof(nm, s)[idx].argmax(1) for s in av}
    rows = []
    for nm in names:
        sd = [s for s in res[nm] if s in res[base]]
        f = [f1_score(y[idx], res[nm][s], average='macro') for s in sd]
        if nm == base or not sd: rows.append(dict(config=nm, seeds=len(res[nm]), macroF1=np.mean([f1_score(y[idx], res[nm][s], average='macro') for s in res[nm]]) if res[nm] else np.nan, diff_vs_base=np.nan, ci_lo=np.nan, ci_hi=np.nan)); continue
        d = []
        for b in boots:
            d.append(np.mean([f1_score(y[idx][b], res[nm][s][b], average='macro') - f1_score(y[idx][b], res[base][s][b], average='macro') for s in sd]))
        rows.append(dict(config=nm, seeds=len(res[nm]), macroF1=np.mean(f), diff_vs_base=np.mean(f) - np.mean([f1_score(y[idx], res[base][s], average='macro') for s in sd]), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows).round(4)

BASE = dict(name='base224', arr='img224', nblk=4, ep=8, bs=32, aug='light')
CFGS = {
    'base224': BASE,
    'strong224': dict(BASE, name='strong224', aug='strong'),
    'gray224': dict(BASE, name='gray224', gray=True),
    'lcn224': dict(BASE, name='lcn224', arr='img224_lcn'),
    'lines224_k4': dict(BASE, name='lines224_k4', unit='line', arr='lines224', K=4),
    'lines224_k4u': dict(BASE, name='lines224_k4u', unit='line', arr='lines224', K=4, use_union=True),
    # added Dec 6 (confirmation runs)
    'd224_b8':   dict(BASE, name='d224_b8', nblk=8),
    'd224_ep15': dict(BASE, name='d224_ep15', ep=15),
    'c224_b4':   dict(BASE, name='c224_b4', model='clip'),
    'd448_b4':   dict(BASE, name='d448_b4', arr='img448', bs=16),
}
