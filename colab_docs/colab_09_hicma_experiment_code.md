# colab_09: HICMA as extra training data (Dec 10): code and how it was run

Runs in Colab (T4). Needs prep.py + lib.py from the project folder (EECE693_Project/code); in the session run on Dec 10 slimmed copies of them were loaded (image-level pipeline only, same split, same img224 array from the original union crops; the crop fixes were not applied, as recommended in model-and-crop-fix-results.md). The manual-duplicate groups (groups_manual.csv) were not loaded, so the bootstrap used the frozen groups.

Order: (1) prep job_all -> work/duwat.parquet, manifest_frozen.csv (sha b318ae3d... MATCH), img224.npy; (2) hicma_build() below; (3) run_queue over base224, hx_site, hx_site_ms for seeds 0-2; (4) summarize + perclass.

```python
# --- code/hicma_prep.py ---
"""EECE 693 / DuwatBench: HICMA as extra TRAINING data (never as evaluation data).

Needs prep.py already executed in the same namespace (norm_line, dhash, lb, W) and work/duwat.parquet + work/manifest_frozen.csv.
    exec(open('code/hicma_prep.py').read(), globals())
    hicma_build()          # downloads HICMA (Google Drive file from hicma.net), drops everything that overlaps DuwatBench,
                           # letterboxes the usable rows to 224 px -> work/hicma224.npy, work/hicma_use.csv
Overlap rule (same as code/02_explore_hicma.ipynb, strict): a HICMA image is dropped when it is the same file or within 4 dHash bits of ANY
DuwatBench image (dev or holdout), or when its page (all lines cut from one source image, guessed from the file name) has the same bag of words
as ANY DuwatBench image with a transcription; the whole page is dropped if one line matches.
Muhaquaq has no DuwatBench class and is not used; Thuluth is not used (already the majority class).
"""
import os, re, io, glob, zipfile, tarfile, subprocess, hashlib
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
HROOT = '/content/hicma'
STY = {'Diwani': 'Diwani', 'Kufic': 'Kufic', 'Naskh': 'Naskh', 'Thuluth': 'Thuluth'}   # HICMA class -> DuwatBench style name

def hicma_download():
    data = HROOT + '/data'
    if glob.glob(data + '/Full_Dataset/Set*/labels.csv'): return
    os.makedirs(HROOT, exist_ok=True); arc = HROOT + '/hicma_archive'
    if not os.path.exists(arc):
        subprocess.run(['pip', '-q', 'install', 'gdown'], check=True)
        import gdown; gdown.download(id='17mTXVsAnZo3tIjc0oFFiEAvru62bwRct', output=arc, quiet=False)
    os.makedirs(data, exist_ok=True)
    if zipfile.is_zipfile(arc): zipfile.ZipFile(arc).extractall(data)
    elif tarfile.is_tarfile(arc): tarfile.open(arc).extractall(data)
    else:
        subprocess.run('apt-get -qq install -y p7zip-full p7zip-rar > /dev/null', shell=True)
        subprocess.run(['7z', 'x', '-y', '-o' + data, arc], check=True, stdout=subprocess.DEVNULL)
    for z in glob.glob(data + '/**/*.zip', recursive=True): zipfile.ZipFile(z).extractall(os.path.dirname(z))

def _read(p):
    for enc in ('utf-8-sig', 'utf-8', 'cp1256'):
        try: return pd.read_csv(p, encoding=enc, keep_default_na=False)
        except UnicodeDecodeError: pass
    raise ValueError(p)

def hicma_table():
    parts = []
    for p in sorted(glob.glob(HROOT + '/data/Full_Dataset/Set*/labels.csv')):
        t = _read(p); t.columns = [str(c).strip() for c in t.columns]; t = t.drop(columns=[c for c in t.columns if c.startswith('Unnamed')])
        d = os.path.dirname(p); t['source'] = os.path.basename(d); t['path'] = d + '/images/' + t['img_name'].astype(str).str.strip(); parts.append(t)
    m = pd.concat(parts, ignore_index=True).rename(columns={'class': 'style_raw', 'label': 'text'})
    m['style_raw'] = m.style_raw.astype(str).str.strip(); m['text'] = m.text.astype(str)
    m = m[m.path.map(os.path.exists)].reset_index(drop=True)
    def facts(p):
        try:
            b = open(p, 'rb').read(); im = Image.open(p).convert('RGB'); return dict(W=im.size[0], H=im.size[1], sha=hashlib.sha256(b).hexdigest(), dhash=dhash(im), ok=True)
        except Exception: return dict(ok=False)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex: F = list(ex.map(facts, m.path))
    m = m.join(pd.DataFrame(F)); m = m[m.ok == True].drop(columns='ok').reset_index(drop=True)
    m['text_key'] = m.text.map(norm_line)
    m['page'] = m.path.map(lambda p: os.path.relpath(os.path.dirname(p), HROOT) + '/' + re.sub(r'[_\-\s.]*(line|l|row|r)?[_\-\s.]*\d+$', '', os.path.splitext(os.path.basename(p))[0], flags=re.I))
    return m

def hicma_overlap(m, ham_max=4):
    t = pq.read_table(W + '/duwat.parquet', columns=['image_id', 'image', 'text']).to_pandas()
    wordbag = lambda lines: ' '.join(sorted(' '.join(lines).split()))
    rows = []
    for _, r in t.iterrows():
        b = r['image']['bytes']; lines = [k for k in (norm_line(x) for x in (r['text'] if r['text'] is not None else [])) if k]
        rows.append(dict(image_id=r['image_id'], dsha=hashlib.sha256(b).hexdigest(), ddhash=dhash(Image.open(io.BytesIO(b)).convert('RGB')), dbag=wordbag(lines)))
    dw = pd.DataFrame(rows)
    hb = np.array([int(h, 16) for h in m.dhash], dtype=np.uint64); db = np.array([int(h, 16) for h in dw.ddhash], dtype=np.uint64)
    x = hb[:, None] ^ db[None, :]
    ham = np.bitwise_count(x) if hasattr(np, 'bitwise_count') else np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)
    img_hit = (ham.min(1) <= ham_max) | m.sha.isin(set(dw.dsha))
    bags = set(dw.dbag[dw.dbag != ''])
    piece_bag = m.groupby('page').text_key.apply(lambda s: wordbag(list(s)))
    txt_hit = m.page.map(piece_bag).isin(bags)
    bad_pages = set(m.loc[img_hit | txt_hit, 'page'])
    m['dw_drop'] = m.page.isin(bad_pages); m['why'] = np.select([m.sha.isin(set(dw.dsha)), img_hit, txt_hit], ['same file', 'near-identical image', 'same full text'], '')
    return m

def hicma_build(res=224, ms_per_set=150, seed=0):
    hicma_download(); m = hicma_table(); m = hicma_overlap(m)
    m['style'] = m.style_raw.map(STY)
    print(pd.crosstab(m['style'].fillna('Muhaquaq (unused)'), [m.source, m.dw_drop.map({True: 'drop', False: 'keep'})]).to_string())
    u = m[(~m.dw_drop) & m['style'].isin(['Diwani', 'Kufic', 'Naskh']) & ~m.sha.duplicated()].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    u['sel_site'] = (u.source == 'Set1')                                   # website calligraphy: Naskh, Diwani, Kufic
    u['sel_ms'] = u['sel_site']
    for s in ('Set2', 'Set3'):                                             # manuscripts: random subset of Naskh lines
        ix = u.index[(u.source == s) & (u['style'] == 'Naskh')]; u.loc[rng.choice(ix, min(ms_per_set, len(ix)), replace=False), 'sel_ms'] = True
    keep = u.sel_ms.values
    u = u[keep].reset_index(drop=True)
    HX = np.stack([lb(Image.open(p).convert('RGB'), res) for p in u.path])
    np.save(W + '/hicma%d.npy' % res, HX)
    u[['path', 'source', 'style', 'text_key', 'sha', 'page', 'sel_site', 'sel_ms']].to_csv(W + '/hicma_use.csv', index=False)
    print('hicma rows used (site / site+manuscripts):', int(u.sel_site.sum()), len(u)); print(pd.crosstab(u['style'], [u.source, u.sel_site]).to_string())
    return u

```

```python
# --- code/hicma_exp.py ---
"""EECE 693 / DuwatBench: experiments with HICMA rows added to TRAINING only (lib.py + hicma_prep.py must be loaded; hicma_build() run).

    exec(open('code/hicma_exp.py').read(), globals())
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

```

Run cell:
```python
exec(open('code/hicma_prep.py').read(), globals()); exec(open('code/hicma_exp.py').read(), globals())
hicma_build()
run_queue([(CFGS[n], s) for s in (0, 1, 2) for n in ['base224', 'hx_site', 'hx_site_ms']])
print(summarize(['base224', 'hx_site', 'hx_site_ms'], 'base224')); print(perclass(['base224', 'hx_site', 'hx_site_ms']))
```
