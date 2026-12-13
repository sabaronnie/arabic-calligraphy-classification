"""EECE 693 / DuwatBench: HICMA as extra TRAINING data (never as evaluation data).

Needs prep.py already executed in the same namespace (norm_line, dhash, lb, W) and work/duwat.parquet + work/manifest_frozen.csv.
    exec(open('code/experiments/external_data/hicma_prep.py').read(), globals())
    hicma_build()          # downloads HICMA (Google Drive file from hicma.net), drops everything that overlaps DuwatBench,
                           # letterboxes the usable rows to 224 px -> work/hicma224.npy, work/hicma_use.csv
Overlap rule (same as code/notebooks/01_explore_hicma.ipynb, strict): a HICMA image is dropped when it is the same file or within 4 dHash bits of ANY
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
