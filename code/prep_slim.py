import os, io, re, json, hashlib, time, traceback
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import StratifiedGroupKFold
W = 'work'                                     # generated files (relative to the repo root)
CROP_FIXES = 'crop-fix-experiment/crop_fixes.json'
DUP_REVIEW = 'duplicate-review/manual_duplicates.csv'; DUP_HASHES = 'duplicate-review/pixel_hashes.csv'
os.makedirs(W, exist_ok=True)
PAD = (124, 116, 104)
EXPECT = 'b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f'
# diacritics U+064B-U+0652, superscript alef U+0670, tatweel U+0640
DIAC = re.compile('[\u064b-\u0652\u0670\u0640]')
def L(*a):
    print(*a, flush=True)
    with open(W + '/prep.log', 'a') as f: print(*a, file=f, flush=True)
def norm_line(s):
    s = DIAC.sub('', s); s = re.sub('[\u0623\u0625\u0622]', '\u0627', s).replace('\u0649', '\u064a')
    s = re.sub(r'[^\w\s]', '', s); return re.sub(r'\s+', ' ', s).strip()
def dhash(im):
    g = np.asarray(im.convert('L').resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return '%016x' % int(''.join('1' if b else '0' for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)

def stage_meta():
    t = pq.read_table(W + '/duwat.parquet').to_pandas(); rows = []
    for i in range(len(t)):
        r = t.iloc[i]; b = r['image']['bytes']; im = Image.open(io.BytesIO(b)).convert('RGB')
        bx = np.array([list(map(float, q)) for q in r['bboxes']], float).reshape(-1, 4)
        lines = [norm_line(s) for s in r['text']]; lines = [s for s in lines if s]
        rows.append(dict(image_id=r['image_id'], style=r['style'], category=r['category'], source=r['source'] or '', W=im.size[0], H=im.size[1],
            sha=hashlib.sha256(b).hexdigest(), dhash=dhash(im), n_boxes=len(bx), boxes=json.dumps(bx.tolist()),
            text_key='|'.join(sorted(lines)), lines=json.dumps(list(r['text']), ensure_ascii=False)))
        if i % 200 == 0: L('meta', i)
    pd.DataFrame(rows).to_csv(W + '/meta.csv', index=False); L('meta done', len(rows))

def stage_groups():
    m = pd.read_csv(W + '/meta.csv', keep_default_na=False)
    n = len(m); parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    for col in ['text_key', 'source', 'sha', 'dhash']:
        first = {}
        for i, v in enumerate(m[col]):
            if v == '': continue
            if v in first: union(first[v], i)
            else: first[v] = i
    m['group'] = [find(i) for i in range(n)]
    single = m[~m['style'].str.contains(',')].copy().reset_index(drop=True)
    gs = single.groupby('group').size()
    L('single', len(single), 'groups', len(gs), 'largest', gs.max(), 'singletons', (gs == 1).sum())
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    y = single['style'].values; g = single['group'].values
    tr, ho = next(sg.split(single, y, g))
    single['holdout'] = 0; single.loc[ho, 'holdout'] = 1
    dev = single[single.holdout == 0].reset_index(drop=True)
    for seed in range(5):
        f = np.full(len(dev), -1)
        for k, (a, b) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(dev, dev['style'], dev['group'])): f[b] = k
        dev['fold_s%d' % seed] = f
    out = single.merge(dev[['image_id'] + [c for c in dev.columns if c.startswith('fold_s')]], on='image_id', how='left')
    out.to_csv(W + '/manifest_provisional.csv', index=False)
    man = pd.read_csv(W + '/manifest_provisional.csv', keep_default_na=False)
    man = man.sort_values('image_id').reset_index(drop=True)
    keep = ['image_id', 'style', 'group', 'holdout'] + ['fold_s%d' % s for s in range(5)]
    man[keep].to_csv(W + '/manifest_frozen_rebuilt.csv', index=False)
    sha = hashlib.sha256(open(W + '/manifest_frozen_rebuilt.csv', 'rb').read()).hexdigest()
    L('holdout', int(man.holdout.sum()), 'sha', sha, 'MATCH' if sha == EXPECT else 'MISMATCH')
    if sha == EXPECT:
        import shutil; shutil.copy(W + '/manifest_frozen_rebuilt.csv', W + '/manifest_frozen.csv')
    return sha == EXPECT

def lb(im, res):
    w, h = im.size; s = res / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new('RGB', (res, res), PAD); c.paste(im, ((res - im.size[0]) // 2, (res - im.size[1]) // 2)); return np.asarray(c)
def clipbox(x, y, w, h, Wd, H, m=0.08):
    x0, y0, x1, y1 = x, y, x + w, y + h; mw, mh = m * (x1 - x0), m * (y1 - y0)
    return max(0, x0 - mw), max(0, y0 - mh), min(Wd, x1 + mw), min(H, y1 + mh)
def cut(im, b):
    x0, y0, x1, y1 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    c = im.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))); s = 1024 / max(c.size)
    if s < 1: c = c.resize((round(c.size[0] * s), round(c.size[1] * s)), Image.LANCZOS)
    return c

def union_crop(bx, Wd, H):
    # default model crop: union of all boxes + 8% margin; full image if it covers under 1% of the image
    cb = [clipbox(x, y, w, h, Wd, H, 0) for x, y, w, h in bx]
    ux0, uy0, ux1, uy1 = min(c[0] for c in cb), min(c[1] for c in cb), max(c[2] for c in cb), max(c[3] for c in cb)
    mw, mh = 0.08 * (ux1 - ux0), 0.08 * (uy1 - uy0)
    u = (max(0, ux0 - mw), max(0, uy0 - mh), min(Wd, ux1 + mw), min(H, uy1 + mh))
    if (u[2] - u[0]) * (u[3] - u[1]) / (Wd * H) < 0.01: u = (0, 0, Wd, H)
    return u

def arrays_slim(res=224):
    """original union crops only (no crop fixes, no line crops, no lcn): work/img224.npy in the order of manifest_frozen.csv"""
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False)
    meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    t = pq.read_table(W + '/duwat.parquet').to_pandas(); pos = {v: i for i, v in enumerate(t['image_id'])}; U = []
    for i, r in man.iterrows():
        iid = r['image_id']; im = Image.open(io.BytesIO(t.iloc[pos[iid]]['image']['bytes'])).convert('RGB'); Wd, H = im.size
        bx = np.array(json.loads(meta.loc[iid, 'boxes']), float).reshape(-1, 4)
        U.append(lb(cut(im, union_crop(bx, Wd, H)), res))
        if i % 200 == 0: L('arrays', i)
    np.save(W + '/img%d.npy' % res, np.stack(U)); L('arrays done', len(U))

def job_slim():
    try:
        if not os.path.exists(W + '/meta.csv'): stage_meta()
        ok = stage_groups()
        if ok: arrays_slim(224)
        L('ALL DONE ok=%s' % ok)
    except Exception: L(traceback.format_exc()); raise
