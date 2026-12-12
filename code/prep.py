"""EECE 693 / DuwatBench: full rebuild of metadata, groups, frozen split and image arrays.

Paths are relative to the repo root (the setup cell of each notebook unzips the uploaded project to /content/arabic-calligraphy-classification and changes into it).
Inputs are read from the repo; generated files go to work/ (git-ignored). Run with work/duwat.parquet present:
    exec(open('code/prep.py').read(), globals())
    start('prep', job_all)      # background thread (code/jobs.py); the cell returns at once
    print(open('work/prep.log').read()[-1500:])   # poll progress, re-run any time
    wait()                      # blocks until every started job has finished; raises if one failed
About 5 minutes. Progress in work/prep.log. Expected end state:
    single 1252 groups 564 largest 52 singletons 457; holdout 241; sha ... MATCH
    crop fixes: edits 35 | apply 34 (dev 27, holdout 7) | skip 1 | ERROR 0
    arrays done 1252, lines.csv rows 1801 (1595 line crops + 206 union crops)
Crop fixes: read from crop-fix-experiment/crop_fixes.json; stage_arrays applies
them by default. Without the file, or with stage_arrays(res, overrides={}), the original crops are used.
Manual duplicate review: read from duplicate-review/manual_duplicates.csv and pixel_hashes.csv;
job_all runs manual_duplicates() after the split. It checks that the review's images are
the pipeline's images (pixel hashes), checks the confirmed duplicate pairs against the frozen split and
writes groups_manual.csv (used by lib.data() for the group bootstrap). It never changes the frozen split.
    manual duplicates: confirmed pairs 12 | pixels match 1272/1272 | ... | split across holdout/dev 0 | ...
Dataset: MBZUAI/DuwatBench rev 11d15cb19b53917977a96bde81f190442e4d424b, file
data/train-00000-of-00001.parquet
"""
import os, io, re, json, hashlib, time, traceback
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import StratifiedGroupKFold
W = 'work'                                     # generated files (relative to the repo root)
CROP_FIXES = 'crop-fix-experiment/crop_fixes.json'
DUP_REVIEW = 'duplicate-review/manual_duplicates.csv'; DUP_HASHES = 'duplicate-review/pixel_hashes.csv'
os.makedirs(W, exist_ok=True)
exec(open('code/jobs.py').read(), globals())   # start(): background jobs; wait(): blocks until they have finished
PAD = (124, 116, 104)
EXPECT = 'b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f'
# diacritics U+064B-U+0652, superscript alef U+0670, tatweel U+0640
DIAC = re.compile('[ً-ْٰـ]')
def L(*a):
    with open(W + '/prep.log', 'a') as f: print(*a, file=f, flush=True)
def norm_line(s):
    s = DIAC.sub('', s); s = re.sub('[أإآ]', 'ا', s).replace('ى', 'ي')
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

def rgb_image(im):
    # same decoding as the Nov 26 EDA / duplicate review (DuwatBench_EDA.ipynb), so pixel hashes are comparable
    im = ImageOps.exif_transpose(im)
    if im.mode == 'RGB' and 'transparency' not in im.info: return im
    if im.mode not in ('RGBA', 'LA') and 'transparency' not in im.info: return im.convert('RGB')
    rgba = im.convert('RGBA'); return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
def pixel_digest(im):
    d = hashlib.sha256(str(im.size).encode())
    for top in range(0, im.height, 128): d.update(im.crop((0, top, im.width, min(top + 128, im.height))).tobytes())
    return d.hexdigest()

MANUAL_SAME = ('same_image', 'same_artwork')
def manual_duplicates(path=None, hashes=None, verify_all=True):
    """Apply the manual duplicate review (duplicate-review/manual_duplicates.csv, Nov 26, same dataset revision).
    1. Same pictures: recompute the review's pixel hash for every image (verify_all) or only the reviewed ones,
       from duwat.parquet, and compare with pixel_hashes.csv. A mismatch on a reviewed image raises.
    2. For each confirmed pair (same_image / same_artwork): is it already in one group, on the same side of the
       holdout, and in the same fold for seeds 0-4? A pair split across holdout/dev or across folds is a leak.
    3. Writes duplicate_review_report.csv and groups_manual.csv (frozen group merged along confirmed pairs).
    The frozen split (manifest_frozen.csv) is not changed."""
    path = path or DUP_REVIEW; hashes = hashes or DUP_HASHES
    if not os.path.exists(path):
        L('manual duplicates: %s not found, skipped' % path); return None
    d = pd.read_csv(path, keep_default_na=False)
    meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False).set_index('image_id')
    unknown = sorted((set(d.image_id_a) | set(d.image_id_b)) - set(meta.index))
    if unknown: raise ValueError('manual duplicates: image ids not in the dataset: %s' % unknown)
    # 1. same pictures
    ref = pd.read_csv(hashes).set_index('image_id').pixel_hash if os.path.exists(hashes) else pd.Series(dtype=str)
    ref = ref.combine_first(pd.concat([d.set_index('image_id_a').pixel_hash_a, d.set_index('image_id_b').pixel_hash_b]).groupby(level=0).first())
    reviewed = set(d.image_id_a) | set(d.image_id_b)
    check = [i for i in meta.index if i in ref.index and (verify_all or i in reviewed)]
    t = pq.read_table(W + '/duwat.parquet', columns=['image_id', 'image']).to_pandas(); pos = {v: i for i, v in enumerate(t['image_id'])}
    got = {i: pixel_digest(rgb_image(Image.open(io.BytesIO(t.iloc[pos[i]]['image']['bytes'])))) for i in check}
    bad = [i for i in check if got[i] != ref[i]]
    if set(bad) & reviewed: raise ValueError('manual duplicates: reviewed images differ from the pipeline images: %s' % sorted(set(bad) & reviewed))
    # 2. confirmed pairs vs the frozen split
    rows = []
    for r in d.itertuples():
        a, b = r.image_id_a, r.image_id_b; row = dict(image_id_a=a, image_id_b=b, decision=r.decision)
        if a not in man.index or b not in man.index:
            row['status'] = 'not in study (mixed label)'; rows.append(row); continue
        A, B = man.loc[a], man.loc[b]
        row.update(same_group=A.group == B.group, holdout_a=int(A.holdout), holdout_b=int(B.holdout))
        same_side = int(A.holdout) == int(B.holdout)
        diff_folds = [s for s in range(5) if same_side and int(A.holdout) == 0 and str(A['fold_s%d' % s]) != str(B['fold_s%d' % s])]
        row['folds_differ_seeds'] = ','.join(map(str, diff_folds))
        if r.decision in MANUAL_SAME:
            row['status'] = ('already grouped' if A.group == B.group else
                             'LEAK: holdout vs dev' if not same_side else
                             'LEAK: different folds (seeds %s)' % row['folds_differ_seeds'] if diff_folds else 'same split, different groups')
        else:
            row['status'] = 'different artwork' + (' (grouped anyway by text/source/hash)' if A.group == B.group else '')
        rows.append(row)
    rep = pd.DataFrame(rows); rep.to_csv(W + '/duplicate_review_report.csv', index=False)
    # 3. groups merged along confirmed pairs (a coarsening of the frozen groups)
    g = {i: str(v) for i, v in man.group.items()}; parent = {v: v for v in g.values()}
    def find(v):
        while parent[v] != v: parent[v] = parent[parent[v]]; v = parent[v]
        return v
    for r in d[d.decision.isin(MANUAL_SAME)].itertuples():
        if r.image_id_a in g and r.image_id_b in g: parent[find(g[r.image_id_b])] = find(g[r.image_id_a])
    gm = pd.DataFrame(dict(image_id=list(g), group_manual=[find(v) for v in g.values()]))
    gm.to_csv(W + '/groups_manual.csv', index=False)
    conf = rep[rep.decision.isin(MANUAL_SAME)]; st = conf.status.fillna('')
    L('manual duplicates: confirmed pairs %d | pixels match %d/%d | already grouped %d | same split, different groups %d | '
      'split across holdout/dev %d | split across folds %d | groups %d -> %d' % (len(conf), len(check) - len(bad), len(check),
      (st == 'already grouped').sum(), (st == 'same split, different groups').sum(), st.str.startswith('LEAK: holdout').sum(),
      st.str.startswith('LEAK: different folds').sum(), man.group.nunique(), gm.group_manual.nunique()))
    if bad: L('manual duplicates: pixel hash differs for %d images not in the review: %s' % (len(bad), bad[:10]))
    return rep

def lb(im, res):
    w, h = im.size; s = res / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new('RGB', (res, res), PAD); c.paste(im, ((res - im.size[0]) // 2, (res - im.size[1]) // 2)); return np.asarray(c)
def lcn(im, res):
    w, h = im.size; s = res / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    g = np.asarray(im.convert('L'), dtype=np.float32) / 255
    mu = gaussian_filter(g, 5, mode='reflect'); sd = np.sqrt(np.maximum(gaussian_filter((g - mu) ** 2, 5, mode='reflect'), 0))
    z = np.clip((g - mu) / (sd + 0.05), -3, 3); u8 = ((z + 3) / 6 * 255).round().astype(np.uint8)
    c = np.full((res, res), 128, np.uint8); oy = (res - u8.shape[0]) // 2; ox = (res - u8.shape[1]) // 2
    c[oy:oy + u8.shape[0], ox:ox + u8.shape[1]] = u8; return c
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

def crop_fixes(path=None, min_side=8, holdout=True):
    """Validate crop_fixes.json (exported by crop_fixer.html) against the dataset and the frozen manifest.
    Returns {image_id: [x0, y0, x1, y1]} for the edits to apply and writes crop_fix_report.csv.
    Edits on mixed-label images (not in the 1,252) are skipped; holdout=False keeps holdout crops original.
    Raises if any edit is invalid (unknown id, size mismatch, box out of order / outside the image / too small)."""
    path = path or CROP_FIXES
    if not os.path.exists(path):
        L('crop fixes: %s not found, using original crops' % path); return {}
    E = json.load(open(path))['edits']
    meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False).set_index('image_id')
    rows = []
    for key, v in E.items():
        iid = key.split('#')[0]; x0, y0, x1, y1 = [float(c) for c in v['crop']]; err = []
        if iid not in meta.index: err.append('image_id not in dataset')
        else:
            m = meta.loc[iid]
            if (int(m.W), int(m.H)) != (int(v['width']), int(v['height'])): err.append('size %sx%s in file vs %dx%d in dataset' % (v['width'], v['height'], m.W, m.H))
            if x0 < 0 or y0 < 0 or x1 > m.W or y1 > m.H: err.append('box outside image')
        if not (x0 < x1 and y0 < y1): err.append('box corners out of order')
        if (x1 - x0) < min_side or (y1 - y0) < min_side: err.append('box smaller than %d px' % min_side)
        split = 'mixed' if iid not in man.index else ('holdout' if int(man.loc[iid].holdout) == 1 else 'dev')
        status = 'ERROR' if err else ('skip' if split == 'mixed' or (split == 'holdout' and not holdout) else 'apply')
        rows.append(dict(image_id=iid, split=split, status=status, x0=x0, y0=y0, x1=x1, y1=y1, problems='; '.join(err)))
    rep = pd.DataFrame(rows).sort_values(['status', 'split', 'image_id']).reset_index(drop=True)
    rep.to_csv(W + '/crop_fix_report.csv', index=False)
    ap = rep[rep.status == 'apply']
    L('crop fixes: edits %d | apply %d (dev %d, holdout %d) | skip %d | ERROR %d' % (len(rep), len(ap),
      (ap.split == 'dev').sum(), (ap.split == 'holdout').sum(), (rep.status == 'skip').sum(), (rep.status == 'ERROR').sum()))
    if (rep.status == 'ERROR').any():
        raise ValueError('invalid crop fixes:\n' + rep.loc[rep.status == 'ERROR', ['image_id', 'problems']].to_string(index=False))
    return {r.image_id: [r.x0, r.y0, r.x1, r.y1] for r in ap.itertuples()}

def stage_arrays(res=224, overrides=None, min_side=8, tag=''):
    # overrides = {image_id: [x0, y0, x1, y1]} replaces the union crop; None (default) applies
    # crop_fixes.json via crop_fixes(), {} gives the original union crops
    # tag is appended to every output name (img224<tag>.npy, lines<tag>.csv, ...)
    if overrides is None: overrides = crop_fixes()
    man = pd.read_csv(W + '/manifest_frozen.csv', keep_default_na=False)
    meta = pd.read_csv(W + '/meta.csv', keep_default_na=False).set_index('image_id')
    t = pq.read_table(W + '/duwat.parquet').to_pandas(); pos = {v: i for i, v in enumerate(t['image_id'])}
    U, UL, LA, LL, rows = [], [], [], [], []
    for i, r in man.iterrows():
        iid = r['image_id']; im = Image.open(io.BytesIO(t.iloc[pos[iid]]['image']['bytes'])).convert('RGB'); Wd, H = im.size
        bx = np.array(json.loads(meta.loc[iid, 'boxes']), float).reshape(-1, 4)
        u = union_crop(bx, Wd, H)
        if iid in overrides: u = tuple(overrides[iid])
        cu = cut(im, u); U.append(lb(cu, res)); UL.append(lcn(cu, res))
        items = []
        for j, (x, y, w, h) in enumerate(bx):
            b = clipbox(x, y, w, h, Wd, H)
            if b[2] - b[0] >= min_side and b[3] - b[1] >= min_side: items.append((j, b))
        if not items: items = [(0, u)]
        items.sort(key=lambda q: -(q[1][2] - q[1][0]) * (q[1][3] - q[1][1]))
        nl = len(items)
        base = dict(image_idx=i, image_id=iid, n_lines=nl)
        if nl > 1:
            LA.append(lb(cu, res)); LL.append(lcn(cu, res))
            rows.append(dict(base, crop_id=iid + '__U', kind='union', j=-1, rank=-1, x0=u[0], y0=u[1], x1=u[2], y1=u[3]))
        for rk, (j, b) in enumerate(items):
            c = cut(im, b); LA.append(lb(c, res)); LL.append(lcn(c, res))
            rows.append(dict(base, crop_id='%s__L%d' % (iid, j), kind='line', j=j, rank=rk, x0=b[0], y0=b[1], x1=b[2], y1=b[3]))
        if i % 200 == 0: L('arrays', i)
    Ld = pd.DataFrame(rows); Ld['area_frac'] = (Ld.x1 - Ld.x0) * (Ld.y1 - Ld.y0) / np.array([meta.loc[q, 'W'] * meta.loc[q, 'H'] for q in Ld.image_id])
    Ld['aspect'] = (Ld.x1 - Ld.x0) / np.maximum(Ld.y1 - Ld.y0, 1)
    Ld.to_csv(W + '/lines%s.csv' % tag, index=False)
    np.save(W + '/img%d%s.npy' % (res, tag), np.stack(U)); np.save(W + '/img%d_lcn%s.npy' % (res, tag), np.stack(UL))
    np.save(W + '/lines%d%s.npy' % (res, tag), np.stack(LA)); np.save(W + '/lines%d_lcn%s.npy' % (res, tag), np.stack(LL))
    L('arrays done', res, tag, len(U), 'overrides used', sum(i in overrides for i in man.image_id), 'line rows', len(Ld), Ld.kind.value_counts().to_dict())

def job_all():
    if not os.path.exists(W + '/duwat.parquet'):
        raise FileNotFoundError('%s/duwat.parquet missing (cwd %s): run the setup cell (project zip), then the download cell' % (W, os.getcwd()))
    try:
        if not os.path.exists(W + '/meta.csv'): stage_meta()
        ok = stage_groups()
        if ok: manual_duplicates(); stage_arrays(224)
        L('ALL DONE ok=%s' % ok)
    except Exception: L(traceback.format_exc()); raise
