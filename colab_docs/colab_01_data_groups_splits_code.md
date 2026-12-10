# Colab code, step 1-2: data prep, groups, holdout, folds, freeze

## 1. Data prep (script text not preserved verbatim; the cell was overwritten; redo from this specification)
(Superseded by code/prep.py, which rebuilds the same metadata, groups and manifest and checks the sha256.)
Run result recorded at the time: rows 1272, 192 s, bbox valid as xywh 1639 vs xyxy 926 of 1640, crop area < 1%: 3, outside the image: 3, within 1% of an edge: 101.
- Download https://huggingface.co/datasets/MBZUAI/DuwatBench/resolve/11d15cb19b53917977a96bde81f190442e4d424b/data/train-00000-of-00001.parquet to /content/work/duwat.parquet.
- For each image: decode with PIL; sha256 of the bytes; 9x8 dHash; normalised transcription (strip diacritics U+064B-U+0652, U+0670, U+0640, unify alef forms and alef maksura, strip punctuation, collapse spaces); text_key = '|'.join(sorted(normalised lines)); source URL; number of boxes.
- Boxes are xywh. Crop = union of boxes + 8% of the union size on each side, clipped to the image, resized so the max side is 1024, saved as /content/work/crops/<image_id>.png (the override step below writes <image_id>.png too, e.g. 5_93.jpg.png).
- meta.csv columns: image_id, style, category, source, W, H, sha, dhash, n_boxes, v_xywh, v_xyxy, outside, edge, crop_x0, crop_y0, crop_x1, crop_y1, crop_area_frac, text_key, lines.

## 2. Groups, crop overrides, provisional holdout and folds (ran as written)
```python
import pandas as pd, numpy as np, json, io, collections
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
m = pd.read_csv('/content/work/meta.csv', keep_default_na=False)
bad = m[m.crop_area_frac < 0.01]
if len(bad):
    t = pq.read_table('/content/work/duwat.parquet', columns=['image_id','image'], filters=[('image_id','in',list(bad.image_id))]).to_pandas()
    for _, r in t.iterrows():
        im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
        s = 1024 / max(im.size)
        if s < 1: im = im.resize((round(im.size[0]*s), round(im.size[1]*s)), Image.LANCZOS)
        im.save('/content/work/crops/' + r['image_id'].replace('/','_') + '.png')
m['crop_policy'] = np.where(m.crop_area_frac < 0.01, 'full_image_override', 'union_box_margin8')
m[m.crop_area_frac < 0.01][['image_id','style','crop_area_frac']].to_csv('/content/work/crop_overrides.csv', index=False)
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
# result: 1252 single-style images, 564 groups, largest 52, 457 singletons, 65 groups contain more than one style
sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
y = single['style'].values; g = single['group'].values
tr, ho = next(sg.split(single, y, g))
single['holdout'] = 0; single.loc[ho, 'holdout'] = 1      # holdout n = 241, largest group in it 35
dev = single[single.holdout==0].reset_index(drop=True)      # dev n = 1011
for seed in range(5):
    f = np.full(len(dev), -1)
    for k, (a, b) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(dev, dev['style'], dev['group'])):
        f[b] = k
    dev['fold_s%d' % seed] = f
out = single.merge(dev[['image_id'] + [c for c in dev.columns if c.startswith('fold_s')]], on='image_id', how='left')
out.to_csv('/content/work/manifest_provisional.csv', index=False)
```
Sensitivity noted: grouping by shared single phrase lines instead (a looser rule) created one giant group of 363 images, so the stricter whole-transcription rule was used.

## 3. Freeze (near-duplicate probe, frozen files, protocol.md)
```python
import pandas as pd, numpy as np, json, hashlib, datetime
man = pd.read_csv('/content/work/manifest_provisional.csv', keep_default_na=False)
meta = pd.read_csv('/content/work/meta.csv', keep_default_na=False)[['image_id','dhash']].rename(columns={'dhash':'dh'})
man = man.merge(meta, on='image_id', how='left')
def toint(v):
    s = str(v)
    try: return int(s, 16)
    except Exception: return int(float(s))
h = [toint(v) for v in man['dh']]
ho = np.where(man.holdout.values == 1)[0]; de = np.where(man.holdout.values == 0)[0]
near = []
for i in ho:
    d = [bin(h[i] ^ h[j]).count('1') for j in de]
    k = int(np.argmin(d))
    if d[k] <= 6: near.append((man.image_id[i], man.image_id[de[k]], int(d[k]), man['style'][i], man['style'][de[k]]))
json.dump(near, open('/content/work/near_dup_check.json','w'))     # 24 holdout images with a dev neighbour
man = man.sort_values('image_id').reset_index(drop=True)
holdout_ids = man[man.holdout==1].image_id.tolist()
folds = {'seed%d'%s: {str(k): man[(man.holdout==0)&(man['fold_s%d'%s]==k)].image_id.tolist() for k in range(5)} for s in range(5)}
json.dump(holdout_ids, open('/content/work/holdout_ids.json','w')); json.dump(folds, open('/content/work/folds.json','w'))
keep = ['image_id','style','group','holdout'] + ['fold_s%d'%s for s in range(5)]
man[keep].to_csv('/content/work/manifest_frozen.csv', index=False)
# sha256 of manifest_frozen.csv = b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f
```
Per-class holdout counts: Thuluth 146, Diwani 27, Naskh 19, Kufic 17, Nasta'liq 17, Ruq'ah 15. Dev counts: Thuluth 560, Diwani 197, Naskh 84, Kufic 63, Ruq'ah 60, Nasta'liq 47. Smallest fold has 7 Nasta'liq images.

protocol.md text (also in /content/work/protocol.md): metric macro-F1; selection only on out-of-fold scores; decision rule: config A beats B only if the paired mean macro-F1 difference over folds x seeds has a group-bootstrap 95% CI above 0, else prefer the simpler/cheaper one; holdout touched once.
