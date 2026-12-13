"""Builds the HICMA training sets for the Thuluth run (Dec 10 evening). Run as a script from /content (needs work/duwat.parquet, work/meta.csv and code/experiments/external_data/hicma_diag.py, code/experiments/external_data/hicma_prep.py).
HICMA website set (Set1) after the usual overlap filter: Diwani, Naskh and Thuluth lines (Kufic and Muhaquaq not used).
  hx_thu       = the real lines, letterboxed to 224 (like the DuwatBench crops)
  hx_thu_tile  = the same lines stacked into blocks of 2-4 lines of the same style (k from the DuwatBench median aspect of that style); lines of similar width are stacked
                 together so the rescale to the block's common width stays small. Real pixels only, apart from that rescaling.
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/content/work/code')
import hicma_diag as hd
from PIL import Image
W = '/content/work'
m = hd.hicma_table(); m = hd.hicma_overlap(m); m['style'] = m.style_raw.map(hd.STY)
u = m[(~m.dw_drop) & m['style'].isin(['Diwani', 'Naskh', 'Thuluth']) & (m.source == 'Set1') & ~m.sha.duplicated()].sort_values(['style', 'page', 'path']).reset_index(drop=True)
print(pd.crosstab(u['style'], 'rows').to_string(), flush=True)
meta = pd.read_csv(W + '/meta.csv', keep_default_na=False); asp = {}
for st in ('Diwani', 'Naskh', 'Thuluth'):
    a = []
    for b, s in zip(meta.boxes, meta['style']):
        if s != st: continue
        bx = np.array(json.loads(b), float).reshape(-1, 4)
        if len(bx): a.append(((bx[:, 0] + bx[:, 2]).max() - bx[:, 0].min()) / max(1e-6, (bx[:, 1] + bx[:, 3]).max() - bx[:, 1].min()))
    asp[st] = float(np.median(a))
print('DuwatBench median crop aspect (w/h):', asp, flush=True)
def small(im, mw=1024):   # lines wider than 1024 px are shrunk first (only the tiling needs this; the final input is 224 px anyway)
    return im if im.size[0] <= mw else im.resize((mw, max(1, round(im.size[1] * mw / im.size[0]))), Image.LANCZOS)
import os
if not os.path.exists(W + '/hx_thu.npy'):   # already built by the first run: keep it (the training queue may be reading it)
    np.save(W + '/hx_thu.npy', np.stack([hd.lbx(Image.open(p).convert('RGB'))[0] for p in u.path]))
    pd.DataFrame(dict(style=u['style'], use=1, source=u.source, page=u.page)).to_csv(W + '/hx_thu.csv', index=False)
ims = [small(Image.open(p).convert('RGB')) for p in u.path]
A, S, info = [], [], {}
for st in ('Diwani', 'Naskh', 'Thuluth'):
    ix = np.where(u['style'].values == st)[0]; lines = sorted([(ims[i], u.page[i]) for i in ix], key=lambda t: t[0].size[0])
    asph = float(np.median([im.size[0] / im.size[1] for im, _ in lines])); k = int(np.clip(round(asph / asp[st]), 2, 4)); hd.SCALES.clear(); blocks = []
    for i in range(0, len(lines) // k * k, k): blocks.append(hd.stack([c[0] for c in lines[i:i + k]]))
    sc = np.array(hd.SCALES); ba = [b.size[0] / b.size[1] for b in blocks]
    info[st] = dict(lines=len(lines), k=k, blocks=len(blocks), line_aspect=asph, block_median_aspect=float(np.median(ba)), duwat_aspect=asp[st], rescale_p5_p50_p95=[float(np.percentile(sc, q)) for q in (5, 50, 95)])
    print(st, info[st], flush=True)
    for b in blocks: A.append(hd.lbx(b)[0]); S.append(st)
np.save(W + '/hx_thu_tile.npy', np.stack(A)); pd.DataFrame(dict(style=S, use=1)).to_csv(W + '/hx_thu_tile.csv', index=False)
json.dump(info, open(W + '/hx_thu_info.json', 'w'), indent=1)

print('BUILD DONE', len(ims), len(A), flush=True)
try:
    Image.fromarray(np.concatenate([np.concatenate(list(np.load(W + '/hx_thu.npy', mmap_mode='r')[[0, 300, 700, 1000]]), 1), np.concatenate(list(np.load(W + '/hx_thu_tile.npy', mmap_mode='r')[[0, 20, 60, 100]]), 1)], 0)).resize((896, 448)).save(W + '/hx_thu_montage.png')
except Exception as e: print('montage failed', e)
