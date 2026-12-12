# Naskh case study code (Dec 12)

Needs the files from explainability-code.md (xai_common.py, xai_compare.py helper section) plus work/img224.npy (original union crops). Run `python work/xai_naskh.py`, then `python work/xai_naskh_report.py`.

## xai_naskh.py
```python
src = open('/content/work/xai_compare.py').read().split('# ---- images')[0]
exec(src)
X = np.load('/content/work/img224.npy')          # original union crops, as the base224 baseline used
ls = open('/content/work/code/lib_slim.py').read(); a = ls.index('def run_one'); b = ls.index('def run_queue')
ro = ls[a:b].replace("del bb, f, head, opt, tp; torch.cuda.empty_cache()\n    return P, te_img, te, Pi", "return P, te_img, te, Pi, (bb, f, head, norm)").replace('def run_one', 'def run_keep')
exec(ro)
WRONG14 = ['2_138.jpg','4_305.jpg','6_239.jpg','6_308.jpg','7_857.jpg','6_451.jpg','6_244.jpg','1_180.jpg','4_393.jpg','6_233.jpg','6_671.jpg','1_266.jpg','1_267.jpg','6_240.jpg']
AISHA = ['6_239.jpg','6_244.jpg','6_233.jpg','6_240.jpg']
PADC = np.array([124, 116, 104]); SEED = 0
def inkmask(img):
    g = img.astype(np.float32).mean(-1); bg = np.kron(ndi.median_filter(g[::2, ::2], size=13), np.ones((2, 2))); d = np.abs(g - bg); return d > max(10.0, np.percentile(d, 85))
def padmask(img): return np.abs(img.astype(int) - PADC).sum(-1) <= 6
def bgfill(img): return np.stack([np.kron(ndi.median_filter(img[::2, ::2, c], size=9), np.ones((2, 2))) for c in range(3)], -1)
def v_pad_black(img): o = img.copy(); o[padmask(img)] = 0; return o
def v_ink_removed(img): m = ndi.binary_dilation(inkmask(img), iterations=2); o = img.copy(); b = bgfill(img); o[m] = b[m]; return o
def v_ink_only(img): m = ndi.binary_dilation(inkmask(img), iterations=1); o = np.full_like(img, img.reshape(-1, 3).mean(0).astype(np.uint8)); o[m] = img[m]; return o
def v_gray(img): g = img.astype(np.float32).mean(-1, keepdims=True); return np.repeat(g, 3, -1).astype(np.uint8)
def v_shuffle(img):
    p = img.reshape(16, 14, 16, 14, 3).transpose(0, 2, 1, 3, 4).reshape(256, 14, 14, 3); perm = np.random.RandomState(0).permutation(256)
    return p[perm].reshape(16, 16, 14, 14, 3).transpose(0, 2, 1, 3, 4).reshape(224, 224, 3)
def v_blur(img): return ndi.gaussian_filter(img.astype(np.float32), (3, 3, 0)).astype(np.uint8)
VAR = dict(pad_black=v_pad_black, ink_removed=v_ink_removed, ink_only=v_ink_only, gray=v_gray, shuffle=v_shuffle, blur3=v_blur)
rows = []; MP = {}; MT = {}; OOFp = np.full((len(man), 6), np.nan)
fo = D['folds'][SEED]; ids = man.image_id.values
for k in range(5):
    t0 = time.time(); P, te_img, te, Pi, (bb, f, head, norm) = run_keep(BASE, SEED, k); OOFp[te_img] = P
    m_, s_ = norm[0].to(dev), norm[1].to(dev)
    sel = [i for i in te_img if y[i] == 2]
    for i in sel:
        img = X[i]; p0 = logits_np(img[None]); c = int(p0.argmax()); pr = np.exp(p0 - p0.max()); pr /= pr.sum()
        mp = shap_map(img, c); mt = shap_map(img, 2) if c != 2 else mp; MP[int(i)] = mp; MT[int(i)] = mt
        ik = ink16(img); pd16 = to16(padmask(img).astype(np.float32)); pos = np.clip(mp, 0, None); tot = max(pos.sum(), 1e-9); post = np.clip(mt, 0, None)
        r = dict(i=int(i), image_id=ids[i], pred=CLASSES[c], correct=int(c == 2), p_naskh=float(pr[0, 2]), p_thuluth=float(pr[0, 5]), conf=float(pr[0, c]), wrong14=int(ids[i] in WRONG14), aisha=int(ids[i] in AISHA),
                 pad_frac=float(pd16.mean()), pad_attr=float((pos * (pd16 > .5)).sum() / tot), ink_frac=float(ik.mean()), ink_attr=float((pos * ik).sum() / tot), top10=float(np.sort(pos.ravel())[::-1][:26].sum() / tot),
                 naskh_ev_ink=float((post * ik).sum() / max(post.sum(), 1e-9)), naskh_pos_sum=float(post.sum()), naskh_neg_sum=float(np.clip(mt, None, 0).sum()))
        for name, fn in VAR.items():
            q = logits_np(fn(img)[None]); qq = np.exp(q - q.max()); qq /= qq.sum(); r['pn_' + name] = float(qq[0, 2]); r['pt_' + name] = float(qq[0, 5]); r['pred_' + name] = CLASSES[int(q.argmax())]
        rows.append(r)
    pd.DataFrame(rows).to_csv('/content/work/xai_naskh.csv', index=False); np.save('/content/work/xai_naskh_oof.npy', OOFp)
    del bb, f, head; torch.cuda.empty_cache()
np.savez('/content/work/xai_naskh_maps.npz', ids=np.array(list(MP.keys())), shap_pred=np.stack(list(MP.values())), shap_naskh=np.stack(list(MT.values())))
```

## xai_naskh_report.py
Groups the CSV into aisha / wrong14 / right / wrong_other, prints the group means of P(Naskh), padding and ink shares, Naskh evidence sums, mean P(Naskh) and the share still predicted Naskh after each edit, and draws the SHAP-for-Naskh overlays (red = for Naskh, blue = against; `zoom(map16, 14, order=1)` blended over a dimmed grayscale copy, alpha 0.75 times the normalised absolute attribution, per-image scaling).
