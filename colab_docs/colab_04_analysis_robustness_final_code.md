# Colab code, steps 6-9: error analysis and calibration, near-duplicate check, robustness, one-shot holdout run, holdout summary

Run order used: 6 (analysis) -> 7 (near-duplicate check) -> 8 (robustness) -> 9 (holdout run, once) -> 10 (holdout summary). Scripts 8 and 9 run in background threads; 6, 7 and 10 are short. The holdout script stores each model's scores in holdout_final.json and skips any model already scored, so no model can be scored twice.

## 6. Out-of-fold error analysis and temperature scaling (dev OOF probabilities of the fine-tuned DINOv2-base)
```python
import numpy as np, pandas as pd, json
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, confusion_matrix
W='/content/work'
man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
meta = pd.read_csv(W+'/meta.csv', keep_default_na=False).set_index('image_id').loc[man.image_id]
classes = sorted(man['style'].unique()); cidx = {c:i for i,c in enumerate(classes)}; y = np.array([cidx[s] for s in man['style']])
devm = man.holdout.values==0
folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
def oof(name):
    out = {}
    for s in range(3):
        P = np.full((len(man),6), np.nan)
        for k in range(5):
            te = np.where(devm & (folds[s]==k))[0]; P[te] = np.load(W+'/oof_%s_s%d_f%d.npy' % (name,s,k))
        out[s] = P
    return out
O = oof('dinov2b_ft4'); idx = np.where(devm)[0]
cm = sum(confusion_matrix(y[idx], O[s][idx].argmax(1), labels=range(6)) for s in range(3))/3
print(pd.DataFrame(cm.round(1), index=classes, columns=[c[:4] for c in classes]).to_string())
rows=[]
for s in range(3):
    p = O[s][idx].argmax(1); f = f1_score(y[idx], p, average=None, labels=range(6))
    rec = np.diag(confusion_matrix(y[idx], p, labels=range(6)))/np.bincount(y[idx],minlength=6); pre = np.diag(confusion_matrix(y[idx], p, labels=range(6)))/np.maximum(np.bincount(p,minlength=6),1)
    rows.append(np.vstack([pre,rec,f,np.bincount(y[idx],minlength=6),np.bincount(p,minlength=6)]))
R = np.mean(rows,0); print(pd.DataFrame(R.T.round(3), index=classes, columns=['precision','recall','F1','true_n','pred_n']).to_string())
off = [(classes[i], classes[j], round(cm[i,j],1)) for i in range(6) for j in range(6) if i!=j]; off.sort(key=lambda t:-t[2]); print('top confusions', off[:6])
err = np.mean([(O[s][idx].argmax(1)!=y[idx]) for s in range(3)],0)
d = pd.DataFrame(dict(style=man['style'].values[idx], err=err, group=man.group.values[idx]))
cw = (meta.crop_x1.astype(float)-meta.crop_x0.astype(float)).values; ch = (meta.crop_y1.astype(float)-meta.crop_y0.astype(float)).values
d['aspect'] = (cw/np.maximum(ch,1))[idx]
d['shape'] = pd.cut(d.aspect, [0,0.8,1.5,3,100], labels=['tall<0.8','squareish','wide1.5-3','strip>3'])
print(d.groupby('shape', observed=True).err.agg(['mean','count']).round(3).to_string())
print(d[d['style']=='Nasta'+chr(39)+'liq'].groupby('shape', observed=True).err.agg(['mean','count']).round(3).to_string())
gs = d.groupby('group').agg(n=('err','size'), e=('err','mean')); big = gs[gs.n>=15].sort_values('e',ascending=False); print(big.round(3).head(8).to_string())
print('small groups (n<=3) error', round(float(d[d.group.map(gs.n)<=3].err.mean()),3), ' large groups (n>=15)', round(float(d[d.group.map(gs.n)>=15].err.mean()),3))
w = d.assign(image=man.image_id.values[idx]); w['pred'] = [classes[i] for i in np.round(np.mean([O[s][idx].argmax(1) for s in range(3)],0)).astype(int)]
bad = w[w.err==1.0]; print('images wrong in all 3 seeds:', len(bad), 'of', len(w)); print(bad.groupby(['style','pred']).size().sort_values(ascending=False).head(8).to_string())
bad.to_csv(W+'/errors_all_seeds.csv', index=False)
def nll(T, P, ys): lp = np.log(np.clip(P,1e-9,1))/T; lp = lp - lp.max(1,keepdims=True); lp = lp - np.log(np.exp(lp).sum(1,keepdims=True)); return -lp[np.arange(len(ys)), ys].mean()
def ece(P, ys, nb=15):
    c = P.max(1); a = (P.argmax(1)==ys); b = np.minimum((c*nb).astype(int), nb-1); e=0
    for i in range(nb):
        m = b==i
        if m.any(): e += m.mean()*abs(a[m].mean()-c[m].mean())
    return e
def temper(P,T): lp = np.log(np.clip(P,1e-9,1))/T; lp -= lp.max(1,keepdims=True); q = np.exp(lp); return q/q.sum(1,keepdims=True)
Pall = np.vstack([O[s][idx] for s in range(3)]); yall = np.concatenate([y[idx]]*3)
T = minimize_scalar(lambda t: nll(t,Pall,yall), bounds=(0.2,10), method='bounded').x
print('T =', round(T,3), 'ECE raw %.3f -> scaled %.3f ; NLL raw %.3f -> %.3f' % (ece(Pall,yall), ece(temper(Pall,T),yall), nll(1,Pall,yall), nll(T,Pall,yall)))
T01 = minimize_scalar(lambda t: nll(t,np.vstack([O[0][idx],O[1][idx]]),np.concatenate([y[idx]]*2)), bounds=(0.2,10), method='bounded').x
print('cross-check T(seeds 0-1) =', round(T01,3), 'seed 2 ECE %.3f -> %.3f' % (ece(O[2][idx],y[idx]), ece(temper(O[2][idx],T01),y[idx])))
Pc = temper(Pall,T); conf = Pc.max(1); order = np.argsort(-conf); ok = (Pc.argmax(1)==yall)
for cov in [1.0,0.9,0.8,0.7,0.6,0.5]:
    n = int(cov*len(order)); sel = order[:n]; print(cov, round(ok[sel].mean(),3), round(f1_score(yall[sel], Pc.argmax(1)[sel], average='macro'),3), 'min conf', round(conf[sel].min(),2))
json.dump(dict(T=float(T)), open(W+'/temperature_dinov2b.json','w'))
```

## 7. Near-duplicate check across the holdout boundary (frozen DINOv2-base CLS embeddings, cosine)
```python
import numpy as np, pandas as pd
W='/content/work'
man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
F = np.load(W+'/feats_facebook_dinov2-base.npy')[:, :768]; F = F/np.linalg.norm(F,axis=1,keepdims=True)
ho = np.where(man.holdout.values==1)[0]; de = np.where(man.holdout.values==0)[0]
S = F[ho] @ F[de].T; j = S.argmax(1); mx = S.max(1)
Sd = F[de] @ F[de].T; g = man.group.values[de]; Sd[g[:,None]==g[None,:]] = -1; mxd = Sd.max(1)
print(np.round(np.quantile(mx,[.5,.9,.95,.99,1.0]),3), np.round(np.quantile(mxd,[.5,.9,.95,.99,1.0]),3))
pd.DataFrame(dict(holdout=man.image_id.values[ho], nearest_dev=man.image_id.values[de[j]], cos=mx)).to_csv(W+'/holdout_nn_cosine.csv', index=False)
```
Rule fixed before the holdout run: primary result = all 241 holdout images; sensitivity = also report without holdout images whose nearest dev image has cosine >= 0.95 (5 images).

## 8. Corruption robustness (DINOv2-base ft, seed-0 folds, retrained per fold; corruption applied to the held-out fold only)
Conditions: clean; Gaussian blur sigma 1.0, 1.5, 3.0; Gaussian noise sd 0.05, 0.1, 0.2 (fixed generator seed 7); JPEG quality 50, 20, 10; contrast factor 0.7, 0.5, 0.3. Training identical to colab_03 section 5 (8 epochs, last 4 blocks, balanced sampling, light augmentation). Output cv_robustness.csv, log rob.log.
```python
import os, io, time, threading, traceback, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF
W='/content/work'
if 'JOB_ROB' in globals() and JOB_ROB.is_alive():
    print('already running')
else:
    logr=open(W+'/rob.log','a')
    def Lr(*a): print(*a, file=logr, flush=True)
    def job_rob():
        try:
            from sklearn.metrics import f1_score
            from transformers import AutoModel
            man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
            classes = sorted(man['style'].unique()); cidx = {c:i for i,c in enumerate(classes)}
            y = np.array([cidx[s] for s in man['style']]); devm = man.holdout.values==0
            fo = pd.to_numeric(man['fold_s0'], errors='coerce').fillna(-1).astype(int).values
            arr = np.load(W+'/img224.npy'); dev='cuda'
            X = torch.from_numpy(arr).to(dev).permute(0,3,1,2).contiguous(); yt = torch.from_numpy(y).to(dev)
            gk = torch.tensor([1,4,6,4,1],device=dev,dtype=torch.float32); gk = (gk[:,None]*gk[None,:]); gk = (gk/gk.sum()).view(1,1,5,5).repeat(3,1,1,1)
            mean = torch.tensor([0.485,0.456,0.406],device=dev).view(1,3,1,1); std = torch.tensor([0.229,0.224,0.225],device=dev).view(1,3,1,1)
            def prep(xb, aug):
                x = xb.float()/255; n = x.shape[0]
                if aug:
                    u = lambda: torch.empty(n,1,1,1,device=dev).uniform_(0.8,1.2)
                    x = x*u(); mu = x.mean((1,2,3),keepdim=True); x = (x-mu)*u()+mu; g = x.mean(1,keepdim=True); x = (x-g)*u()+g; x = x.clamp(0,1)
                    mk = lambda: (torch.rand(n,1,1,1,device=dev)<0.15)
                    x = torch.where(mk(), x.mean(1,keepdim=True).expand_as(x), x)
                    x = torch.where(mk(), F.conv2d(x, gk, padding=2, groups=3), x)
                    x = torch.where(mk(), x + 0.02*torch.randn_like(x), x); x = x.clamp(0,1)
                return (x-mean)/std
            def corrupt(xb, kind, lvl):
                x = xb.float()/255
                if kind=='clean': return x
                if kind=='blur': return TF.gaussian_blur(x, kernel_size=2*int(np.ceil(3*lvl))+1, sigma=lvl)
                if kind=='noise': g = torch.Generator(device=dev); g.manual_seed(7); return (x + lvl*torch.randn(x.shape, device=dev, generator=g)).clamp(0,1)
                if kind=='contrast': mu = x.mean((1,2,3),keepdim=True); return ((x-mu)*lvl+mu).clamp(0,1)
                if kind=='jpeg':
                    outs=[]
                    for im in (x*255).byte().permute(0,2,3,1).cpu().numpy():
                        b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=int(lvl)); outs.append(np.asarray(Image.open(io.BytesIO(b.getvalue())).convert('RGB')))
                    return torch.from_numpy(np.stack(outs)).to(dev).permute(0,3,1,2).float()/255
            conds = [('clean',0)] + [('blur',1.0),('blur',1.5),('blur',3.0),('noise',0.05),('noise',0.1),('noise',0.2),('jpeg',50),('jpeg',20),('jpeg',10),('contrast',0.7),('contrast',0.5),('contrast',0.3)]
            out_csv = W+'/cv_robustness.csv'; done = set()
            if os.path.exists(out_csv):
                d0 = pd.read_csv(out_csv); done = set(d0.fold)
            EP = 8
            for k in range(5):
                if k in done: continue
                torch.manual_seed(k); np.random.seed(k)
                te_idx = np.where(devm & (fo==k))[0]; tr_idx = np.where(devm & (fo!=k) & (fo>=0))[0]
                bb = AutoModel.from_pretrained('facebook/dinov2-base').to(dev)
                f = lambda x: (lambda h: torch.cat([h[:,0], h[:,1:].mean(1)],1))(bb(pixel_values=x).last_hidden_state)
                for p in bb.parameters(): p.requires_grad = False
                tp = [p for l in bb.encoder.layer[-4:] for p in l.parameters()] + list(bb.layernorm.parameters())
                for p in tp: p.requires_grad = True
                head = nn.Sequential(nn.Dropout(0.1), nn.Linear(1536, 6)).to(dev)
                cnt = np.bincount(y[tr_idx], minlength=6); sw = (1.0/cnt)[y[tr_idx]]; sw = sw/sw.sum()
                opt = torch.optim.AdamW([{'params': tp, 'lr': 2e-5}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
                steps = EP*int(np.ceil(len(tr_idx)/32)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5,1e-3], total_steps=steps, pct_start=0.15)
                scaler = torch.amp.GradScaler(); bb.eval()
                for ep in range(EP):
                    head.train(); idx = np.random.choice(tr_idx, len(tr_idx), p=sw)
                    for i in range(0, len(idx), 32):
                        b = torch.from_numpy(idx[i:i+32]).to(dev)
                        with torch.autocast('cuda', dtype=torch.float16): o = head(f(prep(X[b], True)))
                        loss = F.cross_entropy(o.float(), yt[b]); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                        if sched.last_epoch < steps-1: sched.step()
                head.eval(); rows=[]
                for kind, lvl in conds:
                    ps=[]
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                        for i in range(0, len(te_idx), 64):
                            xb = X[torch.from_numpy(te_idx[i:i+64]).to(dev)]; ps.append(head(f((corrupt(xb, kind, lvl)-mean)/std)).float().argmax(1).cpu().numpy())
                    p = np.concatenate(ps); yy = y[te_idx]
                    rows.append(dict(cond=kind, level=lvl, fold=k, macroF1=f1_score(yy,p,average='macro'), acc=(p==yy).mean(), n=len(yy)))
                pd.DataFrame(rows).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
                Lr('done fold', k); del bb, f, head, opt, tp; torch.cuda.empty_cache()
        except Exception:
            Lr(traceback.format_exc())
    JOB_ROB = threading.Thread(target=job_rob, daemon=True); JOB_ROB.start()
```
Note: the fold seeds in this script are torch.manual_seed(1000*0+k) in the original run; the line above is equivalent for seed 0 folds apart from writing 1000*0+k as k.

## 9. One-shot holdout run (train on all 1,011 dev images, score the 241 holdout images once)
Models: DINOv2-base ft and CLIP ViT-B/16 ft (settings of colab_03 section 5, 8 epochs, 3 seeds: torch/numpy seed 5000+seed), ResNet18 config C + layer4 (colab_03 section 4: 8 + 10 epochs, balanced sampling + aug, 3 seeds), HOG+LinearSVM and metadata random forest (one fit each). Asserts that train and holdout share no group. Outputs holdout_final.json and holdout_probs_<model>_s<seed>.npy. The code is the same training functions as colab_03 (sections 4 and 5), with tr_idx = all dev images and the evaluation images = holdout, as in this specification:
```python
# per model/seed: P = train_fn(seed)  -> softmax probabilities on the 241 holdout images
# score(): macroF1, balanced accuracy, accuracy -> holdout_final.json (never re-scored: skip if str(seed) already in the file)
# assert len(tr_idx)==1011 and len(ho_idx)==241 and not (set(group[tr_idx]) & set(group[ho_idx]))
```
(The full script text of this cell is long and mirrors colab_03; the only differences are the training/evaluation index sets, the seed offset 5000, the single-pass scoring file and the HOG/metadata fits on dev only.)

## 10. Holdout summary (bootstrap over groups, calibration with T from dev, abstention thresholds from dev, sensitivity)
Resample the holdout's groups with replacement (2,000 times), recompute each seed's macro-F1 on the resample, average over the 3 seeds; paired differences use the same resample for both models. Calibration: apply T = 1.534 (fitted on dev out-of-fold probabilities, section 6) to each seed's holdout probabilities; ECE with 15 bins. Abstention thresholds on the calibrated confidence (0.60, 0.76, 0.85, 0.90) were read from the dev curve (about 90%, 80%, 70%, 60% dev coverage) before applying them to the holdout.
