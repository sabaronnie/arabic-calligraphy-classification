# Extracted from colab_docs/colab_04_analysis_robustness_final_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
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
