# Extracted from colab_docs/colab_02_features_and_probes_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
import os, threading, traceback, numpy as np, pandas as pd
from PIL import Image
W='/content/work'
log=open(W+'/cv3.log','w')
def L(*a): print(*a, file=log, flush=True)
def job():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import f1_score, balanced_accuracy_score
    man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
    meta = pd.read_csv(W+'/meta.csv', keep_default_na=False).set_index('image_id').loc[man.image_id]
    y = man['style'].values; devm = (man.holdout.values==0)
    folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
    def cs(i):
        for c in (i+'.png', i.replace('/','_')+'.png'):
            if os.path.exists(W+'/crops/'+c): p=W+'/crops/'+c
        a = np.asarray(Image.open(p).convert('RGB').resize((64,64)),dtype=np.float32)/255
        return list(a.mean((0,1)))+list(a.std((0,1)))
    col = np.array([cs(i) for i in man.image_id])
    Wd = meta.W.astype(float).values; Hd = meta.H.astype(float).values
    M = np.column_stack([Wd, Hd, Wd/Hd, np.log(Wd*Hd), col]); np.save(W+'/feats_metadata.npy', M)
    models = {'resnet50':'feats_resnet50.tv_in1k.npy','convnext_tiny':'feats_convnext_tiny.fb_in1k.npy','vit_b16_in21k':'feats_vit_base_patch16_224.augreg_in21k_ft_in1k.npy','dinov2_small':'feats_facebook_dinov2-small.npy','dinov2_base':'feats_facebook_dinov2-base.npy','clip_b16':'feats_openai_clip-vit-base-patch16.npy','metadata_only(RF)':'feats_metadata.npy'}
    rows=[]
    for nm, fn in models.items():
        X = np.load(W+'/'+fn)
        for s in range(3):
            fo = folds[s]
            for k in range(5):
                te = devm & (fo==k); tr = devm & (fo!=k) & (fo>=0)
                clf = RandomForestClassifier(300, class_weight='balanced', random_state=0, n_jobs=2) if 'RF' in nm else make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight='balanced'))
                clf.fit(X[tr], y[tr]); p = clf.predict(X[te])
                rows.append(dict(model=nm, seed=s, fold=k, macroF1=f1_score(y[te],p,average='macro'), balacc=balanced_accuracy_score(y[te],p), acc=(p==y[te]).mean()))
    pd.DataFrame(rows).to_csv(W+'/cv_frozen_probe.csv', index=False)
threading.Thread(target=job, daemon=True).start()
