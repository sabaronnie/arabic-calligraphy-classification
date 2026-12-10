# Colab code, step 3: frozen features, linear probes, metadata baseline

Both scripts run in a background thread (the browser REPL times out after about 45 s) and write progress to a log file. Do not launch a script twice; a second copy runs in parallel and slows everything.

## 3a. Feature extraction (letterboxed 224x224 crops, 6 backbones) -> /content/work/feats_*.npy
Output files: feats_resnet50.tv_in1k.npy, feats_convnext_tiny.fb_in1k.npy, feats_vit_base_patch16_224.augreg_in21k_ft_in1k.npy, feats_facebook_dinov2-small.npy, feats_facebook_dinov2-base.npy (CLS + mean patch tokens concatenated), feats_openai_clip-vit-base-patch16.npy. About 30 s per backbone on the T4.
```python
import os, sys, json, time, threading, traceback, numpy as np, pandas as pd, torch
from PIL import Image
W='/content/work'
log=open(W+'/feat.log','w')
def L(*a): print(*a, file=log, flush=True)
def job():
    man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
    def path(i):
        for c in (i+'.png', i.replace('/','_')+'.png', os.path.splitext(i)[0]+'.png'):
            if os.path.exists(W+'/crops/'+c): return W+'/crops/'+c
        raise FileNotFoundError(i)
    paths=[path(i) for i in man.image_id]
    dev = 'cuda'
    def load(p, mean, std, S=224):
        im = Image.open(p).convert('RGB'); w,h = im.size; s = S/max(w,h)
        im = im.resize((max(1,round(w*s)), max(1,round(h*s))), Image.BICUBIC)
        can = Image.new('RGB',(S,S),tuple(int(255*m) for m in mean)); can.paste(im,((S-im.size[0])//2,(S-im.size[1])//2))
        a = (np.asarray(can,dtype=np.float32)/255 - np.array(mean,dtype=np.float32))/np.array(std,dtype=np.float32)
        return torch.from_numpy(a.transpose(2,0,1))
    IMN=((0.485,0.456,0.406),(0.229,0.224,0.225)); CLP=((0.4815,0.4578,0.4082),(0.2686,0.2613,0.2758))
    import timm
    from transformers import AutoModel, CLIPModel
    def mk(name):
        if name.startswith('timm:'):
            m = timm.create_model(name[5:], pretrained=True, num_classes=0).eval().to(dev); return (lambda x: m(x)), IMN
        if name.startswith('dino:'):
            m = AutoModel.from_pretrained(name[5:]).eval().to(dev)
            def f(x):
                h = m(pixel_values=x).last_hidden_state; return torch.cat([h[:,0], h[:,1:].mean(1)],1)
            return f, IMN
        if name.startswith('clip:'):
            m = CLIPModel.from_pretrained(name[5:]).eval().to(dev)
            # newer transformers returns an output object, hence the tensor check
            return (lambda x: (lambda o: o if torch.is_tensor(o) else (o.image_embeds if getattr(o,'image_embeds',None) is not None else o.pooler_output))(m.get_image_features(pixel_values=x))), CLP
    names = ['timm:resnet50.tv_in1k','timm:convnext_tiny.fb_in1k','timm:vit_base_patch16_224.augreg_in21k_ft_in1k','dino:facebook/dinov2-small','dino:facebook/dinov2-base','clip:openai/clip-vit-base-patch16']
    for nm in names:
        out = W+'/feats_'+nm.split(':')[1].replace('/','_')+'.npy'
        if os.path.exists(out): continue
        f, (mean,std) = mk(nm); fs=[]
        with torch.no_grad():
            for i in range(0,len(paths),32):
                x = torch.stack([load(p,mean,std) for p in paths[i:i+32]]).to(dev)
                with torch.autocast('cuda',dtype=torch.float16): z = f(x)
                fs.append(z.float().cpu().numpy())
        np.save(out, np.concatenate(fs)); del f; torch.cuda.empty_cache()
threading.Thread(target=job, daemon=True).start()
```

## 3b. Grouped-CV linear probes + metadata-only baseline -> cv_frozen_probe.csv
Logistic regression (StandardScaler, C=0.1, class_weight balanced, max_iter 3000) on each feature file; metadata baseline = random forest (300 trees, balanced) on width, height, aspect ratio, log pixels and mean/std RGB of a 64x64 copy of the crop. Folds: dev images only, seeds 0-2, 5 folds each (the fold column is '' for holdout rows, hence the to_numeric/fillna step).
```python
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
```
Paired differences were computed from cv_frozen_probe.csv by pivoting macroF1 on (seed, fold), taking differences between two models and bootstrapping the mean of the 15 differences (5,000 resamples, seed 0). Note: this resamples folds, not groups; the fold results overlap across seeds, so intervals are slightly optimistic.
