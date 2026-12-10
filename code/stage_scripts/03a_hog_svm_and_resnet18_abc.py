# Extracted from colab_docs/colab_03_finetune_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
import os, time, threading, traceback, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image
W='/content/work'
if 'JOB_FT' in globals() and JOB_FT.is_alive():
    print('already running')
else:
    logf=open(W+'/ft.log','a')
    def L(*a): print(*a, file=logf, flush=True)
    def job_ft():
        try:
            from sklearn.metrics import f1_score, balanced_accuracy_score
            man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
            classes = sorted(man['style'].unique()); cidx = {c:i for i,c in enumerate(classes)}
            y = np.array([cidx[s] for s in man['style']]); devm = man.holdout.values==0
            folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
            cache = W+'/img224.npy'
            if not os.path.exists(cache):
                def path(i):
                    for c in (i+'.png', i.replace('/','_')+'.png'):
                        if os.path.exists(W+'/crops/'+c): return W+'/crops/'+c
                a = np.zeros((len(man),224,224,3),np.uint8)
                for j,i in enumerate(man.image_id):
                    im = Image.open(path(i)).convert('RGB'); w,h = im.size; s = 224/max(w,h)
                    im = im.resize((max(1,round(w*s)),max(1,round(h*s))), Image.BICUBIC)
                    can = Image.new('RGB',(224,224),(124,116,104)); can.paste(im,((224-im.size[0])//2,(224-im.size[1])//2)); a[j]=np.asarray(can)
                np.save(cache,a)
            arr = np.load(cache)
            out_csv = W+'/cv_neural.csv'
            done = set()
            if os.path.exists(out_csv):
                d0 = pd.read_csv(out_csv); done = set(zip(d0.config, d0.seed, d0.fold))
            def log_row(r):
                pd.DataFrame([r]).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            if ('HOG_SVM',0,0) not in done:
                from skimage.feature import hog
                from sklearn.svm import LinearSVC
                from sklearn.preprocessing import StandardScaler
                from sklearn.pipeline import make_pipeline
                gray = [np.asarray(Image.fromarray(a).convert('L').resize((128,128), Image.BILINEAR)) for a in arr]
                H = np.array([hog(g, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2)) for g in gray], dtype=np.float32)
                for s in range(3):
                    for k in range(5):
                        te = devm & (folds[s]==k); tr = devm & (folds[s]!=k) & (folds[s]>=0)
                        clf = make_pipeline(StandardScaler(), LinearSVC(C=0.001, class_weight='balanced', max_iter=5000)); clf.fit(H[tr], y[tr]); p = clf.predict(H[te])
                        log_row(dict(config='HOG_SVM', stage='-', seed=s, fold=k, macroF1=f1_score(y[te],p,average='macro'), balacc=balanced_accuracy_score(y[te],p), acc=(p==y[te]).mean(), secs=0))
            dev = 'cuda'
            X = torch.from_numpy(arr).to(dev).permute(0,3,1,2).contiguous(); yt = torch.from_numpy(y).to(dev)
            mean = torch.tensor([0.485,0.456,0.406],device=dev).view(1,3,1,1); std = torch.tensor([0.229,0.224,0.225],device=dev).view(1,3,1,1)
            gk = torch.tensor([1,4,6,4,1],device=dev,dtype=torch.float32); gk = (gk[:,None]*gk[None,:]); gk = (gk/gk.sum()).view(1,1,5,5).repeat(3,1,1,1)
            def prep(xb, aug):
                x = xb.float()/255; n = x.shape[0]
                if aug:
                    u = lambda: torch.empty(n,1,1,1,device=dev).uniform_(0.8,1.2)
                    x = x*u(); mu = x.mean((1,2,3),keepdim=True); x = (x-mu)*u()+mu; g = x.mean(1,keepdim=True); x = (x-g)*u()+g; x = x.clamp(0,1)
                    mk = lambda: (torch.rand(n,1,1,1,device=dev)<0.15)
                    x = torch.where(mk(), x.mean(1,keepdim=True).expand_as(x), x)
                    x = torch.where(mk(), F.conv2d(x, gk, padding=2, groups=3), x)
                    x = torch.where(mk(), x + 0.02*torch.randn_like(x), x); x = x.clamp(0,1)
                return ((x-mean)/std).contiguous(memory_format=torch.channels_last)
            cfgs = {'A_cw_noaug': dict(aug=False, bal=False), 'B_cw_aug': dict(aug=True, bal=False), 'C_bal_aug': dict(aug=True, bal=True)}
            for s in range(3):
                for k in range(5):
                    te_idx = np.where(devm & (folds[s]==k))[0]; tr_idx = np.where(devm & (folds[s]!=k) & (folds[s]>=0))[0]
                    for cn, cfg in cfgs.items():
                        if (cn+'|s1', s, k) in done: continue
                        t0 = time.time(); torch.manual_seed(1000*s+k); np.random.seed(1000*s+k)
                        m = torchvision.models.resnet18(weights='IMAGENET1K_V1'); m.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(512,6)); m = m.to(dev).to(memory_format=torch.channels_last)
                        for p in m.parameters(): p.requires_grad = False
                        for p in m.fc.parameters(): p.requires_grad = True
                        cnt = np.bincount(y[tr_idx], minlength=6); wts = torch.tensor(len(tr_idx)/(6*cnt), dtype=torch.float32, device=dev)
                        sw = (1.0/cnt)[y[tr_idx]]; sw = sw/sw.sum(); scaler = torch.amp.GradScaler()
                        def run_epochs(opt, n_ep):
                            for _ in range(n_ep):
                                m.eval(); m.fc.train()
                                idx = np.random.choice(tr_idx, len(tr_idx), p=sw) if cfg['bal'] else np.random.permutation(tr_idx)
                                for i in range(0, len(idx), 32):
                                    b = torch.from_numpy(idx[i:i+32]).to(dev)
                                    with torch.autocast('cuda', dtype=torch.float16): o = m(prep(X[b], cfg['aug']))
                                    loss = F.cross_entropy(o.float(), yt[b], weight=None if cfg['bal'] else wts)
                                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                        def evaluate():
                            m.eval(); ps = []
                            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                                for i in range(0, len(te_idx), 64): ps.append(torch.softmax(m(prep(X[torch.from_numpy(te_idx[i:i+64]).to(dev)], False)).float(), 1).cpu().numpy())
                            return np.concatenate(ps)
                        def record(tag, P):
                            p = P.argmax(1); yy = y[te_idx]
                            log_row(dict(config=tag, stage=tag[-2:], seed=s, fold=k, macroF1=f1_score(yy,p,average='macro'), balacc=balanced_accuracy_score(yy,p), acc=(p==yy).mean(), secs=round(time.time()-t0,1)))
                            np.save(W+'/oof_%s_s%d_f%d.npy' % (tag.replace('|','_'), s, k), P)
                        run_epochs(torch.optim.AdamW(m.fc.parameters(), lr=1e-4, weight_decay=1e-4), 8); record(cn+'|s1', evaluate())
                        for p in m.layer4.parameters(): p.requires_grad = True
                        run_epochs(torch.optim.AdamW([{'params': m.layer4.parameters(), 'lr': 1e-5}, {'params': m.fc.parameters(), 'lr': 1e-4}], weight_decay=1e-4), 10); record(cn+'|s2', evaluate())
        except Exception:
            L(traceback.format_exc())
    JOB_FT = threading.Thread(target=job_ft, daemon=True); JOB_FT.start()
