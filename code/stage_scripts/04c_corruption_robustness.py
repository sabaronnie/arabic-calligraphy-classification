# Extracted from colab_docs/colab_04_analysis_robustness_final_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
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
