# Extracted from colab_docs/colab_03_finetune_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
import os, time, threading, traceback, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
W='/content/work'
if 'JOB_VIT' in globals() and JOB_VIT.is_alive():
    print('already running')
else:
    logv=open(W+'/vit.log','a')
    def Lv(*a): print(*a, file=logv, flush=True)
    def job_vit():
        try:
            from sklearn.metrics import f1_score, balanced_accuracy_score
            from transformers import AutoModel, CLIPModel
            man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
            classes = sorted(man['style'].unique()); cidx = {c:i for i,c in enumerate(classes)}
            y = np.array([cidx[s] for s in man['style']]); devm = man.holdout.values==0
            folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
            arr = np.load(W+'/img224.npy'); dev='cuda'
            X = torch.from_numpy(arr).to(dev).permute(0,3,1,2).contiguous(); yt = torch.from_numpy(y).to(dev)
            gk = torch.tensor([1,4,6,4,1],device=dev,dtype=torch.float32); gk = (gk[:,None]*gk[None,:]); gk = (gk/gk.sum()).view(1,1,5,5).repeat(3,1,1,1)
            def prep(xb, aug, mean, std):
                x = xb.float()/255; n = x.shape[0]
                if aug:
                    u = lambda: torch.empty(n,1,1,1,device=dev).uniform_(0.8,1.2)
                    x = x*u(); mu = x.mean((1,2,3),keepdim=True); x = (x-mu)*u()+mu; g = x.mean(1,keepdim=True); x = (x-g)*u()+g; x = x.clamp(0,1)
                    mk = lambda: (torch.rand(n,1,1,1,device=dev)<0.15)
                    x = torch.where(mk(), x.mean(1,keepdim=True).expand_as(x), x)
                    x = torch.where(mk(), F.conv2d(x, gk, padding=2, groups=3), x)
                    x = torch.where(mk(), x + 0.02*torch.randn_like(x), x); x = x.clamp(0,1)
                return (x-mean)/std
            IMN = (torch.tensor([0.485,0.456,0.406],device=dev).view(1,3,1,1), torch.tensor([0.229,0.224,0.225],device=dev).view(1,3,1,1))
            CLP = (torch.tensor([0.4815,0.4578,0.4082],device=dev).view(1,3,1,1), torch.tensor([0.2686,0.2613,0.2758],device=dev).view(1,3,1,1))
            NTR = 4
            def build(name):
                if name=='dinov2b':
                    bb = AutoModel.from_pretrained('facebook/dinov2-base').to(dev); layers = bb.encoder.layer; extra = list(bb.layernorm.parameters())
                    f = lambda x: (lambda h: torch.cat([h[:,0], h[:,1:].mean(1)],1))(bb(pixel_values=x).last_hidden_state); d = 1536; norm = IMN
                else:
                    c = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev); vm = c.vision_model; layers = vm.encoder.layers; extra = list(vm.post_layernorm.parameters()) + list(c.visual_projection.parameters())
                    bb = c; f = lambda x: c.visual_projection(vm(pixel_values=x).pooler_output); d = 512; norm = CLP
                for p in bb.parameters(): p.requires_grad = False
                tp = [p for l in layers[-NTR:] for p in l.parameters()] + extra
                for p in tp: p.requires_grad = True
                head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 6)).to(dev)
                return bb, f, head, tp, norm
            out_csv = W+'/cv_vit_ft.csv'; done = set()
            if os.path.exists(out_csv):
                d0 = pd.read_csv(out_csv); done = set(zip(d0.config, d0.seed, d0.fold))
            EP = 8
            for name in ['dinov2b','clipb16']:
                for s in range(3):
                    for k in range(5):
                        cn = name+'_ft'+str(NTR)
                        if (cn, s, k) in done: continue
                        t0 = time.time(); torch.manual_seed(1000*s+k); np.random.seed(1000*s+k)
                        te_idx = np.where(devm & (folds[s]==k))[0]; tr_idx = np.where(devm & (folds[s]!=k) & (folds[s]>=0))[0]
                        bb, f, head, tp, (mean, std) = build(name)
                        cnt = np.bincount(y[tr_idx], minlength=6); sw = (1.0/cnt)[y[tr_idx]]; sw = sw/sw.sum()
                        opt = torch.optim.AdamW([{'params': tp, 'lr': 2e-5}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
                        steps = EP*int(np.ceil(len(tr_idx)/32)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5,1e-3], total_steps=steps, pct_start=0.15)
                        scaler = torch.amp.GradScaler(); bb.eval()
                        for ep in range(EP):
                            head.train(); idx = np.random.choice(tr_idx, len(tr_idx), p=sw)
                            for i in range(0, len(idx), 32):
                                b = torch.from_numpy(idx[i:i+32]).to(dev)
                                with torch.autocast('cuda', dtype=torch.float16): o = head(f(prep(X[b], True, mean, std)))
                                loss = F.cross_entropy(o.float(), yt[b]); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                                if sched.last_epoch < steps-1: sched.step()
                        head.eval(); ps = []
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                            for i in range(0, len(te_idx), 64): ps.append(torch.softmax(head(f(prep(X[torch.from_numpy(te_idx[i:i+64]).to(dev)], False, mean, std))).float(),1).cpu().numpy())
                        P = np.concatenate(ps); p = P.argmax(1); yy = y[te_idx]
                        pd.DataFrame([dict(config=cn, stage='-', seed=s, fold=k, macroF1=f1_score(yy,p,average='macro'), balacc=balanced_accuracy_score(yy,p), acc=(p==yy).mean(), secs=round(time.time()-t0,1))]).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
                        np.save(W+'/oof_%s_s%d_f%d.npy' % (cn, s, k), P)
                        del bb, f, head, opt, tp; torch.cuda.empty_cache()
        except Exception:
            Lv(traceback.format_exc())
    JOB_VIT = threading.Thread(target=job_vit, daemon=True); JOB_VIT.start()
