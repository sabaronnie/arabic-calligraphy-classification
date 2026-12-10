# Extracted from colab_docs/colab_02_features_and_probes_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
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
