"""C1 leakage-inflation run: DINOv2 baseline with ungrouped stratified CV.

Run in the existing Colab T4 environment after the baseline data prep:
    %run /content/03c_leakage_inflation_c1.py

Requires /content/work/manifest_frozen.csv and img224.npy. Outputs are kept
separate from grouped-CV artifacts: cv_vit_ft_leakage_c1.csv and
oof_dinov2b_ft4_leakage_c1_s<seed>_f<fold>.npy.
"""
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel

W = os.environ.get('WORK_DIR', '/content/work')
OUT = os.path.join(W, 'cv_vit_ft_leakage_c1.csv')
SEEDS = (0, 1, 2)
EPOCHS = 8
DEVICE = 'cuda'

if not torch.cuda.is_available():
    raise RuntimeError('C1 expects a CUDA GPU (Colab T4).')

manifest = pd.read_csv(os.path.join(W, 'manifest_frozen.csv'), keep_default_na=False)
classes = sorted(manifest['style'].unique())
class_to_idx = {name: i for i, name in enumerate(classes)}
y = np.array([class_to_idx[name] for name in manifest['style']])
dev_idx = np.flatnonzero(manifest['holdout'].to_numpy() == 0)
dev_y = y[dev_idx]
images = np.load(os.path.join(W, 'img224.npy'))
if len(images) != len(manifest):
    raise ValueError('img224.npy rows do not match manifest_frozen.csv')
X = torch.from_numpy(images).to(DEVICE).permute(0, 3, 1, 2).contiguous()
yt = torch.from_numpy(y).to(DEVICE)

gk = torch.tensor([1, 4, 6, 4, 1], device=DEVICE, dtype=torch.float32)
gk = gk[:, None] * gk[None, :]
gk = (gk / gk.sum()).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def prep(xb, augment):
    x = xb.float() / 255
    n = x.shape[0]
    if augment:
        u = lambda: torch.empty(n, 1, 1, 1, device=DEVICE).uniform_(0.8, 1.2)
        x = x * u()
        mu = x.mean((1, 2, 3), keepdim=True)
        x = (x - mu) * u() + mu
        gray = x.mean(1, keepdim=True)
        x = (x - gray) * u() + gray
        x = x.clamp(0, 1)
        mask = lambda: torch.rand(n, 1, 1, 1, device=DEVICE) < 0.15
        x = torch.where(mask(), x.mean(1, keepdim=True).expand_as(x), x)
        x = torch.where(mask(), F.conv2d(x, gk, padding=2, groups=3), x)
        x = torch.where(mask(), x + 0.02 * torch.randn_like(x), x).clamp(0, 1)
    return (x - mean) / std

def build_model():
    backbone = AutoModel.from_pretrained('facebook/dinov2-base').to(DEVICE)
    layers = backbone.encoder.layer
    trainable = [p for layer in layers[-4:] for p in layer.parameters()]
    trainable += list(backbone.layernorm.parameters())
    for p in backbone.parameters():
        p.requires_grad = False
    for p in trainable:
        p.requires_grad = True
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(1536, 6)).to(DEVICE)
    return backbone, head, trainable

def features(backbone, pixels):
    h = backbone(pixel_values=pixels).last_hidden_state
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)

rows = []
done = set()
if os.path.exists(OUT):
    previous = pd.read_csv(OUT)
    done = set(zip(previous.seed.astype(int), previous.fold.astype(int)))
for seed in SEEDS:
    # Plain StratifiedKFold over dev only; group labels are intentionally unused.
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(dev_idx)), dev_y))
    for fold, (tr_local, te_local) in enumerate(splits):
        if (seed, fold) in done:
            continue
        train_idx, test_idx = dev_idx[tr_local], dev_idx[te_local]
        t0 = time.time()
        torch.manual_seed(1000 * seed + fold)
        np.random.seed(1000 * seed + fold)
        backbone, head, trainable = build_model()

        counts = np.bincount(y[train_idx], minlength=6)
        weights = (1.0 / counts)[y[train_idx]]
        weights = weights / weights.sum()
        opt = torch.optim.AdamW([
            {'params': trainable, 'lr': 2e-5},
            {'params': head.parameters(), 'lr': 1e-3},
        ], weight_decay=0.05)
        steps = EPOCHS * int(np.ceil(len(train_idx) / 32))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[2e-5, 1e-3], total_steps=steps, pct_start=0.15)
        scaler = torch.amp.GradScaler('cuda')
        backbone.eval()
        for _epoch in range(EPOCHS):
            head.train()
            sampled = np.random.choice(train_idx, len(train_idx), p=weights)
            for start in range(0, len(sampled), 32):
                batch = torch.as_tensor(sampled[start:start + 32], device=DEVICE)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = head(features(backbone, prep(X[batch], True)))
                loss = F.cross_entropy(logits.float(), yt[batch])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if sched.last_epoch < steps - 1:
                    sched.step()

        head.eval()
        probs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for start in range(0, len(test_idx), 64):
                batch = torch.as_tensor(test_idx[start:start + 64], device=DEVICE)
                probs.append(torch.softmax(head(features(backbone, prep(X[batch], False))).float(), 1).cpu().numpy())
        P = np.concatenate(probs)
        pred = P.argmax(1)
        yy = y[test_idx]
        row = dict(config='dinov2b_ft4_leakage_c1', stage='-', seed=seed, fold=fold,
                   macroF1=f1_score(yy, pred, average='macro'),
                   balacc=balanced_accuracy_score(yy, pred), acc=(pred == yy).mean(),
                   secs=round(time.time() - t0, 1))
        pd.DataFrame([row]).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
        np.save(os.path.join(W, f'oof_dinov2b_ft4_leakage_c1_s{seed}_f{fold}.npy'), P)
        rows.append(row)
        print(row, flush=True)
        del backbone, head, trainable, opt
        torch.cuda.empty_cache()

result = pd.read_csv(OUT)
result = result[result.config == 'dinov2b_ft4_leakage_c1'].drop_duplicates(['seed', 'fold'])
print('\nC1 macro-F1 mean (15 folds):', result.macroF1.mean())
print('C1 macro-F1 SD (15 folds):', result.macroF1.std(ddof=1))
grouped_mean = 0.841  # recorded grouped-CV baseline, seeds 0-2, 15 folds
gap = result.macroF1.mean() - grouped_mean
print('Grouped-CV reference macro-F1:', grouped_mean)
print('Leakage-inflation gap (C1 - grouped):', gap)
