# Extracted from colab_docs/colab_05_viz_demo_and_accuracy_experiments_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
import numpy as np, pandas as pd
from collections import Counter
W='/content/work'
man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
classes = sorted(man['style'].unique()); cidx={c:i for i,c in enumerate(classes)}
y = np.array([cidx[s] for s in man['style']]); devm = man.holdout.values==0
folds = {s: pd.to_numeric(man['fold_s%d'%s], errors='coerce').fillna(-1).astype(int).values for s in range(3)}
pred = {}
for s in range(3):
    P = np.full((len(man),6), np.nan)
    for k in range(5):
        te = np.where(devm & (folds[s]==k))[0]; P[te] = np.load(W+'/oof_dinov2b_ft4_s%d_f%d.npy' % (s,k))
    pred[s] = P.argmax(1)
rows=[]
for i in np.where(devm)[0]:
    if all(pred[s][i]!=y[i] for s in range(3)):
        c = Counter([pred[s][i] for s in range(3)]).most_common(1)[0]
        rows.append(dict(image=man.image_id.values[i], style=classes[y[i]], pred=classes[c[0]], pred_votes=c[1], seeds_predictions='|'.join(classes[pred[s][i]] for s in range(3))))
pd.DataFrame(rows).to_csv(W+'/errors_all_seeds.csv', index=False)
