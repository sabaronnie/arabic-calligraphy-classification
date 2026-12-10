# Extracted from colab_docs/colab_04_analysis_robustness_final_code.md. Colab cell code: needs /content/work with the files that step lists; run in a Colab T4 notebook cell.
import numpy as np, pandas as pd
W='/content/work'
man = pd.read_csv(W+'/manifest_frozen.csv', keep_default_na=False)
F = np.load(W+'/feats_facebook_dinov2-base.npy')[:, :768]; F = F/np.linalg.norm(F,axis=1,keepdims=True)
ho = np.where(man.holdout.values==1)[0]; de = np.where(man.holdout.values==0)[0]
S = F[ho] @ F[de].T; j = S.argmax(1); mx = S.max(1)
Sd = F[de] @ F[de].T; g = man.group.values[de]; Sd[g[:,None]==g[None,:]] = -1; mxd = Sd.max(1)
print(np.round(np.quantile(mx,[.5,.9,.95,.99,1.0]),3), np.round(np.quantile(mxd,[.5,.9,.95,.99,1.0]),3))
pd.DataFrame(dict(holdout=man.image_id.values[ho], nearest_dev=man.image_id.values[de[j]], cos=mx)).to_csv(W+'/holdout_nn_cosine.csv', index=False)
