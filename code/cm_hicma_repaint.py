import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
cl=["Diwani","Kufic","Naskh","Nasta'liq","Ruq'ah","Thuluth"]
R={"Baseline (no HICMA)":[[508,1,0,2,4,76],[0,175,2,0,1,11],[6,3,171,8,6,58],[14,0,5,109,0,13],[4,0,8,3,142,23],[88,2,24,3,4,1559]],
"+ repainted HICMA (Diwani, Naskh, Thuluth)":[[512,0,0,5,3,71],[1,173,6,0,0,9],[10,3,181,3,3,52],[16,0,9,106,1,9],[9,0,15,6,137,13],[95,3,49,5,9,1519]],
"+ repainted HICMA (Diwani, Naskh only)":[[510,0,0,5,7,69],[2,173,4,0,1,9],[9,3,179,4,4,53],[11,0,7,108,1,14],[3,0,13,6,137,21],[75,1,40,2,5,1557]]}
f1={"Baseline (no HICMA)":0.8499,"+ repainted HICMA (Diwani, Naskh, Thuluth)":0.8340,"+ repainted HICMA (Diwani, Naskh only)":0.8438}
fig,ax=plt.subplots(1,3,figsize=(21,8.2))
for a,(n,m) in zip(ax,R.items()):
    m=np.array(m); r=m/m.sum(1,keepdims=True)
    a.imshow(r,cmap='Blues',vmin=0,vmax=1)
    for i in range(6):
        for j in range(6):
            a.text(j,i,f"{r[i,j]*100:.0f}%\n({m[i,j]})",ha='center',va='center',fontsize=9,color='white' if r[i,j]>0.55 else 'black')
    a.set_xticks(range(6)); a.set_xticklabels(cl,rotation=35,ha='right'); a.set_yticks(range(6)); a.set_yticklabels(cl)
    a.set_xlabel('Predicted'); a.set_ylabel('True'); a.set_title(f"{n}\nmacro-F1 {f1[n]:.4f}",fontsize=11)
fig.suptitle("Out-of-fold confusion matrices on the 1,011 dev images (3 seeds pooled; rows add to 100%, counts in brackets)",fontsize=13,y=0.985)
plt.tight_layout(rect=(0,0,1,0.94)); plt.savefig('/mnt/user-data/outputs/confusion_hicma_repaint.png',dpi=110,bbox_inches='tight')
