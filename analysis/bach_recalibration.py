"""Label-light recalibration of the BACH operating point (sensitivity analysis, Table 16).

For every model instance of Table 15 (pre-specified pipeline, short side 224 px), a calibration
subset of 20, 40 or 80 BACH images (equal numbers per class) is drawn 500 times; on it either the
Youden threshold ("you") or a single logit offset fitted by maximum likelihood ("int", threshold 0.5)
is estimated, and sensitivity, specificity and balanced accuracy are computed on the remaining
images. "oracle" is the Youden threshold on all 400 images (unattainable reference). The AUC is
unchanged by both adjustments. Runs on CPU in about 1.5 minutes.

Usage:
  REV=results_revision OUT_DIR=analysis/revision_outputs python analysis/bach_recalibration.py
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.optimize import minimize_scalar
R=os.path.join(os.environ.get('REV','results_revision'),'external')
OUT=os.path.join(os.environ.get('OUT_DIR','analysis/revision_outputs'),'bach_recalibration_results.csv')
a=pd.read_csv(os.path.join(R,'bach_seeds.csv')); b=pd.read_csv(os.path.join(R,'bach_foundation_allfolds.csv')); b=b[b.scale==224]
d=pd.concat([a,b]); d['inst']=d.model+'|'+d.fold.astype(str)+'|'+d.seed.astype(str)
order=['Baseline CNN','ResNet-50','EfficientNetV2-B0','ConvNeXt-T','ViT-S/16','Swin-T','Phikon (linear probe)','Phikon-v2 (linear probe)','UNI (linear probe)','CONCH (linear probe)']
names=sorted(d.name.unique()); 
P={}; 
for inst,g in d.groupby('inst'):
    g=g.set_index('name').loc[names]; P[inst]=g.prob.values; y=g.y.values; cls=g.cls.values
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def ops(p,y,t):
    pr=p>=t; se=pr[y==1].mean(); sp=(~pr[y==0]).mean(); return se,sp,(se+sp)/2
def youden(p,y):
    f,t,th=roc_curve(y,p); i=np.argmax(t-f); return th[i]
def intercept(p,y):
    z=logit(p)
    nll=lambda c: -np.mean(y*np.log(1/(1+np.exp(-(z+c))))+(1-y)*np.log(1-1/(1+np.exp(-(z+c)))+1e-12))
    c=minimize_scalar(nll,bounds=(-20,20),method='bounded').x
    return 1/(1+np.exp(c))  # threshold equivalent: sigmoid(z+c)>=.5 <=> p>=sigmoid(-c)
rng=np.random.default_rng(2026); ND=500
idx_by_cls={c:np.where(cls==c)[0] for c in ['Normal','Benign','InSitu','Invasive']}
draws={}
for ncal in [20,40,80]:
    k=ncal//4; L=[]
    for _ in range(ND):
        cal=np.concatenate([rng.choice(v,k,replace=False) for v in idx_by_cls.values()])
        m=np.ones(len(y),bool); m[cal]=False; L.append((cal,m))
    draws[ncal]=L
rows=[]
for mod in order:
    insts=[i for i in P if i.split('|')[0]==mod]
    base=np.array([ops(P[i],y,0.5) for i in insts]); auc=np.mean([roc_auc_score(y,P[i]) for i in insts])
    rec={'model':mod,'n':len(insts),'auc':auc,'se05':base[:,0].mean()*100,'sp05':base[:,1].mean()*100,'ba05':base[:,2].mean()*100}
    for ncal in [20,40,80]:
        for meth,fn in [('you',youden),('int',intercept)]:
            per=[]  # per draw mean over instances
            for cal,m in draws[ncal]:
                v=[ops(P[i][m],y[m],fn(P[i][cal],y[cal])) for i in insts]
                per.append(np.mean(v,0))
            per=np.array(per)*100
            rec[f'{meth}{ncal}_ba']=per[:,2].mean(); rec[f'{meth}{ncal}_ba_lo']=np.percentile(per[:,2],2.5); rec[f'{meth}{ncal}_ba_hi']=np.percentile(per[:,2],97.5)
            rec[f'{meth}{ncal}_se']=per[:,0].mean(); rec[f'{meth}{ncal}_sp']=per[:,1].mean()
    # oracle: Youden on all 400 (upper bound)
    rec['oracle_ba']=np.mean([ops(P[i],y,youden(P[i],y))[2] for i in insts])*100
    rows.append(rec); print(mod, {k:round(v,1) if isinstance(v,float) else v for k,v in rec.items() if k in ['auc','sp05','ba05','you40_ba','you40_se','you40_sp','int40_ba','int40_se','int40_sp','you20_ba','you80_ba','oracle_ba']},flush=True)
pd.DataFrame(rows).to_csv(OUT,index=False); print('wrote',OUT)
