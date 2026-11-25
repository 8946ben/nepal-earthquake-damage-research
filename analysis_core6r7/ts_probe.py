import os, numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
D=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data")
Q=os.path.join(ROOT,"analysis_core6r7","r6probe"); P=os.path.join(ROOT,"analysis_core6r7","probs")
tr=pd.read_csv(os.path.join(D,"train_values.csv")); lab=pd.read_csv(os.path.join(D,"train_labels.csv")); te=pd.read_csv(os.path.join(D,"test_values.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1; n=len(y); nt=len(te)
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y))
# 1) hill9 variants
for nm in ["blendcal_hill9","blendcal_hill9_plus_ts","blendcal_hill9_plus_ts_w15s","blendcal_hill9_plus_all3"]:
    o=norm(np.load(os.path.join(Q,nm+"_oof.npy")))
    print("%-30s acc=%.5f ll=%.5f"%(nm,(o.argmax(1)==y).mean(),log_loss(y,o,labels=[0,1,2])))
# 2) reconstruct ts_a p1
p1=np.full(n,np.nan); q=np.full(n,np.nan)
for f,(ti,vi) in enumerate(folds):
    a=np.load(os.path.join(Q,"fold%d_ts_a_valp1.npy"%f)).ravel()
    b=np.load(os.path.join(Q,"fold%d_ts_b_valp1.npy"%f)).ravel()
    print("fold",f,"val",len(vi),"a",a.shape,"b",b.shape,"testa",np.load(os.path.join(Q,"fold%d_ts_a_testp1.npy"%f)).shape)
    p1[vi]=a; q[vi]=b
print("nan p1",np.isnan(p1).sum(),"nan q",np.isnan(q).sum())
m=~np.isnan(p1)
print("ts_a p1 AUC(1 vs rest)=%.5f  mean=%.4f"%(roc_auc_score((y[m]==0).astype(int),p1[m]),p1[m].mean()))
# 3-class conversion using core blend conditional 2/3 ratio
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE]); base=O.mean(0)
p1t=np.nanmean([np.load(os.path.join(Q,"fold%d_ts_a_testp1.npy"%f)).ravel() for f in range(5)],axis=0)
q1=np.where(m,np.clip(p1,1e-6,1-1e-6),np.nan)
rest=base[:,1]+base[:,2]
cond=np.where(rest>0,base[:,2]/np.maximum(rest,1e-9),0.5)
spec=np.zeros_like(base); spec[:,0]=p1; spec[:,1]=(1-p1)*(1-cond); spec[:,2]=(1-p1)*cond
print("ts_a 3class(cond from base) acc=%.5f"%((spec.argmax(1)==y).mean()))
# two-stage full (a+b): p2=(1-p1)(1-q), p3=(1-p1)q
ts=np.zeros_like(base); ts[:,0]=p1; ts[:,1]=(1-p1)*(1-q); ts[:,2]=(1-p1)*q
print("ts(a+b) acc=%.5f ll=%.5f"%((ts.argmax(1)==y).mean(),log_loss(y,ts,labels=[0,1,2])))
# correlations with base
for nm,a in [("spec_a",spec),("ts_ab",ts)]:
    cors=[np.corrcoef(a[:,k],base[:,k])[0,1] for k in range(3)]
    print(nm,"corr",np.round(cors,4))
# 4) add as 7th member
for nm,a in [("spec_a",spec),("ts_ab",ts)]:
    p=(base*6+a)/7; print("add7 %-8s acc=%.5f d=%+.5f"%(nm,(p.argmax(1)==y).mean(),(p.argmax(1)==y).mean()-(base.argmax(1)==y).mean()))
# 5) Recalibrate class1 of base with p1 (A-style) nested lambda
ks=np.arange(0,1.01,0.05); best=None
for k in ks:
    p=base.copy(); p[:,0]=(1-k)*p[:,0]+k*p1; 
    # renormalize 2/3
    s=p[:,1]+p[:,2]; p[:,1]*=(1-p[:,0])/np.maximum(s,1e-9); p[:,2]*=(1-p[:,0])/np.maximum(s,1e-9)
    a=(p.argmax(1)==y).mean()
    if best is None or a>best[0]: best=(a,k)
print("A-style p1 recal (full-OOF best)=%.5f k=%.2f"%best)
# nested lambda
ins=[]
for ti,vi in folds:
    bb=None
    for k in ks:
        p=base[ti].copy(); p[:,0]=(1-k)*p[:,0]+k*p1[ti]
        s=p[:,1]+p[:,2]; p[:,1]*=(1-p[:,0])/np.maximum(s,1e-9); p[:,2]*=(1-p[:,0])/np.maximum(s,1e-9)
        a=(p.argmax(1)==y[ti]).mean()
        if bb is None or a>bb[0]: bb=(a,k)
    k=bb[1]; p=base[vi].copy(); p[:,0]=(1-k)*p[:,0]+k*p1[vi]
    s=p[:,1]+p[:,2]; p[:,1]*=(1-p[:,0])/np.maximum(s,1e-9); p[:,2]*=(1-p[:,0])/np.maximum(s,1e-9)
    ins.append((p.argmax(1)==y[vi]).mean())
print("A-style nested=%.5f"%np.mean(ins))
