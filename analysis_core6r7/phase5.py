import os, json, itertools, numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
DATA=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data"); P=os.path.join(ROOT,"analysis_core6r7","probs")
tr=pd.read_csv(os.path.join(DATA,"train_values.csv")); lab=pd.read_csv(os.path.join(DATA,"train_labels.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1; n=len(y)
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE])
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y))
base=O.mean(0).argmax(1); bacc=(base==y).mean(); bf=[(base[va]==y[va]).mean() for _,va in folds]
rows=[]
for w in itertools.product([0,1,2],repeat=6):
    if sum(w)==0: continue
    ws=np.array(w,dtype=float); p=(O*ws[:,None,None]).sum(0)/ws.sum(); pr=p.argmax(1)
    fa=[(pr[va]==y[va]).mean() for _,va in folds]
    rows.append((w,(pr==y).mean(),sum(f>b for f,b in zip(fa,bf)),log_loss(y,p,labels=[0,1,2])))
rows.sort(key=lambda r:-r[1])
print("base %.5f"%bacc)
print("top 15 weight vectors (w1..w6):")
for w,a,fb,ll in rows[:15]: print("  %-14s acc=%.5f d=%+.5f fold_better=%d ll=%.5f"%(str(w),a,a-bacc,fb,ll))
# nested choose weights
nest=[]
for _,va in folds:
    ti=np.setdiff1d(np.arange(n),va); best=(-1,None)
    for w,a,fb,ll in rows:
        ws=np.array(w,dtype=float); pr=((O*ws[:,None,None]).sum(0)/ws.sum()).argmax(1)
        s=(pr[ti]==y[ti]).mean()
        if s>best[0]: best=(s,w)
    ws=np.array(best[1],dtype=float); pr=((O*ws[:,None,None]).sum(0)/ws.sum()).argmax(1)
    nest.append((pr[va]==y[va]).mean())
print("nested weight selection = %.5f (bias %+.5f)"%(np.mean(nest),np.mean(nest)-bacc))
# 预指定：p1 双权重 / p6 半权重近似（p6权重1，其余1；p1=2）
for w in [(2,1,1,1,1,1),(1,1,1,1,1,0),(1,1,1,1,1,1),(2,1,1,1,1,0),(2,2,1,1,1,1),(1,1,1,1,1,2)]:
    ws=np.array(w,dtype=float); pr=((O*ws[:,None,None]).sum(0)/ws.sum()).argmax(1)
    fa=[(pr[va]==y[va]).mean() for _,va in folds]
    print("  w=%-14s acc=%.5f d=%+.5f fold=%s"%(str(w),(pr==y).mean(),(pr==y).mean()-bacc,np.round(fa,5)))
