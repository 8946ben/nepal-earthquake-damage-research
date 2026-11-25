import os, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
DATA=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data")
P=os.path.join(ROOT,"analysis_core6r7","probs")
TAB=os.path.join(ROOT,"experiments","tabicl","out")
train=pd.read_csv(os.path.join(DATA,"train_values.csv")); lab=pd.read_csv(os.path.join(DATA,"train_labels.csv"))
y=lab.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int)-1
n=len(y)
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
def L(d,k): return norm(np.load(os.path.join(d,k)))
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O={k:L(P,k+"__oof.npy") for k in CORE}
base=np.mean([O[k] for k in CORE],0); bp=base.argmax(1); bacc=(bp==y).mean()
skf=StratifiedKFold(5,shuffle=True,random_state=42); folds=list(skf.split(np.zeros(n),y))
bfold=[(bp[va]==y[va]).mean() for _,va in folds]
print("base %.5f"%bacc)
for f in sorted(os.listdir(TAB)):
    if not f.endswith("_oof_probs.npy"): continue
    k=f[:-len("_oof_probs.npy")]
    a=norm(np.load(os.path.join(TAB,f)))
    if a.shape!=(n,3):
        print("skip shape",k,a.shape); continue
    acc=(a.argmax(1)==y).mean()
    cors=[np.corrcoef(a[:,c],base[:,c])[0,1] for c in range(3)]
    p=(base*6+a)/7; pr=p.argmax(1); acc7=(pr==y).mean()
    fold=[(pr[va]==y[va]).mean() for _,va in folds]
    print("%-22s single=%.5f corr=%.4f  add7=%.5f d=%+.5f fold_better=%d"%(k,acc,np.mean(cors),acc7,acc7-bacc,sum(f2>b2 for f2,b2 in zip(fold,bfold))))
