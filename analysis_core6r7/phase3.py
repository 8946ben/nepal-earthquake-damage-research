import os, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
DATA=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data")
P=os.path.join(ROOT,"analysis_core6r7","probs")
train=pd.read_csv(os.path.join(DATA,"train_values.csv")); lab=pd.read_csv(os.path.join(DATA,"train_labels.csv"))
y=lab.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int)-1
n=len(y)
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE])
Pblend=O.mean(0); pred=Pblend.argmax(1)
skf=StratifiedKFold(5,shuffle=True,random_state=42); folds=list(skf.split(np.zeros(n),y))

print("class support:",np.bincount(y))
pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=[0,1,2])
print("precision",np.round(pr,4),"recall",np.round(rc,4),"f1",np.round(f1,4))
print("confusion\n",confusion_matrix(y,pred,labels=[0,1,2]))

correct=np.stack([O[i].argmax(1)==y for i in range(6)])
cnt=correct.sum(0); err=pred!=y
print("\n错误中最常见的正确成员数:")
for k in range(7):
    m=(err)&(cnt==k); print("  correct_members=%d -> %d (%.1f%% of errors)"%(k,m.sum(),100*m.sum()/err.sum()))
print("\n按真类分组的错误/全员错/可修:")
for t in range(3):
    mt=(y==t)
    e=mt&err; un=e&(cnt==0); fix=e&(cnt>0)
    print("  true%d: n=%d err=%d (%.1f%%) 全员错=%d 可修=%d"%(t+1,mt.sum(),e.sum(),100*e.sum()/mt.sum(),un.sum(),fix.sum()))

# 排名信息：错误行中真实类别的概率排名
print("\n错误行中真实类别概率排名:")
order=np.argsort(-Pblend,axis=1)
rank=np.empty(n,dtype=int)
for r in range(3):
    rank[order[:,r]==y]=r
for r in range(3):
    m=err&(rank==r); print("  rank%d: %d (%.1f%%)"%(r+1,m.sum(),100*m.sum()/err.sum()))

# 概率间隔
p_true=Pblend[np.arange(n),y]; p_max=Pblend.max(1)
gap=p_max-p_true
print("\n错误行的 max-true 间隔分位:",np.round(np.quantile(gap[err],[0.1,0.25,0.5,0.75,0.9]),4))
print("正确行的间隔分位:",np.round(np.quantile(gap[~err],[0.1,0.25,0.5,0.75,0.9]),4))

# 类别缩放（嵌套）
def scale(p,ks):
    q=p.copy()
    for c,k in enumerate(ks): q[:,c]*=k
    return q/q.sum(1,keepdims=True)
grid1=np.arange(0.80,1.201,0.02); grid3=np.arange(0.80,1.201,0.02)
# 单参数：类1缩放
nested=[]
for _,va in folds:
    tr=np.setdiff1d(np.arange(n),va)
    best=(-1,1.0)
    for k in grid1:
        a=(scale(Pblend[tr],[k,1,1]).argmax(1)==y[tr]).mean()
        if a>best[0]: best=(a,k)
    nested.append((scale(Pblend[va],[best[1],1,1]).argmax(1)==y[va]).mean())
print("\n嵌套类1缩放: full=%.5f nested=%.5f"%(max((scale(Pblend,[k,1,1]).argmax(1)==y).mean() for k in grid1),np.mean(nested)))
# 双参数：类1+类3
nested2=[]
for _,va in folds:
    tr=np.setdiff1d(np.arange(n),va)
    best=(-1,1.0,1.0)
    for k1 in grid1[::2]:
        for k3 in grid3[::2]:
            a=(scale(Pblend[tr],[k1,1,k3]).argmax(1)==y[tr]).mean()
            if a>best[0]: best=(a,k1,k3)
    nested2.append((scale(Pblend[va],[best[1],1,best[2]]).argmax(1)==y[va]).mean())
print("嵌套类1+类3缩放: nested=%.5f"%np.mean(nested2))

# 固定变换：logit 平均 / 几何平均 / 秩平均
def geo(a):
    z=np.log(np.clip(a,1e-9,1)); z=z-z.mean(1,keepdims=True); return np.exp(z)/np.exp(z).sum(1,keepdims=True)
def logit(p):
    p=np.clip(p,1e-6,1-1e-6); z=np.log(p)-np.log1p(-p); z=z-z.mean(1,keepdims=True)
    e=np.exp(z); return e/e.sum(1,keepdims=True)
for name,arr in [("arith",Pblend),("geo",geo(Pblend)),("logit_mean",logit(Pblend))]:
    print("%-11s acc=%.5f ll=%.5f"%(name,(arr.argmax(1)==y).mean(),log_loss(y,arr,labels=[0,1,2])))
# 对成员先logit再平均
Plog=np.exp(np.log(np.clip(O,1e-9,1))-np.log(np.clip(O,1e-9,1)).mean(2,keepdims=True))
Plog/=Plog.sum(2,keepdims=True)
print("member_logit_then_mean acc=%.5f"%((Plog.mean(0).argmax(1)==y).mean()))
