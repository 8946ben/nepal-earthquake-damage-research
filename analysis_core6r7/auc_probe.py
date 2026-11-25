import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
D=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data"); P=os.path.join(ROOT,"analysis_core6r7","probs")
tr=pd.read_csv(os.path.join(D,"train_values.csv")); lab=pd.read_csv(os.path.join(D,"train_labels.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE]); b=O.mean(0)
print("%-14s %8s %8s"%("member","AUC_c1","AUC_c3"))
for i,k in enumerate(CORE):
    print("%-14s %8.5f %8.5f"%(k,roc_auc_score((y==0).astype(int),O[i][:,0]),roc_auc_score((y==2).astype(int),O[i][:,2])))
print("%-14s %8.5f %8.5f"%("BLEND",roc_auc_score((y==0).astype(int),b[:,0]),roc_auc_score((y==2).astype(int),b[:,2])))
for k in ["f1__w20","f2__final4","f3__lr03_81","b__lgb_deep","b__xgb_d9"]:
    a=norm(np.load(os.path.join(P,k+"__oof.npy")))
    print("%-14s %8.5f %8.5f"%(k,roc_auc_score((y==0).astype(int),a[:,0]),roc_auc_score((y==2).astype(int),a[:,2])))
# 在 base 判定为 1 的样本上，class1 的精确率/召回
pr,rc,f1,sup=precision_recall_fscore_support(y,b.argmax(1),labels=[0,1,2])
print("blend c1 P/R/F1",np.round([pr[0],rc[0],f1[0]],4))
# 若只用 class1 AUC 完美排序，最优阈值下的 recall/precision 上限
from sklearn.metrics import roc_curve
fpr,tpr,thr=roc_curve((y==0).astype(int),b[:,0])
j=tpr-fpr; i=j.argmax()
print("best-threshold on p1: recall=%.4f fpr=%.4f thr=%.4f"%(tpr[i],fpr[i],thr[i]))
