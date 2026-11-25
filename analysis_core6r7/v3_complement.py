import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
D=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data"); P=os.path.join(ROOT,"analysis_core6r7","probs")
s=np.load(os.path.join(ROOT,"analysis_core6r7","v3probe","s_oof.npy")).astype(np.float64)
tr=pd.read_csv(os.path.join(D,"train_values.csv")); lab=pd.read_csv(os.path.join(D,"train_labels.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); z=a.sum(1,keepdims=True); z[z<=0]=1; return a/z
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE]); b=O.mean(0); bp=b.argmax(1)
print("blend acc=%.5f  ET AUC=%.5f  corr=%.4f"%( (bp==y).mean(), roc_auc_score((y==0),s), np.corrcoef(s,b[:,0])[0,1]))
# ET 在类1上的召回/精确率（阈值 0.5）
ep=(s>=0.5).astype(int); t1=(y==0).astype(int)
print("ET thr0.5: recall=%.4f precision=%.4f"%( (ep[t1==1]==1).mean(), (t1[ep==1]==1).mean() ))
# 互补性：只改 1/非1 边界
print("\n--- 1/非1 边界互补性（ET 阈值 0.5）---")
fix=((ep==1)&(bp!=0)&(y==0)).sum(); harm=((ep==1)&(bp!=0)&(y!=0)).sum()
print("ET 判1 而融合非1：修对 %d，误伤 %d，净 %+d"%(fix,harm,fix-harm))
# 融合的类1错误 11011 中被 ET 修好多少
c1err=((bp!=0)&(y==0)); print("融合类1错误=%d，其中 ET 判1=%d"%(c1err.sum(),(c1err&(ep==1)).sum()))
# 分阈值扫描净收益（只改1/非1，其他保持融合）
print("\n阈值扫描（只把 1/非1 边界替换为 ET，2/3 保持）:")
best=None
for t in np.arange(0.05,0.96,0.01):
    e=(s>=t)
    # 新预测：若 ET 判1 则 1；否则用融合原预测（若融合判1则改为融合的次优类）
    pred=bp.copy()
    pred[e]=0
    # 非1 且融合判1：改为融合 p2/p3 较大者
    m=(~e)&(bp==0); pred[m]=np.where(b[m,1]>=b[m,2],1,2)
    a=(pred==y).mean()
    if best is None or a>best[0]: best=(a,t,int((pred!=bp).sum()))
print("full-OOF best: acc=%.5f thr=%.2f changed=%d (base %.5f)"%(*best,(bp==y).mean()))
# 每个真实类上的改判方向
for c in range(3):
    m=(y==c); print("  true%d: ET判1比例=%.3f 融合判1比例=%.3f"%(c+1,(s[m]>=0.5).mean(),(bp[m]==0).mean()))
