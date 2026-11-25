import os, numpy as np, pandas as pd
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
D=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data"); P=os.path.join(ROOT,"analysis_core6r7","probs")
tr=pd.read_csv(os.path.join(D,"train_values.csv")); lab=pd.read_csv(os.path.join(D,"train_labels.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1; n=len(y)
def norm(a):
    a=np.nan_to_num(a.astype(np.float64)); a=np.clip(a,0,None); s=a.sum(1,keepdims=True); s[s<=0]=1; return a/s
CORE=["f1__hill9","f3__final9","f3__ff75_82","f4__blend4","f4__xgb","f2__r7"]
O=np.stack([norm(np.load(os.path.join(P,k+"__oof.npy"))) for k in CORE]); b=O.mean(0); bp=b.argmax(1); cok=bp==y
conf=b.max(1)
print("core acc %.5f"%cok.mean())
for Bk in ["b__lgb_deep","f1__w20"]:
    B=norm(np.load(os.path.join(P,Bk+"__oof.npy"))); bpk=B.argmax(1); bok=bpk==y
    print("\n=== B=%s acc=%.5f ==="%(Bk,bok.mean()))
    print("%-10s %8s %8s %8s %8s %8s"%("conf_bin","n","core","B","switch","harm"))
    for lo,hi in [(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,1.01)]:
        m=(conf>=lo)&(conf<hi)
        print("%.1f-%.1f   %8d %8.4f %8.4f %8d %8d"%(lo,hi,m.sum(),cok[m].mean(),bok[m].mean(),((~cok)&bok&m).sum(),(cok&~bok&m).sum()))
    # geo3 区域
    g=tr["geo_level_3_id"].values
    df=pd.DataFrame({"g":g,"core":cok.astype(int),"B":bok.astype(int),"sw":((~cok)&bok).astype(int),"hm":(cok&~bok).astype(int)})
    agg=df.groupby("g").agg(n=("core","size"),core=("core","mean"),B=("B","mean"),sw=("sw","sum"),hm=("hm","sum"))
    agg=agg[agg.n>=300]
    agg["d"]=agg.B-agg.core
    print("geo3 regions n>=300: %d, mean delta=%.4f, std=%.4f"%(len(agg),agg.d.mean(),agg.d.std()))
    print("  delta>+0.02: %d regions, delta<-0.02: %d, |delta|<=0.02: %d"%( (agg.d>0.02).sum(),(agg.d<-0.02).sum(),(agg.d.abs()<=0.02).sum()))
    top=agg.sort_values("d",ascending=False).head(5)
    print("  best regions:\n",top[["n","core","B","d","sw","hm"]].round(3).to_string())
    # 若按区域真实最优路由（oracle region）的上限
    best_region_acc=(agg[["core","B"]].max(axis=1)*agg.n).sum()/agg.n.sum()
    print("  region-oracle on covered rows=%.5f (整体 %.5f)"%(best_region_acc,cok.mean()))
