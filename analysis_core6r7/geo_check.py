import os, numpy as np, pandas as pd
ROOT=r"c:\Users\ben\Desktop\数据挖掘2026\大作业\myWork"
D=os.path.join(ROOT,"nepal-earthquake-damage-agent-task","data")
tr=pd.read_csv(os.path.join(D,"train_values.csv")); lab=pd.read_csv(os.path.join(D,"train_labels.csv"))
y=lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int)-1
g=tr["geo_level_3_id"].values
vc=pd.Series(g).value_counts()
print("geo3 类别数=%d, top1 占比=%.4f, n>=300 的区域数=%d, 覆盖行数=%d (%.1f%%)"%(
    len(vc), vc.iloc[0]/len(g), (vc>=300).sum(), (vc>=300).map(lambda z: z).sum() if False else int(vc[vc>=300].sum()), 100*vc[vc>=300].sum()/len(g)))
print("n>=100 区域数=%d 覆盖=%.1f%%"%((vc>=100).sum(),100*vc[vc>=100].sum()/len(g)))
print("n>=50 区域数=%d 覆盖=%.1f%%"%((vc>=50).sum(),100*vc[vc>=50].sum()/len(g)))
