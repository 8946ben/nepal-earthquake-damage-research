import pickle
import numpy as np

o = pickle.load(open("/workspace/cache_r6/fold0.pkl", "rb"))
print(type(o), list(o.keys()))
print("X_tr", o["X_tr"].shape)
print("X_va", o["X_va"].shape)
print("X_te", o["X_te"].shape)
print("y_tr", o["y_tr"].shape, np.bincount(o["y_tr"]))
print("y_va", o["y_va"].shape, np.bincount(o["y_va"]))
print("cat cols", len(o["X_tr"].select_dtypes(include=["category"]).columns))
print("dtypes", o["X_tr"].dtypes.value_counts().to_dict())
print("val_idx", o["val_idx"].shape)
