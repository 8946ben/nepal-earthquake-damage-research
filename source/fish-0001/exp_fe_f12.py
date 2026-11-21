import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from sklearn.decomposition import TruncatedSVD

from fe_utils import build_base_features, compute_hierarchical_te_pair


def build_enhanced_features(train_val: pd.DataFrame, test_val: pd.DataFrame):
    t0 = time.time()
    train_fe, test_fe = build_base_features(train_val, test_val)
    n_train = len(train_fe)
    all_df = pd.concat([train_fe, test_fe], ignore_index=True)

    orig_cols = [c for c in train_val.columns if c != "building_id"]
    super_cols = [c for c in orig_cols if c.startswith("has_superstructure_")]
    no_age_cols = [c for c in orig_cols if c != "age"]
    no_age_fam_cols = [c for c in orig_cols if c not in ["age", "count_families", "area_percentage", "height_percentage"]]
    geo3_struct_fl_cols = [
        "geo_level_3_id",
        "count_floors_pre_eq",
        "foundation_type",
        "roof_type",
        "ground_floor_type",
        "other_floor_type",
    ] + super_cols

    new_cols = {}
    # 1. Multi-granularity duplicate / cluster IDs and cluster sizes
    new_cols["exact_dup_id"] = all_df.groupby(orig_cols).ngroup()
    new_cols["no_age_dup_id"] = all_df.groupby(no_age_cols).ngroup()
    new_cols["no_age_dup_count"] = all_df.groupby("building_id")["building_id"].transform("count") # placeholder replaced below
    new_cols["no_age_dup_count"] = all_df.groupby(no_age_cols)["building_id"].transform("count")
    new_cols["no_age_fam_dup_id"] = all_df.groupby(no_age_fam_cols).ngroup()
    new_cols["no_age_fam_dup_count"] = all_df.groupby(no_age_fam_cols)["building_id"].transform("count")
    new_cols["geo3_struct_fl_id"] = all_df.groupby(geo3_struct_fl_cols).ngroup()
    new_cols["geo3_struct_fl_count"] = all_df.groupby(geo3_struct_fl_cols)["building_id"].transform("count")

    # 2. Finer hierarchy interactions for hierarchical TE
    new_cols["geo3_found_roof"] = (
        all_df["geo_level_3_id"].astype(str) + "_" + all_df["found_roof_combo"].astype(str)
    )
    new_cols["geo3_floors"] = (
        all_df["geo_level_3_id"].astype(str) + "_" + all_df["count_floors_pre_eq"].astype(str)
    )
    new_cols["geo2_super_struct"] = (
        all_df["geo_level_2_id"].astype(str)
        + "_"
        + all_df["struct_combo"].astype(str)
        + "_"
        + all_df["super_bitmask"].astype(str)
    )
    new_cols["geo3_super_struct"] = (
        all_df["geo_level_3_id"].astype(str)
        + "_"
        + all_df["struct_combo"].astype(str)
        + "_"
        + all_df["super_bitmask"].astype(str)
    )

    # 3. Relative z-scores & ratios inside geo_level_3_id and geo_level_2_id
    for c in ["age_clean", "area_percentage", "height_percentage", "count_floors_pre_eq"]:
        new_cols[f"{c}_z_geo3"] = all_df[f"{c}_diff_geo_level_3_id"] / (
            all_df[f"{c}_std_in_geo_level_3_id"] + 1.0
        )
        new_cols[f"{c}_z_geo2"] = all_df[f"{c}_diff_geo_level_2_id"] / (
            all_df[f"{c}_std_in_geo_level_2_id"] + 1.0
        )
        new_cols[f"{c}_ratio_geo3"] = all_df[c] / (all_df[f"{c}_mean_in_geo_level_3_id"] + 1.0)

    # 4. Superstructure proportions within geo_level_3_id and geo_level_2_id (local architectural profile)
    g3_super_means = all_df.groupby("geo_level_3_id")[super_cols].transform("mean")
    g2_super_means = all_df.groupby("geo_level_2_id")[super_cols].transform("mean")
    for sc in super_cols:
        new_cols[f"{sc}_mean_geo3"] = g3_super_means[sc]
        new_cols[f"{sc}_mean_geo2"] = g2_super_means[sc]

    # 5. TruncatedSVD latent structural embedding of geo_level_3_id and geo_level_2_id
    # Build geo3 profile matrix: normalized counts of foundation, roof, ground_floor, other_floor, super_cols
    cat_oh = pd.get_dummies(
        all_df[["foundation_type", "roof_type", "ground_floor_type", "other_floor_type", "land_surface_condition", "position"]],
        dtype=np.float32,
    )
    prof_cols = pd.concat([cat_oh, all_df[super_cols].astype(np.float32)], axis=1)
    prof_cols["geo_level_3_id"] = all_df["geo_level_3_id"].values
    g3_prof = prof_cols.groupby("geo_level_3_id").mean()
    svd3 = TruncatedSVD(n_components=8, random_state=42)
    g3_emb = pd.DataFrame(
        svd3.fit_transform(g3_prof.values),
        index=g3_prof.index,
        columns=[f"geo3_svd_{i}" for i in range(8)],
    )
    g3_mapped = all_df[["geo_level_3_id"]].merge(g3_emb, on="geo_level_3_id", how="left")
    for i in range(8):
        new_cols[f"geo3_svd_{i}"] = g3_mapped[f"geo3_svd_{i}"].values.astype(np.float32)

    all_df = pd.concat([all_df, pd.DataFrame(new_cols, index=all_df.index)], axis=1)
    print(f"Enhanced features built in {time.time()-t0:.1f}s: shape={all_df.shape}")
    return all_df.iloc[:n_train].reset_index(drop=True), all_df.iloc[n_train:].reset_index(drop=True)


def compute_enhanced_te_pair(
    tr_df: pd.DataFrame,
    tr_y: np.ndarray,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame = None,
    inner_splits: int = 5,
    seed: int = 100,
):
    # Base hierarchical TE
    res_base = compute_hierarchical_te_pair(tr_df, tr_y, va_df, te_df, inner_splits=inner_splits, seed=seed)
    if te_df is None:
        tr_base, va_base = res_base
    else:
        tr_base, va_base, te_base = res_base

    # Additional fine-grained TEs smoothed towards each sample's own te3_p{c}_m8 / te3s_p{c}
    extra_cols = [
        "geo_level_3_id",
        "geo3_found_roof",
        "geo3_floors",
        "geo2_super_struct",
        "geo3_super_struct",
    ]

    def _fit_extra(src_df, src_base, src_y, dst_pairs):
        tmp = src_df[extra_cols].copy()
        tmp["y"] = src_y
        for c in range(3):
            tmp[f"y_{c}"] = (src_y == c).astype(float)

        # Group stats for each fine grain
        specs = [
            ("geo3_found_roof", "te3", 5.0, "g3fr"),
            ("geo3_floors", "te3", 5.0, "g3fl"),
            ("geo2_super_struct", "te2s", 8.0, "g2ss"),
            ("geo3_super_struct", "te3s", 4.0, "g3ss"),
        ]
        aggs = {}
        for col, _, _, tag in specs:
            aggs[tag] = tmp.groupby(col).agg(
                n=("y", "count"),
                m=("y", "mean"),
                p0=("y_0", "mean"),
                p1=("y_1", "mean"),
                p2=("y_2", "mean"),
            )

        outs = []
        for dst_df, dst_base in dst_pairs:
            out = pd.DataFrame(index=dst_df.index)
            for col, prior_type, m_s, tag in specs:
                d = dst_df[[col]].merge(aggs[tag], on=col, how="left")
                n_v = d["n"].fillna(0).values
                m_v = d["m"].fillna(0).values
                if prior_type == "te3":
                    pr_m = dst_base["te3_mean_m8"].values
                    pr_p = [dst_base[f"te3_p{c}_m8"].values for c in range(3)]
                elif prior_type == "te2s":
                    pr_m = dst_base["te2s_mean"].values
                    pr_p = [dst_base[f"te2s_p{c}"].values for c in range(3)]
                else:
                    pr_m = dst_base["te3s_mean"].values
                    pr_p = [dst_base[f"te3s_p{c}"].values for c in range(3)]

                out[f"te_{tag}_mean"] = (n_v * m_v + m_s * pr_m) / (n_v + m_s)
                for c in range(3):
                    p_v = d[f"p{c}"].fillna(0).values
                    out[f"te_{tag}_p{c}"] = (n_v * p_v + m_s * pr_p[c]) / (n_v + m_s)
            out["te_g3ss_minus_te3"] = out["te_g3ss_mean"] - dst_base["te3_mean_m8"].values
            outs.append(out)
        return outs

    inner_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    tr_parts = []
    for itrn, ival in inner_skf.split(tr_df, tr_y):
        part = _fit_extra(
            tr_df.iloc[itrn],
            tr_base.iloc[itrn],
            tr_y[itrn],
            [(tr_df.iloc[ival], tr_base.iloc[ival])],
        )[0]
        tr_parts.append(part)
    tr_extra = pd.concat(tr_parts).loc[tr_df.index]

    dst_pairs = [(va_df, va_base)] if te_df is None else [(va_df, va_base), (te_df, te_base)]
    dst_extras = _fit_extra(tr_df, tr_base, tr_y, dst_pairs)

    tr_full = pd.concat([tr_base, tr_extra], axis=1)
    va_full = pd.concat([va_base, dst_extras[0]], axis=1)
    if te_df is None:
        return tr_full, va_full
    te_full = pd.concat([te_base, dst_extras[1]], axis=1)
    return tr_full, va_full, te_full


if __name__ == "__main__":
    train_val = pd.read_csv("data/train_values.csv")
    train_lbl = pd.read_csv("data/train_labels.csv")
    test_val = pd.read_csv("data/test_values.csv")
    y = train_lbl["damage_grade"].values - 1

    train_fe, test_fe = build_enhanced_features(train_val, test_val)

    base_cats = [
        "land_surface_condition",
        "foundation_type",
        "roof_type",
        "ground_floor_type",
        "other_floor_type",
        "position",
        "plan_configuration",
        "legal_ownership_status",
        "found_roof_combo",
        "floor_combo",
    ]
    high_card_drop = [
        "geo1_struct",
        "geo2_struct",
        "geo3_struct",
        "geo2_super",
        "geo3_super",
        "geo3_found_roof",
        "geo3_floors",
        "geo2_super_struct",
        "geo3_super_struct",
        "exact_dup_id",
        "no_age_dup_id",
        "no_age_fam_dup_id",
        "geo3_struct_fl_id",
    ]
    cat_cols_A = base_cats + [
        "geo_level_1_id",
        "geo_level_2_id",
        "geo_level_3_id",
        "struct_combo",
        "super_bitmask",
    ]

    n_train = len(train_fe)
    combined = pd.concat(
        [
            train_fe.drop(columns=["building_id"] + high_card_drop),
            test_fe.drop(columns=["building_id"] + high_card_drop),
        ],
        ignore_index=True,
    )
    for c in cat_cols_A:
        combined[c] = combined[c].astype("category")

    X_all = combined.iloc[:n_train].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trn_idx, val_idx = next(skf.split(X_all, y))

    t_te = time.time()
    tr_te, va_te = compute_enhanced_te_pair(
        train_fe.iloc[trn_idx],
        y[trn_idx],
        train_fe.iloc[val_idx],
        None,
        inner_splits=5,
        seed=100,
    )
    print(f"Enhanced TE computed in {time.time()-t_te:.1f}s: te_cols={tr_te.shape[1]}")

    X_tr = pd.concat([X_all.iloc[trn_idx], tr_te], axis=1)
    X_va = pd.concat([X_all.iloc[val_idx], va_te], axis=1)
    y_tr, y_va = y[trn_idx], y[val_idx]

    t_m = time.time()
    m_lgb1 = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=1800,
        learning_rate=0.05,
        num_leaves=255,
        colsample_bytree=0.60,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=50,
        cat_smooth=80.0,
        cat_l2=20.0,
        max_cat_to_onehot=12,
        reg_alpha=1.5,
        reg_lambda=6.0,
        n_jobs=20,
        random_state=42,
        verbose=-1,
    )
    m_lgb1.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    p_lgb1 = m_lgb1.predict_proba(X_va)
    print(f"New Fold 1 LGB1 F1: {(p_lgb1.argmax(axis=1) == y_va).mean():.5f} | LL: {log_loss(y_va, p_lgb1):.5f} | iter={m_lgb1.best_iteration_} ({time.time()-t_m:.1f}s)")

    # Test XGBoost D8 and D10
    X_tr_xgb = X_tr.copy()
    X_va_xgb = X_va.copy()
    for c in X_tr_xgb.select_dtypes(include=["category"]).columns:
        X_tr_xgb[c] = X_tr_xgb[c].cat.codes
        X_va_xgb[c] = X_va_xgb[c].cat.codes
    X_tr_xgb = X_tr_xgb.astype(np.float32)
    X_va_xgb = X_va_xgb.astype(np.float32)

    t_m = time.time()
    m_xgb = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=1400,
        learning_rate=0.06,
        max_depth=9,
        max_bin=256,
        colsample_bytree=0.50,
        subsample=0.8,
        min_child_weight=40,
        reg_alpha=1.5,
        reg_lambda=6.0,
        tree_method="hist",
        early_stopping_rounds=40,
        n_jobs=20,
        random_state=4042,
    )
    m_xgb.fit(X_tr_xgb, y_tr, eval_set=[(X_va_xgb, y_va)], verbose=False)
    p_xgb = m_xgb.predict_proba(X_va_xgb)
    print(f"New Fold 1 XGB-D9 F1: {(p_xgb.argmax(axis=1) == y_va).mean():.5f} | LL: {log_loss(y_va, p_xgb):.5f} | iter={m_xgb.best_iteration} ({time.time()-t_m:.1f}s)")

    # Test CatBoost
    t_m = time.time()
    m_cb = cb.CatBoostClassifier(
        loss_function="MultiClass",
        iterations=2000,
        learning_rate=0.08,
        depth=8,
        l2_leaf_reg=6.0,
        random_seed=5042,
        thread_count=20,
        verbose=False,
    )
    m_cb.fit(X_tr_xgb, y_tr, eval_set=(X_va_xgb, y_va), early_stopping_rounds=50, verbose=False)
    p_cb = m_cb.predict_proba(X_va_xgb)
    print(f"New Fold 1 CatBoost-D8 F1: {(p_cb.argmax(axis=1) == y_va).mean():.5f} | LL: {log_loss(y_va, p_cb):.5f} | iter={m_cb.get_best_iteration()} ({time.time()-t_m:.1f}s)")

    p_ens_new = 0.4 * p_lgb1 + 0.4 * p_xgb + 0.2 * p_cb
    print(f"New Fold 1 3-Model Ensemble F1: {(p_ens_new.argmax(axis=1) == y_va).mean():.5f} | LL: {log_loss(y_va, p_ens_new):.5f}")

    oof_ens_r1 = 0.35*np.load("artifacts/oof_lgb1.npy") + 0.25*np.load("artifacts/oof_lgb2.npy") + 0.15*np.load("artifacts/oof_ord.npy") + 0.25*np.load("artifacts/oof_xgb.npy")
    p_comb = 0.5 * oof_ens_r1[val_idx] + 0.5 * p_ens_new
    print(f"Fold 1 R1 + R2 Ensemble F1: {(p_comb.argmax(axis=1) == y_va).mean():.5f} | LL: {log_loss(y_va, p_comb):.5f}")
