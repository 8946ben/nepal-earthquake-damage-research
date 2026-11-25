import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def build_base_features(train_val: pd.DataFrame, test_val: pd.DataFrame):
    """Build leakage-free static and contextual aggregation features on combined train+test."""
    all_df = pd.concat([train_val, test_val], ignore_index=True)

    super_cols = [c for c in all_df.columns if c.startswith("has_superstructure_")]
    sec_cols = [c for c in all_df.columns if c.startswith("has_secondary_use_")]

    all_df["super_sum"] = all_df[super_cols].sum(axis=1)
    all_df["sec_sum"] = all_df[sec_cols].sum(axis=1)

    weights = 1 << np.arange(len(super_cols))
    all_df["super_bitmask"] = all_df[super_cols].values.dot(weights)

    # Material vulnerability / strength indices
    all_df["has_weak_super"] = (
        all_df["has_superstructure_adobe_mud"]
        + all_df["has_superstructure_mud_mortar_stone"]
        + all_df["has_superstructure_stone_flag"]
        + all_df["has_superstructure_mud_mortar_brick"]
    )
    all_df["has_strong_super"] = (
        all_df["has_superstructure_cement_mortar_stone"]
        + all_df["has_superstructure_cement_mortar_brick"]
        + all_df["has_superstructure_rc_non_engineered"]
        + all_df["has_superstructure_rc_engineered"]
    )
    all_df["has_flex_super"] = (
        all_df["has_superstructure_timber"] + all_df["has_superstructure_bamboo"]
    )
    all_df["net_strength_super"] = all_df["has_strong_super"] - all_df["has_weak_super"]
    all_df["weak_ratio_super"] = all_df["has_weak_super"] / (all_df["super_sum"] + 1e-5)
    all_df["strong_ratio_super"] = all_df["has_strong_super"] / (all_df["super_sum"] + 1e-5)

    # Structural categorical combinations
    all_df["struct_combo"] = (
        all_df["foundation_type"].astype(str)
        + "_"
        + all_df["roof_type"].astype(str)
        + "_"
        + all_df["ground_floor_type"].astype(str)
        + "_"
        + all_df["other_floor_type"].astype(str)
    )
    all_df["found_roof_combo"] = (
        all_df["foundation_type"].astype(str) + "_" + all_df["roof_type"].astype(str)
    )
    all_df["floor_combo"] = (
        all_df["ground_floor_type"].astype(str) + "_" + all_df["other_floor_type"].astype(str)
    )
    all_df["geo3_struct"] = (
        all_df["geo_level_3_id"].astype(str) + "_" + all_df["struct_combo"]
    )
    all_df["geo2_struct"] = (
        all_df["geo_level_2_id"].astype(str) + "_" + all_df["struct_combo"]
    )
    all_df["geo1_struct"] = (
        all_df["geo_level_1_id"].astype(str) + "_" + all_df["struct_combo"]
    )
    all_df["geo3_super"] = (
        all_df["geo_level_3_id"].astype(str) + "_" + all_df["super_bitmask"].astype(str)
    )
    all_df["geo2_super"] = (
        all_df["geo_level_2_id"].astype(str) + "_" + all_df["super_bitmask"].astype(str)
    )

    # Age features (995 is outlier/sentinel)
    all_df["is_age_995"] = (all_df["age"] == 995).astype(int)
    all_df["age_clean"] = all_df["age"].replace(995, np.nan)
    all_df["age_log"] = np.log1p(all_df["age_clean"].fillna(100))

    # Physical geometry & density ratios
    all_df["height_per_floor"] = all_df["height_percentage"] / (
        all_df["count_floors_pre_eq"] + 1e-5
    )
    all_df["area_per_height"] = all_df["area_percentage"] / (
        all_df["height_percentage"] + 1e-5
    )
    all_df["slenderness"] = all_df["height_percentage"] / np.sqrt(
        all_df["area_percentage"] + 1e-5
    )
    all_df["area_x_height"] = all_df["area_percentage"] * all_df["height_percentage"]
    all_df["area_x_floors"] = all_df["area_percentage"] * all_df["count_floors_pre_eq"]
    all_df["families_per_area"] = all_df["count_families"] / (
        all_df["area_percentage"] + 1e-5
    )
    all_df["families_per_floor"] = all_df["count_families"] / (
        all_df["count_floors_pre_eq"] + 1e-5
    )

    # Frequency encoding on full dataset (train + test)
    freq_cols = [
        "geo_level_1_id",
        "geo_level_2_id",
        "geo_level_3_id",
        "struct_combo",
        "super_bitmask",
        "geo3_struct",
        "geo2_struct",
        "geo3_super",
        "geo2_super",
    ]
    for col in freq_cols:
        all_df[f"{col}_count"] = all_df[col].map(all_df[col].value_counts())

    all_df["geo3_to_geo2_count_ratio"] = all_df["geo_level_3_id_count"] / (
        all_df["geo_level_2_id_count"] + 1e-5
    )
    all_df["geo2_to_geo1_count_ratio"] = all_df["geo_level_2_id_count"] / (
        all_df["geo_level_1_id_count"] + 1e-5
    )
    all_df["geo3_struct_prop_in_geo3"] = all_df["geo3_struct_count"] / (
        all_df["geo_level_3_id_count"] + 1e-5
    )
    all_df["geo2_struct_prop_in_geo2"] = all_df["geo2_struct_count"] / (
        all_df["geo_level_2_id_count"] + 1e-5
    )
    all_df["geo3_super_prop_in_geo3"] = all_df["geo3_super_count"] / (
        all_df["geo_level_3_id_count"] + 1e-5
    )

    all_df["geo3_n_unique_in_geo2"] = all_df.groupby("geo_level_2_id")[
        "geo_level_3_id"
    ].transform("nunique")
    all_df["geo2_n_unique_in_geo1"] = all_df.groupby("geo_level_1_id")[
        "geo_level_2_id"
    ].transform("nunique")

    # Contextual aggregations across geo_level_3_id, geo_level_2_id, and geo_level_1_id
    agg_num_cols = [
        "age_clean",
        "area_percentage",
        "height_percentage",
        "count_floors_pre_eq",
        "has_weak_super",
        "has_strong_super",
        "net_strength_super",
        "super_sum",
    ]
    new_cols = {}
    for gcol in ["geo_level_3_id", "geo_level_2_id", "geo_level_1_id"]:
        g = all_df.groupby(gcol)[agg_num_cols]
        means = g.transform("mean")
        stds = g.transform("std").fillna(0)
        for c in agg_num_cols:
            new_cols[f"{c}_mean_in_{gcol}"] = means[c]
            if gcol != "geo_level_1_id":
                new_cols[f"{c}_std_in_{gcol}"] = stds[c]
            new_cols[f"{c}_diff_{gcol}"] = all_df[c] - means[c]

    # Relative village vulnerability compared to sub-region (geo3 mean minus geo2 mean)
    for c in ["has_weak_super", "has_strong_super", "net_strength_super", "age_clean", "count_floors_pre_eq"]:
        new_cols[f"{c}_geo3_minus_geo2"] = (
            new_cols[f"{c}_mean_in_geo_level_3_id"] - new_cols[f"{c}_mean_in_geo_level_2_id"]
        )

    # Category proportion within geo_level_3_id and geo_level_2_id
    for gcol in ["geo_level_3_id", "geo_level_2_id"]:
        for ccol in [
            "foundation_type",
            "roof_type",
            "ground_floor_type",
            "other_floor_type",
            "land_surface_condition",
        ]:
            comb_cnt = all_df.groupby([gcol, ccol])["building_id"].transform("count")
            new_cols[f"{ccol}_prop_in_{gcol}"] = comb_cnt / all_df[f"{gcol}_count"]

    # Exact feature duplicate group count
    orig_feat_cols = [c for c in train_val.columns if c != "building_id"]
    new_cols["exact_dup_count"] = all_df.groupby(orig_feat_cols)["building_id"].transform(
        "count"
    )

    all_df = pd.concat([all_df, pd.DataFrame(new_cols, index=all_df.index)], axis=1)

    n_train = len(train_val)
    train_fe = all_df.iloc[:n_train].reset_index(drop=True)
    test_fe = all_df.iloc[n_train:].reset_index(drop=True)
    return train_fe, test_fe


def compute_hierarchical_te_pair(
    tr_df: pd.DataFrame,
    tr_y: np.ndarray,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame = None,
    inner_splits: int = 5,
    seed: int = 100,
):
    """
    Out-of-fold hierarchical target encoding on (geo1 -> geo2 -> geo3 -> geo3_struct / geo3_super).
    Strictly computed inside each outer CV fold to prevent any target leakage.
    """
    p_global = np.bincount(tr_y, minlength=3) / len(tr_y)
    mean_global = float(tr_y.mean())

    cols_needed = [
        "geo_level_1_id",
        "geo_level_2_id",
        "geo_level_3_id",
        "struct_combo",
        "geo2_struct",
        "geo3_struct",
        "geo2_super",
        "geo3_super",
    ]

    def _fit_transform(src_df, src_y, dst_list):
        tmp = src_df[cols_needed].copy()
        for c in cols_needed:
            tmp[c] = tmp[c].astype(object)
        tmp["y"] = src_y
        for c in range(3):
            tmp[f"y_{c}"] = (src_y == c).astype(float)

        # 1. geo_level_1_id
        g1 = tmp.groupby("geo_level_1_id").agg(
            n1=("y", "count"),
            m1=("y", "mean"),
            p1_0=("y_0", "mean"),
            p1_1=("y_1", "mean"),
            p1_2=("y_2", "mean"),
        )
        m_1 = 10.0
        g1["te1_mean"] = (g1["n1"] * g1["m1"] + m_1 * mean_global) / (g1["n1"] + m_1)
        for c in range(3):
            g1[f"te1_p{c}"] = (g1["n1"] * g1[f"p1_{c}"] + m_1 * p_global[c]) / (
                g1["n1"] + m_1
            )

        # 2. geo_level_2_id smoothed towards geo_level_1_id
        g2 = (
            tmp.groupby(["geo_level_1_id", "geo_level_2_id"])
            .agg(
                n2=("y", "count"),
                m2=("y", "mean"),
                std2=("y", "std"),
                p2_0=("y_0", "mean"),
                p2_1=("y_1", "mean"),
                p2_2=("y_2", "mean"),
            )
            .reset_index()
            .merge(
                g1[["te1_mean", "te1_p0", "te1_p1", "te1_p2"]],
                on="geo_level_1_id",
                how="left",
            )
        )
        for m_2 in [5.0, 20.0]:
            g2[f"te2_mean_m{int(m_2)}"] = (
                g2["n2"] * g2["m2"] + m_2 * g2["te1_mean"]
            ) / (g2["n2"] + m_2)
            for c in range(3):
                g2[f"te2_p{c}_m{int(m_2)}"] = (
                    g2["n2"] * g2[f"p2_{c}"] + m_2 * g2[f"te1_p{c}"]
                ) / (g2["n2"] + m_2)

        # 3. geo_level_3_id smoothed towards geo_level_2_id
        g3 = (
            tmp.groupby(["geo_level_2_id", "geo_level_3_id"])
            .agg(
                n3=("y", "count"),
                m3=("y", "mean"),
                std3=("y", "std"),
                p3_0=("y_0", "mean"),
                p3_1=("y_1", "mean"),
                p3_2=("y_2", "mean"),
            )
            .reset_index()
            .merge(
                g2[
                    [
                        "geo_level_2_id",
                        "te2_mean_m20",
                        "te2_p0_m20",
                        "te2_p1_m20",
                        "te2_p2_m20",
                    ]
                ],
                on="geo_level_2_id",
                how="left",
            )
        )
        for m_3 in [2.0, 8.0, 25.0]:
            g3[f"te3_mean_m{int(m_3)}"] = (
                g3["n3"] * g3["m3"] + m_3 * g3["te2_mean_m20"]
            ) / (g3["n3"] + m_3)
            for c in range(3):
                g3[f"te3_p{c}_m{int(m_3)}"] = (
                    g3["n3"] * g3[f"p3_{c}"] + m_3 * g3[f"te2_p{c}_m20"]
                ) / (g3["n3"] + m_3)

        # 4. geo3_struct smoothed towards geo_level_3_id (m=8)
        g3s = (
            tmp.groupby(["geo_level_3_id", "geo3_struct"])
            .agg(
                n3s=("y", "count"),
                m3s=("y", "mean"),
                p3s_0=("y_0", "mean"),
                p3s_1=("y_1", "mean"),
                p3s_2=("y_2", "mean"),
            )
            .reset_index()
            .merge(
                g3[
                    [
                        "geo_level_3_id",
                        "te3_mean_m8",
                        "te3_p0_m8",
                        "te3_p1_m8",
                        "te3_p2_m8",
                    ]
                ],
                on="geo_level_3_id",
                how="left",
            )
        )
        m_3s = 5.0
        g3s["te3s_mean"] = (g3s["n3s"] * g3s["m3s"] + m_3s * g3s["te3_mean_m8"]) / (
            g3s["n3s"] + m_3s
        )
        for c in range(3):
            g3s[f"te3s_p{c}"] = (
                g3s["n3s"] * g3s[f"p3s_{c}"] + m_3s * g3s[f"te3_p{c}_m8"]
            ) / (g3s["n3s"] + m_3s)

        # 5. geo2_struct smoothed towards geo_level_2_id (m=20)
        g2s = (
            tmp.groupby(["geo_level_2_id", "geo2_struct"])
            .agg(
                n2s=("y", "count"),
                m2s=("y", "mean"),
                p2s_0=("y_0", "mean"),
                p2s_1=("y_1", "mean"),
                p2s_2=("y_2", "mean"),
            )
            .reset_index()
            .merge(
                g2[
                    [
                        "geo_level_2_id",
                        "te2_mean_m20",
                        "te2_p0_m20",
                        "te2_p1_m20",
                        "te2_p2_m20",
                    ]
                ],
                on="geo_level_2_id",
                how="left",
            )
        )
        m_2s = 10.0
        g2s["te2s_mean"] = (g2s["n2s"] * g2s["m2s"] + m_2s * g2s["te2_mean_m20"]) / (
            g2s["n2s"] + m_2s
        )
        for c in range(3):
            g2s[f"te2s_p{c}"] = (
                g2s["n2s"] * g2s[f"p2s_{c}"] + m_2s * g2s[f"te2_p{c}_m20"]
            ) / (g2s["n2s"] + m_2s)

        # 6. geo3_super smoothed towards geo_level_3_id (m=8)
        g3p = (
            tmp.groupby(["geo_level_3_id", "geo3_super"])
            .agg(
                n3p=("y", "count"),
                m3p=("y", "mean"),
                p3p_0=("y_0", "mean"),
                p3p_1=("y_1", "mean"),
                p3p_2=("y_2", "mean"),
            )
            .reset_index()
            .merge(
                g3[
                    [
                        "geo_level_3_id",
                        "te3_mean_m8",
                        "te3_p0_m8",
                        "te3_p1_m8",
                        "te3_p2_m8",
                    ]
                ],
                on="geo_level_3_id",
                how="left",
            )
        )
        m_3p = 5.0
        g3p["te3p_mean"] = (g3p["n3p"] * g3p["m3p"] + m_3p * g3p["te3_mean_m8"]) / (
            g3p["n3p"] + m_3p
        )
        for c in range(3):
            g3p[f"te3p_p{c}"] = (
                g3p["n3p"] * g3p[f"p3p_{c}"] + m_3p * g3p[f"te3_p{c}_m8"]
            ) / (g3p["n3p"] + m_3p)

        results = []
        for dst_df in dst_list:
            out = pd.DataFrame(index=dst_df.index)
            dst_tmp = dst_df[cols_needed].copy()
            for c in cols_needed:
                dst_tmp[c] = dst_tmp[c].astype(object)

            d1 = dst_tmp[["geo_level_1_id"]].merge(
                g1[["te1_mean", "te1_p0", "te1_p1", "te1_p2"]],
                on="geo_level_1_id",
                how="left",
            )
            d2 = dst_tmp[["geo_level_1_id", "geo_level_2_id"]].merge(
                g2, on=["geo_level_1_id", "geo_level_2_id"], how="left"
            )
            d3 = dst_tmp[["geo_level_2_id", "geo_level_3_id"]].merge(
                g3, on=["geo_level_2_id", "geo_level_3_id"], how="left"
            )
            d2s = dst_tmp[["geo_level_2_id", "geo2_struct"]].merge(
                g2s, on=["geo_level_2_id", "geo2_struct"], how="left"
            )
            d3s = dst_tmp[["geo_level_3_id", "geo3_struct"]].merge(
                g3s, on=["geo_level_3_id", "geo3_struct"], how="left"
            )
            d3p = dst_tmp[["geo_level_3_id", "geo3_super"]].merge(
                g3p, on=["geo_level_3_id", "geo3_super"], how="left"
            )

            for col in ["te1_mean", "te1_p0", "te1_p1", "te1_p2"]:
                out[col] = d1[col].values
            for m_2 in [5, 20]:
                out[f"te2_mean_m{m_2}"] = (
                    d2[f"te2_mean_m{m_2}"].fillna(out["te1_mean"]).values
                )
                for c in range(3):
                    out[f"te2_p{c}_m{m_2}"] = (
                        d2[f"te2_p{c}_m{m_2}"].fillna(out[f"te1_p{c}"]).values
                    )
            out["te2_std"] = d2["std2"].fillna(-1).values

            for m_3 in [2, 8, 25]:
                out[f"te3_mean_m{m_3}"] = (
                    d3[f"te3_mean_m{m_3}"].fillna(out["te2_mean_m20"]).values
                )
                for c in range(3):
                    out[f"te3_p{c}_m{m_3}"] = (
                        d3[f"te3_p{c}_m{m_3}"].fillna(out[f"te2_p{c}_m20"]).values
                    )
            out["te3_std"] = d3["std3"].fillna(-1).values

            out["te2s_mean"] = d2s["te2s_mean"].fillna(out["te2_mean_m20"]).values
            for c in range(3):
                out[f"te2s_p{c}"] = (
                    d2s[f"te2s_p{c}"].fillna(out[f"te2_p{c}_m20"]).values
                )

            out["te3s_mean"] = d3s["te3s_mean"].fillna(out["te3_mean_m8"]).values
            for c in range(3):
                out[f"te3s_p{c}"] = (
                    d3s[f"te3s_p{c}"].fillna(out[f"te3_p{c}_m8"]).values
                )

            out["te3p_mean"] = d3p["te3p_mean"].fillna(out["te3_mean_m8"]).values
            for c in range(3):
                out[f"te3p_p{c}"] = (
                    d3p[f"te3p_p{c}"].fillna(out[f"te3_p{c}_m8"]).values
                )

            out["te3_minus_te2"] = out["te3_mean_m8"] - out["te2_mean_m20"]
            out["te2_minus_te1"] = out["te2_mean_m20"] - out["te1_mean"]
            out["te3s_minus_te3"] = out["te3s_mean"] - out["te3_mean_m8"]
            out["te3p_minus_te3"] = out["te3p_mean"] - out["te3_mean_m8"]
            results.append(out)
        return results

    inner_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    tr_parts = []
    for itrn, ival in inner_skf.split(tr_df, tr_y):
        part = _fit_transform(tr_df.iloc[itrn], tr_y[itrn], [tr_df.iloc[ival]])[0]
        tr_parts.append(part)
    tr_res = pd.concat(tr_parts).loc[tr_df.index]

    dst_targets = [va_df] if te_df is None else [va_df, te_df]
    dst_outs = _fit_transform(tr_df, tr_y, dst_targets)
    if te_df is None:
        return tr_res, dst_outs[0]
    return tr_res, dst_outs[0], dst_outs[1]
