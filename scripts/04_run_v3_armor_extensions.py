# -*- coding: utf-8 -*-
"""
04_run_v3_armor_extensions.py
=============================
V3 Top-Journal Armor Extensions (5 high-impact referee-proofing tests on CGED-Q V12 & CBDB 2026):
  V3-1: 1850 Incumbent Attrition/Survival DID + Balanced Panel + LOCF ITT + Adversarial Bounds
  V3-2: Within-Incumbent Heterogeneity (Qualification Channel x Phase; Starting Tier & Capital/Prov x Phase)
  V3-3: Nationwide Law-of-Avoidance (Huibi) Deployment & War-Theater vs. Non-War-Theater Bannerman Displacement
  V3-4: CBDB Strict Homonym-Proof Visibility Linkage (Strict Non-Missing Index Year & 3-Character Names Only)
  V3-5: CBDB Clean Pre-War Baseline (1840s & 1870-89 Separated), 1720-1889 Decade Event Study,
        Jiangsu-Zhejiang Occupied Core, and Literary-Works / Pure-Republican Non-Official Make Tests

Outputs saved to qing_heroes/05_outputs/tables/
"""

import json
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
OUT = ROOT / "05_outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

PROVS_18 = [
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
]
PROVS_SET = set(PROVS_18)
PROV_EN = {
    "直隶": "Zhili", "江苏": "Jiangsu", "安徽": "Anhui", "山西": "Shanxi",
    "山东": "Shandong", "河南": "Henan", "陕西": "Shaanxi", "甘肃": "Gansu",
    "浙江": "Zhejiang", "江西": "Jiangxi", "湖北": "Hubei", "湖南": "Hunan",
    "四川": "Sichuan", "福建": "Fujian", "广东": "Guangdong", "广西": "Guangxi",
    "云南": "Yunnan", "贵州": "Guizhou",
}
WAR_7 = {"广西", "湖南", "湖北", "江西", "安徽", "江苏", "浙江"}


def run_v3_1_attrition_and_bounds(df: pd.DataFrame) -> dict:
    print("[V3-1] Running 1850 Incumbent Attrition/Survivorship DID, LOCF ITT, Balanced Panel & Adversarial Bounds...")
    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"),
        prov=("prov", "first"),
        banner=("is_banner", "max"),
        xian=("xian_clean", "first"),
    ).sort_values(["person_id", "year"])

    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_SET)].copy()
    obs_years = sorted(inc["year"].unique())  # 13 observed non-1863 years: 1850..1864 excl 1853, 1863

    # Static metadata per incumbent
    meta = inc.groupby("person_id", as_index=False).agg(
        prov=("prov", "first"),
        xian=("xian", "first"),
        r0=("rank", "first"),
        last_year=("year", "max"),
        n_yrs=("year", "size"),
    )
    meta["county_cl"] = np.where(meta["xian"] != "", meta["prov"] + "_" + meta["xian"], meta["prov"] + "_UNK")
    meta["surv_p2"] = (meta["last_year"] >= 1860).astype(float)
    meta["surv_1855"] = (meta["last_year"] >= 1855).astype(float)

    # Province-level survival summary
    meta["pgrp"] = np.where(meta["prov"] == "湖南", "Hunan",
                   np.where(meta["prov"] == "安徽", "Anhui",
                   np.where(meta["prov"].isin(["江苏", "浙江"]), "Jiangsu_Zhejiang", "Other_14")))
    surv_sum = meta.groupby("pgrp", as_index=False).agg(
        n_1850=("person_id", "size"),
        mean_r0=("r0", "mean"),
        mean_yrs=("n_yrs", "mean"),
        share_multi_yr=("n_yrs", lambda s: float((s >= 2).mean())),
        share_surv_1855=("surv_1855", "mean"),
        share_surv_p2=("surv_p2", "mean"),
    )
    surv_sum.to_csv(OUT / "tab_v3_1a_survival_summary.csv", index=False, encoding="utf-8-sig")

    # Build fully balanced skeleton: 6,334 persons x 13 observed years = 82,342 rows
    skel = pd.MultiIndex.from_product([meta["person_id"].values, obs_years], names=["person_id", "year"]).to_frame(index=False)
    skel = skel.merge(meta[["person_id", "prov", "county_cl", "r0", "surv_p2"]], on="person_id", how="left")
    skel = skel.merge(inc[["person_id", "year", "rank"]], on=["person_id", "year"], how="left")
    skel["active"] = skel["rank"].notna().astype(float)

    # LOCF (Last Observation Carried Forward) for full ITT panel
    skel = skel.sort_values(["person_id", "year"])
    skel["rank_locf"] = skel.groupby("person_id")["rank"].ffill()
    skel["neg_rank_locf"] = -skel["rank_locf"]
    skel["jump15_locf"] = ((skel["r0"] - skel["rank_locf"]) >= 1.5).astype(float)
    skel["high3_locf"] = (skel["rank_locf"] <= 3.0).astype(float)

    # Adversarial bound: for disappeared Hunanese rows, impute ZERO gain (rank = r0, jump15 = 0, high3 = (r0<=3))
    # while keeping all non-Hunanese at LOCF (worst-case attrition test against Hunan!)
    is_hn_miss = (skel["prov"] == "湖南") & (skel["active"] == 0)
    skel["rank_adv"] = np.where(is_hn_miss, skel["r0"], skel["rank_locf"])
    skel["neg_rank_adv"] = -skel["rank_adv"]
    skel["jump15_adv"] = np.where(is_hn_miss, 0.0, skel["jump15_locf"])
    skel["high3_adv"] = np.where(is_hn_miss, (skel["r0"] <= 3.0).astype(float), skel["high3_locf"])

    # Phase indicators
    for df_x in [skel]:
        df_x["p1"] = df_x["year"].between(1851, 1859).astype(float)
        df_x["p2"] = df_x["year"].between(1860, 1864).astype(float)
        df_x["hn_p1"] = (df_x["prov"] == "湖南").astype(float) * df_x["p1"]
        df_x["hn_p2"] = (df_x["prov"] == "湖南").astype(float) * df_x["p2"]
        df_x["ah_p1"] = (df_x["prov"] == "安徽").astype(float) * df_x["p1"]
        df_x["ah_p2"] = (df_x["prov"] == "安徽").astype(float) * df_x["p2"]
        df_x["jz_p1"] = df_x["prov"].isin(["江苏", "浙江"]).astype(float) * df_x["p1"]
        df_x["jz_p2"] = df_x["prov"].isin(["江苏", "浙江"]).astype(float) * df_x["p2"]

    # Balanced survivors panel (those active into Phase II, using observed rows only)
    bal_surv = skel[(skel["surv_p2"] == 1) & (skel["active"] == 1)].copy()
    bal_surv["neg_rank"] = -bal_surv["rank"]
    bal_surv["jump15"] = ((bal_surv["r0"] - bal_surv["rank"]) >= 1.5).astype(float)
    bal_surv["high3"] = (bal_surv["rank"] <= 3.0).astype(float)

    rows = []
    specs = [
        ("1_Attrition_Active_On_Roster", skel, "active"),
        ("2_Full_LOCF_ITT_NegRank", skel, "neg_rank_locf"),
        ("2_Full_LOCF_ITT_Jump15", skel, "jump15_locf"),
        ("2_Full_LOCF_ITT_High3", skel, "high3_locf"),
        ("3_Balanced_P2_Survivors_NegRank", bal_surv, "neg_rank"),
        ("3_Balanced_P2_Survivors_Jump15", bal_surv, "jump15"),
        ("3_Balanced_P2_Survivors_High3", bal_surv, "high3"),
        ("4_Adversarial_Bound_NegRank", skel, "neg_rank_adv"),
        ("4_Adversarial_Bound_Jump15", skel, "jump15_adv"),
        ("4_Adversarial_Bound_High3", skel, "high3_adv"),
    ]
    for label, d_use, ycol in specs:
        f = pf.feols(f"{ycol} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year",
                     data=d_use, vcov={"CRV1": "county_cl"})
        td = f.tidy()
        for tm in ["hn_p1", "hn_p2", "ah_p2", "jz_p1", "jz_p2"]:
            rows.append({
                "spec": label, "outcome": ycol, "term": tm,
                "coef": float(td.loc[tm, "Estimate"]),
                "se": float(td.loc[tm, "Std. Error"]),
                "p": float(td.loc[tm, "Pr(>|t|)"]),
                "n_obs": int(f._N),
                "n_persons": int(d_use["person_id"].nunique()),
            })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "tab_v3_1b_attrition_and_bounds.csv", index=False, encoding="utf-8-sig")
    print("  -> V3-1 done. Survival summary:")
    print(surv_sum.to_string(index=False))
    return {"survival_summary": surv_sum.to_dict("records"), "attrition_bounds": rows}


def run_v3_2_incumbent_heterogeneity(df: pd.DataFrame, pw: pd.DataFrame) -> dict:
    print("[V3-2] Running Within-Incumbent Heterogeneity (Channel x Phase; Starting Tier & Capital/Prov x Phase)...")
    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"),
        prov=("prov", "first"),
        banner=("is_banner", "max"),
        xian=("xian_clean", "first"),
        is_cap=("is_capital", "max"),
    ).sort_values(["person_id", "year"])

    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_SET)].copy()

    pw_tp = pw[pw["window"] == "1850-1864"][["person_id", "channel"]].drop_duplicates("person_id")
    inc = inc.merge(pw_tp, on="person_id", how="left")
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["cap0"] = inc.groupby("person_id")["is_cap"].transform("first")
    inc["neg_rank"] = -inc["rank"]
    inc["jump15"] = ((inc["r0"] - inc["rank"]) >= 1.5).astype(float)
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")

    inc["p1"] = inc["year"].between(1851, 1859).astype(float)
    inc["p2"] = inc["year"].between(1860, 1864).astype(float)
    inc["is_hn"] = (inc["prov"] == "湖南").astype(float)
    inc["is_pur"] = (inc["channel"] == "purchase").astype(float)
    inc["is_milm"] = inc["channel"].isin(["military_merit", "exam_and_merit"]).astype(float)
    inc["is_lowd"] = (inc["channel"] == "lower_degree").astype(float)
    inc["is_exam"] = (inc["channel"] == "exam_upper").astype(float)

    # 2A. Empire-wide Channel x Phase within 1850 incumbents (ref = exam_upper)
    inc["pur_p1"] = inc["is_pur"] * inc["p1"]
    inc["pur_p2"] = inc["is_pur"] * inc["p2"]
    inc["milm_p1"] = inc["is_milm"] * inc["p1"]
    inc["milm_p2"] = inc["is_milm"] * inc["p2"]
    inc["lowd_p1"] = inc["is_lowd"] * inc["p1"]
    inc["lowd_p2"] = inc["is_lowd"] * inc["p2"]

    het_rows = []
    d_ch = inc[inc["channel"].isin(["exam_upper", "purchase", "military_merit", "exam_and_merit", "lower_degree"])].copy()
    for ycol in ["neg_rank", "jump15", "high3"]:
        # Model A: All provinces, channel x phase (controlling for person + year FE)
        f = pf.feols(f"{ycol} ~ pur_p1 + pur_p2 + milm_p1 + milm_p2 + lowd_p1 + lowd_p2 | person_id + year",
                     data=d_ch, vcov={"CRV1": "county_cl"})
        td = f.tidy()
        for tm in ["pur_p1", "pur_p2", "milm_p1", "milm_p2", "lowd_p1", "lowd_p2"]:
            het_rows.append({
                "panel": "A_AllProvs_Channel_vs_Exam", "subgroup": "All_18_Provs", "outcome": ycol, "term": tm,
                "coef": float(td.loc[tm, "Estimate"]), "se": float(td.loc[tm, "Std. Error"]),
                "p": float(td.loc[tm, "Pr(>|t|)"]), "n_obs": int(f._N),
            })

    # 2B. Subsample Hunan Phase I/II effect by Channel & by Starting Tier / Capital vs Provincial!
    inc["hn_p1"] = inc["is_hn"] * inc["p1"]
    inc["hn_p2"] = inc["is_hn"] * inc["p2"]
    inc["ah_p1"] = (inc["prov"] == "安徽").astype(float) * inc["p1"]
    inc["ah_p2"] = (inc["prov"] == "安徽").astype(float) * inc["p2"]
    inc["jz_p1"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p1"]
    inc["jz_p2"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p2"]

    subgroups = [
        ("B_Channel", "Upper_Exam_Only", inc[inc["is_exam"] == 1]),
        ("B_Channel", "Purchase_Only", inc[inc["is_pur"] == 1]),
        ("B_Channel", "LowerDeg_or_MilMerit", inc[(inc["is_lowd"] == 1) | (inc["is_milm"] == 1)]),
        ("C_StartPost", "Capital_1850_Incumbents", inc[inc["cap0"] == 1]),
        ("C_StartPost", "Provincial_1850_Incumbents", inc[inc["cap0"] == 0]),
        ("D_StartRank", "Mid_Tier_Rank_3b_to_5b", inc[inc["r0"].between(3.5, 5.5)]),
        ("D_StartRank", "Local_Rank_6a_to_7a", inc[inc["r0"].between(6.0, 7.0)]),
        ("D_StartRank", "Sub_Local_Rank_7b_plus", inc[inc["r0"] >= 7.5]),
    ]
    for pan, slab, d_sub in subgroups:
        n_hn = int(d_sub.loc[d_sub["is_hn"] == 1, "person_id"].nunique())
        for ycol in ["neg_rank", "jump15", "high3"]:
            try:
                f = pf.feols(f"{ycol} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year",
                             data=d_sub, vcov={"CRV1": "county_cl"})
                td = f.tidy()
                for tm in ["hn_p1", "hn_p2"]:
                    het_rows.append({
                        "panel": pan, "subgroup": f"{slab} (n_HN={n_hn})", "outcome": ycol, "term": tm,
                        "coef": float(td.loc[tm, "Estimate"]), "se": float(td.loc[tm, "Std. Error"]),
                        "p": float(td.loc[tm, "Pr(>|t|)"]), "n_obs": int(f._N),
                    })
            except Exception as e:
                print(f"    [WARN] {slab} {ycol}: {e}")

    het_df = pd.DataFrame(het_rows)
    het_df.to_csv(OUT / "tab_v3_2_incumbent_heterogeneity.csv", index=False, encoding="utf-8-sig")
    print(f"  -> V3-2 done ({len(het_rows)} estimates).")
    return {"heterogeneity": het_rows}


def run_v3_3_huibi_and_banner_theater(df: pd.DataFrame) -> dict:
    print("[V3-3] Running Nationwide Law-of-Avoidance (Huibi) Takeover & War- vs Non-War-Theater Bannerman Audit...")
    # 34 full-coverage provincial years
    full_years = sorted([y for y in df["year"].unique() if y not in {1761, 1773, 1786, 1912}])
    dufu = df[df["year"].isin(full_years) & (df["is_dufu"] == 1) & df["person_id"].notna()].copy()
    dufu["era"] = np.where(dufu["year"] <= 1798, "1_Qianlong",
                  np.where(dufu["year"] <= 1859, "2_Taiping_P1",
                  np.where(dufu["year"] <= 1864, "3_Taiping_P2", "4_LateQing")))

    # Person-year-post_prov unique postings (note: governors-general oversee 1-3 provs; post_prov records primary province)
    dp = dufu.groupby(["era", "year", "person_id"], as_index=False).agg(
        prov=("prov", "first"),
        post_prov=("post_prov", "first"),
        banner=("is_banner", "max"),
        office=("duty_office", "first"),
    )
    dp["in_war_theater"] = dp["post_prov"].isin(WAR_7).astype(int)
    dp["post_valid"] = dp["post_prov"].isin(PROVS_SET).astype(int)

    # 3A. Bannerman share & Hunan share split by Posting Theater (7 War Provinces vs 11 Non-War Provinces)
    theater_rows = []
    dp_v = dp[dp["post_valid"] == 1].copy()
    for era in ["1_Qianlong", "2_Taiping_P1", "3_Taiping_P2", "4_LateQing"]:
        for th_val, th_lab in [(1, "War_Theater_7Provs"), (0, "Non_War_11Provs")]:
            g = dp_v[(dp_v["era"] == era) & (dp_v["in_war_theater"] == th_val)]
            g_han = g[(g["banner"] == 0) & g["prov"].isin(PROVS_SET)]
            # Also peak 1856 and trough 1864 banner share if Taiping
            theater_rows.append({
                "era": era, "theater": th_lab,
                "n_person_years": int(len(g)),
                "banner_share": float(g["banner"].mean()) if len(g) else np.nan,
                "n_han_py": int(len(g_han)),
                "hunan_sh_han": float((g_han["prov"] == "湖南").mean()) if len(g_han) else np.nan,
                "anhui_sh_han": float((g_han["prov"] == "安徽").mean()) if len(g_han) else np.nan,
                "jz_sh_han": float(g_han["prov"].isin(["江苏", "浙江"]).mean()) if len(g_han) else np.nan,
            })
    # Also annual 1850, 1856, 1864 by theater!
    ann_th_rows = []
    for yr in [1850, 1856, 1859, 1862, 1864]:
        for th_val, th_lab in [(1, "War_Theater_7Provs"), (0, "Non_War_11Provs")]:
            g = dp_v[(dp_v["year"] == yr) & (dp_v["in_war_theater"] == th_val)]
            g_han = g[(g["banner"] == 0) & g["prov"].isin(PROVS_SET)]
            ann_th_rows.append({
                "year": yr, "theater": th_lab, "n_all": int(len(g)),
                "banner_share": float(g["banner"].mean()) if len(g) else np.nan,
                "hunan_sh_han": float((g_han["prov"] == "湖南").mean()) if len(g_han) else np.nan,
            })

    # 3B. Law of Avoidance (Huibi) Geographic Footprint: How many distinct provinces did Hunan / Anhui govern?
    huibi_rows = []
    for era in ["1_Qianlong", "2_Taiping_P1", "3_Taiping_P2", "4_LateQing"]:
        for orig_p, orig_en in [("湖南", "Hunan"), ("安徽", "Anhui"), ("江苏", "Jiangsu"), ("浙江", "Zhejiang")]:
            g = dp_v[(dp_v["era"] == era) & (dp_v["banner"] == 0) & (dp_v["prov"] == orig_p)]
            provs_gov = sorted(g["post_prov"].unique())
            non_home = [p for p in provs_gov if p != orig_p]
            same_home = int((g["post_prov"] == orig_p).sum())
            huibi_rows.append({
                "era": era, "origin_prov": orig_en,
                "n_exec_py": int(len(g)),
                "n_unique_officials": int(g["person_id"].nunique()),
                "n_provs_governed": int(len(provs_gov)),
                "n_nonhome_provs_governed": int(len(non_home)),
                "same_home_py": same_home,
                "share_in_nonwar_provs": float((g["in_war_theater"] == 0).mean()) if len(g) else np.nan,
                "provs_list_en": ", ".join([PROV_EN.get(p, p) for p in provs_gov]),
            })

    pd.DataFrame(theater_rows).to_csv(OUT / "tab_v3_3a_theater_displacement.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ann_th_rows).to_csv(OUT / "tab_v3_3b_theater_annual_key.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(huibi_rows).to_csv(OUT / "tab_v3_3c_huibi_footprint.csv", index=False, encoding="utf-8-sig")
    print("  -> V3-3 done.")
    print(pd.DataFrame(theater_rows).to_string(index=False))
    print(pd.DataFrame(huibi_rows)[["era", "origin_prov", "n_unique_officials", "n_nonhome_provs_governed", "same_home_py", "share_in_nonwar_provs"]].to_string(index=False))
    return {"theater": theater_rows, "theater_key_yrs": ann_th_rows, "huibi": huibi_rows}


def run_v3_4_cbdb_homonym_robust(pw: pd.DataFrame, cbdb: pd.DataFrame) -> dict:
    print("[V3-4] Running CBDB Strict Anti-Homonym Visibility Checks (Strict Index-Year + 3-Char Names Only)...")
    windows_era = [("1760-1798", 1710, 1840), ("1850-1864", 1800, 1915), ("1900-1912", 1840, 1960)]
    cb_base = cbdb[(cbdb["c_name_chn"].fillna("").str.len() >= 2) & cbdb["prov"].isin(PROVS_SET)].copy()

    reg_rows = []
    rate_rows = []
    for mode_lab, min_len, require_idx_yr in [
        ("1_Baseline_2plus_AllowNullYr", 2, False),
        ("2_Strict_NonNull_IndexYear", 2, True),
        ("3_Strict_3CharNames_And_IndexYr", 3, True),
    ]:
        all_m = []
        for w, y_lo, y_hi in windows_era:
            if require_idx_yr:
                sub_cb = cb_base[(cb_base["c_name_chn"].str.len() >= min_len) & cb_base["c_index_year"].between(y_lo, y_hi)]
            else:
                sub_cb = cb_base[(cb_base["c_name_chn"].str.len() >= min_len) & (cb_base["c_index_year"].isna() | cb_base["c_index_year"].between(y_lo, y_hi))]

            sin_k = set(zip(sub_cb.loc[sub_cb["has_sinica"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_sinica"] == 1, "prov"]))
            wik_k = set(zip(sub_cb.loc[sub_cb["has_wiki"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_wiki"] == 1, "prov"]))
            ind_k = set(zip(sub_cb.loc[sub_cb["has_indep"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_indep"] == 1, "prov"]))

            sub_p = pw[
                (pw["window"] == w) & (pw["is_civ_any"] == 1) & (pw["is_banner"] == 0) &
                (pw["name"].fillna("").str.len() >= min_len) & pw["prov"].isin(PROVS_SET)
            ].copy()
            keys = list(zip(sub_p["name"], sub_p["prov"]))
            sub_p["m_sinica"] = [int(k in sin_k) for k in keys]
            sub_p["m_wiki"] = [int(k in wik_k) for k in keys]
            sub_p["m_indep"] = [int(k in ind_k) for k in keys]
            sub_p["tier"] = np.where(sub_p["best_rank"] <= 3.0, "1_Top(<=3a)",
                            np.where(sub_p["best_rank"] <= 4.5, "2_Mid(3b-4b)",
                            np.where(sub_p["best_rank"] <= 7.0, "3_Local(5a-7a)", "4_Sub(7b+)")))
            sub_p["ch3"] = np.where(sub_p["channel"].isin(["military_merit", "exam_and_merit"]), "MilMerit",
                           np.where(sub_p["channel"] == "exam_upper", "Exam",
                           np.where(sub_p["channel"] == "purchase", "Purchase", "Other")))
            all_m.append(sub_p[["window", "person_id", "prov", "tier", "ch3", "m_sinica", "m_wiki", "m_indep"]])

        reg_df = pd.concat(all_m, ignore_index=True)
        reg_df = reg_df[reg_df["tier"].isin(["1_Top(<=3a)", "2_Mid(3b-4b)", "3_Local(5a-7a)"]) & reg_df["ch3"].isin(["Exam", "Purchase", "MilMerit"])].copy()
        reg_df["is_purchase"] = (reg_df["ch3"] == "Purchase").astype(float)
        reg_df["is_milmerit"] = (reg_df["ch3"] == "MilMerit").astype(float)
        reg_df["is_top"] = (reg_df["tier"] == "1_Top(<=3a)").astype(float)
        reg_df["pur_x_top"] = reg_df["is_purchase"] * reg_df["is_top"]
        reg_df["mil_x_top"] = reg_df["is_milmerit"] * reg_df["is_top"]

        # Wartime rates check
        dtp = reg_df[reg_df["window"] == "1850-1864"]
        for t_lab, ch_lab in [("3_Local(5a-7a)", "Exam"), ("3_Local(5a-7a)", "Purchase"),
                              ("1_Top(<=3a)", "Exam"), ("1_Top(<=3a)", "MilMerit"), ("1_Top(<=3a)", "Purchase")]:
            g = dtp[(dtp["tier"] == t_lab) & (dtp["ch3"] == ch_lab)]
            rate_rows.append({
                "mode": mode_lab, "tier": t_lab, "channel": ch_lab, "n": int(len(g)),
                "sinica": float(g["m_sinica"].mean()) if len(g) else np.nan,
                "wiki": float(g["m_wiki"].mean()) if len(g) else np.nan,
                "any_indep": float(g["m_indep"].mean()) if len(g) else np.nan,
            })

        for ycol in ["m_sinica", "m_wiki", "m_indep"]:
            f1 = pf.feols(f"{ycol} ~ is_purchase + is_milmerit | tier + prov + window", data=reg_df, vcov={"CRV1": "prov"})
            t1 = f1.tidy()
            reg_rows.append({
                "mode": mode_lab, "sample": "Pooled_3Win", "outcome": ycol, "term": "is_purchase",
                "coef": float(t1.loc["is_purchase", "Estimate"]), "se": float(t1.loc["is_purchase", "Std. Error"]),
                "p": float(t1.loc["is_purchase", "Pr(>|t|)"]), "n": int(f1._N),
            })
            f2 = pf.feols(f"{ycol} ~ is_purchase + is_milmerit + pur_x_top + mil_x_top | tier + prov", data=dtp, vcov={"CRV1": "prov"})
            t2 = f2.tidy()
            for tm in ["is_purchase", "mil_x_top"]:
                reg_rows.append({
                    "mode": mode_lab, "sample": "Taiping_1850_64", "outcome": ycol, "term": tm,
                    "coef": float(t2.loc[tm, "Estimate"]), "se": float(t2.loc[tm, "Std. Error"]),
                    "p": float(t2.loc[tm, "Pr(>|t|)"]), "n": int(f2._N),
                })

    pd.DataFrame(reg_rows).to_csv(OUT / "tab_v3_4a_homonym_reg.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rate_rows).to_csv(OUT / "tab_v3_4b_homonym_rates.csv", index=False, encoding="utf-8-sig")
    print("  -> V3-4 done.")
    print(pd.DataFrame(reg_rows).to_string(index=False))
    return {"homonym_reg": reg_rows, "homonym_rates": rate_rows}


def run_v3_5_cbdb_cohort_extensions(cbdb: pd.DataFrame) -> dict:
    print("[V3-5] Running CBDB Clean Pre-War Reference (1720-1809), 1720-1889 Dynamic Event Study, JZ Occupied Core, Literary & Republican Tests...")
    decades_17 = list(range(1720, 1890, 10))  # 17 decades: 1720s..1880s

    def build_panel(dy_list, extra_mask=None):
        cb = cbdb[cbdb["c_dy"].isin(dy_list) & cbdb["c_birthyear"].between(1720, 1889) & cbdb["prov"].isin(PROVS_SET) & (cbdb["has_indep"] == 1)].copy()
        if extra_mask is not None:
            cb = cb[extra_mask(cb)].copy()
        cb["decade"] = (cb["c_birthyear"] // 10) * 10
        g = pd.MultiIndex.from_product([PROVS_18, decades_17], names=["prov", "decade"]).to_frame(index=False)
        agg = cb.groupby(["prov", "decade"]).agg(
            n_ind=("c_personid", "size"),
            n_sin=("has_sinica", "sum"),
            n_wik=("has_wiki", "sum"),
            n_wrk=("has_works", "sum"),
        ).reset_index()
        g = g.merge(agg, on=["prov", "decade"], how="left").fillna(0)
        for c in ["n_ind", "n_sin", "n_wik", "n_wrk"]:
            tot = g.groupby("decade")[c].transform("sum")
            g[f"sh_{c}"] = g[c] / tot.replace(0, np.nan)
        g["is_reveal"] = g["decade"].isin([1810, 1820, 1830]).astype(float)
        g["is_adol"] = (g["decade"] == 1840).astype(float)
        g["is_make"] = g["decade"].isin([1850, 1860]).astype(float)
        g["is_post"] = g["decade"].isin([1870, 1880]).astype(float)
        g["dec_idx"] = (g["decade"] - 1720) / 10.0
        return g, int(len(cb))

    g_main, n_main = build_panel([20, 21])
    g_non_sin, n_non_sin = build_panel([20, 21], lambda d: d["has_sinica"] == 0)  # Strictly NON-Qing-Imperial-Archive biographies!

    # 5A. Clean Pre-War Reference (1720-1809 ONLY!) with explicit 1840s Adolescent & 1870-89 Post-War dummies
    # Evaluated for Hunan, Anhui, (Anhui, Hunan), and (Jiangsu, Zhejiang) with exact RI!
    clean_rows = []
    for sample_lab, gdf, use_trend, outc in [
        ("CleanRef_1720_1809_Baseline", g_main, False, "sh_n_sin"),
        ("CleanRef_1720_1809_Baseline", g_main, False, "sh_n_wik"),
        ("CleanRef_1720_1809_Baseline", g_main, False, "sh_n_wrk"),
        ("CleanRef_1720_1809_ProvTrends", g_main, True, "sh_n_sin"),
        ("CleanRef_1720_1809_ProvTrends", g_main, True, "sh_n_wik"),
        ("CleanRef_1720_1809_ProvTrends", g_main, True, "sh_n_wrk"),
        ("NonImperialArchive_Wiki", g_non_sin, False, "sh_n_wik"),
        ("NonImperialArchive_Wiki_Trends", g_non_sin, True, "sh_n_wik"),
    ]:
        rev_m, ado_m, mak_m, pst_m, dif_m = {}, {}, {}, {}, {}
        for pv in PROVS_18:
            gdf["tr_rev"] = (gdf["prov"] == pv).astype(float) * gdf["is_reveal"]
            gdf["tr_ado"] = (gdf["prov"] == pv).astype(float) * gdf["is_adol"]
            gdf["tr_mak"] = (gdf["prov"] == pv).astype(float) * gdf["is_make"]
            gdf["tr_pst"] = (gdf["prov"] == pv).astype(float) * gdf["is_post"]
            fe_rhs = "prov + decade + prov[dec_idx]" if use_trend else "prov + decade"
            f = pf.feols(f"{outc} ~ tr_rev + tr_ado + tr_mak + tr_pst | {fe_rhs}", data=gdf)
            td = f.tidy()
            rev_m[pv] = float(td.loc["tr_rev", "Estimate"])
            ado_m[pv] = float(td.loc["tr_ado", "Estimate"])
            mak_m[pv] = float(td.loc["tr_mak", "Estimate"])
            pst_m[pv] = float(td.loc["tr_pst", "Estimate"])
            dif_m[pv] = rev_m[pv] - mak_m[pv]

        r_rev = sorted(rev_m.items(), key=lambda kv: -kv[1])
        r_dif = sorted(dif_m.items(), key=lambda kv: -kv[1])
        hn_rev_rk = [k for k, _ in r_rev].index("湖南") + 1
        hn_dif_rk = [k for k, _ in r_dif].index("湖南") + 1

        pairs_dif, pairs_rev, pairs_mak = [], [], []
        for i in range(18):
            for j in range(i + 1, 18):
                a, b = PROVS_18[i], PROVS_18[j]
                pairs_rev.append(((a, b), (rev_m[a] + rev_m[b]) / 2.0))
                pairs_mak.append(((a, b), (mak_m[a] + mak_m[b]) / 2.0))
                pairs_dif.append(((a, b), (dif_m[a] + dif_m[b]) / 2.0))
        pairs_rev.sort(key=lambda kv: -kv[1])
        pairs_dif.sort(key=lambda kv: -kv[1])
        pairs_mak_asc = sorted(pairs_mak, key=lambda kv: kv[1])
        pairs_rev_asc = sorted(pairs_rev, key=lambda kv: kv[1])

        ha_dif_rk = [k for k, _ in pairs_dif].index(("安徽", "湖南")) + 1
        ha_rev_rk = [k for k, _ in pairs_rev].index(("安徽", "湖南")) + 1
        jz_rev_bot = [k for k, _ in pairs_rev_asc].index(("江苏", "浙江")) + 1
        jz_mak_bot = [k for k, _ in pairs_mak_asc].index(("江苏", "浙江")) + 1

        clean_rows.append({
            "spec": sample_lab, "outcome": outc, "n_cells": int(len(gdf)),
            "hn_rev": rev_m["湖南"], "hn_adol": ado_m["湖南"], "hn_make": mak_m["湖南"], "hn_post7080": pst_m["湖南"],
            "hn_diff": dif_m["湖南"], "hn_rev_rk18": hn_rev_rk, "hn_diff_rk18": hn_dif_rk,
            "ah_rev": rev_m["安徽"], "ah_adol": ado_m["安徽"], "ah_make": mak_m["安徽"], "ah_post7080": pst_m["安徽"],
            "ha_pair_diff": (dif_m["湖南"] + dif_m["安徽"]) / 2.0, "ha_pair_diff_rk153": ha_dif_rk, "ha_pair_diff_p": ha_dif_rk / 153.0,
            "ha_pair_rev_rk153": ha_rev_rk, "ha_pair_rev_p": ha_rev_rk / 153.0,
            "jz_pair_rev": (rev_m["江苏"] + rev_m["浙江"]) / 2.0, "jz_rev_bot153": jz_rev_bot,
            "jz_pair_make": (mak_m["江苏"] + mak_m["浙江"]) / 2.0, "jz_mak_bot153": jz_mak_bot,
        })

    # 5B. Decade-by-Decade Dynamic Event Study (1720s..1880s, ref = 1800s) for Hunan, Anhui, Jiangsu-Zhejiang
    # Computing raw demeaned relative-to-1720-1809 pre-war mean AND exact TWFE event-study coefficients!
    ev_rows = []
    for outc in ["sh_n_sin", "sh_n_wik", "sh_n_wrk"]:
        for grp_lab, p_list in [("Hunan", ["湖南"]), ("Anhui", ["安徽"]), ("Jiangsu_Zhejiang", ["江苏", "浙江"])]:
            gdf = g_main.copy()
            gdf["in_grp"] = gdf["prov"].isin(p_list).astype(float)
            # Collapse to province-decade, interact in_grp with every decade != 1800
            terms = []
            for dec in decades_17:
                if dec == 1800:
                    continue
                col = f"d_{dec}"
                gdf[col] = gdf["in_grp"] * (gdf["decade"] == dec).astype(float)
                terms.append(col)
            f = pf.feols(f"{outc} ~ {' + '.join(terms)} | prov + decade", data=gdf, vcov={"CRV1": "prov"})
            td = f.tidy()
            # Also store raw group sum share in each decade
            grp_raw = g_main[g_main["prov"].isin(p_list)].groupby("decade")[outc].sum()
            for dec in decades_17:
                if dec == 1800:
                    c_est, c_se = 0.0, 0.0
                else:
                    col = f"d_{dec}"
                    c_est, c_se = float(td.loc[col, "Estimate"]), float(td.loc[col, "Std. Error"])
                ev_rows.append({
                    "outcome": outc, "group": grp_lab, "decade": dec,
                    "raw_group_share": float(grp_raw.get(dec, np.nan)),
                    "did_coef_per_prov": c_est, "did_se": c_se,
                })

    # 5C. Pure Republican (c_dy = 21) birth cohorts (1850-1889): check if Hunan/Anhui war-born (1850-69) surged in Republican era!
    rep_cb = cbdb[(cbdb["c_dy"] == 21) & cbdb["c_birthyear"].between(1850, 1889) & cbdb["prov"].isin(PROVS_SET) & (cbdb["has_indep"] == 1)].copy()
    rep_cb["decade"] = (rep_cb["c_birthyear"] // 10) * 10
    rep_cb["pgrp"] = np.where(rep_cb["prov"] == "湖南", "Hunan",
                     np.where(rep_cb["prov"] == "安徽", "Anhui",
                     np.where(rep_cb["prov"].isin(["江苏", "浙江"]), "Jiangsu_Zhejiang", "Other_14")))
    rep_tab = rep_cb.groupby(["decade", "pgrp"], as_index=False).agg(
        n_ind=("c_personid", "size"), n_wik=("has_wiki", "sum")
    )
    rep_tot = rep_tab.groupby("decade", as_index=False).agg(tot_ind=("n_ind", "sum"), tot_wik=("n_wik", "sum"))
    rep_tab = rep_tab.merge(rep_tot, on="decade")
    rep_tab["sh_ind"] = rep_tab["n_ind"] / rep_tab["tot_ind"]
    rep_tab["sh_wik"] = rep_tab["n_wik"] / rep_tab["tot_wik"].replace(0, np.nan)

    pd.DataFrame(clean_rows).to_csv(OUT / "tab_v3_5a_cbdb_clean_baseline.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ev_rows).to_csv(OUT / "tab_v3_5b_cbdb_decade_event_study.csv", index=False, encoding="utf-8-sig")
    rep_tab.to_csv(OUT / "tab_v3_5c_cbdb_republican_1850_1889.csv", index=False, encoding="utf-8-sig")
    print(f"  -> V3-5 done (N_main 1720-1889 = {n_main}, N_non_imperial = {n_non_sin}, N_rep_1850_89 = {len(rep_cb)}).")
    print(pd.DataFrame(clean_rows)[["spec", "outcome", "hn_rev", "hn_adol", "hn_make", "hn_post7080", "ha_pair_diff", "ha_pair_diff_rk153", "ha_pair_diff_p"]].to_string(index=False))
    return {"n_main_1720_1889": n_main, "n_non_sin": n_non_sin, "clean_baseline": clean_rows}


def main():
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    pw = pd.read_parquet(DATA / "cgedq_person_window.parquet")
    cbdb = pd.read_parquet(DATA / "cbdb_qing_republic_clean.parquet")

    res = {}
    res["v3_1"] = run_v3_1_attrition_and_bounds(df)
    res["v3_2"] = run_v3_2_incumbent_heterogeneity(df, pw)
    res["v3_3"] = run_v3_3_huibi_and_banner_theater(df)
    res["v3_4"] = run_v3_4_cbdb_homonym_robust(pw, cbdb)
    res["v3_5"] = run_v3_5_cbdb_cohort_extensions(cbdb)

    with open(OUT / "v3_armor_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nALL 5 V3 ARMOR EXTENSIONS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
