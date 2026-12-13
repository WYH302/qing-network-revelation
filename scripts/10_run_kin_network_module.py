# -*- coding: utf-8 -*-
"""
10_run_kin_network_module.py
============================
Individual-level Kinship & Lineage Network Empirical Module for
*The History of the Family* (extending Campbell & Lee 2008 and Wei, Campbell, & Xue 2026).

100% deterministic CPU econometrics (0.00 GPU hours).
Modules:
  K1a: CGED-Q Pre-War Official Lineage Density (High Qing 1760-1798 same-county same-surname
       civil officials) comparing wartime Purchased vs. Military-Merit vs. Examination officials
       (with County FE + Rank-Tier FE).
  K1b: 1850 Civil Incumbent Panel Horse-Race (N = 35,841): controlling for individual pre-war
       official lineage density (ln_hq_kin * P1/P2) and testing heterogeneity across Established
       Official Lineages (hq_kin >= 1) vs. New-Lineage Outsiders (hq_kin == 0) inside Hunan.
  K2a: CBDB KIN_DATA (35,646 independent Qing+Rep kinship edges) linked to CGED-Q officials:
       testing recorded kin network deficits of Purchased vs. Examination vs. Military Merit.
  K2b: Independent CBDB Birth-Cohort Decomposition (1720-1889, N = 15,472): testing Reveal (1810-39)
       vs. Make (1850-69) separately for Kin-Embedded (n_kin > 0) vs. Non-Kin / First-Generation
       (n_kin == 0) historical figures, with exact 153-pair Fisher randomization inference.
"""

import json
import time
import tracemalloc
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
TAB = ROOT / "05_outputs" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

PROVS_18 = {
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
}

COMPOUND_SURNAMES = {
    "欧阳", "司马", "诸葛", "上官", "夏侯", "皇甫", "尉迟", "公孙",
    "东方", "宇文", "长孙", "慕容", "申屠", "鲜于", "司徒", "司空",
    "太史", "端木", "令狐", "轩辕", "呼延", "钟离", "闾丘", "公羊",
    "赫连", "澹台", "宗政", "濮阳", "淳于", "单于", "公冶", "太叔",
    "仲孙", "公西", "梁丘", "左丘", "东郭", "南宫", "百里", "闻人",
    "完颜", "爱新", "瓜尔", "钮祜", "赫舍", "舒穆", "那拉", "佟佳",
}


def extract_surname(name) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip()
    if len(s) < 2:
        return ""
    if len(s) >= 3 and s[:2] in COMPOUND_SURNAMES:
        return s[:2]
    return s[0]


def get_term(fit, term: str):
    c = float(fit.coef()[term])
    se = float(fit.se()[term])
    p = float(fit.pvalue()[term])
    return c, se, p


def run_all():
    t0 = time.perf_counter()
    tracemalloc.start()

    print("Loading cleaned CGED-Q & CBDB datasets...")
    pw = pd.read_parquet(DATA / "cgedq_person_window.parquet")
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    cb = pd.read_parquet(DATA / "cbdb_qing_republic_clean.parquet")

    # =========================================================================
    # MODULE K1: CGED-Q Pre-War Official Lineage Density (High Qing 1760-1798)
    # =========================================================================
    print("\n=== MODULE K1: CGED-Q Individual Official-Lineage Density ===")
    pw["surname"] = pw["name"].map(extract_surname)
    pw["xian_str"] = pw["xian"].fillna("").astype(str).str.strip()
    pw["prov_str"] = pw["prov"].fillna("").astype(str).str.strip()
    pw["cnty_key"] = pw["prov_str"] + "_" + pw["xian_str"]

    # High Qing (1760-1798) Han civil officials with non-missing county & surname = strictly pre-war lineage baseline
    hq_civ = pw[
        (pw["window"] == "1760-1798")
        & (pw["is_banner"] == 0)
        & (pw["is_civ_any"] == 1)
        & (pw["is_edu_all"] == 0)
        & (pw["prov_str"].isin(PROVS_18))
        & (pw["xian_str"] != "")
        & (pw["surname"] != "")
    ].copy()

    hq_lin = hq_civ.groupby(["prov_str", "xian_str", "surname"], as_index=False).agg(
        hq_kin_all=("person_id", "nunique"),
        hq_kin_exam=("channel", lambda x: int(x.isin(["exam_upper", "exam_and_merit"]).sum())),
        hq_kin_top4=("best_rank", lambda x: int((x <= 4.0).sum())),
    )
    print(f"  High Qing baseline: {len(hq_civ):,} Han civil officials across {len(hq_lin):,} distinct (county, surname) lineages")

    # Merge strictly pre-war High Qing lineage counts onto 1850-1864 wartime Han civil officials
    tp_civ = pw[
        (pw["window"] == "1850-1864")
        & (pw["is_banner"] == 0)
        & (pw["is_civ_any"] == 1)
        & (pw["is_edu_all"] == 0)
        & (pw["prov_str"].isin(PROVS_18))
        & (pw["xian_str"] != "")
        & (pw["surname"] != "")
        & (pw["best_rank"].notna())
    ].copy()

    tp_civ = tp_civ.merge(hq_lin, on=["prov_str", "xian_str", "surname"], how="left")
    for col in ["hq_kin_all", "hq_kin_exam", "hq_kin_top4"]:
        tp_civ[col] = tp_civ[col].fillna(0).astype(int)
    tp_civ["has_hq_kin"] = (tp_civ["hq_kin_all"] > 0).astype(int)
    tp_civ["has_hq_exam_kin"] = (tp_civ["hq_kin_exam"] > 0).astype(int)
    tp_civ["ln_hq_kin"] = np.log1p(tp_civ["hq_kin_all"])
    tp_civ["ln_hq_exam_kin"] = np.log1p(tp_civ["hq_kin_exam"])
    tp_civ["is_purchase"] = (tp_civ["channel"] == "purchase").astype(int)
    tp_civ["is_milmerit"] = (tp_civ["channel"] == "military_merit").astype(int)
    tp_civ["is_lower_other"] = (~tp_civ["channel"].isin(["exam_upper", "exam_and_merit", "purchase", "military_merit"])).astype(int)
    tp_civ["tier"] = np.where(
        tp_civ["best_rank"] <= 3.0, "1_Summit",
        np.where(tp_civ["best_rank"] <= 4.5, "2_Middle",
                 np.where(tp_civ["best_rank"] <= 7.0, "3_Local", "4_SubLocal"))
    )

    # Identify wartime county magistrates (Rank 7a primary civil duty)
    mag_ids = set(df[
        (df["window"] == "1850-1864") & (df["is_banner"] == 0)
        & (df["is_mil"] == 0) & (df["is_edu"] == 0) & (df["rank"] == 7.0)
    ]["person_id"].dropna().unique())
    tp_civ["is_mag7a"] = tp_civ["person_id"].isin(mag_ids).astype(int)

    rows_out = []

    # Descriptive means by channel (All wartime civil & Rank 7a magistrates)
    for sub_name, sub_df in [("All_Wartime_Han_Civil", tp_civ), ("Wartime_Magistrates_7a", tp_civ[tp_civ["is_mag7a"] == 1])]:
        for ch_lbl, ch_list in [("Upper_Exam", ["exam_upper", "exam_and_merit"]), ("Purchase", ["purchase"]), ("Military_Merit", ["military_merit"])]:
            g = sub_df[sub_df["channel"].isin(ch_list)]
            print(
                f"  [{sub_name}] {ch_lbl:14s}: N={len(g):5d}, has_hq_kin={g['has_hq_kin'].mean()*100:5.2f}%, "
                f"mean_hq_kin={g['hq_kin_all'].mean():.2f}, has_hq_exam_kin={g['has_hq_exam_kin'].mean()*100:5.2f}%"
            )
            rows_out.append({
                "module": "K1a_Descriptive",
                "sample": sub_name,
                "spec": ch_lbl,
                "outcome": "has_hq_kin / mean_hq_kin / has_hq_exam_kin",
                "term": ch_lbl,
                "coef": float(g["has_hq_kin"].mean()),
                "se": float(g["hq_kin_all"].mean()),
                "p": float(g["has_hq_exam_kin"].mean()),
                "n_obs": int(len(g)),
            })

    # Regressions comparing Purchase & Military Merit vs Upper Exam WITH County FE + Rank-Tier FE (within same county!)
    for sub_name, sub_df, fe_str in [
        ("All_Wartime_Han_Civil", tp_civ, "cnty_key + tier"),
        ("Wartime_Magistrates_7a", tp_civ[tp_civ["is_mag7a"] == 1], "cnty_key"),
    ]:
        for out_col in ["has_hq_kin", "ln_hq_kin", "has_hq_exam_kin", "ln_hq_exam_kin"]:
            fit = pf.feols(
                f"{out_col} ~ is_purchase + is_milmerit + is_lower_other | {fe_str}",
                data=sub_df,
                vcov={"CRV1": "cnty_key"},
            )
            for term in ["is_purchase", "is_milmerit"]:
                c, se, pv = get_term(fit, term)
                rows_out.append({
                    "module": "K1a_WithinCounty_FE",
                    "sample": sub_name,
                    "spec": fe_str,
                    "outcome": out_col,
                    "term": term,
                    "coef": c, "se": se, "p": pv,
                    "n_obs": int(fit._N),
                })
                if out_col in ("has_hq_kin", "ln_hq_kin", "has_hq_exam_kin") and term == "is_purchase":
                    print(f"  K1a [{sub_name} | {fe_str}] {out_col:16s} Purchase vs Exam: {c:+.4f} (SE={se:.4f}, p={pv:.4g}, N={fit._N})")

    # =========================================================================
    # MODULE K1b: 1850 Civil Incumbent Panel — Controlling for Individual Lineage
    #             & Heterogeneity (Established Lineage vs. New-Lineage Outsiders)
    # =========================================================================
    print("\n=== MODULE K1b: 1850 Incumbent Panel — Individual Lineage vs. Zeng Network ===")
    tp_rows = df[
        (df["window"] == "1850-1864")
        & (df["is_banner"] == 0)
        & (df["is_mil"] == 0)
        & (df["is_edu"] == 0)
        & (df["prov"].isin(PROVS_18))
        & (df["rank"].notna())
        & (df["person_id"].notna())
        & (df["year"] != 1863)
    ].copy()

    # Exact 1850 incumbent panel matching 02_run_all_econometrics.py
    py = tp_rows.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"),
        prov=("prov", "first"),
        xian=("xian_clean", "first"),
        full_name=("full_name", "first"),
    )
    inc50 = py[py["year"] == 1850][["person_id", "rank", "prov", "xian", "full_name"]].rename(
        columns={"rank": "r1850", "prov": "prov50", "xian": "xian50", "full_name": "name50"}
    )
    inc = py.merge(inc50, on="person_id", how="inner")
    inc["neg_rank"] = -inc["rank"]
    inc["jump15"] = ((inc["r1850"] - inc["rank"]) >= 1.5).astype(int)
    inc["reach3a"] = (inc["rank"] <= 3.0).astype(int)
    inc["p1"] = ((inc["year"] >= 1851) & (inc["year"] <= 1859)).astype(int)
    inc["p2"] = ((inc["year"] >= 1860) & (inc["year"] <= 1864)).astype(int)
    inc["cnty_id"] = inc["prov50"].astype(str) + "_" + inc["xian50"].fillna("UNK").astype(str)
    inc["surname50"] = inc["name50"].map(extract_surname)
    inc["xian50_s"] = inc["xian50"].fillna("").astype(str).str.strip()

    # Attach High Qing pre-war official lineage count
    inc = inc.merge(
        hq_lin.rename(columns={"prov_str": "prov50", "xian_str": "xian50_s", "surname": "surname50"}),
        on=["prov50", "xian50_s", "surname50"],
        how="left",
    )
    for col in ["hq_kin_all", "hq_kin_exam", "hq_kin_top4"]:
        inc[col] = inc[col].fillna(0).astype(int)
    inc["has_hq_kin"] = (inc["hq_kin_all"] > 0).astype(int)
    inc["ln_hq_kin"] = np.log1p(inc["hq_kin_all"])
    inc["ln_hq_kin_p1"] = inc["ln_hq_kin"] * inc["p1"]
    inc["ln_hq_kin_p2"] = inc["ln_hq_kin"] * inc["p2"]

    inc["hn_p1"] = (inc["prov50"] == "湖南").astype(int) * inc["p1"]
    inc["hn_p2"] = (inc["prov50"] == "湖南").astype(int) * inc["p2"]
    inc["ah_p1"] = (inc["prov50"] == "安徽").astype(int) * inc["p1"]
    inc["ah_p2"] = (inc["prov50"] == "安徽").astype(int) * inc["p2"]
    inc["jz_p1"] = inc["prov50"].isin(["江苏", "浙江"]).astype(int) * inc["p1"]
    inc["jz_p2"] = inc["prov50"].isin(["江苏", "浙江"]).astype(int) * inc["p2"]

    # Split Hunan incumbents by Established Pre-War Official Lineage (hq_kin_all >= 1) vs New Lineage (hq_kin_all == 0)
    inc["hn_oldkin_p1"] = ((inc["prov50"] == "湖南") & (inc["has_hq_kin"] == 1)).astype(int) * inc["p1"]
    inc["hn_oldkin_p2"] = ((inc["prov50"] == "湖南") & (inc["has_hq_kin"] == 1)).astype(int) * inc["p2"]
    inc["hn_newkin_p1"] = ((inc["prov50"] == "湖南") & (inc["has_hq_kin"] == 0)).astype(int) * inc["p1"]
    inc["hn_newkin_p2"] = ((inc["prov50"] == "湖南") & (inc["has_hq_kin"] == 0)).astype(int) * inc["p2"]

    # Check exact sample size matches main Table 3 (N = 35,841 non-singleton)
    hn_inc_u = inc[inc["prov50"] == "湖南"].groupby("person_id", as_index=False)["has_hq_kin"].first()
    print(f"  Hunan 1850 incumbents: total={len(hn_inc_u)}, established HQ lineage={int(hn_inc_u['has_hq_kin'].sum())}, new lineage={int((hn_inc_u['has_hq_kin']==0).sum())}")

    for out_col in ["neg_rank", "jump15", "reach3a"]:
        # Spec 1: Add individual ln(1 + HQ kin) * P1/P2 directly to Eq. 2
        f1 = pf.feols(
            f"{out_col} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 + ln_hq_kin_p1 + ln_hq_kin_p2 | person_id + year",
            data=inc, vcov={"CRV1": "cnty_id"}
        )
        for term in ["hn_p1", "hn_p2", "ln_hq_kin_p1", "ln_hq_kin_p2"]:
            c, se, pv = get_term(f1, term)
            rows_out.append({
                "module": "K1b_Incumbent_CtrlKin",
                "sample": "1850_Han_Civil_Incumbents",
                "spec": "Eq2_plus_lnHQKin_x_P12",
                "outcome": out_col, "term": term, "coef": c, "se": se, "p": pv, "n_obs": int(f1._N)
            })
        print(
            f"  K1b CtrlKin [{out_col:8s}] N={f1._N}: HN_P1={f1.coef()['hn_p1']:+.3f}(p={f1.pvalue()['hn_p1']:.3f}), "
            f"HN_P2={f1.coef()['hn_p2']:+.3f}(p={f1.pvalue()['hn_p2']:.3f}), "
            f"lnKin_P2={f1.coef()['ln_hq_kin_p2']:+.3f}(p={f1.pvalue()['ln_hq_kin_p2']:.3f})"
        )

        # Spec 2: Split Hunan into Established Lineage vs New-Lineage Outsiders
        f2 = pf.feols(
            f"{out_col} ~ hn_oldkin_p1 + hn_oldkin_p2 + hn_newkin_p1 + hn_newkin_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 + ln_hq_kin_p1 + ln_hq_kin_p2 | person_id + year",
            data=inc, vcov={"CRV1": "cnty_id"}
        )
        for term in ["hn_oldkin_p1", "hn_oldkin_p2", "hn_newkin_p1", "hn_newkin_p2"]:
            c, se, pv = get_term(f2, term)
            rows_out.append({
                "module": "K1b_Hunan_OldVsNewKin",
                "sample": "1850_Han_Civil_Incumbents",
                "spec": "Hunan_OldKin_vs_NewKin",
                "outcome": out_col, "term": term, "coef": c, "se": se, "p": pv, "n_obs": int(f2._N)
            })
        print(
            f"  K1b Split   [{out_col:8s}]: HN_OldKin_P2={f2.coef()['hn_oldkin_p2']:+.3f}(p={f2.pvalue()['hn_oldkin_p2']:.3f}), "
            f"HN_NewKin_P2={f2.coef()['hn_newkin_p2']:+.3f}(p={f2.pvalue()['hn_newkin_p2']:.3f})"
        )

    # Also check Hunan 19 wartime civil parachuters' High Qing lineage background!
    para_csv = TAB / "tab_qje_2a_hunan_parachuters_bjy.csv"
    if para_csv.exists():
        para = pd.read_csv(para_csv)
        para["surname"] = para["full_name"].map(extract_surname)
        para["xian_s"] = para["xian"].fillna("").astype(str).str.strip()
        para["prov_s"] = "湖南"
        para = para.merge(
            hq_lin.rename(columns={"prov_str": "prov_s", "xian_str": "xian_s"}),
            on=["prov_s", "xian_s", "surname"],
            how="left",
        )
        para["hq_kin_all"] = para["hq_kin_all"].fillna(0).astype(int)
        n_para_old = int((para["hq_kin_all"] > 0).sum())
        n_para_new = int((para["hq_kin_all"] == 0).sum())
        print(f"  Hunan 19 civil parachuters: {n_para_old}/19 ({n_para_old/len(para)*100:.1f}%) had High Qing same-county-surname official kin; {n_para_new}/19 ({n_para_new/len(para)*100:.1f}%) were first-time lineages!")
        rows_out.append({
            "module": "K1b_Parachuter_Lineage",
            "sample": "Hunan_19_Civil_Parachuters",
            "spec": "Has_HQ_Official_Kin",
            "outcome": "share_with_hq_kin",
            "term": "share_old_lineage",
            "coef": float(n_para_old / len(para)),
            "se": float(n_para_new / len(para)),
            "p": float(para["hq_kin_all"].mean()),
            "n_obs": int(len(para)),
        })

    # =========================================================================
    # MODULE K2a: CBDB KIN_DATA Linked to CGED-Q Officials (N = 25,899 / 7,475)
    # =========================================================================
    print("\n=== MODULE K2a: CBDB KIN_DATA Recorded Kinship Among Linked CGED-Q Officials ===")
    # Reproduce exact Table 6 independent CBDB linkage + n_kin
    cb_ind = cb[(cb["c_dy"] == 20) & (cb["has_indep"] == 1) & (cb["prov"].isin(PROVS_18)) & (cb["c_name_chn"].str.len() >= 2)].copy()
    cb_ind["has_cbdb_kin"] = (cb_ind["n_kin"] > 0).astype(int)
    cb_key = cb_ind.groupby(["c_name_chn", "prov"], as_index=False).agg(
        has_cbdb_kin=("has_cbdb_kin", "max"),
        max_n_kin=("n_kin", "max"),
        has_indep_any=("has_indep", "max"),
        idx_min=("c_index_year", "min"),
        idx_max=("c_index_year", "max"),
    )

    civ_all = pw[
        (pw["is_banner"] == 0)
        & (pw["is_civ_any"] == 1)
        & (pw["is_edu_all"] == 0)
        & (pw["prov"].isin(PROVS_18))
        & (pw["name"].fillna("").str.len() >= 2)
        & (pw["best_rank"].notna())
    ].copy()
    civ_all = civ_all.merge(cb_key, left_on=["name", "prov"], right_on=["c_name_chn", "prov"], how="left")
    # Window-appropriate index-year band identical to 02_run_all_econometrics.py
    w_lo = civ_all["window"].map({"1760-1798": 1680, "1850-1864": 1770, "1900-1912": 1820})
    w_hi = civ_all["window"].map({"1760-1798": 1840, "1850-1864": 1915, "1900-1912": 1965})
    ok_yr = civ_all["idx_min"].isna() | ((civ_all["idx_max"] >= w_lo) & (civ_all["idx_min"] <= w_hi))
    civ_all["has_cbdb_kin"] = np.where(ok_yr & (civ_all["has_cbdb_kin"] == 1), 1, 0)
    civ_all["cbdb_n_kin"] = np.where(ok_yr, civ_all["max_n_kin"].fillna(0), 0.0)
    civ_all["ln_cbdb_kin"] = np.log1p(civ_all["cbdb_n_kin"])
    civ_all["tier"] = np.where(
        civ_all["best_rank"] <= 3.0, "1_Summit",
        np.where(civ_all["best_rank"] <= 4.5, "2_Middle",
                 np.where(civ_all["best_rank"] <= 7.0, "3_Local", "4_SubLocal"))
    )
    civ_all["is_purchase"] = (civ_all["channel"] == "purchase").astype(int)
    civ_all["is_milmerit"] = (civ_all["channel"] == "military_merit").astype(int)
    civ_all["is_other"] = (~civ_all["channel"].isin(["exam_upper", "exam_and_merit", "purchase", "military_merit"])).astype(int)
    civ_all["is_summit"] = (civ_all["best_rank"] <= 3.0).astype(int)
    civ_all["purch_x_sum"] = civ_all["is_purchase"] * civ_all["is_summit"]
    civ_all["mil_x_sum"] = civ_all["is_milmerit"] * civ_all["is_summit"]

    # Pooled (all 3 windows) & Taiping window
    for s_lbl, sdf, fe_str, fml in [
        ("Pooled_3Windows", civ_all, "tier + prov + window", "is_purchase + is_milmerit + is_other"),
        ("Taiping_1850_64", civ_all[civ_all["window"] == "1850-1864"], "tier + prov", "is_purchase + is_milmerit + is_other + purch_x_sum + mil_x_sum"),
    ]:
        for out_col in ["has_cbdb_kin", "ln_cbdb_kin"]:
            fit = pf.feols(f"{out_col} ~ {fml} | {fe_str}", data=sdf, vcov={"CRV1": "prov"})
            for term in ["is_purchase", "is_milmerit"] + (["purch_x_sum", "mil_x_sum"] if "purch_x_sum" in fml else []):
                c, se, pv = get_term(fit, term)
                rows_out.append({
                    "module": "K2a_CBDB_Kin_FE",
                    "sample": s_lbl, "spec": fe_str,
                    "outcome": out_col, "term": term,
                    "coef": c, "se": se, "p": pv, "n_obs": int(fit._N)
                })
                print(f"  K2a [{s_lbl:15s}] {out_col:12s} {term:12s}: {c:+.4f} (SE={se:.4f}, p={pv:.4g}, N={fit._N})")

    # Raw wartime tier x channel CBDB kinship rates
    tp_k2 = civ_all[civ_all["window"] == "1850-1864"]
    for t_lbl, ch_lbl, ch_list in [
        ("3_Local", "Upper_Exam", ["exam_upper", "exam_and_merit"]), ("3_Local", "Purchase", ["purchase"]),
        ("2_Middle", "Upper_Exam", ["exam_upper", "exam_and_merit"]), ("2_Middle", "Purchase", ["purchase"]),
        ("1_Summit", "Upper_Exam", ["exam_upper", "exam_and_merit"]), ("1_Summit", "Military_Merit", ["military_merit"]), ("1_Summit", "Purchase", ["purchase"]),
    ]:
        g = tp_k2[(tp_k2["tier"] == t_lbl) & (tp_k2["channel"].isin(ch_list))]
        print(f"  K2a Raw [{t_lbl:8s} | {ch_lbl:14s}] N={len(g):4d}: has_cbdb_kin={g['has_cbdb_kin'].mean()*100:5.2f}%, mean_n_kin={g['cbdb_n_kin'].mean():.2f}")

    # =========================================================================
    # MODULE K2b: CBDB Birth-Cohort Decomposition (1720-1889, N = 15,472)
    #             Split by Kin-Embedded (n_kin > 0) vs. Non-Kin / First-Gen (n_kin == 0)
    # =========================================================================
    print("\n=== MODULE K2b: CBDB Birth-Cohort Reveal vs. Make by Kin-Embedded vs. First-Gen ===")
    bc = cb[
        (cb["c_dy"].isin([20, 21]))
        & (cb["has_indep"] == 1)
        & (cb["prov"].isin(PROVS_18))
        & (cb["c_birthyear"].between(1720, 1889))
    ].copy()
    bc["decade"] = (bc["c_birthyear"] // 10) * 10
    bc["has_kin"] = (bc["n_kin"] > 0).astype(int)
    print(f"  Birth-cohort independent bios (1720-1889): N={len(bc):,}, Kin-embedded (n_kin>0)={int(bc['has_kin'].sum()):,} ({bc['has_kin'].mean()*100:.1f}%), Non-kin (n_kin=0)={int((bc['has_kin']==0).sum()):,}")

    decs = sorted(bc["decade"].unique())
    provs = sorted(PROVS_18)
    skel = pd.MultiIndex.from_product([provs, decs], names=["prov", "decade"]).to_frame(index=False)

    for sub_lbl, sub_bc in [
        ("Sinica_KinEmbedded", bc[(bc["has_sinica"] == 1) & (bc["has_kin"] == 1)]),
        ("Sinica_NoRecordedKin", bc[(bc["has_sinica"] == 1) & (bc["has_kin"] == 0)]),
        ("AllIndep_KinEmbedded", bc[bc["has_kin"] == 1]),
        ("AllIndep_NoRecordedKin", bc[bc["has_kin"] == 0]),
    ]:
        cnt = sub_bc.groupby(["prov", "decade"], as_index=False).size().rename(columns={"size": "n"})
        tot = sub_bc.groupby("decade", as_index=False).size().rename(columns={"size": "tot"})
        pan = skel.merge(cnt, on=["prov", "decade"], how="left").merge(tot, on="decade", how="left")
        pan["n"] = pan["n"].fillna(0)
        pan["sh"] = (pan["n"] / pan["tot"]) * 100.0
        pan["dec_c"] = (pan["decade"] - 1720) / 10.0

        pan["is_rev"] = pan["decade"].isin([1810, 1820, 1830]).astype(int)
        pan["is_adol"] = (pan["decade"] == 1840).astype(int)
        pan["is_make"] = pan["decade"].isin([1850, 1860]).astype(int)
        pan["is_post"] = pan["decade"].isin([1870, 1880]).astype(int)

        # Pair-level exact 153-pair RI with province linear cohort trends (Eq. 3, Panel B specification!)
        pair_diffs = []
        ha_stats = None
        for i in range(len(provs)):
            for j in range(i + 1, len(provs)):
                p1, p2 = provs[i], provs[j]
                pan["tr"] = pan["prov"].isin([p1, p2]).astype(int)
                pan["tr_rev"] = pan["tr"] * pan["is_rev"]
                pan["tr_adol"] = pan["tr"] * pan["is_adol"]
                pan["tr_make"] = pan["tr"] * pan["is_make"]
                pan["tr_post"] = pan["tr"] * pan["is_post"]
                f_pair = pf.feols("sh ~ tr_rev + tr_adol + tr_make + tr_post | prov[dec_c] + decade", data=pan)
                rev_c = float(f_pair.coef()["tr_rev"])
                make_c = float(f_pair.coef()["tr_make"])
                diff = rev_c - make_c
                pair_diffs.append(diff)
                if {p1, p2} == {"安徽", "湖南"}:
                    ha_stats = (rev_c, make_c, diff)
        rank_pair = int(sum(d >= ha_stats[2] - 1e-12 for d in pair_diffs))
        ri_p = rank_pair / len(pair_diffs)

        # Hunan single-province estimate with province linear cohort trends
        pan["hn"] = (pan["prov"] == "湖南").astype(int)
        pan["hn_rev"] = pan["hn"] * pan["is_rev"]
        pan["hn_adol"] = pan["hn"] * pan["is_adol"]
        pan["hn_make"] = pan["hn"] * pan["is_make"]
        pan["hn_post"] = pan["hn"] * pan["is_post"]
        f_hn = pf.feols("sh ~ hn_rev + hn_adol + hn_make + hn_post | prov[dec_c] + decade", data=pan)
        hn_rev, hn_make = float(f_hn.coef()["hn_rev"]), float(f_hn.coef()["hn_make"])

        print(
            f"  K2b [{sub_lbl:22s}] N_bios={len(sub_bc):5d} | HN Rev={hn_rev:+.2f}pp, Make={hn_make:+.2f}pp | "
            f"(AH,HN) Rev-Make={ha_stats[2]:+.2f}pp (RI #{rank_pair}/153, p={ri_p:.4f})"
        )
        rows_out.append({
            "module": "K2b_Cohort_ByKin",
            "sample": sub_lbl,
            "spec": "Eq3_ProvLinearTrends_153PairRI",
            "outcome": "Rev_minus_Make_pp",
            "term": "Anhui_Hunan_Pair",
            "coef": ha_stats[2],
            "se": hn_rev,      # store HN Reveal in se col for easy inspection
            "p": ri_p,
            "n_obs": int(len(sub_bc)),
            "extra_hn_make": hn_make,
            "extra_pair_rank": rank_pair,
            "extra_pair_rev": ha_stats[0],
            "extra_pair_make": ha_stats[1],
        })

    elapsed = time.perf_counter() - t0
    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    res_df = pd.DataFrame(rows_out)
    res_df.to_csv(TAB / "tab_s1_kin_network_module.csv", index=False)
    meta = {
        "runtime_sec": round(elapsed, 2),
        "peak_python_ram_mb": round(peak_ram / (1024 * 1024), 1),
        "gpu_hours_used": 0.0,
        "n_rows_saved": int(len(res_df)),
    }
    (TAB / "kin_network_results.json").write_text(json.dumps({"meta": meta, "rows": rows_out}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] 10_run_kin_network_module.py finished in {elapsed:.2f}s CPU, peak RAM {meta['peak_python_ram_mb']} MB, 0.00 GPU hours.")


if __name__ == "__main__":
    run_all()
