# -*- coding: utf-8 -*-
"""
08_run_ssh_final_checks.py
==========================
Supplementary Social Science History (Cambridge UP) diagnostics:
  1. Exact 1850 Baseline Covariate Balance Table across the exact 6,334 Han civil
     incumbent cohort (matching Module 3 in 02_run_all_econometrics.py).
  2. Fully Saturated 1850 Incumbent DID absorbing Person FE + Initial-Rank-Tier x Year FE
     + Entry-Channel x Year FE + 1850-Capital-Status x Year FE (proving Hunan's wartime
     ascent holds above and beyond 1850 baseline rank/credential/posting composition).
  3. Exact two-sided Fisher's Exact Tests for wartime (1850-1864) CBDB archival
     visibility comparisons across all tiers (including small summit cells N=11 vs N=10).
"""

import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
OUT = ROOT / "05_outputs" / "tables"

PROVS_18 = {
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
}


def run_baseline_and_saturated_did():
    print("[SSH Check 1 & 2] 1850 Baseline Covariate Balance & Fully Saturated Incumbent DID...")
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    pw = pd.read_parquet(DATA / "cgedq_person_window.parquet")

    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    sub_tp["is_cap_row"] = (~sub_tp["post_prov"].isin(PROVS_18)).astype(float)

    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"),
        prov=("prov", "first"),
        post_prov=("post_prov", "first"),
        banner=("is_banner", "max"),
        xian=("xian_clean", "first"),
        is_cap=("is_cap_row", "max"),
    ).sort_values(["person_id", "year"])

    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_18)].copy()

    # Propagated channel from person_window (1850-1864)
    pw_tp = pw[pw["window"] == "1850-1864"][["person_id", "channel"]].drop_duplicates("person_id")
    inc = inc.merge(pw_tp, on="person_id", how="left")
    inc["channel"] = inc["channel"].fillna("other_unknown")

    # Initial 1850 characteristics (first year = 1850 for every person in inc)
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["cap0"] = inc.groupby("person_id")["is_cap"].transform("first").astype(int)
    inc["r0_tier"] = np.where(inc["r0"] <= 3.0, "T1_Top3",
                     np.where(inc["r0"] <= 5.5, "T2_Mid",
                     np.where(inc["r0"] <= 7.0, "T3_Local", "T4_Sub")))
    inc["r0_tier_yr"] = inc["r0_tier"] + "_" + inc["year"].astype(str)
    inc["chan_yr"] = inc["channel"] + "_" + inc["year"].astype(str)
    inc["cap0_yr"] = inc["cap0"].astype(str) + "_" + inc["year"].astype(str)

    # Exact 1850 cross-section (1 row per incumbent)
    y1850 = inc.groupby("person_id", as_index=False).first()
    y1850["start_summit"] = (y1850["r0"] <= 3.0).astype(float)
    y1850["start_mid"] = ((y1850["r0"] > 3.0) & (y1850["r0"] <= 5.5)).astype(float)
    y1850["start_local"] = ((y1850["r0"] > 5.5) & (y1850["r0"] <= 7.0)).astype(float)
    y1850["start_sub"] = (y1850["r0"] > 7.0).astype(float)
    y1850["ch_exam"] = y1850["channel"].isin(["exam_upper", "exam_and_merit"]).astype(float)
    y1850["ch_purchase"] = (y1850["channel"] == "purchase").astype(float)
    y1850["ch_lower"] = (y1850["channel"] == "lower_degree").astype(float)
    y1850["grp"] = np.where(y1850["prov"] == "湖南", "Hunan",
                   np.where(y1850["prov"] == "安徽", "Anhui",
                   np.where(y1850["prov"].isin(["江苏", "浙江"]), "Jiangsu_Zhejiang", "Other_14")))

    print(f"  Exact 1850 incumbent cohort: N = {len(y1850)} | groups = {y1850['grp'].value_counts().to_dict()}")

    vars_meta = [
        ("r0", "Mean initial statutory rank (1850; lower = higher)", False),
        ("start_summit", "Starting at Civil Summit (Rank <= 3a, %)", True),
        ("start_mid", "Starting at Middle Tier (Rank 3b-5b, %)", True),
        ("start_local", "Starting at Local Tier (Rank 6a-7a, %)", True),
        ("start_sub", "Starting at Sub-Local Tier (Rank 7b+, %)", True),
        ("ch_exam", "Upper examination degree (Jinshi/Juren, %)", True),
        ("ch_purchase", "Purchased qualification (Juanna/Jiansheng, %)", True),
        ("ch_lower", "Lower gentry degree (Gongsheng/Shengyuan, %)", True),
        ("cap0", "Serving in Beijing central government in 1850 (%)", True),
    ]

    hn = y1850[y1850["grp"] == "Hunan"]
    ah = y1850[y1850["grp"] == "Anhui"]
    jz = y1850[y1850["grp"] == "Jiangsu_Zhejiang"]
    oth = y1850[y1850["grp"] == "Other_14"]
    rest = y1850[y1850["grp"] != "Hunan"]

    rows = []
    for col, lab, is_pct in vars_meta:
        mult = 100.0 if is_pct else 1.0
        _, p_hn_rest = stats.ttest_ind(hn[col], rest[col], equal_var=False)
        rows.append({
            "variable": col, "label": lab,
            "hunan_mean": float(hn[col].mean()) * mult,
            "anhui_mean": float(ah[col].mean()) * mult,
            "jz_mean": float(jz[col].mean()) * mult,
            "other14_mean": float(oth[col].mean()) * mult,
            "all_mean": float(y1850[col].mean()) * mult,
            "welch_p_hn_vs_rest": float(p_hn_rest),
            "n_hunan": len(hn), "n_anhui": len(ah), "n_jz": len(jz), "n_other14": len(oth),
        })
    bal_df = pd.DataFrame(rows)
    bal_df.to_csv(OUT / "tab_ssh_1_baseline_balance_1850.csv", index=False, encoding="utf-8-sig")
    print(bal_df[["label", "hunan_mean", "anhui_mean", "jz_mean", "other14_mean", "welch_p_hn_vs_rest"]].to_string(index=False))

    # Fully saturated DID: Person FE + Initial-Rank-Tier x Year + Entry-Channel x Year + Capital-1850 x Year
    inc["neg_rank"] = -inc["rank"]
    inc["gain"] = inc["r0"] - inc["rank"]
    inc["jump15"] = (inc["gain"] >= 1.5).astype(float)
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")
    inc["p1"] = inc["year"].between(1851, 1859).astype(float)
    inc["p2"] = inc["year"].between(1860, 1864).astype(float)
    for pref, cond in [("hn", inc["prov"] == "湖南"), ("ah", inc["prov"] == "安徽"), ("jz", inc["prov"].isin(["江苏", "浙江"]))]:
        inc[f"{pref}_p1"] = cond.astype(float) * inc["p1"]
        inc[f"{pref}_p2"] = cond.astype(float) * inc["p2"]

    sat_rows = []
    for outc in ["neg_rank", "jump15", "high3"]:
        for spec_name, fe_str in [
            ("1_Baseline_Person_Year", "person_id + year"),
            ("2_Plus_InitRank_x_Year", "person_id + r0_tier_yr"),
            ("3_Plus_Channel_x_Year", "person_id + chan_yr"),
            ("4_Full_Saturated_Rank_Chan_Cap_x_Year", "person_id + r0_tier_yr + chan_yr + cap0_yr"),
        ]:
            fit = pf.feols(
                f"{outc} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | {fe_str}",
                data=inc, vcov={"CRV1": "county_cl"}
            )
            td = fit.tidy()
            for term in ["hn_p1", "hn_p2", "ah_p2", "jz_p2"]:
                sat_rows.append({
                    "outcome": outc, "spec": spec_name, "term": term,
                    "coef": float(td.loc[term, "Estimate"]),
                    "se": float(td.loc[term, "Std. Error"]),
                    "p": float(td.loc[term, "Pr(>|t|)"]),
                    "n_obs": int(fit._N),
                })
    sat_df = pd.DataFrame(sat_rows)
    sat_df.to_csv(OUT / "tab_ssh_3_saturated_incumbent_did.csv", index=False, encoding="utf-8-sig")
    print("\n--- Fully Saturated 1850 Incumbent DID (controlling for Rank x Year + Channel x Year + Capital x Year) ---")
    print(sat_df[sat_df["term"].isin(["hn_p1", "hn_p2", "jz_p2"])].to_string(index=False))


def run_fisher_exact_visibility():
    print("\n[SSH Check 3] Exact Two-Sided Fisher's Exact Tests on 1850-1864 CBDB Visibility...")
    t6 = pd.read_csv(OUT / "tab6a_cbdb_visibility_exact.csv")
    tp = t6[t6["window"] == "1850-1864"].copy()

    def get_counts(tier, channel, outcome):
        r = tp[(tp["tier"] == tier) & (tp["channel"] == channel)].iloc[0]
        n = int(r["n"])
        k = int(round(float(r[outcome]) * n))
        return k, n

    comparisons = [
        ("1_Top(<=3a)", "MilMerit", "Exam", "Summit: Military Merit (N=11) vs. Exam (N=275)"),
        ("1_Top(<=3a)", "MilMerit", "Purchase", "Summit: Military Merit (N=11) vs. Purchase (N=10)"),
        ("1_Top(<=3a)", "Purchase", "Exam", "Summit: Purchase (N=10) vs. Exam (N=275)"),
        ("2_Mid(3b-4b)", "Purchase", "Exam", "Middle Tier: Purchase (N=103) vs. Exam (N=506)"),
        ("3_Local(5a-7a)", "Purchase", "Exam", "Local Tier: Purchase (N=1,837) vs. Exam (N=4,620)"),
    ]
    rows = []
    for tier, c1, c2, lab in comparisons:
        rec = {"comparison": lab, "tier": tier, "group1": c1, "group2": c2}
        for outc in ["sinica", "wiki", "any_indep", "works"]:
            k1, n1 = get_counts(tier, c1, outc)
            k2, n2 = get_counts(tier, c2, outc)
            _, pval = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
            rec[f"{outc}_rate1_pct"] = 100.0 * k1 / n1
            rec[f"{outc}_rate2_pct"] = 100.0 * k2 / n2
            rec[f"{outc}_diff_pp"] = 100.0 * (k1 / n1 - k2 / n2)
            rec[f"{outc}_fisher_p"] = float(pval)
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tab_ssh_2_fisher_exact_visibility.csv", index=False, encoding="utf-8-sig")
    print(res[["comparison", "sinica_diff_pp", "sinica_fisher_p", "wiki_fisher_p", "any_indep_fisher_p", "works_fisher_p"]].to_string(index=False))


if __name__ == "__main__":
    run_baseline_and_saturated_did()
    run_fisher_exact_visibility()
    print("\nDONE.")
