# -*- coding: utf-8 -*-
"""02_run_all_econometrics.py

Complete econometric & quantitative historical analysis suite for:
  "Do Hard Times Make Heroes, or Just Reveal Them?
   Crisis, Institutional Breakdown, and Top-Tail Elite Ascent in Qing China"

Reads the clean parquet datasets built by 01_build_clean_datasets.py,
executes all 5 analytical modules + robustness checks + exact randomization
inference + CBDB linkage, and writes all CSV outputs and master_results.json
to qing_heroes/05_outputs/tables/.
"""
from __future__ import annotations

import json
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
RAW_QC = ROOT / "01_raw_data" / "qing_collapse" / "QingCollapse-main" / "QingDatasets"
OUT = ROOT / "05_outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

PROVS_18 = sorted([
    "直隶", "山东", "山西", "河南", "陕西", "甘肃",
    "江苏", "安徽", "浙江", "江西", "福建",
    "湖北", "湖南", "广东", "广西", "四川", "云南", "贵州"
])
PROVS_SET = set(PROVS_18)
EXPOSURE_7 = {
    "广西": 1851, "湖南": 1852, "湖北": 1852,
    "江西": 1853, "安徽": 1853, "江苏": 1853, "浙江": 1860
}
FULL_YEARS_34 = None  # populated dynamically excluding partial-prov years 1761,1773,1786,1912

PROV_EN = {
    "直隶": "Zhili", "山东": "Shandong", "山西": "Shanxi", "河南": "Henan",
    "陕西": "Shaanxi", "甘肃": "Gansu", "江苏": "Jiangsu", "安徽": "Anhui",
    "浙江": "Zhejiang", "江西": "Jiangxi", "福建": "Fujian", "湖北": "Hubei",
    "湖南": "Hunan", "广东": "Guangdong", "广西": "Guangxi", "四川": "Sichuan",
    "云南": "Yunnan", "贵州": "Guizhou"
}


def se_prop(p: float, n: int) -> float:
    return float(np.sqrt(p * (1.0 - p) / n)) if n > 0 else np.nan


def module_1_windows_and_tiers(df: pd.DataFrame, pw: pd.DataFrame) -> dict:
    print("[Module 1] Computing 3-window mobility, brevet inflation, and hierarchical gatekeeping...")
    windows = ["1760-1798", "1850-1864", "1900-1912"]
    civ_adm = df[(df["is_mil"] == 0) & (df["is_edu"] == 0) & df["person_id"].notna() & df["rank"].notna()].copy()

    # 1A. Civil Administrative Career Speed, Net Rise, Leapfrogging, Top-Tail Climb
    speed_rows = []
    for w in windows:
        sub = civ_adm[civ_adm["window"] == w]
        yb = sub.groupby(["person_id", "year"], sort=False)["rank"].min().reset_index().sort_values(["person_id", "year"])
        cnt = yb.groupby("person_id")["year"].transform("size")
        yb2 = yb[cnt >= 2]
        f = yb2.groupby("person_id").head(1).set_index("person_id")
        l = yb2.groupby("person_id").tail(1).set_index("person_id")
        span = l["year"] - f["year"]
        gain = f["rank"] - l["rank"]
        spd = gain / span
        n_m = len(span)

        # Also row-level brevet / honors / acting / expectant
        speed_rows.append({
            "window": w,
            "total_civ_adm_rows": int(len(sub)),
            "unique_civ_adm_persons": int(sub["person_id"].nunique()),
            "multi_year_persons": int(n_m),
            "median_span_yrs": float(span.median()),
            "mean_speed": float(spd.mean()),
            "se_speed": float(spd.std(ddof=1) / np.sqrt(n_m)),
            "median_speed": float(spd.median()),
            "p90_speed": float(np.quantile(spd, 0.90)),
            "share_net_rise": float((gain > 0).mean()),
            "se_net_rise": se_prop(float((gain > 0).mean()), n_m),
            "share_jump15": float((gain >= 1.5).mean()),
            "se_jump15": se_prop(float((gain >= 1.5).mean()), n_m),
            "share_jump20": float((gain >= 2.0).mean()),
            "share_jump30": float((gain >= 3.0).mean()),
            "n_low_to_top3": int(((f["rank"] > 4.5) & (l["rank"] <= 3.0)).sum()),
            "share_low_to_top3": float(((f["rank"] > 4.5) & (l["rank"] <= 3.0)).mean()),
            "n_low_to_top4": int(((f["rank"] > 4.5) & (l["rank"] <= 4.0)).sum()),
            "share_low_to_top4": float(((f["rank"] > 4.5) & (l["rank"] <= 4.0)).mean()),
            "row_brevet_any": float(sub["f_add"].mean()),
            "row_brevet_higher": float(sub["f_add_higher"].mean()),
            "row_honors": float(sub["f_hon"].mean()),
            "row_acting": float(sub["f_acting"].mean()),
            "row_expectant": float(sub["f_expect"].mean()),
        })
    speed_df = pd.DataFrame(speed_rows)
    speed_df.to_csv(OUT / "tab1_civil_mobility_windows.csv", index=False, encoding="utf-8-sig")

    # 1B. Hierarchical Credential Bifurcation Across Four Civil Tiers (propagated person-window credentials!)
    # Merge propagated person-window channel back onto civil office holders!
    pw_key = pw[["window", "person_id", "channel", "is_banner", "prov", "best_rank", "f_add_higher", "f_hon", "f_acting"]].copy()
    civ_rows = df[(df["is_mil"] == 0) & df["person_id"].notna() & df["rank"].notna()].copy()

    tier_defs = [
        ("1_Magistrate (Rank 7a)", civ_rows["duty_office"].eq("知縣")),
        ("2_Prefect (Rank 4b)", civ_rows["duty_office"].eq("知府")),
        ("3_Intendant (Rank 4a)", civ_rows["duty_office"].eq("道員")),
        ("4_Provincial_Exec (GG/Gov/FC/JC)", civ_rows["is_dufu"].eq(1)),
        ("5_All_Civil_Summit (Rank<=3a)", civ_rows["rank"].le(3.0)),
    ]
    tier_rows = []
    for tname, mask in tier_defs:
        sub_ids = civ_rows.loc[mask, ["window", "person_id"]].drop_duplicates()
        m = sub_ids.merge(pw_key, on=["window", "person_id"], how="left")
        for w in windows:
            mw = m[m["window"] == w]
            mw_han = mw[mw["is_banner"] == 0]
            # Shares among ALL and among HAN-ONLY (non-Banner)
            def ch_shares(dsub):
                n = len(dsub)
                if n == 0:
                    return {}
                return {
                    "n": int(n),
                    "sh_exam": float(dsub["channel"].isin(["exam_upper", "exam_and_merit"]).mean()),
                    "sh_purchase": float(dsub["channel"].eq("purchase").mean()),
                    "sh_jungong": float(dsub["channel"].isin(["military_merit", "exam_and_merit"]).mean()),
                    "sh_lower_deg": float(dsub["channel"].eq("lower_degree").mean()),
                    "sh_hered": float(dsub["channel"].eq("hereditary").mean()),
                    "sh_other_unk": float(dsub["channel"].isin(["other_unknown", "banner_clerk", "yixu_merit", "mil_exam"]).mean()),
                    "sh_brevet_higher": float(dsub["f_add_higher"].mean()),
                    "sh_honors": float(dsub["f_hon"].mean()),
                }
            s_all = ch_shares(mw)
            s_han = ch_shares(mw_han)
            tier_rows.append({
                "tier": tname, "window": w,
                "n_all": s_all.get("n", 0),
                "banner_share": float(mw["is_banner"].mean()) if len(mw) else np.nan,
                "all_exam": s_all.get("sh_exam", np.nan),
                "all_purchase": s_all.get("sh_purchase", np.nan),
                "all_jungong": s_all.get("sh_jungong", np.nan),
                "n_han": s_han.get("n", 0),
                "han_exam": s_han.get("sh_exam", np.nan),
                "han_purchase": s_han.get("sh_purchase", np.nan),
                "han_jungong": s_han.get("sh_jungong", np.nan),
                "han_lower_deg": s_han.get("sh_lower_deg", np.nan),
                "han_hered": s_han.get("sh_hered", np.nan),
                "han_other_unk": s_han.get("sh_other_unk", np.nan),
                "han_brevet_higher": s_han.get("sh_brevet_higher", np.nan),
                "han_honors": s_han.get("sh_honors", np.nan),
            })
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(OUT / "tab4a_hierarchical_gatekeeping.csv", index=False, encoding="utf-8-sig")

    # 1C. Conditional probability P(Rank<=3a | channel) & P(Rank<=4a | channel) separately for Civil vs Military
    cond_rows = []
    for track_name, tmask in [("Civil", pw["is_civ_any"] == 1), ("Military", pw["is_mil_any"] == 1)]:
        tpw = pw[tmask]
        for w in windows:
            wsub = tpw[tpw["window"] == w]
            for ch_lab, cmask in [
                ("exam_upper", wsub["channel"].isin(["exam_upper", "exam_and_merit"])),
                ("military_merit", wsub["channel"].isin(["military_merit", "exam_and_merit"])),
                ("purchase", wsub["channel"].eq("purchase")),
                ("yixu_merit", wsub["channel"].eq("yixu_merit")),
                ("lower_degree", wsub["channel"].eq("lower_degree")),
            ]:
                s = wsub[cmask]
                cond_rows.append({
                    "track": track_name, "window": w, "channel": ch_lab,
                    "n": int(len(s)),
                    "n_top3": int(s["best_rank"].le(3.0).sum()),
                    "rate_top3": float(s["best_rank"].le(3.0).mean()) if len(s) else np.nan,
                    "n_top4": int(s["best_rank"].le(4.0).sum()),
                    "rate_top4": float(s["best_rank"].le(4.0).mean()) if len(s) else np.nan,
                })
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(OUT / "tab_cond_prob_civil_vs_mil.csv", index=False, encoding="utf-8-sig")

    return {
        "speed_summary": speed_df.to_dict("records"),
        "tier_gatekeeping": tier_df.to_dict("records"),
    }


def module_2_two_phase_and_longrun(df: pd.DataFrame) -> dict:
    print("[Module 2] Running Two-Phase Summit Dynamics & 18-Province x 34-Year Panel DID + Exact RI...")
    full_years = [y for y in sorted(df["year"].unique()) if y not in {1761, 1773, 1786, 1912}]
    sf = df[df["year"].isin(full_years) & df["person_id"].notna() & df["rank"].notna()].copy()

    # Person-year unique holders
    dufu_py = sf[sf["is_dufu"] == 1].groupby(["year", "person_id"], as_index=False).agg(
        prov=("prov", "first"), banner=("is_banner", "max")
    )
    civ4_py = sf[(sf["is_mil"] == 0) & (sf["is_capital"] == 0) & (sf["rank"] <= 4.0)].groupby(["year", "person_id"], as_index=False).agg(
        prov=("prov", "first"), banner=("is_banner", "max")
    )
    civall_py = sf[(sf["is_mil"] == 0) & (sf["is_edu"] == 0) & (sf["is_capital"] == 0)].groupby(["year", "person_id"], as_index=False).agg(
        prov=("prov", "first"), banner=("is_banner", "max")
    )
    mil3_py = sf[(sf["is_mil"] == 1) & (sf["rank"] <= 3.0)].groupby(["year", "person_id"], as_index=False).agg(
        prov=("prov", "first"), banner=("is_banner", "max")
    )

    # 2A. Annual time series for Dufu-Sidao (1760-1911) — especially exact 1850-1864 Phase I vs Phase II!
    ann_rows = []
    for y in full_years:
        sd = dufu_py[dufu_py["year"] == y]
        sd_han = sd[(sd["banner"] == 0) & sd["prov"].isin(PROVS_SET)]
        sm = mil3_py[mil3_py["year"] == y]
        sm_han = sm[(sm["banner"] == 0) & sm["prov"].isin(PROVS_SET)]
        ann_rows.append({
            "year": int(y),
            "dufu_n_all": int(len(sd)),
            "dufu_n_han": int(len(sd_han)),
            "dufu_banner_sh": float(sd["banner"].mean()) if len(sd) else np.nan,
            "dufu_hunan_sh_all": float((sd["prov"] == "湖南").mean()) if len(sd) else np.nan,
            "dufu_hunan_sh_han": float((sd_han["prov"] == "湖南").mean()) if len(sd_han) else np.nan,
            "dufu_anhui_sh_han": float((sd_han["prov"] == "安徽").mean()) if len(sd_han) else np.nan,
            "dufu_jz_sh_all": float(sd["prov"].isin(["江苏", "浙江"]).mean()) if len(sd) else np.nan,
            "dufu_jz_sh_han": float(sd_han["prov"].isin(["江苏", "浙江"]).mean()) if len(sd_han) else np.nan,
            "mil3_n_all": int(len(sm)),
            "mil3_banner_sh": float(sm["banner"].mean()) if len(sm) else np.nan,
            "mil3_hunan_sh_han": float((sm_han["prov"] == "湖南").mean()) if len(sm_han) else np.nan,
            "mil3_anhui_sh_han": float((sm_han["prov"] == "安徽").mean()) if len(sm_han) else np.nan,
        })
    ann_df = pd.DataFrame(ann_rows)
    ann_df.to_csv(OUT / "fig2_annual_summit_series.csv", index=False, encoding="utf-8-sig")

    # 2B. Balanced 18-province x 34-year panel (N = 612)
    grid = pd.MultiIndex.from_product([PROVS_18, full_years], names=["prov", "year"]).to_frame(index=False)
    for pref, py in [("dufu", dufu_py), ("civ4", civ4_py), ("civall", civall_py), ("mil3", mil3_py)]:
        han = py[(py["banner"] == 0) & py["prov"].isin(PROVS_SET)]
        cnt = han.groupby(["prov", "year"]).size().reset_index(name=f"{pref}_n")
        tot_h = han.groupby("year").size().reset_index(name=f"{pref}_tot_han")
        tot_a = py.groupby("year").size().reset_index(name=f"{pref}_tot_all")
        grid = grid.merge(cnt, on=["prov", "year"], how="left").merge(tot_h, on="year", how="left").merge(tot_a, on="year", how="left")
        grid[f"{pref}_n"] = grid[f"{pref}_n"].fillna(0)
        grid[f"{pref}_sh_han"] = grid[f"{pref}_n"] / grid[f"{pref}_tot_han"]
        grid[f"{pref}_sh_all"] = grid[f"{pref}_n"] / grid[f"{pref}_tot_all"]

    grid["era"] = np.where(grid["year"] <= 1798, "1_Qianlong",
                  np.where(grid["year"] <= 1859, "2_Taiping_P1",
                  np.where(grid["year"] <= 1864, "3_Taiping_P2", "4_LateQing")))
    grid["pgrp"] = np.where(grid["prov"] == "湖南", "Hunan",
                   np.where(grid["prov"] == "安徽", "Anhui",
                   np.where(grid["prov"].isin(["江苏", "浙江"]), "Jiangsu_Zhejiang",
                   np.where(grid["prov"].isin(["湖北", "江西", "广西"]), "Other_Taiping_War", "Non_War_11"))))
    grid.to_csv(OUT / "panel_18prov_34yr.csv", index=False, encoding="utf-8-sig")

    # Era-group summary table
    pg_yr = grid.groupby(["era", "year", "pgrp"], as_index=False).agg(
        dufu_sh_han=("dufu_sh_han", "sum"),
        dufu_sh_all=("dufu_sh_all", "sum"),
        civ4_sh_han=("civ4_sh_han", "sum"),
        mil3_sh_han=("mil3_sh_han", "sum"),
        civall_sh_han=("civall_sh_han", "sum"),
    )
    pg_era = pg_yr.groupby(["era", "pgrp"], as_index=False).mean(numeric_only=True)
    pg_era["dufu_overrep"] = pg_era["dufu_sh_han"] / pg_era["civall_sh_han"]
    pg_era.to_csv(OUT / "tab2a_era_regional_shares.csv", index=False, encoding="utf-8-sig")

    # Banner share across 4 eras
    banner_era = {}
    for lab, py in [("dufu", dufu_py), ("civ4", civ4_py), ("civall", civall_py), ("mil3", mil3_py)]:
        tmp = py.copy()
        tmp["era"] = np.where(tmp["year"] <= 1798, "1_Qianlong",
                     np.where(tmp["year"] <= 1859, "2_Taiping_P1",
                     np.where(tmp["year"] <= 1864, "3_Taiping_P2", "4_LateQing")))
        banner_era[lab] = tmp.groupby("era")["banner"].mean().round(4).to_dict()

    # Formal TWFE DID + Exact 18-Province RI & 153-Pair RI (with and without controlling for civall_sh_han!)
    grid["is_p1"] = grid["year"].between(1850, 1859).astype(float)
    grid["is_p2"] = grid["year"].between(1860, 1864).astype(float)
    grid["is_lq"] = grid["year"].between(1900, 1911).astype(float)

    ri_rows = []
    for outc, ctrl in [
        ("dufu_sh_han", ""),
        ("dufu_sh_han", " + civall_sh_han"),
        ("civ4_sh_han", ""),
        ("mil3_sh_han", ""),
    ]:
        p1_map, p2_map, lq_map = {}, {}, {}
        for pv in PROVS_18:
            grid["tr_p1"] = (grid["prov"] == pv).astype(float) * grid["is_p1"]
            grid["tr_p2"] = (grid["prov"] == pv).astype(float) * grid["is_p2"]
            grid["tr_lq"] = (grid["prov"] == pv).astype(float) * grid["is_lq"]
            fit = pf.feols(f"{outc} ~ tr_p1 + tr_p2 + tr_lq{ctrl} | prov + year", data=grid)
            td = fit.tidy()
            p1_map[pv] = float(td.loc["tr_p1", "Estimate"])
            p2_map[pv] = float(td.loc["tr_p2", "Estimate"])
            lq_map[pv] = float(td.loc["tr_lq", "Estimate"])

        # Exact 18-province ranks and 153-pair ranks
        def rank_18(mp, target, asc=False):
            arr = sorted(mp.items(), key=lambda kv: kv[1] if asc else -kv[1])
            rk = [k for k, _ in arr].index(target) + 1
            return rk, rk / 18.0

        def rank_pair_153(mp, p_a, p_b, asc=False):
            pairs = []
            for i in range(18):
                for j in range(i + 1, 18):
                    a, b = PROVS_18[i], PROVS_18[j]
                    pairs.append(((a, b), (mp[a] + mp[b]) / 2.0))
            pairs.sort(key=lambda kv: kv[1] if asc else -kv[1])
            key = tuple(sorted([p_a, p_b]))
            rk = [k for k, _ in pairs].index(key) + 1
            return rk, rk / 153.0, (mp[p_a] + mp[p_b]) / 2.0

        hn_p2_rk, hn_p2_p = rank_18(p2_map, "湖南")
        hn_lq_rk, hn_lq_p = rank_18(lq_map, "湖南")
        ah_lq_rk, ah_lq_p = rank_18(lq_map, "安徽")
        ha_lq_rk, ha_lq_p, ha_lq_avg = rank_pair_153(lq_map, "安徽", "湖南")
        jz_p2_rk, jz_p2_p, jz_p2_avg = rank_pair_153(p2_map, "江苏", "浙江", asc=True)
        jz_lq_rk, jz_lq_p, jz_lq_avg = rank_pair_153(lq_map, "江苏", "浙江", asc=True)

        ri_rows.append({
            "outcome": outc,
            "controls": "civ_base_share" if ctrl else "none",
            "n_obs": int(len(grid)),
            "hunan_p1": p1_map["湖南"],
            "hunan_p2": p2_map["湖南"], "hunan_p2_rk18": hn_p2_rk, "hunan_p2_ri_p": hn_p2_p,
            "hunan_lq": lq_map["湖南"], "hunan_lq_rk18": hn_lq_rk, "hunan_lq_ri_p": hn_lq_p,
            "anhui_lq": lq_map["安徽"], "anhui_lq_rk18": ah_lq_rk, "anhui_lq_ri_p": ah_lq_p,
            "ha_pair_lq_avg": ha_lq_avg, "ha_pair_lq_rk153": ha_lq_rk, "ha_pair_lq_ri_p": ha_lq_p,
            "jz_pair_p2_avg": jz_p2_avg, "jz_pair_p2_rk153_bot": jz_p2_rk, "jz_pair_p2_ri_p": jz_p2_p,
            "jz_pair_lq_avg": jz_lq_avg, "jz_pair_lq_rk153_bot": jz_lq_rk, "jz_pair_lq_ri_p": jz_lq_p,
        })
    ri_df = pd.DataFrame(ri_rows)
    ri_df.to_csv(OUT / "tab2b_longrun_did_ri.csv", index=False, encoding="utf-8-sig")

    # 2C. County-level concentration inside Hunan & Anhui (Civil Rank<=4a)
    county_rows = []
    for pv in ["湖南", "安徽"]:
        sub_c = df[(df["prov"] == pv) & (df["is_mil"] == 0) & (df["is_banner"] == 0) & (df["rank"] <= 4.0) & df["person_id"].notna()].copy()
        # Normalize common county variant characters (鄉/郷, 寧/寕/甯, 陰/隂, 縣/县, 鳳/鳯)
        sub_c["xian_norm"] = (
            sub_c["xian_clean"]
            .str.replace("郷", "鄉", regex=False)
            .str.replace("寕", "寧", regex=False)
            .str.replace("甯", "寧", regex=False)
            .str.replace("隂", "陰", regex=False)
            .str.replace("县", "縣", regex=False)
            .str.replace("长", "長", regex=False)
            .str.replace("鳯", "鳳", regex=False)
        )
        for w in ["1760-1798", "1850-1864", "1900-1912"]:
            s = sub_c[sub_c["window"] == w].groupby("person_id")["xian_norm"].first()
            s = s[s != ""]
            vc = s.value_counts()
            hhi = float(((vc / vc.sum()) ** 2).sum()) if len(vc) else np.nan
            for rank_idx, (cty, cnt) in enumerate(vc.head(6).items(), 1):
                county_rows.append({
                    "province": pv, "window": w, "total_top4_with_county": int(len(s)),
                    "county_rank": rank_idx, "county": cty, "n_officials": int(cnt),
                    "share": float(cnt / len(s)), "hhi": hhi,
                })
    county_df = pd.DataFrame(county_rows)
    county_df.to_csv(OUT / "tab5_county_concentration.csv", index=False, encoding="utf-8-sig")

    return {
        "n_full_years": len(full_years),
        "banner_era": banner_era,
        "longrun_did_ri": ri_df.to_dict("records"),
    }


def module_3_incumbents_and_parachuters(df: pd.DataFrame, pw: pd.DataFrame) -> dict:
    print("[Module 3] Running 1850 Incumbent Panel DID, Event Study, Exact RI, Placebos & Civil Parachuter Audit...")
    # Clean Civil Administrators (excluding military & dead-end education officials & 1863 missing-capital year)
    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"),
        prov=("prov", "first"),
        post_prov=("post_prov", "first"),
        banner=("is_banner", "max"),
        xian=("xian_clean", "first"),
        add_higher=("f_add_higher", "max"),
    ).sort_values(["person_id", "year"])

    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_SET)].copy()
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["r0_tier"] = np.where(inc["r0"] <= 3.0, "T1_Top3",
                     np.where(inc["r0"] <= 4.5, "T2_Mid",
                     np.where(inc["r0"] <= 7.0, "T3_Local", "T4_Sub")))
    inc["r0_tier_yr"] = inc["r0_tier"] + "_" + inc["year"].astype(str)
    inc["neg_rank"] = -inc["rank"]
    inc["gain"] = inc["r0"] - inc["rank"]
    inc["jump15"] = (inc["gain"] >= 1.5).astype(float)
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["high4"] = (inc["rank"] <= 4.0).astype(float)
    # Consecutive 1-year binary promotion
    inc["prev_yr"] = inc.groupby("person_id")["year"].shift(1)
    inc["prev_rk"] = inc.groupby("person_id")["rank"].shift(1)
    inc["prom_1yr"] = np.where(inc["prev_yr"] == inc["year"] - 1, (inc["rank"] < inc["prev_rk"] - 1e-6).astype(float), np.nan)

    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")
    inc["exp7"] = inc["prov"].map(EXPOSURE_7)
    inc["post_war7"] = np.where(inc["exp7"].notna(), (inc["year"] >= inc["exp7"]).astype(float), 0.0)
    inc["post_posting7"] = np.where(inc["post_prov"].map(EXPOSURE_7).notna(), (inc["year"] >= inc["post_prov"].map(EXPOSURE_7)).astype(float), 0.0)
    inc["p1"] = inc["year"].between(1851, 1859).astype(float)
    inc["p2"] = inc["year"].between(1860, 1864).astype(float)
    inc["hn_p1"] = (inc["prov"] == "湖南").astype(float) * inc["p1"]
    inc["hn_p2"] = (inc["prov"] == "湖南").astype(float) * inc["p2"]
    inc["ah_p1"] = (inc["prov"] == "安徽").astype(float) * inc["p1"]
    inc["ah_p2"] = (inc["prov"] == "安徽").astype(float) * inc["p2"]
    inc["jz_p1"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p1"]
    inc["jz_p2"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p2"]

    # 3A. Main DID Comparison Table: Naive 7-War-Prov DID vs Disaggregated Mobilization vs Occupied Jiangnan
    did_rows = []
    for outc in ["neg_rank", "jump15", "high3", "high4", "prom_1yr"]:
        d_use = inc.dropna(subset=[outc]).copy()
        # Model 1: Naive pooled 7-war-province DID (county-clustered SE & prov-clustered SE)
        f_naive_c = pf.feols(f"{outc} ~ post_war7 | person_id + year", data=d_use, vcov={"CRV1": "county_cl"})
        f_naive_p = pf.feols(f"{outc} ~ post_war7 | person_id + year", data=d_use, vcov={"CRV1": "prov"})
        tnc, tnp = f_naive_c.tidy().iloc[0], f_naive_p.tidy().iloc[0]
        did_rows.append({
            "outcome": outc, "spec": "1_Naive_War7_HomeProv", "term": "post_war7",
            "coef": float(tnc["Estimate"]), "se_county": float(tnc["Std. Error"]), "p_county": float(tnc["Pr(>|t|)"]),
            "se_prov": float(tnp["Std. Error"]), "p_prov": float(tnp["Pr(>|t|)"]),
            "n_obs": int(f_naive_c._N), "n_persons": int(d_use["person_id"].nunique()),
        })
        # Model 2: Disaggregated Mobilization (Hunan, Anhui) vs Occupied (Jiangsu+Zhejiang) x Phase I / II
        f_dis = pf.feols(f"{outc} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year", data=d_use, vcov={"CRV1": "county_cl"})
        f_dis_p = pf.feols(f"{outc} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year", data=d_use, vcov={"CRV1": "person_id"})
        tdc, tdp = f_dis.tidy(), f_dis_p.tidy()
        for tm in ["hn_p1", "hn_p2", "ah_p1", "ah_p2", "jz_p1", "jz_p2"]:
            did_rows.append({
                "outcome": outc, "spec": "2_Disaggregated_Phase12", "term": tm,
                "coef": float(tdc.loc[tm, "Estimate"]), "se_county": float(tdc.loc[tm, "Std. Error"]), "p_county": float(tdc.loc[tm, "Pr(>|t|)"]),
                "se_prov": float(tdp.loc[tm, "Std. Error"]), "p_prov": float(tdp.loc[tm, "Pr(>|t|)"]),
                "n_obs": int(f_dis._N), "n_persons": int(d_use["person_id"].nunique()),
            })
        # Model 3: Disaggregated + Initial Rank Tier x Year FE (controls for starting-rank career paths!)
        f_r0 = pf.feols(f"{outc} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + r0_tier_yr", data=d_use, vcov={"CRV1": "county_cl"})
        tdr = f_r0.tidy()
        for tm in ["hn_p2", "ah_p2", "jz_p2"]:
            did_rows.append({
                "outcome": outc, "spec": "3_With_InitRank_x_YearFE", "term": tm,
                "coef": float(tdr.loc[tm, "Estimate"]), "se_county": float(tdr.loc[tm, "Std. Error"]), "p_county": float(tdr.loc[tm, "Pr(>|t|)"]),
                "se_prov": np.nan, "p_prov": np.nan,
                "n_obs": int(f_r0._N), "n_persons": int(d_use["person_id"].nunique()),
            })
        # Model 4: Posting-Province Exposure Placebo
        f_post = pf.feols(f"{outc} ~ post_posting7 | person_id + year", data=d_use, vcov={"CRV1": "county_cl"})
        tpst = f_post.tidy().iloc[0]
        did_rows.append({
            "outcome": outc, "spec": "4_PostingProv_Placebo", "term": "post_posting7",
            "coef": float(tpst["Estimate"]), "se_county": float(tpst["Std. Error"]), "p_county": float(tpst["Pr(>|t|)"]),
            "se_prov": np.nan, "p_prov": np.nan,
            "n_obs": int(f_post._N), "n_persons": int(d_use["person_id"].nunique()),
        })
    did_df = pd.DataFrame(did_rows)
    did_df.to_csv(OUT / "tab3_incumbent_did_main.csv", index=False, encoding="utf-8-sig")

    # 3B. Exact 18-Province Fisher Randomization Inference for Incumbent Panel (neg_rank, jump15, high3, high4)
    ri_inc_rows = []
    for outc in ["neg_rank", "jump15", "high3", "high4"]:
        for pv in PROVS_18:
            inc["tr1"] = (inc["prov"] == pv).astype(float) * inc["p1"]
            inc["tr2"] = (inc["prov"] == pv).astype(float) * inc["p2"]
            fit = pf.feols(f"{outc} ~ tr1 + tr2 | person_id + year", data=inc, vcov={"CRV1": "county_cl"})
            td = fit.tidy()
            ri_inc_rows.append({
                "outcome": outc, "province": pv, "province_en": PROV_EN[pv],
                "p1_coef": float(td.loc["tr1", "Estimate"]),
                "p2_coef": float(td.loc["tr2", "Estimate"]),
                "p2_se_county": float(td.loc["tr2", "Std. Error"]),
                "p2_p_county": float(td.loc["tr2", "Pr(>|t|)"]),
            })
    ri_inc_df = pd.DataFrame(ri_inc_rows)
    ri_inc_df.to_csv(OUT / "fig3b_incumbent_ri_18provs.csv", index=False, encoding="utf-8-sig")

    # 3C. Dynamic Year-by-Year Event Study (1850-1864, ref=1850) for Hunan & JiangZhe (Jiangsu+Zhejiang)
    yrs_es = [y for y in sorted(inc["year"].unique()) if y != 1850]
    es_rows = []
    for grp_name, gmask in [("Hunan", inc["prov"] == "湖南"), ("Jiangsu_Zhejiang", inc["prov"].isin(["江苏", "浙江"])), ("Anhui", inc["prov"] == "安徽")]:
        cols = []
        for y in yrs_es:
            c = f"d_{y}"
            inc[c] = (gmask & (inc["year"] == y)).astype(float)
            cols.append(c)
        rhs = " + ".join(cols)
        for outc in ["neg_rank", "jump15", "high3"]:
            fit_es = pf.feols(f"{outc} ~ {rhs} | person_id + year", data=inc, vcov={"CRV1": "county_cl"})
            td = fit_es.tidy()
            es_rows.append({"group": grp_name, "outcome": outc, "year": 1850, "coef": 0.0, "se": 0.0, "p": np.nan})
            for y in yrs_es:
                c = f"d_{y}"
                es_rows.append({
                    "group": grp_name, "outcome": outc, "year": int(y),
                    "coef": float(td.loc[c, "Estimate"]),
                    "se": float(td.loc[c, "Std. Error"]),
                    "p": float(td.loc[c, "Pr(>|t|)"]),
                })
    es_df = pd.DataFrame(es_rows)
    es_df.to_csv(OUT / "fig3a_incumbent_event_study.csv", index=False, encoding="utf-8-sig")

    # 3D. Provincial-Only Civil Sample Robustness (all 14 years incl. 1863!)
    sub_prov = df[
        df["year"].between(1850, 1864) & (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        (df["is_capital"] == 0) & df["person_id"].notna() & df["rank"].notna()
    ].copy()
    ybp = sub_prov.groupby(["person_id", "year"], as_index=False).agg(rank=("rank", "min"), prov=("prov", "first"), banner=("is_banner", "max"), xian=("xian_clean", "first")).sort_values(["person_id", "year"])
    incp_ids = set(ybp.loc[ybp["year"] == 1850, "person_id"])
    incp = ybp[ybp["person_id"].isin(incp_ids) & (ybp["banner"] == 0) & ybp["prov"].isin(PROVS_SET)].copy()
    incp["r0"] = incp.groupby("person_id")["rank"].transform("first")
    incp["neg_rank"] = -incp["rank"]
    incp["jump15"] = ((incp["r0"] - incp["rank"]) >= 1.5).astype(float)
    incp["high3"] = (incp["rank"] <= 3.0).astype(float)
    incp["county_cl"] = np.where(incp["xian"] != "", incp["prov"] + "_" + incp["xian"], incp["prov"] + "_UNK")
    incp["p1"] = incp["year"].between(1851, 1859).astype(float)
    incp["p2"] = incp["year"].between(1860, 1864).astype(float)
    incp["hn_p1"] = (incp["prov"] == "湖南").astype(float) * incp["p1"]
    incp["hn_p2"] = (incp["prov"] == "湖南").astype(float) * incp["p2"]
    incp["ah_p1"] = (incp["prov"] == "安徽").astype(float) * incp["p1"]
    incp["ah_p2"] = (incp["prov"] == "安徽").astype(float) * incp["p2"]
    incp["jz_p1"] = incp["prov"].isin(["江苏", "浙江"]).astype(float) * incp["p1"]
    incp["jz_p2"] = incp["prov"].isin(["江苏", "浙江"]).astype(float) * incp["p2"]

    prov_rob = []
    for outc in ["neg_rank", "jump15", "high3"]:
        f = pf.feols(f"{outc} ~ hn_p1 + hn_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year", data=incp, vcov={"CRV1": "county_cl"})
        td = f.tidy()
        for tm in ["hn_p1", "hn_p2", "ah_p2", "jz_p2"]:
            prov_rob.append({
                "outcome": outc, "term": tm,
                "coef": float(td.loc[tm, "Estimate"]), "se_county": float(td.loc[tm, "Std. Error"]),
                "p_county": float(td.loc[tm, "Pr(>|t|)"]), "n_obs": int(f._N),
            })
    pd.DataFrame(prov_rob).to_csv(OUT / "tab3_robust_provincial_incl1863.csv", index=False, encoding="utf-8-sig")

    # 3E. Qianlong (1760-1798) Placebo Check
    sub_ql = df[df["year"].between(1760, 1798) & (df["is_mil"] == 0) & (df["is_edu"] == 0) & df["person_id"].notna() & df["rank"].notna()]
    yb_ql = sub_ql.groupby(["person_id", "year"], as_index=False).agg(rank=("rank", "min"), prov=("prov", "first"), banner=("is_banner", "max")).sort_values(["person_id", "year"])
    f_ql = yb_ql.groupby("person_id").head(1).set_index("person_id")
    l_ql = yb_ql.groupby("person_id").tail(1).set_index("person_id")
    span_ql = l_ql["year"] - f_ql["year"]
    m_ql = f_ql[span_ql > 0].copy()
    m_ql["gain"] = f_ql.loc[span_ql > 0, "rank"] - l_ql.loc[span_ql > 0, "rank"]
    m_ql["speed"] = m_ql["gain"] / span_ql[span_ql > 0]
    m_ql["jump15"] = (m_ql["gain"] >= 1.5).astype(float)
    m_ql["high3"] = (l_ql.loc[span_ql > 0, "rank"] <= 3.0).astype(float)
    m_ql = m_ql[(m_ql["banner"] == 0) & m_ql["prov"].isin(PROVS_SET)]
    hn_q = m_ql[m_ql["prov"] == "湖南"]
    ot_q = m_ql[m_ql["prov"] != "湖南"]
    ql_placebo = []
    for col in ["gain", "speed", "jump15", "high3"]:
        _, pv_t = stats.ttest_ind(hn_q[col], ot_q[col], equal_var=False)
        ql_placebo.append({
            "metric": col, "hunan_mean": float(hn_q[col].mean()), "other17_mean": float(ot_q[col].mean()),
            "diff": float(hn_q[col].mean() - ot_q[col].mean()), "p_val": float(pv_t),
            "n_hunan": int(len(hn_q)), "n_other": int(len(ot_q)),
        })
    pd.DataFrame(ql_placebo).to_csv(OUT / "tab3_qianlong_placebo.csv", index=False, encoding="utf-8-sig")

    # 3F. Clean Civil vs Military Entrant Decomposition in 1850-1864 (Parachuters vs Incumbents)
    tp_civ = df[df["year"].between(1850, 1864) & (df["is_mil"] == 0) & df["person_id"].notna() & df["rank"].notna()].copy()
    tp_civ = tp_civ.sort_values(["person_id", "year", "rank"])
    c_first = tp_civ.groupby("person_id").head(1)[["person_id", "year", "rank", "duty_office", "full_name", "prov", "is_banner"]].rename(
        columns={"year": "first_year", "rank": "first_rank", "duty_office": "first_office"}
    )
    c_best = tp_civ.sort_values(["person_id", "rank", "year"]).groupby("person_id").head(1)[["person_id", "year", "rank", "duty_office"]].rename(
        columns={"year": "best_year", "rank": "best_rank", "duty_office": "best_office"}
    )
    pw_tp = pw[pw["window"] == "1850-1864"][["person_id", "channel", "f_jinshi", "f_juren", "f_gongsheng", "f_jungong", "f_purchase"]]
    c_all = c_first.merge(c_best, on="person_id").merge(pw_tp, on="person_id", how="left")
    c_top_han = c_all[(c_all["is_banner"] == 0) & (c_all["best_rank"] <= 3.0)].copy()
    c_top_han["is_entrant"] = (c_top_han["first_year"] > 1850).astype(int)
    c_top_han["already_high_at_entry"] = (c_top_han["first_rank"] <= 3.0).astype(int)
    c_top_han.to_csv(OUT / "audit_han_civil_top3_1850_1864.csv", index=False, encoding="utf-8-sig")

    # Province breakdown of 1850 Han Civil Top<=3a Incumbents vs Post-1850 Parachuters
    ent_prov = c_top_han[c_top_han["prov"].isin(PROVS_SET)].groupby(["is_entrant", "prov"]).size().unstack(fill_value=0).T
    ent_prov.columns = ["incumbent_1850", "entrant_post1850"]
    ent_prov["inc_share"] = ent_prov["incumbent_1850"] / ent_prov["incumbent_1850"].sum()
    ent_prov["ent_share"] = ent_prov["entrant_post1850"] / ent_prov["entrant_post1850"].sum()
    ent_prov = ent_prov.sort_values("entrant_post1850", ascending=False)
    ent_prov.to_csv(OUT / "tab4b_civil_parachuters_by_prov.csv", encoding="utf-8-sig")

    # Military track top<=3a entrant audit (for methodological contrast!)
    tp_mil = df[df["year"].between(1850, 1864) & (df["is_mil"] == 1) & df["person_id"].notna() & df["rank"].notna()].copy()
    tp_mil = tp_mil.sort_values(["person_id", "year", "rank"])
    m_first = tp_mil.groupby("person_id").head(1)[["person_id", "year", "rank", "duty_office", "prov", "is_banner"]].rename(
        columns={"year": "first_year", "rank": "first_rank", "duty_office": "first_office"}
    )
    m_best = tp_mil.groupby("person_id", as_index=False)["rank"].min().rename(columns={"rank": "best_rank"})
    m_all = m_first.merge(m_best, on="person_id").merge(pw_tp, on="person_id", how="left")
    m_top = m_all[m_all["best_rank"] <= 3.0]
    m_top_jg = m_top[m_top["channel"].isin(["military_merit", "exam_and_merit"])]

    return {
        "inc_n_persons": int(inc["person_id"].nunique()),
        "inc_n_obs": int(len(inc)),
        "inc_n_counties": int(inc["county_cl"].nunique()),
        "han_civ_top3_total": int(len(c_top_han)),
        "han_civ_top3_inc": int((c_top_han["is_entrant"] == 0).sum()),
        "han_civ_top3_ent": int((c_top_han["is_entrant"] == 1).sum()),
        "han_civ_top3_ent_already_high": float(c_top_han.loc[c_top_han["is_entrant"] == 1, "already_high_at_entry"].mean()),
        "han_civ_top3_ent_hunan_n": int(((c_top_han["is_entrant"] == 1) & (c_top_han["prov"] == "湖南")).sum()),
        "han_civ_top3_ent_prov_known_n": int(((c_top_han["is_entrant"] == 1) & c_top_han["prov"].isin(PROVS_SET)).sum()),
        "mil_top3_total": int(len(m_top)),
        "mil_top3_jg_n": int(len(m_top_jg)),
        "mil_top3_jg_already_high": float((m_top_jg["first_rank"] <= 3.0).mean()) if len(m_top_jg) else np.nan,
        "ql_placebo": ql_placebo,
    }


def module_4_cbdb_visibility(pw: pd.DataFrame, cbdb: pd.DataFrame) -> dict:
    print("[Module 4] Running Exact (Name + Province) CBDB Independent Historical Visibility Analysis...")
    windows_era = [("1760-1798", 1710, 1840), ("1850-1864", 1800, 1915), ("1900-1912", 1840, 1960)]
    all_matched = []
    tab_rows = []

    cb_valid = cbdb[(cbdb["c_name_chn"].fillna("").str.len() >= 2) & cbdb["prov"].isin(PROVS_SET)].copy()

    for w, y_lo, y_hi in windows_era:
        sub_cb = cb_valid[cb_valid["c_index_year"].isna() | cb_valid["c_index_year"].between(y_lo, y_hi)]
        sin_k = set(zip(sub_cb.loc[sub_cb["has_sinica"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_sinica"] == 1, "prov"]))
        wik_k = set(zip(sub_cb.loc[sub_cb["has_wiki"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_wiki"] == 1, "prov"]))
        ind_k = set(zip(sub_cb.loc[sub_cb["has_indep"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_indep"] == 1, "prov"]))
        wrk_k = set(zip(sub_cb.loc[sub_cb["has_works"] == 1, "c_name_chn"], sub_cb.loc[sub_cb["has_works"] == 1, "prov"]))

        # Han Civil officials with >=2-char name and province in 18 provinces
        sub_p = pw[
            (pw["window"] == w) & (pw["is_civ_any"] == 1) & (pw["is_banner"] == 0) &
            (pw["name"].fillna("").str.len() >= 2) & pw["prov"].isin(PROVS_SET)
        ].copy()
        keys = list(zip(sub_p["name"], sub_p["prov"]))
        sub_p["m_sinica"] = [int(k in sin_k) for k in keys]
        sub_p["m_wiki"] = [int(k in wik_k) for k in keys]
        sub_p["m_indep"] = [int(k in ind_k) for k in keys]
        sub_p["m_works"] = [int(k in wrk_k) for k in keys]
        sub_p["tier"] = np.where(sub_p["best_rank"] <= 3.0, "1_Top(<=3a)",
                        np.where(sub_p["best_rank"] <= 4.5, "2_Mid(3b-4b)",
                        np.where(sub_p["best_rank"] <= 7.0, "3_Local(5a-7a)", "4_Sub(7b+)")))
        sub_p["ch3"] = np.where(sub_p["channel"].isin(["military_merit", "exam_and_merit"]), "MilMerit",
                       np.where(sub_p["channel"] == "exam_upper", "Exam",
                       np.where(sub_p["channel"] == "purchase", "Purchase", "Other")))
        all_matched.append(sub_p[["window", "person_id", "prov", "tier", "ch3", "best_rank", "m_sinica", "m_wiki", "m_indep", "m_works"]])

        for tier in ["1_Top(<=3a)", "2_Mid(3b-4b)", "3_Local(5a-7a)"]:
            for ch in ["Exam", "Purchase", "MilMerit"]:
                g = sub_p[(sub_p["tier"] == tier) & (sub_p["ch3"] == ch)]
                n = len(g)
                if n > 0:
                    tab_rows.append({
                        "window": w, "tier": tier, "channel": ch, "n": int(n),
                        "sinica": float(g["m_sinica"].mean()), "se_sinica": se_prop(float(g["m_sinica"].mean()), n),
                        "wiki": float(g["m_wiki"].mean()), "se_wiki": se_prop(float(g["m_wiki"].mean()), n),
                        "any_indep": float(g["m_indep"].mean()), "se_indep": se_prop(float(g["m_indep"].mean()), n),
                        "works": float(g["m_works"].mean()),
                    })

    tab_df = pd.DataFrame(tab_rows)
    tab_df.to_csv(OUT / "tab6a_cbdb_visibility_exact.csv", index=False, encoding="utf-8-sig")

    # Formal regression controlling for Tier FE + Province FE + Window FE (Purchase & MilMerit relative to Exam!)
    reg_df = pd.concat(all_matched, ignore_index=True)
    reg_df = reg_df[reg_df["tier"].isin(["1_Top(<=3a)", "2_Mid(3b-4b)", "3_Local(5a-7a)"]) & reg_df["ch3"].isin(["Exam", "Purchase", "MilMerit"])].copy()
    reg_df["is_purchase"] = (reg_df["ch3"] == "Purchase").astype(float)
    reg_df["is_milmerit"] = (reg_df["ch3"] == "MilMerit").astype(float)
    reg_df["is_top"] = (reg_df["tier"] == "1_Top(<=3a)").astype(float)
    reg_df["pur_x_top"] = reg_df["is_purchase"] * reg_df["is_top"]
    reg_df["mil_x_top"] = reg_df["is_milmerit"] * reg_df["is_top"]

    reg_rows = []
    for ycol in ["m_sinica", "m_wiki", "m_indep", "m_works"]:
        # Pooled (controlling for exact tier + prov + window FE)
        f1 = pf.feols(f"{ycol} ~ is_purchase + is_milmerit | tier + prov + window", data=reg_df, vcov={"CRV1": "prov"})
        t1 = f1.tidy()
        for tm in ["is_purchase", "is_milmerit"]:
            reg_rows.append({
                "outcome": ycol, "sample": "All_3_Windows", "term": tm,
                "coef": float(t1.loc[tm, "Estimate"]), "se": float(t1.loc[tm, "Std. Error"]),
                "p": float(t1.loc[tm, "Pr(>|t|)"]), "n": int(f1._N),
            })
        # Taiping window only (1850-1864) with Top interaction
        d_tp = reg_df[reg_df["window"] == "1850-1864"]
        f2 = pf.feols(f"{ycol} ~ is_purchase + is_milmerit + pur_x_top + mil_x_top | tier + prov", data=d_tp, vcov={"CRV1": "prov"})
        t2 = f2.tidy()
        for tm in ["is_purchase", "is_milmerit", "pur_x_top", "mil_x_top"]:
            reg_rows.append({
                "outcome": ycol, "sample": "Taiping_1850_1864_TopInt", "term": tm,
                "coef": float(t2.loc[tm, "Estimate"]), "se": float(t2.loc[tm, "Std. Error"]),
                "p": float(t2.loc[tm, "Pr(>|t|)"]), "n": int(f2._N),
            })
    reg_out = pd.DataFrame(reg_rows)
    reg_out.to_csv(OUT / "tab6b_cbdb_visibility_reg.csv", index=False, encoding="utf-8-sig")

    return {"n_matched_reg": int(len(reg_df)), "visibility_reg": reg_rows}


def module_5_cbdb_birth_cohort_make_vs_reveal(cbdb: pd.DataFrame) -> dict:
    print("[Module 5] Running CBDB Province x Birth-Decade DID (Make vs. Reveal, 1720-1879) + Exact RI...")
    decades = list(range(1720, 1880, 10))

    def build_cgrid(dy_list):
        cb = cbdb[cbdb["c_dy"].isin(dy_list) & cbdb["c_birthyear"].between(1720, 1879) & cbdb["prov"].isin(PROVS_SET) & (cbdb["has_indep"] == 1)].copy()
        cb["decade"] = (cb["c_birthyear"] // 10) * 10
        g = pd.MultiIndex.from_product([PROVS_18, decades], names=["prov", "decade"]).to_frame(index=False)
        agg = cb.groupby(["prov", "decade"]).agg(
            n_ind=("c_personid", "size"),
            n_sin=("has_sinica", "sum"),
            n_wik=("has_wiki", "sum"),
        ).reset_index()
        g = g.merge(agg, on=["prov", "decade"], how="left").fillna(0)
        for c in ["n_ind", "n_sin", "n_wik"]:
            tot = g.groupby("decade")[c].transform("sum")
            g[f"sh_{c}"] = g[c] / tot.replace(0, np.nan)
        g["is_reveal"] = g["decade"].isin([1810, 1820, 1830]).astype(float)
        g["is_make"] = g["decade"].isin([1850, 1860]).astype(float)
        g["is_trans"] = g["decade"].isin([1840, 1870]).astype(float)
        g["dec_idx"] = (g["decade"] - 1720) / 10.0
        return g, len(cb)

    cgrid, n_bio_all = build_cgrid([20, 21])
    cgrid_q, n_bio_q = build_cgrid([20])

    # Export decade-by-group shares for Figure 6A
    cgrid["pgrp"] = np.where(cgrid["prov"] == "湖南", "Hunan",
                    np.where(cgrid["prov"] == "安徽", "Anhui",
                    np.where(cgrid["prov"].isin(["江苏", "浙江"]), "Jiangsu_Zhejiang", "Other_14")))
    fig6a = cgrid.groupby(["decade", "pgrp"], as_index=False).agg(
        sh_sin=("sh_n_sin", "sum"), sh_wik=("sh_n_wik", "sum"), sh_ind=("sh_n_ind", "sum"),
        n_sin=("n_sin", "sum"), n_wik=("n_wik", "sum"), n_ind=("n_ind", "sum")
    )
    fig6a.to_csv(OUT / "fig6a_cbdb_cohort_shares.csv", index=False, encoding="utf-8-sig")

    # Formal TWFE DID + Exact 18-Province RI & 153-Pair RI (Baseline + Province-Specific Linear Trend + Qing-only c_dy=20!)
    ri_rows = []
    pair_dist_rows = []
    for sample_lab, gdf, use_trend in [
        ("Main_QingPlusRep", cgrid, False),
        ("Main_WithProvLinearTrends", cgrid, True),
        ("QingOnly_cdy20", cgrid_q, False),
    ]:
        for outc in ["sh_n_sin", "sh_n_wik", "sh_n_ind"]:
            rev_map, mak_map, diff_map = {}, {}, {}
            for pv in PROVS_18:
                gdf["tr_rev"] = (gdf["prov"] == pv).astype(float) * gdf["is_reveal"]
                gdf["tr_mak"] = (gdf["prov"] == pv).astype(float) * gdf["is_make"]
                if use_trend:
                    # Include province-specific linear trend via prov[dec_idx]
                    f = pf.feols(f"{outc} ~ tr_rev + tr_mak | prov + decade + prov[dec_idx]", data=gdf)
                else:
                    f = pf.feols(f"{outc} ~ tr_rev + tr_mak | prov + decade", data=gdf)
                td = f.tidy()
                rev_map[pv] = float(td.loc["tr_rev", "Estimate"])
                mak_map[pv] = float(td.loc["tr_mak", "Estimate"])
                diff_map[pv] = rev_map[pv] - mak_map[pv]

            r_rev = sorted(rev_map.items(), key=lambda kv: -kv[1])
            r_diff = sorted(diff_map.items(), key=lambda kv: -kv[1])
            hn_rev_rk = [k for k, _ in r_rev].index("湖南") + 1
            hn_diff_rk = [k for k, _ in r_diff].index("湖南") + 1

            pairs_rev, pairs_diff = [], []
            for i in range(18):
                for j in range(i + 1, 18):
                    a, b = PROVS_18[i], PROVS_18[j]
                    v_r = (rev_map[a] + rev_map[b]) / 2.0
                    v_d = (diff_map[a] + diff_map[b]) / 2.0
                    pairs_rev.append(((a, b), v_r))
                    pairs_diff.append(((a, b), v_d))
                    if sample_lab == "Main_QingPlusRep" and outc == "sh_n_sin":
                        pair_dist_rows.append({
                            "prov_a": a, "prov_b": b, "is_anhui_hunan": int((a, b) == ("安徽", "湖南")),
                            "pair_reveal": v_r, "pair_reveal_minus_make": v_d,
                        })
            pairs_rev.sort(key=lambda kv: -kv[1])
            pairs_diff.sort(key=lambda kv: -kv[1])
            ha_rev_rk = [k for k, _ in pairs_rev].index(("安徽", "湖南")) + 1
            ha_diff_rk = [k for k, _ in pairs_diff].index(("安徽", "湖南")) + 1

            ri_rows.append({
                "sample": sample_lab, "outcome": outc, "n_cells": int(len(gdf)),
                "hunan_reveal": rev_map["湖南"], "hunan_make": mak_map["湖南"], "hunan_diff": diff_map["湖南"],
                "hunan_rev_rk18": hn_rev_rk, "hunan_rev_ri_p": hn_rev_rk / 18.0,
                "hunan_diff_rk18": hn_diff_rk, "hunan_diff_ri_p": hn_diff_rk / 18.0,
                "anhui_reveal": rev_map["安徽"], "anhui_make": mak_map["安徽"], "anhui_diff": diff_map["安徽"],
                "ha_pair_rev_avg": (rev_map["湖南"] + rev_map["安徽"]) / 2.0,
                "ha_pair_rev_rk153": ha_rev_rk, "ha_pair_rev_ri_p": ha_rev_rk / 153.0,
                "ha_pair_diff_avg": (diff_map["湖南"] + diff_map["安徽"]) / 2.0,
                "ha_pair_diff_rk153": ha_diff_rk, "ha_pair_diff_ri_p": ha_diff_rk / 153.0,
            })

    pd.DataFrame(ri_rows).to_csv(OUT / "tab7_cbdb_make_vs_reveal_did.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_dist_rows).to_csv(OUT / "fig6b_cbdb_153pair_ri.csv", index=False, encoding="utf-8-sig")

    return {"n_bio_qing_rep_18prov": int(n_bio_all), "n_bio_qing_only_18prov": int(n_bio_q), "cohort_did": ri_rows}


def main():
    print("Loading clean parquet datasets...")
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    pw = pd.read_parquet(DATA / "cgedq_person_window.parquet")
    cbdb = pd.read_parquet(DATA / "cbdb_qing_republic_clean.parquet")

    master = {}
    master["module_1"] = module_1_windows_and_tiers(df, pw)
    master["module_2"] = module_2_two_phase_and_longrun(df)
    master["module_3"] = module_3_incumbents_and_parachuters(df, pw)
    master["module_4"] = module_4_cbdb_visibility(pw, cbdb)
    master["module_5"] = module_5_cbdb_birth_cohort_make_vs_reveal(cbdb)

    with open(OUT / "master_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)
    print("\nALL 5 ECONOMETRIC MODULES COMPLETED SUCCESSFULLY! Saved master_results.json.")


if __name__ == "__main__":
    main()
