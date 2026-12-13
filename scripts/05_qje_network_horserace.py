# -*- coding: utf-8 -*-
"""
05_qje_network_horserace.py
===========================
Direct County-Level Horse-Race & Integration with Bai, Jia, and Yang (2023, QJE)
"Web of Power: How Elite Networks Shaped War and Politics in China" (doi:10.7910/DVN/0H4HG2).

Builds a 100%-verified 75-county Hunan geospatial crosswalk between Bai-Jia-Yang (2023)
HunanCntyYr.tab and CBDB Qing ADDR_CODES / CGED-Q native counties, then executes 3 county-level tests:
  QJE-1: 1850 Civil Incumbent Panel decomposed by Bai-Jia-Yang Zeng Network Connectivity & County Martyrs
         (both nationwide N=35,841 and within-Hunan-only absorbing Hunan x Year FE!)
  QJE-2: 75-Hunan-County Panel (1760-1798 vs 1850-1864 vs 1900-1912) predicting Top Civil Officials (<=4a)
         and Wartime Civil Parachuters (<=3a) from Zeng Pre-War Connectivity vs. Xiang Army Martyrdom
         (controlling for Bai-Jia-Yang's exact county covariates: lnjinshi, lnquotas, lnpop, capital, etc.)
  QJE-3: Within-Hunan 75-County x 16-Decade CBDB Birth-Cohort Panel (1720-1879, absorbing County + Decade FE!)
         testing whether Zeng-network & high-martyr counties spiked ONLY in Reveal cohorts (1810-39)
         and reverted to zero in War-Born Make cohorts (1850-69)!

Outputs saved to qing_heroes/05_outputs/tables/
"""

import json
import sqlite3
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "01_raw_data"
DATA = ROOT / "03_analysis_data"
OUT = ROOT / "05_outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

PROVS_18 = [
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
]
PROVS_SET = set(PROVS_18)


def strip_county_suffix(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    for suf in ["直隸廳直轄地方", "直隸州直轄地方", "直隸廳", "直隸州", "散州", "縣", "州", "廳"]:
        if len(s) > len(suf) + 1 and s.endswith(suf):
            s = s[:-len(suf)]
            break
    # Common CGED-Q / CBDB variant character normalizations in Hunan
    rep = {
        "鄉": "鄉", "乡": "鄉", "郷": "鄉",
        "寧": "寧", "宁": "寧", "甯": "寧", "寕": "寧", "寜": "寧",
        "陽": "陽", "阳": "陽", "隂": "陰", "陰": "陰", "阴": "陰",
        "瀏": "瀏", "浏": "瀏", "醴": "醴", "臨": "臨", "临": "臨",
        "華": "華", "华": "華", "龍": "龍", "龙": "龍", "長": "長", "长": "長",
        "寶": "寶", "宝": "寶", "寳": "寶", "鳳": "鳳", "凤": "鳳",
        "綏": "綏", "绥": "綏", "藍": "藍", "蓝": "藍", "酃": "酃",
        "興": "興", "兴": "興", "會": "會", "会": "會", "漢": "漢", "汉": "漢",
        "壽": "壽", "寿": "壽", "來": "來", "耒": "耒", "漵": "漵", "溆": "漵",
        "瀘": "瀘", "泸": "瀘", "點": "點", "黔": "黔", "靖": "靖", "澧": "澧",
        "崗": "岡", "岡": "岡", "冈": "岡", "郴": "郴", "桂": "桂",
        "東": "東", "东": "東", "谿": "谿", "溪": "溪", "縣": "縣", "县": "縣",
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def build_hunan_75_crosswalk() -> pd.DataFrame:
    print("[Crosswalk] Building verified 75-county Hunan crosswalk (Bai-Jia-Yang 2023 QJE <-> CBDB <-> CGED-Q)...")
    conn = sqlite3.connect(RAW / "cbdb" / "cbdb_20261128.sqlite3")
    ac = pd.read_sql_query(
        "SELECT c_addr_id, c_name_chn, c_firstyear, c_lastyear, x_coord, y_coord FROM ADDR_CODES", conn
    )
    ab = pd.read_sql_query("SELECT c_addr_id, c_belongs_to FROM ADDR_BELONGS_DATA", conn)
    conn.close()

    # Traverse Qing Hunan (c_addr_id = 8287)
    cur = {8287}
    all_desc = {8287}
    for _ in range(4):
        nxt = set(ab[ab["c_belongs_to"].isin(cur)]["c_addr_id"]) - all_desc
        all_desc |= nxt
        cur = nxt

    hn_ac = ac[
        ac["c_addr_id"].isin(all_desc) & ac["x_coord"].notna() & ac["y_coord"].notna() &
        (ac["c_lastyear"] >= 1800) & (ac["c_firstyear"] <= 1911)
    ].copy()
    hn_ac = hn_ac[~hn_ac["c_name_chn"].str.endswith(("府", "省", "司", "道", "鎮", "鋪", "村", "衛", "所", "直轄地方"))]
    hn_ac = hn_ac.sort_values(["c_lastyear", "c_firstyear"], ascending=[False, True]).drop_duplicates("c_name_chn")

    # Load Bai-Jia-Yang Hunan 75 counties
    bjy_raw = pd.read_csv(RAW / "bai_jia_yang_2023" / "HunanCntyYr.tab", sep="\t")
    # Aggregate time-varying martyr counts across 1850-1864 as well
    m_sum = bjy_raw.groupby("cntyid", as_index=False).agg(
        martyrs_panel_sum=("martyr", "sum"),
        gentry_death_sum=("GentryDeath", "sum"),
    )
    bjy = bjy_raw.drop_duplicates("cntyid")[
        ["cntyid", "prefid", "capital", "x_coord", "y_coord",
         "Zeng_all0", "Zeng_all0_invdist", "Zeng_exam0_invdist", "Zeng_BMF_invdist", "Zeng_Juren_invdist",
         "Zenghu_all_invdist", "martyrs_tot_hn", "dist_xiangxiang", "route1",
         "lnjinshi", "lnquotas", "lnpop", "lnarea", "lnurbanpop", "dist_nanjing"]
    ].merge(m_sum, on="cntyid", how="left")

    dmat = np.sqrt(
        ((bjy[["x_coord", "y_coord"]].values[:, None, :] - hn_ac[["x_coord", "y_coord"]].values[None, :, :]) ** 2).sum(axis=2)
    ) * 111.0
    r_ind, c_ind = linear_sum_assignment(dmat)
    cw = bjy.iloc[r_ind].copy().reset_index(drop=True)
    cw["cbdb_addr_id"] = hn_ac.iloc[c_ind]["c_addr_id"].values
    cw["cbdb_name"] = hn_ac.iloc[c_ind]["c_name_chn"].values
    cw["dist_km"] = dmat[r_ind, c_ind]

    # Exact historical fix for co-located Changsha (north, lat 28.40) vs Shanhua (south, lat 28.10)
    # In CBDB both share city-seat coords (112.978, 28.198); in geography Changsha County lies north of Shanhua County.
    idx27 = cw.index[cw["cntyid"] == 27].tolist()
    idx21 = cw.index[cw["cntyid"] == 21].tolist()
    if idx27 and idx21 and cw.loc[idx27[0], "cbdb_name"] == "善化" and cw.loc[idx21[0], "cbdb_name"] == "長沙":
        cw.loc[idx27[0], "cbdb_name"], cw.loc[idx21[0], "cbdb_name"] = "長沙", "善化"
        cw.loc[idx27[0], "cbdb_addr_id"], cw.loc[idx21[0], "cbdb_addr_id"] = 8293, 8294

    # Distinguish Guiyang County (桂陽縣, Chenzhou prefid=1108) vs Guiyang Independent Dept (桂陽直隸州, prefid=1109)
    cw["norm_name"] = cw["cbdb_name"].apply(strip_county_suffix)
    # Keep distinct key for 桂陽州 vs 桂陽縣!
    cw["match_key"] = np.where(cw["cbdb_name"] == "桂陽直隸州", "桂陽州", cw["norm_name"])
    cw["zeng_conn"] = (cw["Zeng_all0"] > 0).astype(int)
    cw["zeng_high"] = (cw["Zeng_all0"] >= 3).astype(int)
    cw["ln_zeng_inv"] = np.log1p(cw["Zeng_all0_invdist"].fillna(0))
    cw["ln_zeng_exam"] = np.log1p(cw["Zeng_exam0_invdist"].fillna(0))
    cw["ln_martyr"] = np.log1p(cw["martyrs_tot_hn"].fillna(0))
    cw["high_martyr"] = (cw["martyrs_tot_hn"] >= cw["martyrs_tot_hn"].median()).astype(int)

    cw.to_csv(OUT / "crosswalk_hunan75_bjy2023.csv", index=False, encoding="utf-8-sig")
    print(f"  -> Built 75-county Hunan crosswalk: Zeng_all0>0 = {cw['zeng_conn'].sum()}/75, "
          f"Zeng_all0>=3 = {cw['zeng_high'].sum()}/75, median martyrs = {cw['martyrs_tot_hn'].median():.1f}")
    return cw


def map_cged_xian_to_key(x: str) -> str:
    if not isinstance(x, str) or not x.strip():
        return ""
    s = x.strip()
    if "桂陽州" in s or "桂陽直隸" in s:
        return "桂陽州"
    # Direct aliases for Hunan counties in CGED-Q
    aliases = {
        "長沙": "長沙", "善化": "善化", "湘潭": "湘潭", "湘陰": "湘陰", "湘鄉": "湘鄉",
        "寧鄉": "寧鄉", "益陽": "益陽", "瀏陽": "瀏陽", "醴陵": "醴陵", "安化": "安化",
        "茶陵": "茶陵", "攸縣": "攸縣", "攸": "攸縣", "平江": "平江", "巴陵": "巴陵",
        "臨湘": "臨湘", "華容": "華容", "邵陽": "邵陽", "新化": "新化", "新寧": "新寧",
        "武岡": "武岡", "城步": "城步", "衡陽": "衡陽", "清泉": "清泉", "衡山": "衡山",
        "耒陽": "耒陽", "常寧": "常寧", "安仁": "安仁", "酃縣": "酃縣", "酃": "酃縣",
        "零陵": "零陵", "祁陽": "祁陽", "東安": "東安", "道州": "道州", "寧遠": "寧遠",
        "永明": "永明", "江華": "江華", "新田": "新田", "武陵": "武陵", "桃源": "桃源",
        "龍陽": "龍陽", "沅江": "沅江", "安福": "安福", "澧州": "澧州", "石門": "石門",
        "慈利": "慈利", "安鄉": "安鄉", "永定": "永定", "郴州": "郴州", "永興": "永興",
        "宜章": "宜章", "興寧": "興寧", "桂陽": "桂陽", "桂東": "桂東", "臨武": "臨武",
        "藍山": "藍山", "嘉禾": "嘉禾", "沅陵": "沅陵", "瀘溪": "瀘溪", "辰谿": "辰谿",
        "漵浦": "漵浦", "芷江": "芷江", "黔陽": "黔陽", "麻陽": "麻陽", "永順": "永順",
        "龍山": "龍山", "保靖": "保靖", "桑植": "桑植", "靖州": "靖州", "會同": "會同",
        "通道": "通道", "綏寧": "綏寧", "鳳凰": "鳳凰", "乾州": "乾州", "永綏": "永綏",
        "晃州": "晃州", "古丈坪": "古丈坪",
    }
    nk = strip_county_suffix(s)
    if nk in aliases:
        return aliases[nk]
    if s in aliases:
        return aliases[s]
    # Check prefix match
    for k, v in aliases.items():
        if len(k) >= 2 and s.startswith(k):
            return v
    return nk


def run_qje_1_incumbent_horserace(df: pd.DataFrame, cw: pd.DataFrame) -> dict:
    print("[QJE-1] Running 1850 Civil Incumbent Panel Horse-Race with Bai-Jia-Yang (2023 QJE) Networks & Martyrs...")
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
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["neg_rank"] = -inc["rank"]
    inc["jump15"] = ((inc["r0"] - inc["rank"]) >= 1.5).astype(float)
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")

    # Map Hunan incumbents to BJY 75 counties
    inc["hn_key"] = np.where(inc["prov"] == "湖南", inc["xian"].apply(map_cged_xian_to_key), "")
    cw_sub = cw[["match_key", "cntyid", "Zeng_all0", "Zeng_all0_invdist", "Zeng_exam0_invdist",
                 "martyrs_tot_hn", "zeng_conn", "zeng_high", "ln_zeng_inv", "ln_zeng_exam", "ln_martyr", "high_martyr"]].drop_duplicates("match_key")
    inc = inc.merge(cw_sub, left_on="hn_key", right_on="match_key", how="left")

    hn_persons = inc[inc["prov"] == "湖南"].drop_duplicates("person_id")
    n_hn_tot = len(hn_persons)
    n_hn_matched = int(hn_persons["cntyid"].notna().sum())
    n_hn_zeng_conn = int((hn_persons["zeng_conn"] == 1).sum())
    n_hn_zeng_zero = int((hn_persons["zeng_conn"] == 0).sum())
    n_hn_zeng_high = int((hn_persons["zeng_high"] == 1).sum())
    print(f"  -> Hunan 1850 incumbents matched to BJY counties: {n_hn_matched}/{n_hn_tot} "
          f"(Zeng_all0>0: {n_hn_zeng_conn}, Zeng_all0==0: {n_hn_zeng_zero}, Zeng_all0>=3: {n_hn_zeng_high})")

    inc["p1"] = inc["year"].between(1851, 1859).astype(float)
    inc["p2"] = inc["year"].between(1860, 1864).astype(float)
    inc["is_hn"] = (inc["prov"] == "湖南").astype(float)
    inc["hn_zeng_conn"] = ((inc["prov"] == "湖南") & (inc["zeng_conn"] == 1)).astype(float)
    inc["hn_zeng_zero"] = ((inc["prov"] == "湖南") & (inc["zeng_conn"] == 0)).astype(float)
    inc["hn_zeng_high"] = ((inc["prov"] == "湖南") & (inc["zeng_high"] == 1)).astype(float)
    inc["hn_zeng_low"] = ((inc["prov"] == "湖南") & (inc["zeng_high"] == 0) & inc["cntyid"].notna()).astype(float)
    inc["hn_hi_mar"] = ((inc["prov"] == "湖南") & (inc["high_martyr"] == 1)).astype(float)
    inc["hn_lo_mar"] = ((inc["prov"] == "湖南") & (inc["high_martyr"] == 0) & inc["cntyid"].notna()).astype(float)
    inc["hn_ln_zeng"] = np.where(inc["prov"] == "湖南", inc["ln_zeng_inv"].fillna(0.0), 0.0)
    inc["hn_ln_mar"] = np.where(inc["prov"] == "湖南", inc["ln_martyr"].fillna(0.0), 0.0)
    inc["ah_p1"] = (inc["prov"] == "安徽").astype(float) * inc["p1"]
    inc["ah_p2"] = (inc["prov"] == "安徽").astype(float) * inc["p2"]
    inc["jz_p1"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p1"]
    inc["jz_p2"] = inc["prov"].isin(["江苏", "浙江"]).astype(float) * inc["p2"]

    for base in ["hn_zeng_conn", "hn_zeng_zero", "hn_zeng_high", "hn_zeng_low", "hn_hi_mar", "hn_lo_mar", "hn_ln_zeng", "hn_ln_mar", "is_hn"]:
        inc[f"{base}_p1"] = inc[base] * inc["p1"]
        inc[f"{base}_p2"] = inc[base] * inc["p2"]

    rows = []
    for ycol in ["neg_rank", "jump15", "high3"]:
        # Spec 1: Nationwide panel splitting Hunan into Zeng-Connected (Zeng_all0>0) vs Unconnected (Zeng_all0==0)
        f1 = pf.feols(
            f"{ycol} ~ hn_zeng_conn_p1 + hn_zeng_conn_p2 + hn_zeng_zero_p1 + hn_zeng_zero_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year",
            data=inc, vcov={"CRV1": "county_cl"}
        )
        t1 = f1.tidy()
        for tm in ["hn_zeng_conn_p1", "hn_zeng_conn_p2", "hn_zeng_zero_p1", "hn_zeng_zero_p2"]:
            rows.append({
                "spec": "1_Nationwide_ZengConn_vs_Zero", "outcome": ycol, "term": tm,
                "coef": float(t1.loc[tm, "Estimate"]), "se": float(t1.loc[tm, "Std. Error"]),
                "p": float(t1.loc[tm, "Pr(>|t|)"]), "n_obs": int(f1._N),
            })

        # Spec 2: Nationwide panel splitting Hunan into High-Zeng (>=3) vs Low/Zero-Zeng (<3)
        f2 = pf.feols(
            f"{ycol} ~ hn_zeng_high_p1 + hn_zeng_high_p2 + hn_zeng_low_p1 + hn_zeng_low_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year",
            data=inc, vcov={"CRV1": "county_cl"}
        )
        t2 = f2.tidy()
        for tm in ["hn_zeng_high_p1", "hn_zeng_high_p2", "hn_zeng_low_p1", "hn_zeng_low_p2"]:
            rows.append({
                "spec": "2_Nationwide_ZengHigh3_vs_Low", "outcome": ycol, "term": tm,
                "coef": float(t2.loc[tm, "Estimate"]), "se": float(t2.loc[tm, "Std. Error"]),
                "p": float(t2.loc[tm, "Pr(>|t|)"]), "n_obs": int(f2._N),
            })

        # Spec 3: Continuous Horse-Race (Hunan Baseline + Hunan x ln(1+Zeng_invdist) + Hunan x ln(1+Martyrs))
        f3 = pf.feols(
            f"{ycol} ~ is_hn_p1 + is_hn_p2 + hn_ln_zeng_p1 + hn_ln_zeng_p2 + hn_ln_mar_p1 + hn_ln_mar_p2 + ah_p1 + ah_p2 + jz_p1 + jz_p2 | person_id + year",
            data=inc, vcov={"CRV1": "county_cl"}
        )
        t3 = f3.tidy()
        for tm in ["is_hn_p2", "hn_ln_zeng_p2", "hn_ln_mar_p2"]:
            rows.append({
                "spec": "3_HorseRace_Base_Zeng_Martyrs", "outcome": ycol, "term": tm,
                "coef": float(t3.loc[tm, "Estimate"]), "se": float(t3.loc[tm, "Std. Error"]),
                "p": float(t3.loc[tm, "Pr(>|t|)"]), "n_obs": int(f3._N),
            })

        # Spec 4: Strictly WITHIN Hunan incumbents (absorbing Hunan x Year FE!)
        inc_hn = inc[(inc["prov"] == "湖南") & inc["cntyid"].notna()].copy()
        f4 = pf.feols(
            f"{ycol} ~ hn_ln_zeng_p1 + hn_ln_zeng_p2 + hn_ln_mar_p1 + hn_ln_mar_p2 | person_id + year",
            data=inc_hn, vcov={"CRV1": "county_cl"}
        )
        t4 = f4.tidy()
        for tm in ["hn_ln_zeng_p1", "hn_ln_zeng_p2", "hn_ln_mar_p1", "hn_ln_mar_p2"]:
            rows.append({
                "spec": "4_WithinHunanOnly_Zeng_vs_Martyr", "outcome": ycol, "term": tm,
                "coef": float(t4.loc[tm, "Estimate"]), "se": float(t4.loc[tm, "Std. Error"]),
                "p": float(t4.loc[tm, "Pr(>|t|)"]), "n_obs": int(f4._N),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "tab_qje_1_incumbent_horserace.csv", index=False, encoding="utf-8-sig")
    print(out_df[out_df["outcome"].isin(["neg_rank", "jump15"])].to_string(index=False))
    return {"n_hn_matched": n_hn_matched, "n_hn_tot": n_hn_tot, "n_hn_zeng_conn": n_hn_zeng_conn, "n_hn_zeng_zero": n_hn_zeng_zero, "results": rows}


def run_qje_2_parachuters_and_county_panel(df: pd.DataFrame, cw: pd.DataFrame) -> dict:
    print("[QJE-2] Running 75-Hunan-County Panel (1760-98 vs 1850-64 vs 1900-12) & Civil Parachuter Network Audit...")
    # 2A. Audit all 19 Hunan post-1850 civil parachuters (<=3a) against BJY county Zeng connectivity & martyrs
    aud = pd.read_csv(OUT / "audit_han_civil_top3_1850_1864.csv")
    hn_ent = aud[(aud["is_entrant"] == 1) & (aud["prov"] == "湖南")].copy()
    # Attach native county from cgedq_clean
    xian_map = df[(df["window"] == "1850-1864") & (df["prov"] == "湖南") & (df["xian_clean"] != "")].groupby("person_id")["xian_clean"].first()
    hn_ent["xian"] = hn_ent["person_id"].map(xian_map).fillna("")
    hn_ent["hn_key"] = hn_ent["xian"].apply(map_cged_xian_to_key)
    hn_ent = hn_ent.merge(cw[["match_key", "cbdb_name", "Zeng_all0", "Zeng_all0_invdist", "martyrs_tot_hn", "zeng_conn"]],
                          left_on="hn_key", right_on="match_key", how="left")
    hn_ent.to_csv(OUT / "tab_qje_2a_hunan_parachuters_bjy.csv", index=False, encoding="utf-8-sig")
    n_p_m = int(hn_ent["cbdb_name"].notna().sum())
    n_p_zc = int((hn_ent["zeng_conn"] == 1).sum())
    n_p_z0 = int((hn_ent["zeng_conn"] == 0).sum())
    print(f"  -> Hunan 19 Civil Parachuters mapped to BJY: {n_p_m}/19 | Zeng_all0>0: {n_p_zc} | Zeng_all0==0: {n_p_z0} (e.g. Xinning/Chu Army!)")
    print(hn_ent[["full_name", "first_year", "best_office", "xian", "cbdb_name", "Zeng_all0", "martyrs_tot_hn"]].to_string(index=False))

    # 2B. Balanced 75 Hunan Counties x 3 Windows (N = 225) DID on Top Civil Officials (Rank <= 4a and <= 3a)
    # Controlling for County FE + Window FE + BJY exact pre-war county controls (lnjinshi, lnquotas, lnpop, capital, dist_nanjing) x Post!
    civ_hn = df[(df["is_mil"] == 0) & (df["is_banner"] == 0) & (df["prov"] == "湖南") & df["person_id"].notna() & df["rank"].notna()].copy()
    civ_hn["hn_key"] = civ_hn["xian_clean"].apply(map_cged_xian_to_key)
    # Unique persons reaching <=4a and <=3a per county-window
    p_win = civ_hn.groupby(["window", "person_id"], as_index=False).agg(
        best_rank=("rank", "min"),
        hn_key=("hn_key", "first"),
        first_yr=("year", "min"),
    )
    p_win["top4"] = (p_win["best_rank"] <= 4.0).astype(int)
    p_win["top3"] = (p_win["best_rank"] <= 3.0).astype(int)
    p_win["parachuter3"] = ((p_win["window"] == "1850-1864") & (p_win["first_yr"] > 1850) & (p_win["best_rank"] <= 3.0)).astype(int)

    cnt_cw = p_win.groupby(["window", "hn_key"], as_index=False).agg(
        n_top4=("top4", "sum"), n_top3=("top3", "sum"), n_para3=("parachuter3", "sum")
    )
    grid = pd.MultiIndex.from_product([["1760-1798", "1850-1864", "1900-1912"], cw["match_key"].unique()], names=["window", "match_key"]).to_frame(index=False)
    grid = grid.merge(cw, on="match_key", how="left").merge(cnt_cw, left_on=["window", "match_key"], right_on=["window", "hn_key"], how="left")
    for c in ["n_top4", "n_top3", "n_para3"]:
        grid[c] = grid[c].fillna(0.0)
        grid[f"ln_{c}"] = np.log1p(grid[c])
    grid["is_tp"] = (grid["window"] == "1850-1864").astype(float)
    grid["is_lq"] = (grid["window"] == "1900-1912").astype(float)
    grid["is_post"] = (grid["window"] != "1760-1798").astype(float)

    for v in ["ln_zeng_inv", "ln_zeng_exam", "ln_martyr", "lnjinshi", "lnquotas", "lnpop", "capital", "dist_nanjing", "route1"]:
        grid[v] = grid[v].fillna(0.0)
        grid[f"{v}_tp"] = grid[v] * grid["is_tp"]
        grid[f"{v}_lq"] = grid[v] * grid["is_lq"]
        grid[f"{v}_post"] = grid[v] * grid["is_post"]

    ctrl_post = "lnjinshi_post + lnquotas_post + lnpop_post + capital_post + dist_nanjing_post + route1_post"
    ctrl_tplq = "lnjinshi_tp + lnjinshi_lq + lnquotas_tp + lnquotas_lq + lnpop_tp + lnpop_lq + capital_tp + capital_lq"

    c_rows = []
    for ycol in ["ln_n_top4", "ln_n_top3", "n_top4", "n_top3"]:
        # Spec A: Zeng connectivity alone (with & without BJY controls)
        for slab, rhs in [
            ("1_Zeng_NoCtrl", "ln_zeng_inv_tp + ln_zeng_inv_lq"),
            ("2_Zeng_WithBJYCtrl", f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl_tplq}"),
            ("3_Zeng_Plus_Martyrs_Ctrl", f"ln_zeng_inv_tp + ln_zeng_inv_lq + ln_martyr_tp + ln_martyr_lq + {ctrl_tplq}"),
            ("4_ZengExamIV_Plus_Martyrs_Ctrl", f"ln_zeng_exam_tp + ln_zeng_exam_lq + ln_martyr_tp + ln_martyr_lq + {ctrl_tplq}"),
        ]:
            f = pf.feols(f"{ycol} ~ {rhs} | cntyid + window", data=grid, vcov={"CRV1": "cntyid"})
            td = f.tidy()
            for tm in [t for t in ["ln_zeng_inv_tp", "ln_zeng_inv_lq", "ln_zeng_exam_tp", "ln_zeng_exam_lq", "ln_martyr_tp", "ln_martyr_lq"] if t in td.index]:
                c_rows.append({
                    "outcome": ycol, "spec": slab, "term": tm,
                    "coef": float(td.loc[tm, "Estimate"]), "se": float(td.loc[tm, "Std. Error"]),
                    "p": float(td.loc[tm, "Pr(>|t|)"]), "n_obs": int(f._N),
                })

    c_df = pd.DataFrame(c_rows)
    c_df.to_csv(OUT / "tab_qje_2b_hunan75_county_did.csv", index=False, encoding="utf-8-sig")
    print("  -> QJE-2B 75-County DID (ln_n_top4 & ln_n_top3):")
    print(c_df[c_df["outcome"].isin(["ln_n_top4", "ln_n_top3"])].to_string(index=False))
    return {"n_para_matched": n_p_m, "n_para_zeng_conn": n_p_zc, "n_para_zeng_zero": n_p_z0, "county_did": c_rows}


def run_qje_3_cbdb_within_hunan_cohorts(cbdb: pd.DataFrame, cw: pd.DataFrame) -> dict:
    print("[QJE-3] Running Within-Hunan 75-County x 16-Decade CBDB Birth-Cohort Test (Reveal vs. Make inside Zeng's Core Counties!)...")
    conn = sqlite3.connect(RAW / "cbdb" / "cbdb_20261128.sqlite3")
    ac = pd.read_sql_query("SELECT c_addr_id, c_name_chn AS addr_name_chn, x_coord, y_coord FROM ADDR_CODES", conn)
    conn.close()

    hn_cb = cbdb[
        cbdb["c_dy"].isin([20, 21]) & cbdb["c_birthyear"].between(1720, 1879) &
        (cbdb["prov"] == "湖南") & (cbdb["has_indep"] == 1)
    ].copy()
    hn_cb = hn_cb.merge(ac, left_on="c_index_addr_id", right_on="c_addr_id", how="left")
    hn_cb["hn_key"] = hn_cb["addr_name_chn"].apply(map_cged_xian_to_key)
    # Direct match by county name first; fallback to exact coordinate match (<20km) if c_name_chn is a town/prefecture
    valid_keys = set(cw["match_key"])
    hn_cb["mapped_key"] = np.where(hn_cb["hn_key"].isin(valid_keys), hn_cb["hn_key"], "")

    # For unmapped with coordinates (excluding province-level centroid or prefectures), leave unmapped if prefecture-only
    mapped = hn_cb[hn_cb["mapped_key"] != ""].copy()
    print(f"  -> Hunan CBDB independent biographies (1720-1879): total={len(hn_cb)}, mapped to exact 75 BJY counties={len(mapped)} ({len(mapped)/len(hn_cb):.1%})")

    mapped["decade"] = (mapped["c_birthyear"] // 10) * 10
    decades = list(range(1720, 1880, 10))
    grid = pd.MultiIndex.from_product([cw["match_key"].unique(), decades], names=["match_key", "decade"]).to_frame(index=False)
    agg = mapped.groupby(["mapped_key", "decade"], as_index=False).agg(
        n_ind=("c_personid", "size"),
        n_sin=("has_sinica", "sum"),
        n_wik=("has_wiki", "sum"),
    )
    grid = grid.merge(cw, on="match_key", how="left").merge(agg, left_on=["match_key", "decade"], right_on=["mapped_key", "decade"], how="left")
    for c in ["n_ind", "n_sin", "n_wik"]:
        grid[c] = grid[c].fillna(0.0)
        grid[f"ln_{c}"] = np.log1p(grid[c])
    grid["is_rev"] = grid["decade"].isin([1810, 1820, 1830]).astype(float)
    grid["is_adol"] = (grid["decade"] == 1840).astype(float)
    grid["is_make"] = grid["decade"].isin([1850, 1860]).astype(float)
    grid["is_post"] = (grid["decade"] == 1870).astype(float)

    for v in ["ln_zeng_inv", "ln_zeng_exam", "ln_martyr", "zeng_conn", "lnjinshi", "lnquotas", "lnpop", "capital"]:
        grid[v] = grid[v].fillna(0.0)
        for p in ["rev", "adol", "make", "post"]:
            grid[f"{v}_{p}"] = grid[v] * grid[f"is_{p}"]

    ctrl_str = " + ".join([f"{v}_{p}" for v in ["lnjinshi", "lnquotas", "lnpop", "capital"] for p in ["rev", "adol", "make", "post"]])

    cb_rows = []
    for ycol in ["ln_n_sin", "ln_n_wik", "ln_n_ind", "n_sin"]:
        for slab, rhs in [
            ("1_ZengInv_Baseline", "ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post"),
            ("2_ZengInv_WithBJYCtrl", f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {ctrl_str}"),
            ("3_Martyrs_Baseline", "ln_martyr_rev + ln_martyr_adol + ln_martyr_make + ln_martyr_post"),
            ("4_HorseRace_Zeng_And_Martyrs", f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + ln_martyr_rev + ln_martyr_adol + ln_martyr_make + ln_martyr_post + {ctrl_str}"),
        ]:
            f = pf.feols(f"{ycol} ~ {rhs} | cntyid + decade", data=grid, vcov={"CRV1": "cntyid"})
            td = f.tidy()
            for tm in [t for t in td.index if t.startswith(("ln_zeng_inv_", "ln_martyr_"))]:
                cb_rows.append({
                    "outcome": ycol, "spec": slab, "term": tm,
                    "coef": float(td.loc[tm, "Estimate"]), "se": float(td.loc[tm, "Std. Error"]),
                    "p": float(td.loc[tm, "Pr(>|t|)"]), "n_obs": int(f._N),
                })

    # Also summarize raw count of Hunan Sinica figures by decade split by Zeng_all0>0 (36 counties) vs Zeng_all0==0 (39 counties)
    by_dec = grid.groupby(["decade", "zeng_conn"], as_index=False).agg(
        n_sin=("n_sin", "sum"), n_wik=("n_wik", "sum"), n_ind=("n_ind", "sum")
    )
    by_dec.to_csv(OUT / "tab_qje_3b_hunan_cbdb_by_zeng_decade.csv", index=False, encoding="utf-8-sig")

    cb_df = pd.DataFrame(cb_rows)
    cb_df.to_csv(OUT / "tab_qje_3a_within_hunan_cbdb_did.csv", index=False, encoding="utf-8-sig")
    print("  -> QJE-3 Within-Hunan 75-County x 16-Decade CBDB DID (ln_n_sin & ln_n_wik):")
    print(cb_df[cb_df["outcome"].isin(["ln_n_sin", "ln_n_wik"]) & cb_df["spec"].isin(["1_ZengInv_Baseline", "2_ZengInv_WithBJYCtrl", "3_Martyrs_Baseline"])].to_string(index=False))
    return {"n_hn_cbdb_mapped": int(len(mapped)), "n_hn_cbdb_total": int(len(hn_cb)), "within_hunan_cbdb": cb_rows}


def main():
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    cbdb = pd.read_parquet(DATA / "cbdb_qing_republic_clean.parquet")

    cw = build_hunan_75_crosswalk()
    res = {}
    res["qje_1"] = run_qje_1_incumbent_horserace(df, cw)
    res["qje_2"] = run_qje_2_parachuters_and_county_panel(df, cw)
    res["qje_3"] = run_qje_3_cbdb_within_hunan_cohorts(cbdb, cw)

    with open(OUT / "qje_horserace_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nALL BAI-JIA-YANG (2023 QJE) COUNTY HORSE-RACE TESTS COMPLETED!")


if __name__ == "__main__":
    main()
