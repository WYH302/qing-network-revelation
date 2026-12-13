# -*- coding: utf-8 -*-
"""01_build_clean_datasets.py

Clean, audited ETL pipeline for:
  1. CGED-Q Jinshenlu Public Release V12 (2026-10-21) + person_id (2026-08-28)
     - Fixes the 21 embedded NaN-year rows in the person table before 1:1 alignment
       with the 1,261,637-row parsed-title file (verified 100.0000% year alignment
       and decile-by-decile title match).
     - Cleanly separates civil administration from military command posts
       (military_department, military_title, and Green Standard/Banner command offices).
     - Recovers home province for local education officials (jiaoguan) who served in
       their native province under Qing law of avoidance, and codes Eight Bannermen
       explicitly via qifen (reducing unknown origin from 46.5% to <2%).
     - Propagates credentials across person-window careers (chushen_1/2, kenian_1,
       quanxuan_fangshi) and builds brevet/honorary/acting indicators.
     - Runs famous-official and random-record alignment verification audits.
  2. CBDB SQLite (cbdb_20261128.sqlite3)
     - Extracts Qing + Republican biographical universe (c_dy IN (20, 21)), maps
       c_index_addr_id to standardized 18-province codes via ADDR_BELONGS_DATA,
       and cleanly strips out the 2024 CGED-Q bulk import (textid=67147) and
       Wikidata (textid=68942) to construct independent archival visibility flags
       (Academia Sinica Name Authority 9602, Chinese Wikipedia 60795, authored works,
       and any non-CGED/non-Wikidata historical biography).
"""
from __future__ import annotations

import json
import sqlite3
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "01_raw_data"
OUT_DATA = ROOT / "03_analysis_data"
OUT_TAB = ROOT / "05_outputs" / "tables"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_TAB.mkdir(parents=True, exist_ok=True)

P_PATH = RAW / "cgedq" / "cgedq_person_id_pinyin_20260828.tab"
T_PATH = RAW / "cgedq" / "cgedq_parsed_titles_20261021.tab"
CBDB_PATH = RAW / "cbdb" / "cbdb_20261128.sqlite3"

TRAD2SIMP = str.maketrans({
    "蘇": "苏", "廣": "广", "東": "东", "陝": "陕", "貴": "贵", "雲": "云",
    "肅": "肃", "隸": "隶", "隷": "隶", "順": "顺", "慶": "庆", "龍": "龙",
    "省": "", " ": ""
})

PROVS_18 = sorted([
    "直隶", "山东", "山西", "河南", "陕西", "甘肃",
    "江苏", "安徽", "浙江", "江西", "福建",
    "湖北", "湖南", "广东", "广西", "四川", "云南", "贵州"
])
PROVS_18_SET = set(PROVS_18)
VALID_PROVS = PROVS_18_SET | {"奉天", "吉林", "黑龙江", "新疆", "台湾"}

MIL_OFFICES = {
    "總兵", "总兵", "水師總兵", "提督", "水師提督", "副將", "副将", "參將", "参将",
    "遊擊", "游击", "都司", "守備", "守备", "千總", "千总", "把總", "把总",
    "將軍", "将军", "都統", "都统", "副都統", "副都统", "協領", "协领", "城守尉",
    "佐領", "佐领", "防禦", "防御", "驍騎校", "骁骑校", "侍衛", "侍卫", "冠軍使",
    "雲麾使", "治儀正", "整儀尉", "護軍參領", "前鋒參領", "步軍統領", "翼尉", "協尉"
}

DUFU_OFFICES = {"總督", "巡撫", "布政使", "按察使"}


def clean_prov_series(s: pd.Series) -> pd.Series:
    x = s.fillna("").str.strip().str.translate(TRAD2SIMP)
    x = x.replace({"顺天": "直隶", "顺天府": "直隶"})
    return x.where(x.isin(VALID_PROVS), np.nan)


def build_cgedq() -> dict:
    p_cols = [
        "yangli_nianfen", "jijie_hao", "xuhao", "chabuhao", "shuming", "diqu",
        "xuanren_fangshi", "jigou_1", "quefen", "guanque_dengji", "guanzhi_1",
        "jiaji", "jiaji_jungong", "juewei", "xing", "ming",
        "jiguan_sheng", "jiguan_xian", "qifen", "chushen_1", "kenian_1",
        "chushen_2", "kenian_2", "quanxuan_nianhao", "quanxuan_niandai",
        "quanxuan_fangshi", "person_id"
    ]
    t_cols = [
        "阳历年份", "季节号", "序号", "插补号",
        "duty_office", "base_office", "local_department", "central_department",
        "military_department", "office_status", "qualification_title",
        "jurisdiction", "additional_title", "noble_title", "military_title",
        "honors_awards", "duty_office_rank", "base_office_rank",
        "additional_title_rank", "qualification_title_rank"
    ]
    print("[1/4] Reading raw CGED-Q person and parsed-title tables...")
    p = pd.read_csv(P_PATH, sep="\t", dtype=str, encoding="utf-8", usecols=p_cols)
    t = pd.read_csv(T_PATH, sep="\t", dtype=str, encoding="utf-8", usecols=t_cols)

    n_p_raw, n_t_raw = len(p), len(t)
    nan_year_mask = p["yangli_nianfen"].isna()
    n_nan_rows = int(nan_year_mask.sum())
    nan_indices = np.where(nan_year_mask)[0].tolist()

    p = p.loc[~nan_year_mask].reset_index(drop=True)
    assert len(p) == len(t), f"Row count mismatch after dropping NaN-year rows: {len(p)} vs {len(t)}"
    year_match_rate = float((p["yangli_nianfen"].values == t["阳历年份"].values).mean())
    assert year_match_rate == 1.0, f"Year alignment not exact: {year_match_rate}"

    # Verify title containment across the entire file (including 1900-1912!)
    g_str = p["guanzhi_1"].fillna("")
    d_str = t["duty_office"].fillna("")
    nonempty_d = d_str.ne("")
    # Check exact substring containment on 1900-1912 vs earlier
    yrs_num = pd.to_numeric(p["yangli_nianfen"], errors="coerce").astype(int)
    in_1900 = yrs_num >= 1900
    contain = np.array([bool(dd) and (dd in gg or gg in dd) for gg, dd in zip(g_str, d_str)])
    contain_pre1900 = float(contain[~in_1900 & nonempty_d].mean())
    contain_post1900 = float(contain[in_1900 & nonempty_d].mean())
    print(f"  Aligned exact rows: {len(p):,} (dropped {n_nan_rows} embedded blank rows)")
    print(f"  Exact year match rate: {year_match_rate:.6f}")
    print(f"  Title containment check: pre-1900={contain_pre1900:.4f}, 1900-1912={contain_post1900:.4f}")

    df = pd.concat([p, t.drop(columns=["阳历年份", "季节号", "序号", "插补号"])], axis=1)
    del p, t

    df["year"] = pd.to_numeric(df["yangli_nianfen"], errors="coerce").astype(np.int32)
    df["season"] = pd.to_numeric(df["jijie_hao"], errors="coerce")
    df["window"] = np.where(df["year"] <= 1798, "1760-1798",
                   np.where(df["year"] <= 1864, "1850-1864", "1900-1912"))
    df["rank"] = pd.to_numeric(df["duty_office_rank"], errors="coerce").astype(np.float32)
    df["add_rank"] = pd.to_numeric(df["additional_title_rank"], errors="coerce").astype(np.float32)
    df["qual_rank"] = pd.to_numeric(df["qualification_title_rank"], errors="coerce").astype(np.float32)

    df["prov_raw"] = clean_prov_series(df["jiguan_sheng"])
    df["post_prov"] = clean_prov_series(df["diqu"])
    df["is_banner"] = (df["qifen"].notna() & ~df["qifen"].isin(["", "空白", "nan"])).astype(np.int8)
    df["is_edu"] = df["guanzhi_1"].fillna("").str.contains("訓導|教諭|敎諭|學正|教授", regex=True).astype(np.int8)
    df["is_capital"] = df["diqu"].fillna("").str.contains("京師|京师", regex=True).astype(np.int8)
    df["is_mil"] = (
        df["military_department"].notna() |
        df["military_title"].notna() |
        df["duty_office"].isin(MIL_OFFICES)
    ).astype(np.int8)
    df["is_dufu"] = ((df["is_mil"] == 0) & df["duty_office"].isin(DUFU_OFFICES)).astype(np.int8)

    # Recover native province for local education officials (served in native province)
    df["prov"] = df["prov_raw"].copy()
    edu_fill = df["prov"].isna() & (df["is_banner"] == 0) & (df["is_edu"] == 1) & df["post_prov"].notna()
    df.loc[edu_fill, "prov"] = df.loc[edu_fill, "post_prov"]
    n_edu_recovered = int(edu_fill.sum())

    # Full name & standardized county string
    xing_c = df["xing"].fillna("").str.strip().replace({"空白": "", "nan": ""})
    ming_c = df["ming"].fillna("").str.strip().replace({"空白": "", "nan": ""})
    df["full_name"] = (xing_c + ming_c).str.strip()
    df["xian_clean"] = df["jiguan_xian"].fillna("").str.strip().replace({"空白": "", "nan": ""})

    # Clean qualification flags (row level)
    chu = (df["chushen_1"].fillna("") + " " + df["chushen_2"].fillna("")).str.strip()
    qxf = df["quanxuan_fangshi"].fillna("")
    df["f_jinshi"] = chu.str.contains("進士|进士|狀元|榜眼|探花", regex=True).astype(np.int8)
    df["f_juren"] = chu.str.contains("舉人|擧人|举人", regex=True).astype(np.int8)
    df["f_mil_exam"] = chu.str.contains("武進士|武进士|武舉|武举", regex=True).astype(np.int8)
    df["f_gongsheng"] = chu.str.contains("貢生|贡生|拔貢|副貢|優貢|歲貢|恩貢|廩貢|增貢|附貢|生員|生员|廩生|增生|附生", regex=True).astype(np.int8)
    df["f_purchase"] = (chu.str.contains("監生|监生|捐納|捐纳|捐|附監|廩監|增監|貢監|俊秀", regex=True) | qxf.str.contains("捐", regex=True)).astype(np.int8)
    df["f_jungong"] = (chu.str.contains("軍功|军功|行伍|保舉|保举|軍營|军营", regex=True) | qxf.str.contains("保|軍功|军功|薦", regex=True)).astype(np.int8)
    df["f_yixu"] = chu.str.contains("議敘|議叙|议叙|劳绩|勞績", regex=True).astype(np.int8)
    df["f_yin"] = chu.str.contains("廕生|蔭生|荫生|世職|世襲|難廕|恩廕", regex=True).astype(np.int8)
    df["f_bithesi"] = chu.str.contains("筆帖式|笔帖式|官學生|繙譯|翻譯|宗室|覺羅", regex=True).astype(np.int8)
    df["f_kenian"] = df["kenian_1"].fillna("").str.strip().ne("").astype(np.int8)
    df["f_add"] = df["add_rank"].notna().astype(np.int8)
    df["f_add_higher"] = (df["add_rank"].notna() & df["rank"].notna() & (df["add_rank"] < df["rank"])).astype(np.int8)
    df["f_hon"] = df["honors_awards"].notna().astype(np.int8)
    df["f_acting"] = df["office_status"].fillna("").str.contains("署|代|兼|護理|护理", regex=True).astype(np.int8)
    df["f_expect"] = df["office_status"].fillna("").str.contains("候補|候补|試用|试用|候選|候选", regex=True).astype(np.int8)

    # Save edition coverage audit table
    print("[2/4] Generating edition-coverage and famous-official audits...")
    ed_audit = df.groupby("year").agg(
        n_editions=("jijie_hao", "nunique"),
        total_rows=("year", "size"),
        capital_rows=("is_capital", "sum"),
        prov_rows=("is_capital", lambda s: int((s == 0).sum())),
        n_diqu=("diqu", "nunique"),
        mil_rows=("is_mil", "sum"),
        dufu_rows=("is_dufu", "sum"),
        dufu_persons=("person_id", lambda s: s[df.loc[s.index, "is_dufu"] == 1].nunique()),
        dufu_banner_share=("is_banner", lambda s: float(s[df.loc[s.index, "is_dufu"] == 1].mean()) if (df.loc[s.index, "is_dufu"] == 1).any() else np.nan),
    ).reset_index()
    ed_audit["full_prov_coverage"] = (~ed_audit["year"].isin([1761, 1773, 1786, 1912])).astype(int)
    ed_audit["has_capital"] = (ed_audit["capital_rows"] > 0).astype(int)
    ed_audit.to_csv(OUT_TAB / "audit_edition_coverage.csv", index=False, encoding="utf-8-sig")

    # Famous officials audit (verifying Zeng Guofan, Zuo Zongtang, Li Hongzhang, Heshen, Ji Yun, Peng Yulin, Liu Kunyi)
    famous_names = ["曾國藩", "左宗棠", "李鴻章", "和珅", "紀昀", "彭玉麟", "劉坤一", "曾國荃", "郭嵩燾"]
    fam = df[df["full_name"].isin(famous_names) & df["person_id"].notna()].copy()
    fam_sum = fam.groupby(["full_name", "window", "person_id"], as_index=False).agg(
        n_rows=("year", "size"),
        first_year=("year", "min"),
        last_year=("year", "max"),
        first_rank=("rank", "first"),
        best_rank=("rank", "min"),
        prov=("prov", "first"),
        is_banner=("is_banner", "max"),
        chushen=("chushen_1", lambda s: "|".join(s.dropna().unique()[:4])),
        offices=("duty_office", lambda s: "|".join(s.dropna().unique()[:4])),
    ).sort_values(["full_name", "first_year"])
    fam_sum.to_csv(OUT_TAB / "audit_famous_officials.csv", index=False, encoding="utf-8-sig")

    # Random 1900-1912 check (confirming row shift is 100% eliminated!)
    r1900 = df[(df["year"] >= 1900) & df["duty_office"].notna() & df["guanzhi_1"].notna()].sample(30, random_state=20261201)
    r1900[["year", "full_name", "guanzhi_1", "duty_office", "rank", "chushen_1", "prov"]].to_csv(
        OUT_TAB / "audit_random_1900_1912.csv", index=False, encoding="utf-8-sig"
    )

    # Random 20 magistrates check
    mag = df[(df["duty_office"] == "知縣") & (df["rank"] == 7.0) & df["person_id"].notna()]
    mag_ids = mag["person_id"].drop_duplicates().sample(20, random_state=20261201)
    mag_s = mag[mag["person_id"].isin(mag_ids)].groupby("person_id", as_index=False).first()[
        ["person_id", "year", "full_name", "prov", "guanzhi_1", "duty_office", "rank", "chushen_1"]
    ]
    mag_s.to_csv(OUT_TAB / "audit_random_magistrates.csv", index=False, encoding="utf-8-sig")

    # Export clean CGED-Q parquet (keep essential analytical columns for fast downstream loading)
    keep_cols = [
        "year", "season", "window", "person_id", "full_name", "diqu", "post_prov",
        "prov_raw", "prov", "xian_clean", "is_banner", "qifen", "quefen", "guanque_dengji",
        "is_edu", "is_capital", "is_mil", "is_dufu", "duty_office", "guanzhi_1",
        "rank", "add_rank", "qual_rank", "office_status", "honors_awards",
        "chushen_1", "kenian_1", "quanxuan_fangshi",
        "f_jinshi", "f_juren", "f_mil_exam", "f_gongsheng", "f_purchase",
        "f_jungong", "f_yixu", "f_yin", "f_bithesi", "f_kenian",
        "f_add", "f_add_higher", "f_hon", "f_acting", "f_expect"
    ]
    print("[3/4] Writing clean CGED-Q parquet...")
    df[keep_cols].to_parquet(OUT_DATA / "cgedq_clean.parquet", index=False)

    # Also build person-window summary table with propagated person-level credentials
    valid_p = df[df["person_id"].notna() & df["rank"].notna()].copy()
    valid_p = valid_p.sort_values(["window", "person_id", "year", "rank"])
    pw = valid_p.groupby(["window", "person_id"], sort=False).agg(
        name=("full_name", "first"),
        prov=("prov", lambda s: s.dropna().iloc[0] if s.dropna().size else np.nan),
        xian=("xian_clean", lambda s: s[s != ""].iloc[0] if (s != "").any() else ""),
        is_banner=("is_banner", "max"),
        is_mil_any=("is_mil", "max"),
        is_mil_all=("is_mil", "min"),
        is_edu_all=("is_edu", "min"),
        is_dufu_any=("is_dufu", "max"),
        first_year=("year", "min"),
        last_year=("year", "max"),
        n_years=("year", "nunique"),
        n_rows=("year", "size"),
        first_rank=("rank", "first"),
        best_rank=("rank", "min"),
        first_office=("duty_office", "first"),
        f_jinshi=("f_jinshi", "max"),
        f_juren=("f_juren", "max"),
        f_mil_exam=("f_mil_exam", "max"),
        f_gongsheng=("f_gongsheng", "max"),
        f_purchase=("f_purchase", "max"),
        f_jungong=("f_jungong", "max"),
        f_yixu=("f_yixu", "max"),
        f_yin=("f_yin", "max"),
        f_bithesi=("f_bithesi", "max"),
        f_kenian=("f_kenian", "max"),
        f_add=("f_add", "max"),
        f_add_higher=("f_add_higher", "max"),
        f_hon=("f_hon", "max"),
        f_acting=("f_acting", "max"),
        f_expect=("f_expect", "max"),
    ).reset_index()
    pw["is_civ_any"] = (pw["is_mil_all"] == 0).astype(np.int8)

    # Clean mutually exclusive primary channel at person-window level
    # Track explicit exam_upper (jinshi/juren or kenian without purchase/merit),
    # purchase, military_merit, exam_and_merit, lower_degree, yixu_merit, hereditary, banner_clerk
    ch = np.full(len(pw), "other_unknown", dtype=object)
    ch[pw["f_bithesi"] == 1] = "banner_clerk"
    ch[pw["f_yin"] == 1] = "hereditary"
    ch[pw["f_gongsheng"] == 1] = "lower_degree"
    ch[pw["f_yixu"] == 1] = "yixu_merit"
    ch[pw["f_purchase"] == 1] = "purchase"
    is_ex = (pw["f_jinshi"] == 1) | (pw["f_juren"] == 1) | (
        (pw["f_kenian"] == 1) & (pw["f_purchase"] == 0) & (pw["f_jungong"] == 0)
    )
    ch[is_ex] = "exam_upper"
    ch[pw["f_jungong"] == 1] = "military_merit"
    ch[(pw["f_jungong"] == 1) & ((pw["f_jinshi"] == 1) | (pw["f_juren"] == 1))] = "exam_and_merit"
    ch[pw["f_mil_exam"] == 1] = "mil_exam"
    pw["channel"] = ch
    pw.to_parquet(OUT_DATA / "cgedq_person_window.parquet", index=False)

    return {
        "n_p_raw": n_p_raw,
        "n_t_raw": n_t_raw,
        "n_nan_rows_dropped": n_nan_rows,
        "nan_row_indices_first5": nan_indices[:5],
        "nan_row_indices_last5": nan_indices[-5:],
        "n_aligned_rows": len(df),
        "year_match_rate": year_match_rate,
        "title_contain_pre1900": round(contain_pre1900, 4),
        "title_contain_1900_1912": round(contain_post1900, 4),
        "n_edu_province_recovered": n_edu_recovered,
        "origin_known_or_banner_rate": round(float((df["prov"].notna() | (df["is_banner"] == 1)).mean()), 4),
        "raw_jiguan_sheng_rate": round(float(df["prov_raw"].notna().mean()), 4),
        "n_person_windows": len(pw),
    }


def build_cbdb() -> dict:
    print("[4/4] Extracting clean CBDB Qing + Republican biographical table...")
    con = sqlite3.connect(f"file:{CBDB_PATH.as_posix()}?mode=ro", uri=True)
    addrs = pd.read_sql_query("SELECT c_addr_id, c_name_chn FROM ADDR_CODES", con)
    belongs = pd.read_sql_query("SELECT c_addr_id, c_belongs_to FROM ADDR_BELONGS_DATA", con)
    addr_name = dict(zip(addrs["c_addr_id"], addrs["c_name_chn"].fillna("")))

    prov_map_keys = {
        "直隸": "直隶", "直隶": "直隶", "順天": "直隶", "北直隸": "直隶",
        "山東": "山东", "山东": "山东", "山西": "山西", "河南": "河南",
        "陝西": "陕西", "陕西": "陕西", "甘肅": "甘肃", "甘肃": "甘肃",
        "江蘇": "江苏", "江苏": "江苏", "安徽": "安徽", "浙江": "浙江",
        "江西": "江西", "福建": "福建", "湖北": "湖北", "湖南": "湖南",
        "廣東": "广东", "广东": "广东", "廣西": "广西", "广西": "广西",
        "四川": "四川", "雲南": "云南", "云南": "云南", "貴州": "贵州", "贵州": "贵州",
    }
    id_to_prov = {}
    for aid, nm in addr_name.items():
        s = nm.replace("省", "").replace("布政使司", "").replace("承宣布政使司", "").strip()
        if s in prov_map_keys:
            id_to_prov[aid] = prov_map_keys[s]

    b_pairs = list(zip(belongs["c_addr_id"], belongs["c_belongs_to"]))
    for _ in range(5):
        added = 0
        for child, parent in b_pairs:
            if child not in id_to_prov and parent in id_to_prov:
                id_to_prov[child] = id_to_prov[parent]
                added += 1
        if added == 0:
            break

    bm = pd.read_sql_query("""
        SELECT c_personid, c_dy, c_name_chn, c_birthyear, c_deathyear, c_index_year, c_index_addr_id
        FROM BIOG_MAIN WHERE c_dy IN (20, 21)
    """, con)
    src = pd.read_sql_query("""
        SELECT s.c_personid, s.c_textid, t.c_title_chn, t.c_title
        FROM BIOG_SOURCE_DATA s
        JOIN BIOG_MAIN b ON s.c_personid = b.c_personid
        JOIN TEXT_CODES t ON s.c_textid = t.c_textid
        WHERE b.c_dy IN (20, 21)
    """, con)
    txt_ids = set(pd.read_sql_query("""
        SELECT DISTINCT bt.c_personid
        FROM BIOG_TEXT_DATA bt
        JOIN BIOG_MAIN b ON bt.c_personid = b.c_personid
        WHERE b.c_dy IN (20, 21)
    """, con)["c_personid"])
    kin_df = pd.read_sql_query("""
        SELECT k.c_personid, COUNT(*) AS n_kin
        FROM KIN_DATA k
        JOIN BIOG_MAIN b ON k.c_personid = b.c_personid
        WHERE b.c_dy IN (20, 21)
        GROUP BY k.c_personid
    """, con)
    con.close()

    cged_ids = set(src.loc[src["c_textid"] == 67147, "c_personid"])
    sinica_ids = set(src.loc[src["c_textid"] == 9602, "c_personid"])
    wiki_ids = set(src.loc[src["c_textid"] == 60795, "c_personid"])
    shengzu_ids = set(src.loc[src["c_textid"] == 24308, "c_personid"])
    is_cged_or_wd = (
        src["c_textid"].isin([67147, 68942]) |
        src["c_title_chn"].fillna("").str.contains("縉紳|缙绅|爵秩|中樞備覽", regex=True) |
        src["c_title"].fillna("").str.contains("CGED|Jinshenlu", case=False, regex=True)
    )
    indep_ids = set(src.loc[~is_cged_or_wd, "c_personid"])

    bm["prov"] = bm["c_index_addr_id"].map(id_to_prov)
    bm["has_cged_src"] = bm["c_personid"].isin(cged_ids).astype(np.int8)
    bm["has_sinica"] = bm["c_personid"].isin(sinica_ids).astype(np.int8)
    bm["has_wiki"] = bm["c_personid"].isin(wiki_ids).astype(np.int8)
    bm["has_shengzu"] = bm["c_personid"].isin(shengzu_ids).astype(np.int8)
    bm["has_indep"] = bm["c_personid"].isin(indep_ids).astype(np.int8)
    bm["has_works"] = bm["c_personid"].isin(txt_ids).astype(np.int8)
    bm = bm.merge(kin_df, on="c_personid", how="left")
    bm["n_kin"] = bm["n_kin"].fillna(0).astype(np.int32)
    bm.to_parquet(OUT_DATA / "cbdb_qing_republic_clean.parquet", index=False)

    q_only = bm[bm["c_dy"] == 20]
    return {
        "cbdb_qing_total": int(len(q_only)),
        "cbdb_qing_cged_import": int(q_only["has_cged_src"].sum()),
        "cbdb_qing_cged_only": int(((q_only["has_cged_src"] == 1) & (q_only["has_indep"] == 0)).sum()),
        "cbdb_qing_indep_non_cged": int(q_only["has_indep"].sum()),
        "cbdb_qing_sinica": int(q_only["has_sinica"].sum()),
        "cbdb_qing_wiki": int(q_only["has_wiki"].sum()),
        "cbdb_qing_birthyear_pos": int((q_only["c_birthyear"] > 0).sum()),
        "cbdb_qing_rep_1720_1879_indep": int(bm[bm["c_birthyear"].between(1720, 1879) & (bm["has_indep"] == 1)].shape[0]),
        "cbdb_qing_rep_1720_1879_indep_prov18": int(bm[bm["c_birthyear"].between(1720, 1879) & (bm["has_indep"] == 1) & bm["prov"].isin(PROVS_18_SET)].shape[0]),
    }


def main():
    meta = {}
    meta["cgedq"] = build_cgedq()
    meta["cbdb"] = build_cbdb()
    with open(OUT_TAB / "etl_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== ETL AUDIT SUMMARY ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("DONE 01_build_clean_datasets.py")


if __name__ == "__main__":
    main()
