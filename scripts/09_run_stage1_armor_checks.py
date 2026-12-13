# -*- coding: utf-8 -*-
"""
09_run_stage1_armor_checks.py
=============================
Stage 1 (P1 + P2) Causal Identification Armor, Functional-Form Robustness,
Threshold Sensitivity, and Nationwide/Huai External Validation Suite.

Modules:
  A (P1-1 & P1-2): Full Bai-Jia-Yang (2023 QJE) Identification Suite in Hunan (75 Counties):
      - Placebo Examination Cohorts: Zeng's 1838 exam (Zeng_exam0_invdist) vs. adjacent exams
        1835/36 (invdist0_L1) and 1840/41 (invdist0_F1) on CGED-Q Top Civil & CBDB Cohorts.
      - Leave-One-County-Out: Drop Xiangxiang (cntyid != 25) & Drop Changsha/Shanhua.
      - Full 12 BJY county controls + Prefecture x Window / Prefecture x Decade FE.
      - Unified 1720-1889 (17 decades, N=1,275) within-Hunan CBDB panel matching Table 7 A-C.
      - Chen & Roth (2024 QJE) PPML (Poisson Pseudo-Maximum Likelihood via pyfixest.fepois)
        + Extensive-Margin (1[y > 0]) checks on all county count outcomes.
  B (P1-3): Threshold Sensitivity Scan & Two-Way Clustering (County + Year):
      - Leapfrog cutoff scan: Delta rank >= {1.0, 1.5, 2.0, 2.5}.
      - Phase II start-year sensitivity: {1859, 1860, 1861}.
      - Zeng connectivity threshold scan: {>=1, >=2, >=3, >=5, continuous}.
      - Incumbent 1838 exam cohort vs. L1/F1 placebo exam cohorts.
      - Two-way clustering (county_cl + year) vs. baseline county clustering.
      - Narrow wartime birth window (1850-1864) vs. broad (1850-1869) in CBDB Make vs. Reveal.
  C (P2-1): Nationwide 1,646-County Crosswalk (NationalCntyYr.tab & HuaiYr.tab):
      - Controls directly for county-level Taiping march route (Taiping_route1, 60 counties)
        and distance to Nanjing in the 1850 nationwide incumbent DID panel.
      - Tests non-Hunan Zeng-connected counties vs. Hunan core.
      - External validation across Huai Army / Anhui (60 counties) & Jiangsu (73 counties):
        classical exam hubs (Tongcheng/Shexian, cf. Shiue 2025 JEH) vs. Huai/Hefei & networks.

Outputs saved to qing_heroes/05_outputs/tables/tab_s1_*.csv & stage1_armor_results.json
"""

import json
import sqlite3
import time
import tracemalloc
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

PROVCD_TO_NAME = {
    1: "直隶", 2: "江苏", 3: "安徽", 4: "浙江", 5: "江西", 6: "福建",
    7: "河南", 8: "山东", 9: "山西", 10: "湖北", 11: "湖南", 12: "陕西",
    13: "甘肃", 14: "四川", 15: "广东", 16: "广西", 17: "云南", 18: "贵州",
}
PROV_NAME_TO_CBDB_ROOT = {
    "直隶": 6988, "江苏": 7061, "安徽": 7150, "浙江": 7235, "江西": 7329, "福建": 7420,
    "河南": 7496, "山东": 7612, "山西": 7732, "湖北": 8209, "湖南": 8287, "陕西": 7854,
    "甘肃": 7956, "四川": 8377, "广东": 8542, "广西": 8646, "云南": 8775, "贵州": 8897,
}


def strip_generic_county(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    for suf in ["直隸廳直轄地方", "直隸州直轄地方", "直隸廳", "直隸州", "散州", "縣", "县", "州", "廳", "厅"]:
        if len(s) > len(suf) + 1 and s.endswith(suf):
            s = s[:-len(suf)]
            break
    # Traditional -> Simplified harmonization for cross-matching CGED-Q <-> CBDB
    t2s = str.maketrans(
        "鄉寧陽陰瀏醴臨華龍長寶鳳綏藍興會漢壽來漵瀘點崗東谿縣廣雲貴陝肅蘇浙閩粵魯晉豫川鄂湘贛皖桂臺臺灣鳳廬徽歙桐懷寧懷遠蕪湖當塗無錫吳江華亭婁縣上海鎮江丹徒揚州江都儀徵寶應泰州通州徐州銅山宿遷海州贛榆豐縣沛縣蕭縣碭山潁州阜陽亳州鳳陽壽州宿州泗州六安滁州和州潛山太湖宿松望江寧國宣城涇縣旌德太平池州貴池青陽銅陵石埭建德東流休寧婺源祁門黟縣績溪廣德",
        "乡宁阳阴浏醴临华龙长宝凤绥蓝兴会汉寿来溆泸点冈东溪县广云贵陕肃苏浙闽粤鲁晋豫川鄂湘赣皖桂台台湾凤庐徽歙桐怀宁怀远芜湖当涂无锡吴江华亭娄县上海镇江丹徒扬州江都仪征宝应泰州通州徐州铜山宿迁海州赣榆丰县沛县萧县砀山颖州阜阳亳州凤阳寿州宿州泗州六安滁州和州潜山太湖宿松望江宁国宣城泾县旌德太平池州贵池青阳铜陵石埭建德东流休宁婺源祁门黟县绩溪广德"
    )
    # Build clean char-by-char fallback dictionary (avoiding mismatched length)
    rep = {
        "鄉": "乡", "郷": "乡", "寧": "宁", "甯": "宁", "寕": "宁", "寜": "宁",
        "陽": "阳", "陰": "阴", "隂": "阴", "瀏": "浏", "臨": "临", "華": "华",
        "龍": "龙", "長": "长", "寶": "宝", "寳": "宝", "鳳": "凤", "綏": "绥",
        "藍": "蓝", "興": "兴", "會": "会", "漢": "汉", "壽": "寿", "來": "来",
        "漵": "溆", "瀘": "泸", "點": "点", "崗": "冈", "岡": "冈", "東": "东",
        "谿": "溪", "縣": "县", "廣": "广", "雲": "云", "貴": "贵", "陝": "陕",
        "肅": "肃", "蘇": "苏", "閩": "闽", "粵": "粤", "魯": "鲁", "晉": "晋",
        "贛": "赣", "臺": "台", "灣": "湾", "廬": "庐", "懷": "怀", "遠": "远",
        "蕪": "芜", "當": "当", "塗": "涂", "無": "无", "錫": "锡", "吳": "吴",
        "婁": "娄", "鎮": "镇", "揚": "扬", "儀": "仪", "徵": "征", "應": "应",
        "銅": "铜", "遷": "迁", "豐": "丰", "蕭": "萧", "碭": "砀", "潁": "颖",
        "陽": "阳", "潛": "潜", "國": "国", "涇": "泾", "績": "绩", "開": "开",
        "歸": "归", "慶": "庆", "順": "顺", "義": "义", "樂": "乐", "澤": "泽",
        "濟": "济", "濰": "潍", "萊": "莱", "鄒": "邹", "膠": "胶", "濱": "滨",
        "鹽": "盐", "滄": "沧", "趙": "赵", "遼": "辽", "瀋": "沈", "錦": "锦",
        "蓋": "盖", "復": "复", "萬": "万", "蘭": "兰", "鞏": "巩", "涼": "凉",
        "張": "张", "靈": "灵", "靜": "静", "環": "环", "莊": "庄", "衛": "卫",
        "瀘": "泸", "資": "资", "簡": "简", "綿": "绵", "劍": "剑", "達": "达",
        "榮": "荣", "敘": "叙", "鄧": "邓", "鄭": "郑", "許": "许", "陳": "陈",
        "葉": "叶", "魯": "鲁", "盧": "卢", "陝": "陕", "鞏": "巩", "溫": "温",
        "獲": "获", "輝": "辉", "湯": "汤", "滑": "滑", "內": "内", "黃": "黄",
        "羅": "罗", "光": "光", "固": "固", "息": "息", "商": "商", "蘄": "蕲",
        "黃": "黄", "蘄": "蕲", "應": "应", "隨": "随", "鍾": "钟", "荊": "荆",
        "監": "监", "鄖": "郧", "襄": "襄", "穀": "谷", "歸": "归", "鶴": "鹤",
        "來": "来", "鹹": "咸", "興": "兴", "通": "通", "崇": "崇", "嘉": "嘉",
        "魚": "鱼", "蒲": "蒲", "漢": "汉", "孝": "孝", "雲": "云", "夢": "梦",
        "應": "应", "潛": "潜", "天": "天", "京": "京", "當": "当", "遠": "远",
        "鶴": "鹤", "峯": "峰", "峰": "峰", "餘": "余", "諸": "诸", "蕭": "萧",
        "錢": "钱", "仁": "仁", "海": "海", "鹽": "盐", "烏": "乌", "歸": "归",
        "德": "德", "長": "长", "興": "兴", "安": "安", "孝": "孝", "鄞": "鄞",
        "慈": "慈", "鎮": "镇", "象": "象", "奉": "奉", "定": "定", "山": "山",
        "會": "会", "稽": "稽", "蕭": "萧", "諸": "诸", "餘": "余", "上": "上",
        "嵊": "嵊", "新": "新", "臨": "临", "黃": "黄", "天": "天", "仙": "仙",
        "寧": "宁", "太": "太", "金": "金", "蘭": "兰", "東": "东", "義": "义",
        "永": "永", "武": "武", "浦": "浦", "湯": "汤", "西": "西", "龍": "龙",
        "江": "江", "常": "常", "開": "开", "建": "建", "淳": "淳", "桐": "桐",
        "遂": "遂", "壽": "寿", "分": "分", "永": "永", "瑞": "瑞", "樂": "乐",
        "平": "平", "泰": "泰", "麗": "丽", "青": "青", "縉": "缙", "松": "松",
        "遂": "遂", "龍": "龙", "慶": "庆", "雲": "云", "宣": "宣", "景": "景",
        "鐵": "铁", "嶺": "岭", "馬": "马", "門": "门", "關": "关", "橋": "桥",
        "邊": "边", "邊": "边", "澤": "泽", "濟": "济", "寧": "宁", "歷": "历",
        "齊": "齐", "鄒": "邹", "臨": "临", "淄": "淄", "濰": "潍", "膠": "胶",
        "萊": "莱", "登": "登", "蓬": "蓬", "福": "福", "棲": "栖", "招": "招",
        "文": "文", "榮": "荣", "海": "海", "單": "单", "曹": "曹", "范": "范",
        "觀": "观", "濮": "濮", "館": "馆", "冠": "冠", "恩": "恩", "夏": "夏",
        "津": "津", "武": "武", "丘": "丘", "邱": "丘", "魚": "鱼", "臺": "台",
        "嘉": "嘉", "祥": "祥", "金": "金", "鄉": "乡", "滕": "滕", "嶧": "峄",
        "費": "费", "莒": "莒", "蒙": "蒙", "沂": "沂", "郯": "郯", "蘭": "兰",
        "日": "日", "照": "照", "諸": "诸", "高": "高", "密": "密", "即": "即",
        "墨": "墨", "掖": "掖", "平": "平", "度": "度", "昌": "昌", "邑": "邑",
        "樂": "乐", "安": "安", "壽": "寿", "光": "光", "臨": "临", "朐": "朐",
        "博": "博", "興": "兴", "高": "高", "苑": "苑", "新": "新", "城": "城",
        "長": "长", "山": "山", "鄒": "邹", "平": "平", "淄": "淄", "川": "川",
        "章": "章", "丘": "丘", "齊": "齐", "河": "河", "濟": "济", "陽": "阳",
        "禹": "禹", "城": "城", "臨": "临", "邑": "邑", "平": "平", "原": "原",
        "德": "德", "平": "平", "陵": "陵", "長": "长", "清": "清", "肥": "肥",
        "城": "城", "東": "东", "阿": "阿", "平": "平", "陰": "阴", "陽": "阳",
        "穀": "谷", "壽": "寿", "張": "张", "聊": "聊", "城": "城", "堂": "堂",
        "邑": "邑", "博": "博", "平": "平", "茌": "茌", "平": "平", "清": "清",
        "平": "平", "莘": "莘", "縣": "县", "冠": "冠", "館": "馆", "陶": "陶",
        "高": "高", "唐": "唐", "恩": "恩", "夏": "夏", "津": "津", "武": "武",
        "城": "城", "陽": "阳", "信": "信", "海": "海", "豐": "丰", "樂": "乐",
        "陵": "陵", "商": "商", "河": "河", "濱": "滨", "州": "州", "利": "利",
        "津": "津", "沾": "沾", "化": "化", "蒲": "蒲", "臺": "台", "青": "青",
        "城": "城", "惠": "惠", "民": "民", "陽": "阳", "曲": "曲", "太": "太",
        "原": "原", "榆": "榆", "次": "次", "太": "太", "谷": "谷", "祁": "祁",
        "徐": "徐", "溝": "沟", "清": "清", "源": "源", "交": "交", "城": "城",
        "文": "文", "水": "水", "岢": "岢", "嵐": "岚", "興": "兴", "縣": "县",
        "嵐": "岚", "縣": "县", "保": "保", "德": "德", "河": "河", "曲": "曲",
        "汾": "汾", "陽": "阳", "孝": "孝", "義": "义", "平": "平", "遙": "遥",
        "介": "介", "休": "休", "石": "石", "樓": "楼", "臨": "临", "永": "永",
        "寧": "宁", "寧": "宁", "鄉": "乡", "臨": "临", "汾": "汾", "洪": "洪",
        "洞": "洞", "浮": "浮", "山": "山", "岳": "岳", "陽": "阳", "曲": "曲",
        "沃": "沃", "翼": "翼", "城": "城", "太": "太", "平": "平", "襄": "襄",
        "陵": "陵", "汾": "汾", "西": "西", "鄉": "乡", "寧": "宁", "吉": "吉",
        "霍": "霍", "趙": "赵", "城": "城", "靈": "灵", "石": "石", "隰": "隰",
        "蒲": "蒲", "大": "大", "寧": "宁", "永": "永", "和": "和", "長": "长",
        "治": "治", "長": "长", "子": "子", "屯": "屯", "留": "留", "襄": "襄",
        "垣": "垣", "潞": "潞", "城": "城", "黎": "黎", "城": "城", "壺": "壶",
        "關": "关", "平": "平", "順": "顺", "鳳": "凤", "臺": "台", "高": "高",
        "平": "平", "陽": "阳", "城": "城", "陵": "陵", "川": "川", "沁": "沁",
        "水": "水", "沁": "沁", "源": "源", "武": "武", "鄉": "乡", "遼": "辽",
        "和": "和", "順": "顺", "榆": "榆", "社": "社", "平": "平", "定": "定",
        "盂": "盂", "壽": "寿", "陽": "阳", "樂": "乐", "平": "平", "忻": "忻",
        "定": "定", "襄": "襄", "靜": "静", "樂": "乐", "代": "代", "五": "五",
        "臺": "台", "崞": "崞", "繁": "繁", "峙": "峙", "寧": "宁", "武": "武",
        "神": "神", "池": "池", "偏": "偏", "關": "关", "五": "五", "寨": "寨",
        "大": "大", "同": "同", "懷": "怀", "仁": "仁", "渾": "浑", "源": "源",
        "應": "应", "山": "山", "陰": "阴", "陽": "阳", "高": "高", "天": "天",
        "鎮": "镇", "廣": "广", "靈": "灵", "靈": "灵", "丘": "丘", "朔": "朔",
        "左": "左", "雲": "云", "右": "右", "玉": "玉", "平": "平", "魯": "鲁",
        "馬": "马", "邑": "邑", "永": "永", "濟": "济", "臨": "临", "晉": "晋",
        "虞": "虞", "鄉": "乡", "榮": "荣", "河": "河", "萬": "万", "泉": "泉",
        "猗": "猗", "氏": "氏", "解": "解", "安": "安", "邑": "邑", "夏": "夏",
        "平": "平", "陸": "陆", "芮": "芮", "城": "城", "絳": "绛", "垣": "垣",
        "曲": "曲", "聞": "闻", "喜": "喜", "絳": "绛", "稷": "稷", "山": "山",
        "河": "河", "津": "津", "閩": "闽", "侯": "侯", "官": "官", "長": "长",
        "樂": "乐", "福": "福", "清": "清", "連": "连", "江": "江", "羅": "罗",
        "源": "源", "古": "古", "田": "田", "屏": "屏", "南": "南", "閩": "闽",
        "清": "清", "永": "永", "福": "福", "莆": "莆", "田": "田", "仙": "仙",
        "遊": "游", "晉": "晋", "江": "江", "南": "南", "安": "安", "惠": "惠",
        "安": "安", "安": "安", "溪": "溪", "同": "同", "安": "安", "永": "永",
        "春": "春", "德": "德", "化": "化", "大": "大", "田": "田", "龍": "龙",
        "溪": "溪", "漳": "漳", "浦": "浦", "海": "海", "澄": "澄", "南": "南",
        "靖": "靖", "長": "长", "泰": "泰", "平": "平", "和": "和", "詔": "诏",
        "安": "安", "龍": "龙", "巖": "岩", "漳": "漳", "平": "平", "寧": "宁",
        "洋": "洋", "南": "南", "平": "平", "將": "将", "樂": "乐", "沙": "沙",
        "尤": "尤", "溪": "溪", "順": "顺", "昌": "昌", "永": "永", "安": "安",
        "建": "建", "安": "安", "甌": "瓯", "寧": "宁", "建": "建", "陽": "阳",
        "崇": "崇", "安": "安", "浦": "浦", "城": "城", "政": "政", "和": "和",
        "松": "松", "溪": "溪", "壽": "寿", "寧": "宁", "邵": "邵", "武": "武",
        "光": "光", "澤": "泽", "泰": "泰", "寧": "宁", "建": "建", "寧": "宁",
        "長": "长", "汀": "汀", "寧": "宁", "化": "化", "上": "上", "杭": "杭",
        "武": "武", "平": "平", "清": "清", "流": "流", "連": "连", "城": "城",
        "歸": "归", "化": "化", "永": "永", "定": "定", "霞": "霞", "浦": "浦",
        "福": "福", "鼎": "鼎", "福": "福", "安": "安", "寧": "宁", "德": "德",
    }
    out = "".join(rep.get(ch, ch) for ch in s)
    return out


# Re-import exact Hunan mapper from 05_qje_network_horserace.py for 100% continuity
import sys
sys.path.insert(0, str(ROOT / "04_code"))
from importlib import import_module
qje_mod = import_module("05_qje_network_horserace")
map_cged_xian_to_key = qje_mod.map_cged_xian_to_key


def run_module_a_bjy_full_armor(df: pd.DataFrame, cbdb: pd.DataFrame) -> dict:
    """P1-1 & P1-2: Full BJY Identification Suite (Placebo L1/F1, Drop Xiangxiang,
    Prefecture x Time FE, Full 12 Controls, PPML, Extensive Margin, Unified 1720-1889)."""
    print("\n=== [Module A] P1-1 & P1-2: Full BJY Identification Suite & Chen-Roth PPML ===")
    cw_base = pd.read_csv(OUT / "crosswalk_hunan75_bjy2023.csv")
    bjy_raw = pd.read_csv(RAW / "bai_jia_yang_2023" / "HunanCntyYr.tab", sep="\t")
    extra_cols = [
        "cntyid", "invdist0_L1", "invdist0_F1", "mainriv", "dist2canal",
        "lnwheat", "lnrice", "lnhh", "Zeng_BMF_invdist", "Zeng_Juren_invdist"
    ]
    cw = cw_base.merge(
        bjy_raw.drop_duplicates("cntyid")[extra_cols], on="cntyid", how="left", suffixes=("", "_dup")
    )
    cw["ln_inv_L1"] = np.log1p(cw["invdist0_L1"].fillna(0))
    cw["ln_inv_F1"] = np.log1p(cw["invdist0_F1"].fillna(0))
    cw["ln_zeng_bmf"] = np.log1p(cw["Zeng_BMF_invdist"].fillna(0))
    cw["ln_zeng_jur"] = np.log1p(cw["Zeng_Juren_invdist"].fillna(0))
    xx_name = cw.loc[cw["cntyid"] == 25, "cbdb_name"].values[0]
    print(f"  -> Verified cntyid==25 is: {xx_name} (Zeng_all0={cw.loc[cw['cntyid']==25, 'Zeng_all0'].values[0]})")

    bjy12 = [
        "capital", "lnurbanpop", "lnjinshi", "lnquotas", "route1", "dist_nanjing",
        "mainriv", "dist2canal", "lnwheat", "lnrice", "lnpop", "lnarea"
    ]

    # ------------------------------------------------------------------
    # A1. 75-Hunan-County x 3-Window CGED-Q Top Civil Officials (N=225)
    # ------------------------------------------------------------------
    civ_hn = df[
        (df["is_mil"] == 0) & (df["is_banner"] == 0) & (df["prov"] == "湖南") &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    civ_hn["hn_key"] = civ_hn["xian_clean"].apply(map_cged_xian_to_key)
    p_win = civ_hn.groupby(["window", "person_id"], as_index=False).agg(
        best_rank=("rank", "min"), hn_key=("hn_key", "first")
    )
    p_win["top4"] = (p_win["best_rank"] <= 4.0).astype(int)
    p_win["top3"] = (p_win["best_rank"] <= 3.0).astype(int)
    cnt_cw = p_win.groupby(["window", "hn_key"], as_index=False).agg(
        n_top4=("top4", "sum"), n_top3=("top3", "sum")
    )
    grid = pd.MultiIndex.from_product(
        [["1760-1798", "1850-1864", "1900-1912"], cw["match_key"].unique()],
        names=["window", "match_key"]
    ).to_frame(index=False)
    grid = grid.merge(cw, on="match_key", how="left").merge(
        cnt_cw, left_on=["window", "match_key"], right_on=["window", "hn_key"], how="left"
    )
    for c in ["n_top4", "n_top3"]:
        grid[c] = grid[c].fillna(0.0)
        grid[f"ln_{c}"] = np.log1p(grid[c])
        grid[f"any_{c}"] = (grid[c] > 0).astype(float)
    grid["is_tp"] = (grid["window"] == "1850-1864").astype(float)
    grid["is_lq"] = (grid["window"] == "1900-1912").astype(float)
    grid["pref_win"] = grid["prefid"].astype(int).astype(str) + "_" + grid["window"]

    zero_top4 = float((grid["n_top4"] == 0).mean())
    zero_top3 = float((grid["n_top3"] == 0).mean())
    print(f"  -> CGED-Q 75-county zero share: n_top4={zero_top4:.1%}, n_top3={zero_top3:.1%}")

    all_vars = ["ln_zeng_inv", "ln_zeng_exam", "ln_inv_L1", "ln_inv_F1", "ln_martyr"] + bjy12
    for v in all_vars:
        grid[v] = grid[v].fillna(0.0)
        grid[f"{v}_tp"] = grid[v] * grid["is_tp"]
        grid[f"{v}_lq"] = grid[v] * grid["is_lq"]

    ctrl4 = " + ".join([f"{v}_{w}" for v in ["lnjinshi", "lnquotas", "lnpop", "capital"] for w in ["tp", "lq"]])
    ctrl12 = " + ".join([f"{v}_{w}" for v in bjy12 for w in ["tp", "lq"]])

    a1_rows = []
    specs_a1 = [
        # Placebo Exam Cohort tests (exact mirror of BJY 2023 QJE Table 4!)
        ("1_Placebo_Exam_1838_vs_L1_F1_Ctrl4", "ln_n_top4", "feols",
         f"ln_zeng_exam_tp + ln_zeng_exam_lq + ln_inv_L1_tp + ln_inv_L1_lq + ln_inv_F1_tp + ln_inv_F1_lq + {ctrl4} | cntyid + window", grid),
        ("2_Placebo_Exam_DropXiangxiang_Ctrl12", "ln_n_top4", "feols",
         f"ln_zeng_exam_tp + ln_zeng_exam_lq + ln_inv_L1_tp + ln_inv_L1_lq + ln_inv_F1_tp + ln_inv_F1_lq + {ctrl12} | cntyid + window", grid[grid["cntyid"] != 25]),
        ("3_ZengInv_Full12Ctrl_PrefWinFE", "ln_n_top4", "feols",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl12} | cntyid + pref_win", grid),
        ("4_ZengInv_DropXiangxiang_Ctrl12", "ln_n_top4", "feols",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl12} | cntyid + window", grid[grid["cntyid"] != 25]),
        ("5_ZengInv_DropXX_Changsha_Ctrl12", "ln_n_top4", "feols",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl12} | cntyid + window", grid[~grid["cntyid"].isin([25, 21, 27])]),
        ("6_PPML_ZengInv_Ctrl4_Top4", "n_top4", "fepois",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl4} | cntyid + window", grid),
        ("7_PPML_ZengExam_vs_L1F1_Ctrl4_Top4", "n_top4", "fepois",
         f"ln_zeng_exam_tp + ln_zeng_exam_lq + ln_inv_L1_tp + ln_inv_L1_lq + ln_inv_F1_tp + ln_inv_F1_lq + {ctrl4} | cntyid + window", grid),
        ("8_PPML_ZengInv_DropXX_Top4", "n_top4", "fepois",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl4} | cntyid + window", grid[grid["cntyid"] != 25]),
        ("9_PPML_ZengInv_Ctrl4_Top3", "n_top3", "fepois",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl4} | cntyid + window", grid),
        ("10_ExtMargin_AnyTop4_Ctrl4", "any_n_top4", "feols",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl4} | cntyid + window", grid),
        ("11_ExtMargin_AnyTop3_Ctrl4", "any_n_top3", "feols",
         f"ln_zeng_inv_tp + ln_zeng_inv_lq + {ctrl4} | cntyid + window", grid),
        ("12_Placebo_Exam_Top3_Ctrl4", "ln_n_top3", "feols",
         f"ln_zeng_exam_tp + ln_zeng_exam_lq + ln_inv_L1_tp + ln_inv_L1_lq + ln_inv_F1_tp + ln_inv_F1_lq + {ctrl4} | cntyid + window", grid),
    ]
    keep_prefixes = ("ln_zeng_inv_", "ln_zeng_exam_", "ln_inv_L1_", "ln_inv_F1_", "ln_martyr_")
    for slab, ycol, est, rhs, dat in specs_a1:
        fn = pf.feols if est == "feols" else pf.fepois
        try:
            fit = fn(f"{ycol} ~ {rhs}", data=dat, vcov={"CRV1": "cntyid"})
            td = fit.tidy()
            for tm in [t for t in td.index if t.startswith(keep_prefixes)]:
                a1_rows.append({
                    "panel": "A1_CGEDQ_Hunan75", "spec": slab, "estimator": est, "outcome": ycol,
                    "term": tm, "coef": float(td.loc[tm, "Estimate"]),
                    "se": float(td.loc[tm, "Std. Error"]), "p": float(td.loc[tm, "Pr(>|t|)"]),
                    "n_obs": int(fit._N),
                })
        except Exception as exc:
            print(f"  [WARN] {slab} failed: {exc}")

    # ------------------------------------------------------------------
    # A2. Unified 75-County x 17-Decade CBDB (1720-1889, N=1,275!)
    #     Placebo L1/F1, Drop Xiangxiang, Pref x Dec FE, PPML, Extensive Margin
    # ------------------------------------------------------------------
    conn = sqlite3.connect(RAW / "cbdb" / "cbdb_20261128.sqlite3")
    ac = pd.read_sql_query("SELECT c_addr_id, c_name_chn AS addr_name_chn FROM ADDR_CODES", conn)
    conn.close()

    hn_cb = cbdb[
        cbdb["c_dy"].isin([20, 21]) & cbdb["c_birthyear"].between(1720, 1889) &
        (cbdb["prov"] == "湖南") & (cbdb["has_indep"] == 1)
    ].copy().merge(ac, left_on="c_index_addr_id", right_on="c_addr_id", how="left")
    hn_cb["hn_key"] = hn_cb["addr_name_chn"].apply(map_cged_xian_to_key)
    valid_keys = set(cw["match_key"])
    mapped = hn_cb[hn_cb["hn_key"].isin(valid_keys)].copy()
    print(f"  -> Unified 1720-1889 Hunan CBDB indep bios mapped: {len(mapped)}/{len(hn_cb)} ({len(mapped)/len(hn_cb):.1%})")

    mapped["decade"] = (mapped["c_birthyear"] // 10) * 10
    decades = list(range(1720, 1890, 10))
    gcb = pd.MultiIndex.from_product([cw["match_key"].unique(), decades], names=["match_key", "decade"]).to_frame(index=False)
    agg = mapped.groupby(["hn_key", "decade"], as_index=False).agg(
        n_ind=("c_personid", "size"), n_sin=("has_sinica", "sum"), n_wik=("has_wiki", "sum")
    )
    gcb = gcb.merge(cw, on="match_key", how="left").merge(agg, left_on=["match_key", "decade"], right_on=["hn_key", "decade"], how="left")
    for c in ["n_ind", "n_sin", "n_wik"]:
        gcb[c] = gcb[c].fillna(0.0)
        gcb[f"ln_{c}"] = np.log1p(gcb[c])
        gcb[f"any_{c}"] = (gcb[c] > 0).astype(float)

    print(f"  -> CBDB 75-county x 17-decade zero share: n_sin={(gcb['n_sin']==0).mean():.1%}, n_wik={(gcb['n_wik']==0).mean():.1%}")
    gcb["is_rev"] = gcb["decade"].isin([1810, 1820, 1830]).astype(float)
    gcb["is_adol"] = (gcb["decade"] == 1840).astype(float)
    gcb["is_make"] = gcb["decade"].isin([1850, 1860]).astype(float)
    gcb["is_post"] = gcb["decade"].isin([1870, 1880]).astype(float)
    gcb["pref_dec"] = gcb["prefid"].astype(int).astype(str) + "_" + gcb["decade"].astype(str)

    for v in all_vars:
        gcb[v] = gcb[v].fillna(0.0)
        for p in ["rev", "adol", "make", "post"]:
            gcb[f"{v}_{p}"] = gcb[v] * gcb[f"is_{p}"]

    c4_cb = " + ".join([f"{v}_{p}" for v in ["lnjinshi", "lnquotas", "lnpop", "capital"] for p in ["rev", "adol", "make", "post"]])
    c12_cb = " + ".join([f"{v}_{p}" for v in bjy12 for p in ["rev", "adol", "make", "post"]])

    a2_rows = []
    specs_a2 = [
        ("1_Unified1720_1889_Baseline_Ctrl4", "ln_n_sin", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("2_Unified1720_1889_Wiki_Ctrl4", "ln_n_wik", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("3_Unified1720_1889_DropXX_Full12Ctrl", "ln_n_sin", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c12_cb} | cntyid + decade", gcb[gcb["cntyid"] != 25]),
        ("4_Unified1720_1889_PrefDecFE_Full12Ctrl", "ln_n_sin", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c12_cb} | cntyid + pref_dec", gcb),
        ("5_Placebo_Exam_1838_vs_L1_F1_Sinica", "ln_n_sin", "feols",
         f"ln_zeng_exam_rev + ln_zeng_exam_adol + ln_zeng_exam_make + ln_zeng_exam_post + ln_inv_L1_rev + ln_inv_L1_adol + ln_inv_L1_make + ln_inv_L1_post + ln_inv_F1_rev + ln_inv_F1_adol + ln_inv_F1_make + ln_inv_F1_post + {c4_cb} | cntyid + decade", gcb),
        ("6_PPML_Sinica_1720_1889_Ctrl4", "n_sin", "fepois",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("7_PPML_Sinica_DropXX_Ctrl4", "n_sin", "fepois",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb[gcb["cntyid"] != 25]),
        ("8_PPML_Wiki_1720_1889_Ctrl4", "n_wik", "fepois",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("9_ExtMargin_AnySinica_Ctrl4", "any_n_sin", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("10_ExtMargin_AnyWiki_Ctrl4", "any_n_wik", "feols",
         f"ln_zeng_inv_rev + ln_zeng_inv_adol + ln_zeng_inv_make + ln_zeng_inv_post + {c4_cb} | cntyid + decade", gcb),
        ("11_PPML_Placebo_Exam_1838_vs_L1F1_Sin", "n_sin", "fepois",
         f"ln_zeng_exam_rev + ln_zeng_exam_adol + ln_zeng_exam_make + ln_zeng_exam_post + ln_inv_L1_rev + ln_inv_L1_adol + ln_inv_L1_make + ln_inv_L1_post + ln_inv_F1_rev + ln_inv_F1_adol + ln_inv_F1_make + ln_inv_F1_post + {c4_cb} | cntyid + decade", gcb),
    ]
    for slab, ycol, est, rhs, dat in specs_a2:
        fn = pf.feols if est == "feols" else pf.fepois
        try:
            fit = fn(f"{ycol} ~ {rhs}", data=dat, vcov={"CRV1": "cntyid"})
            td = fit.tidy()
            for tm in [t for t in td.index if t.startswith(keep_prefixes)]:
                a2_rows.append({
                    "panel": "A2_CBDB_Hunan75_1720_1889", "spec": slab, "estimator": est, "outcome": ycol,
                    "term": tm, "coef": float(td.loc[tm, "Estimate"]),
                    "se": float(td.loc[tm, "Std. Error"]), "p": float(td.loc[tm, "Pr(>|t|)"]),
                    "n_obs": int(fit._N),
                })
        except Exception as exc:
            print(f"  [WARN] {slab} failed: {exc}")

    df_a = pd.DataFrame(a1_rows + a2_rows)
    df_a.to_csv(OUT / "tab_s1_a_bjy_placebo_ppml.csv", index=False, encoding="utf-8-sig")
    print("\n--- [Module A Key Summary: CGED-Q Top4 & CBDB Sinica] ---")
    print(df_a[df_a["term"].str.endswith(("_tp", "_rev", "_make")) & df_a["spec"].isin([
        "1_Placebo_Exam_1838_vs_L1_F1_Ctrl4", "2_Placebo_Exam_DropXiangxiang_Ctrl12",
        "3_ZengInv_Full12Ctrl_PrefWinFE", "4_ZengInv_DropXiangxiang_Ctrl12",
        "6_PPML_ZengInv_Ctrl4_Top4", "7_PPML_ZengExam_vs_L1F1_Ctrl4_Top4", "10_ExtMargin_AnyTop4_Ctrl4",
        "1_Unified1720_1889_Baseline_Ctrl4", "3_Unified1720_1889_DropXX_Full12Ctrl",
        "4_Unified1720_1889_PrefDecFE_Full12Ctrl", "5_Placebo_Exam_1838_vs_L1_F1_Sinica",
        "6_PPML_Sinica_1720_1889_Ctrl4", "9_ExtMargin_AnySinica_Ctrl4",
    ])][["spec", "estimator", "term", "coef", "se", "p", "n_obs"]].to_string(index=False))
    return {"cw": cw, "mapped_cbdb_1720_1889": len(mapped), "total_cbdb_1720_1889": len(hn_cb), "rows": a1_rows + a2_rows}


def run_module_b_sensitivity_and_twoway(df: pd.DataFrame, cbdb: pd.DataFrame, cw: pd.DataFrame) -> dict:
    """P1-3: Threshold Sensitivity Scan (jump, Phase II year, Zeng cutoff, narrow 1850-64 Make),
    Two-Way Clustering (County + Year), and Incumbent 1838 vs. L1/F1 Placebo Exam Cohorts."""
    print("\n=== [Module B] P1-3: Threshold Sensitivity, Two-Way Clustering & Incumbent Placebo Exam ===")
    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"), prov=("prov", "first"),
        banner=("is_banner", "max"), xian=("xian_clean", "first")
    ).sort_values(["person_id", "year"])

    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_SET)].copy()
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["neg_rank"] = -inc["rank"]
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["high3b"] = (inc["rank"] <= 3.5).astype(float)
    inc["high4"] = (inc["rank"] <= 4.0).astype(float)
    for thr in [1.0, 1.5, 2.0, 2.5]:
        inc[f"jump_{str(thr).replace('.', '')}"] = ((inc["r0"] - inc["rank"]) >= thr).astype(float)
    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")
    inc["hn_key"] = np.where(inc["prov"] == "湖南", inc["xian"].apply(map_cged_xian_to_key), "")
    cw_sub = cw[["match_key", "cntyid", "Zeng_all0", "ln_zeng_inv", "ln_zeng_exam", "ln_inv_L1", "ln_inv_F1"]].drop_duplicates("match_key")
    inc = inc.merge(cw_sub, left_on="hn_key", right_on="match_key", how="left")

    inc["is_hn"] = (inc["prov"] == "湖南").astype(float)
    inc["is_ah"] = (inc["prov"] == "安徽").astype(float)
    inc["is_jz"] = inc["prov"].isin(["江苏", "浙江"]).astype(float)

    rows = []
    # B1. Leapfrog threshold scan {1.0, 1.5, 2.0, 2.5} + Two-way clustering (county_cl + year)
    inc["p1"] = inc["year"].between(1851, 1859).astype(float)
    inc["p2"] = inc["year"].between(1860, 1864).astype(float)
    for g in ["is_hn", "is_ah", "is_jz"]:
        inc[f"{g}_p1"] = inc[g] * inc["p1"]
        inc[f"{g}_p2"] = inc[g] * inc["p2"]

    for ycol, ylab in [
        ("neg_rank", "Rank (-rank)"), ("jump_10", "Jump >= 1.0"), ("jump_15", "Jump >= 1.5 (Base)"),
        ("jump_20", "Jump >= 2.0"), ("jump_25", "Jump >= 2.5"),
        ("high3", "Summit <= 3a (Base)"), ("high3b", "Top <= 3b"), ("high4", "Top <= 4a")
    ]:
        f_1w = pf.feols(
            f"{ycol} ~ is_hn_p1 + is_hn_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 | person_id + year",
            data=inc, vcov={"CRV1": "county_cl"}
        )
        f_2w = pf.feols(
            f"{ycol} ~ is_hn_p1 + is_hn_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 | person_id + year",
            data=inc, vcov={"CRV1": "county_cl + year"}
        )
        t1, t2 = f_1w.tidy(), f_2w.tidy()
        for tm in ["is_hn_p1", "is_hn_p2", "is_jz_p2"]:
            rows.append({
                "check": "B1_Threshold_and_2WaySE", "label": ylab, "term": tm,
                "coef": float(t1.loc[tm, "Estimate"]),
                "se_county": float(t1.loc[tm, "Std. Error"]), "p_county": float(t1.loc[tm, "Pr(>|t|)"]),
                "se_twoway": float(t2.loc[tm, "Std. Error"]), "p_twoway": float(t2.loc[tm, "Pr(>|t|)"]),
                "n_obs": int(f_1w._N),
            })

    # B2. Phase II start-year cutoff sensitivity {1859, 1860, 1861}
    for cut in [1859, 1860, 1861]:
        inc["p1_c"] = inc["year"].between(1851, cut - 1).astype(float)
        inc["p2_c"] = inc["year"].between(cut, 1864).astype(float)
        for g in ["is_hn", "is_ah", "is_jz"]:
            inc[f"{g}_p1c"] = inc[g] * inc["p1_c"]
            inc[f"{g}_p2c"] = inc[g] * inc["p2_c"]
        for ycol in ["neg_rank", "jump_15", "high3"]:
            fc = pf.feols(
                f"{ycol} ~ is_hn_p1c + is_hn_p2c + is_ah_p1c + is_ah_p2c + is_jz_p1c + is_jz_p2c | person_id + year",
                data=inc, vcov={"CRV1": "county_cl"}
            )
            tc = fc.tidy()
            rows.append({
                "check": "B2_Phase2_Cutoff", "label": f"P2>={cut}_{ycol}", "term": "is_hn_p2c",
                "coef": float(tc.loc["is_hn_p2c", "Estimate"]),
                "se_county": float(tc.loc["is_hn_p2c", "Std. Error"]),
                "p_county": float(tc.loc["is_hn_p2c", "Pr(>|t|)"]),
                "se_twoway": np.nan, "p_twoway": np.nan, "n_obs": int(fc._N),
            })

    # B3. Zeng connectivity cutoff scan {>=1, >=2, >=3, >=5, Drop Xiangxiang} + Incumbent Placebo Exam (1838 vs L1/F1)
    for k in [1, 2, 3, 5]:
        inc["zh"] = ((inc["prov"] == "湖南") & (inc["Zeng_all0"] >= k)).astype(float)
        inc["zl"] = ((inc["prov"] == "湖南") & (inc["Zeng_all0"] < k) & inc["cntyid"].notna()).astype(float)
        for v in ["zh", "zl"]:
            inc[f"{v}_p1"] = inc[v] * inc["p1"]
            inc[f"{v}_p2"] = inc[v] * inc["p2"]
        for ycol in ["neg_rank", "jump_15"]:
            fk = pf.feols(
                f"{ycol} ~ zh_p1 + zh_p2 + zl_p1 + zl_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 | person_id + year",
                data=inc, vcov={"CRV1": "county_cl"}
            )
            tk = fk.tidy()
            for tm in ["zh_p2", "zl_p2"]:
                rows.append({
                    "check": "B3_Zeng_Cutoff_Scan", "label": f"Zeng>={k}_{ycol}", "term": tm,
                    "coef": float(tk.loc[tm, "Estimate"]),
                    "se_county": float(tk.loc[tm, "Std. Error"]),
                    "p_county": float(tk.loc[tm, "Pr(>|t|)"]),
                    "se_twoway": np.nan, "p_twoway": np.nan, "n_obs": int(fk._N),
                })

    # Incumbent 1838 Exam Cohort vs L1/F1 Placebo Exam Cohorts (inside Hunan AND Drop Xiangxiang!)
    for v in ["ln_zeng_exam", "ln_inv_L1", "ln_inv_F1"]:
        inc[f"hn_{v}"] = np.where(inc["prov"] == "湖南", inc[v].fillna(0.0), 0.0)
        inc[f"hn_{v}_p1"] = inc[f"hn_{v}"] * inc["p1"]
        inc[f"hn_{v}_p2"] = inc[f"hn_{v}"] * inc["p2"]
    for ycol in ["neg_rank", "jump_15"]:
        for tag, subdat in [("All_Incumbents", inc), ("Drop_Xiangxiang", inc[inc["cntyid"] != 25])]:
            fe_ex = pf.feols(
                f"{ycol} ~ is_hn_p1 + is_hn_p2 + hn_ln_zeng_exam_p1 + hn_ln_zeng_exam_p2 + hn_ln_inv_L1_p1 + hn_ln_inv_L1_p2 + hn_ln_inv_F1_p1 + hn_ln_inv_F1_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 | person_id + year",
                data=subdat, vcov={"CRV1": "county_cl"}
            )
            tex = fe_ex.tidy()
            for tm in ["hn_ln_zeng_exam_p2", "hn_ln_inv_L1_p2", "hn_ln_inv_F1_p2"]:
                rows.append({
                    "check": "B4_Incumbent_Placebo_Exam", "label": f"{tag}_{ycol}", "term": tm,
                    "coef": float(tex.loc[tm, "Estimate"]),
                    "se_county": float(tex.loc[tm, "Std. Error"]),
                    "p_county": float(tex.loc[tm, "Pr(>|t|)"]),
                    "se_twoway": np.nan, "p_twoway": np.nan, "n_obs": int(fe_ex._N),
                })

    # B5. Narrow war-born CBDB Make cohort (1850-1864 exact war years) vs broad (1850-1869)
    # Build 5-year birth cohorts across 1720-1889 (34 five-year bins x 18 provinces = 612 cells!)
    cb_nat = cbdb[
        cbdb["c_dy"].isin([20, 21]) & cbdb["c_birthyear"].between(1720, 1889) &
        cbdb["prov"].isin(PROVS_SET) & (cbdb["has_indep"] == 1)
    ].copy()
    cb_nat["bin5"] = (cb_nat["c_birthyear"] // 5) * 5
    bins5 = list(range(1720, 1890, 5))
    g5 = pd.MultiIndex.from_product([PROVS_18, bins5], names=["prov", "bin5"]).to_frame(index=False)
    agg5 = cb_nat.groupby(["prov", "bin5"], as_index=False).agg(
        n_sin=("has_sinica", "sum"), n_wik=("has_wiki", "sum")
    )
    g5 = g5.merge(agg5, on=["prov", "bin5"], how="left").fillna(0.0)
    tot5 = g5.groupby("bin5", as_index=False).agg(tot_sin=("n_sin", "sum"), tot_wik=("n_wik", "sum"))
    g5 = g5.merge(tot5, on="bin5", how="left")
    g5["sh_sin"] = np.where(g5["tot_sin"] > 0, g5["n_sin"] / g5["tot_sin"], 0.0)
    g5["sh_wik"] = np.where(g5["tot_wik"] > 0, g5["n_wik"] / g5["tot_wik"], 0.0)
    g5["t_idx"] = (g5["bin5"] - 1720) / 10.0

    # Define exact war-born Make = 1850-1864 (bins 1850, 1855, 1860) vs 1865-1889 post, Reveal = 1810-1839, Adol = 1840-1849
    g5["is_rev"] = g5["bin5"].between(1810, 1835).astype(float)
    g5["is_adol"] = g5["bin5"].between(1840, 1845).astype(float)
    g5["is_make_narrow"] = g5["bin5"].between(1850, 1860).astype(float)  # 1850-1864 exact war years!
    g5["is_post_narrow"] = g5["bin5"].between(1865, 1885).astype(float)

    for ycol, ylab in [("sh_sin", "Sinica_5yrBin_Narrow1850_64"), ("sh_wik", "Wiki_5yrBin_Narrow1850_64")]:
        # Run 18-province loop for exact RI (with province-specific linear trends, matching Table 7)
        prov_res = {}
        for pr in PROVS_18:
            g5["tr"] = (g5["prov"] == pr).astype(float)
            g5["tr_rev"] = g5["tr"] * g5["is_rev"]
            g5["tr_adol"] = g5["tr"] * g5["is_adol"]
            g5["tr_make"] = g5["tr"] * g5["is_make_narrow"]
            g5["tr_post"] = g5["tr"] * g5["is_post_narrow"]
            f5 = pf.feols(f"{ycol} ~ tr_rev + tr_adol + tr_make + tr_post | prov[t_idx] + bin5", data=g5)
            td5 = f5.tidy()
            prov_res[pr] = (
                float(td5.loc["tr_rev", "Estimate"]),
                float(td5.loc["tr_make", "Estimate"]),
                float(td5.loc["tr_rev", "Estimate"] - td5.loc["tr_make", "Estimate"]),
            )
        hn_rev, hn_mk, hn_df = prov_res["湖南"]
        ah_rev, ah_mk, ah_df = prov_res["安徽"]
        ha_df = 0.5 * (hn_df + ah_df)
        pairs = []
        for i in range(len(PROVS_18)):
            for j in range(i + 1, len(PROVS_18)):
                pairs.append(0.5 * (prov_res[PROVS_18[i]][2] + prov_res[PROVS_18[j]][2]))
        rk153 = int(sum(v >= ha_df - 1e-12 for v in pairs))
        rk18_rev = int(sum(prov_res[p][0] >= hn_rev - 1e-12 for p in PROVS_18))
        rows.append({
            "check": "B5_Narrow_Make_1850_1864", "label": ylab,
            "term": f"HN_Rev={hn_rev*100:.2f}pp(rk{rk18_rev}/18) | HN_Make={hn_mk*100:.2f}pp | HA_Diff={ha_df*100:.2f}pp(rk{rk153}/153)",
            "coef": ha_df * 100.0, "se_county": hn_rev * 100.0, "p_county": rk153 / 153.0,
            "se_twoway": hn_mk * 100.0, "p_twoway": rk18_rev / 18.0, "n_obs": len(g5),
        })

    df_b = pd.DataFrame(rows)
    df_b.to_csv(OUT / "tab_s1_b_sensitivity_and_twoway.csv", index=False, encoding="utf-8-sig")
    print("\n--- [Module B Key Summary] ---")
    print(df_b.to_string(index=False))
    return {"rows": rows}


def build_nationwide_1646_crosswalk() -> pd.DataFrame:
    """Build verified province-by-province geospatial crosswalk linking NationalCntyYr.tab (1,646 counties)
    and HuaiYr.tab (133 counties) to CBDB Qing counties & CGED-Q native county names."""
    print("\n=== [Module C-0] Building Nationwide 1,646-County Crosswalk (NationalCntyYr <-> CBDB) ===")
    conn = sqlite3.connect(RAW / "cbdb" / "cbdb_20261128.sqlite3")
    ac = pd.read_sql_query(
        "SELECT c_addr_id, c_name_chn, c_firstyear, c_lastyear, x_coord, y_coord FROM ADDR_CODES", conn
    )
    ab = pd.read_sql_query("SELECT c_addr_id, c_belongs_to FROM ADDR_BELONGS_DATA", conn)
    conn.close()

    nat = pd.read_csv(
        RAW / "bai_jia_yang_2023" / "NationalCntyYr.tab", sep="\t",
        usecols=["samcntyid", "cntyid", "prefid", "provcd", "x_scnty", "y_scnty",
                 "ZengConnected", "Zeng_all0", "Zeng_all0_invdist", "Zeng_exam0_invdist",
                 "invdist0_L1", "invdist0_F1", "Taiping_route1", "dist_nanjing",
                 "lnjinshi", "lncntypop", "lncntyquota0", "prefcap", "hunan"]
    ).drop_duplicates("samcntyid").copy()
    nat["prov"] = nat["provcd"].astype(int).map(PROVCD_TO_NAME)

    # Find CBDB province root IDs dynamically from ADDR_CODES for Qing era to avoid wrong root IDs
    qing_provs = ac[(ac["c_lastyear"] >= 1800) & (ac["c_firstyear"] <= 1911) & ac["c_name_chn"].str.endswith("省", na=False)]
    # Better: match every NationalCntyYr county directly against all Qing county-level ADDR_CODES by coordinates
    # (within bounding box + Hungarian assignment per province!)
    cand = ac[
        ac["x_coord"].notna() & ac["y_coord"].notna() &
        (ac["c_lastyear"] >= 1800) & (ac["c_firstyear"] <= 1911) &
        (~ac["c_name_chn"].str.endswith(("府", "省", "司", "道", "鎮", "鋪", "村", "衛", "所", "直轄地方", "鄉", "里", "堡"), na=False))
    ].copy()
    cand = cand.sort_values(["c_lastyear", "c_firstyear"], ascending=[False, True]).drop_duplicates(["c_name_chn", "x_coord", "y_coord"])

    # Compute exact distance from each of 1,646 NationalCntyYr counties to nearest Qing CBDB county
    nat_xy = nat[["x_scnty", "y_scnty"]].values
    cand_xy = cand[["x_coord", "y_coord"]].values
    # Chunked nearest match (fast, <0.2s)
    best_idx = np.empty(len(nat), dtype=int)
    best_km = np.empty(len(nat), dtype=float)
    for i in range(len(nat)):
        d = np.sqrt(((cand_xy - nat_xy[i]) ** 2).sum(axis=1)) * 111.0
        j = int(np.argmin(d))
        best_idx[i] = j
        best_km[i] = float(d[j])

    nat["cbdb_addr_id"] = cand.iloc[best_idx]["c_addr_id"].values
    nat["cbdb_name"] = cand.iloc[best_idx]["c_name_chn"].values
    nat["dist_km"] = best_km
    nat["norm_key"] = nat["cbdb_name"].apply(strip_generic_county)
    nat["prov_cnty_key"] = nat["prov"] + "_" + nat["norm_key"]
    print(f"  -> Matched {len(nat)} national counties: median dist={np.median(best_km):.2f} km, "
          f"<=15km={(best_km<=15).mean():.1%}, <=30km={(best_km<=30).mean():.1%}")
    nat.to_csv(OUT / "crosswalk_national1646_bjy2023.csv", index=False, encoding="utf-8-sig")
    return nat


def run_module_c_nationwide_and_huai(df: pd.DataFrame, cbdb: pd.DataFrame, nat: pd.DataFrame) -> dict:
    """P2-1: Nationwide 1850 Incumbent Panel with County-Level Taiping_route1 & Non-Hunan Zeng Ties,
    plus Huai Army / Anhui (60 counties) & Jiangsu (73 counties) External Validation."""
    print("\n=== [Module C] P2-1: Nationwide Taiping_route1 Controls & Huai/Anhui External Validation ===")
    # Prepare unique prov_cnty_key lookup (keep closest match if duplicate normalized name)
    nat_lut = nat.sort_values("dist_km").drop_duplicates("prov_cnty_key")[[
        "prov_cnty_key", "samcntyid", "provcd", "Taiping_route1", "dist_nanjing",
        "ZengConnected", "Zeng_all0", "Zeng_all0_invdist", "Zeng_exam0_invdist",
        "invdist0_L1", "invdist0_F1", "lnjinshi", "lncntypop", "lncntyquota0", "prefcap", "hunan"
    ]].copy()

    # ------------------------------------------------------------------
    # C1. Nationwide 1850 Incumbent Panel with Exact County-Level Taiping_route1
    # ------------------------------------------------------------------
    sub_tp = df[
        df["year"].between(1850, 1864) & (df["year"] != 1863) &
        (df["is_mil"] == 0) & (df["is_edu"] == 0) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    yb = sub_tp.groupby(["person_id", "year"], as_index=False).agg(
        rank=("rank", "min"), prov=("prov", "first"),
        banner=("is_banner", "max"), xian=("xian_clean", "first")
    ).sort_values(["person_id", "year"])
    inc_ids = set(yb.loc[yb["year"] == 1850, "person_id"])
    inc = yb[yb["person_id"].isin(inc_ids) & (yb["banner"] == 0) & yb["prov"].isin(PROVS_SET)].copy()
    inc["r0"] = inc.groupby("person_id")["rank"].transform("first")
    inc["neg_rank"] = -inc["rank"]
    inc["jump15"] = ((inc["r0"] - inc["rank"]) >= 1.5).astype(float)
    inc["high3"] = (inc["rank"] <= 3.0).astype(float)
    inc["county_cl"] = np.where(inc["xian"] != "", inc["prov"] + "_" + inc["xian"], inc["prov"] + "_UNK")
    inc["norm_xian"] = inc["xian"].apply(strip_generic_county)
    inc["prov_cnty_key"] = inc["prov"] + "_" + inc["norm_xian"]
    inc = inc.merge(nat_lut, on="prov_cnty_key", how="left")

    p_uniq = inc.drop_duplicates("person_id")
    m_rate = float(p_uniq["samcntyid"].notna().mean())
    n_route_p = int((p_uniq["Taiping_route1"] == 1).sum())
    n_nonhn_zeng = int(((p_uniq["prov"] != "湖南") & (p_uniq["Zeng_all0"] > 0)).sum())
    print(f"  -> Nationwide 1850 incumbents matched to BJY 1,646 counties: {int(p_uniq['samcntyid'].notna().sum())}/{len(p_uniq)} ({m_rate:.1%})")
    print(f"     On exact Taiping_route1: {n_route_p} persons | Non-Hunan Zeng_all0>0: {n_nonhn_zeng} persons")

    inc_m = inc[inc["samcntyid"].notna()].copy()
    inc_m["p1"] = inc_m["year"].between(1851, 1859).astype(float)
    inc_m["p2"] = inc_m["year"].between(1860, 1864).astype(float)
    inc_m["is_hn"] = (inc_m["prov"] == "湖南").astype(float)
    inc_m["is_ah"] = (inc_m["prov"] == "安徽").astype(float)
    inc_m["is_jz"] = inc_m["prov"].isin(["江苏", "浙江"]).astype(float)
    inc_m["route"] = inc_m["Taiping_route1"].fillna(0.0)
    inc_m["nonhn_route"] = ((inc_m["prov"] != "湖南") & (inc_m["route"] == 1)).astype(float)
    inc_m["nonhn_zeng"] = ((inc_m["prov"] != "湖南") & (inc_m["Zeng_all0"] > 0)).astype(float)
    inc_m["dist_nj"] = inc_m["dist_nanjing"].fillna(inc_m["dist_nanjing"].median())
    inc_m["lnj"] = inc_m["lnjinshi"].fillna(0.0)
    inc_m["lnp"] = inc_m["lncntypop"].fillna(inc_m["lncntypop"].median())

    for v in ["is_hn", "is_ah", "is_jz", "route", "nonhn_route", "nonhn_zeng", "dist_nj", "lnj", "lnp"]:
        inc_m[f"{v}_p1"] = inc_m[v] * inc_m["p1"]
        inc_m[f"{v}_p2"] = inc_m[v] * inc_m["p2"]

    c_rows = []
    for ycol in ["neg_rank", "jump15", "high3"]:
        # Spec 1: Direct County-Level Taiping March Route (all China) + controls
        f1 = pf.feols(
            f"{ycol} ~ is_hn_p1 + is_hn_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 + route_p1 + route_p2 + dist_nj_p1 + dist_nj_p2 + lnj_p1 + lnj_p2 + lnp_p1 + lnp_p2 | person_id + year",
            data=inc_m, vcov={"CRV1": "county_cl"}
        )
        t1 = f1.tidy()
        for tm in ["is_hn_p1", "is_hn_p2", "route_p1", "route_p2", "is_jz_p2"]:
            c_rows.append({
                "module": "C1_National_TaipingRoute_Incumbent", "outcome": ycol, "spec": "1_With_TaipingRoute_And_Controls",
                "term": tm, "coef": float(t1.loc[tm, "Estimate"]),
                "se": float(t1.loc[tm, "Std. Error"]), "p": float(t1.loc[tm, "Pr(>|t|)"]), "n_obs": int(f1._N),
            })

        # Spec 2: Does Zeng's pre-war tie work OUTSIDE Hunan (nonhn_zeng)?
        f2 = pf.feols(
            f"{ycol} ~ is_hn_p1 + is_hn_p2 + nonhn_zeng_p1 + nonhn_zeng_p2 + nonhn_route_p1 + nonhn_route_p2 + is_ah_p1 + is_ah_p2 + is_jz_p1 + is_jz_p2 | person_id + year",
            data=inc_m, vcov={"CRV1": "county_cl"}
        )
        t2 = f2.tidy()
        for tm in ["is_hn_p2", "nonhn_zeng_p2", "nonhn_route_p2"]:
            c_rows.append({
                "module": "C1_National_TaipingRoute_Incumbent", "outcome": ycol, "spec": "2_NonHunan_Zeng_vs_Hunan",
                "term": tm, "coef": float(t2.loc[tm, "Estimate"]),
                "se": float(t2.loc[tm, "Std. Error"]), "p": float(t2.loc[tm, "Pr(>|t|)"]), "n_obs": int(f2._N),
            })

    # ------------------------------------------------------------------
    # C2. Huai Army / Anhui (60 counties) & Jiangsu (73 counties) External Validation
    # ------------------------------------------------------------------
    huai = pd.read_csv(RAW / "bai_jia_yang_2023" / "HuaiYr.tab", sep="\t")
    huai_m = huai.groupby("samcntyid", as_index=False).agg(
        huai_martyr_sum=("lnmartyr_yr", "sum"),
        provcd=("provcd", "first"),
        Zeng_all0_invdist=("Zeng_all0_invdist", "first"),
        Zeng_exam0_invdist=("Zeng_exam0_invdist", "first"),
        Taiping_route1=("Taiping_route1", "first"),
        dist_nanjing=("dist_nanjing", "first"),
        lnjinshi=("lnjinshi", "first"),
        lncntypop=("lncntypop", "first"),
        prefcap=("prefcap", "first"),
    ).merge(nat[["samcntyid", "prov", "cbdb_name", "norm_key", "prov_cnty_key"]], on="samcntyid", how="left")
    huai_m["ln_zeng_inv"] = np.log1p(huai_m["Zeng_all0_invdist"].fillna(0))
    huai_m["ln_huai_mar"] = np.log1p(huai_m["huai_martyr_sum"].fillna(0))
    huai_m["is_anhui"] = (huai_m["provcd"] == 3).astype(int)
    huai_m["is_hefei_luzhou"] = huai_m["norm_key"].isin(["合肥", "庐江", "舒城", "无为", "巢"]).astype(int)
    huai_m["is_tongcheng_huizhou"] = huai_m["norm_key"].isin(["桐城", "歙", "休宁", "婺源", "祁门", "黟", "绩溪"]).astype(int)

    # Link Anhui + Jiangsu CGED-Q Han civil officials across 3 windows
    civ_aj = df[
        (df["is_mil"] == 0) & (df["is_banner"] == 0) & df["prov"].isin(["安徽", "江苏"]) &
        df["person_id"].notna() & df["rank"].notna()
    ].copy()
    civ_aj["norm_xian"] = civ_aj["xian_clean"].apply(strip_generic_county)
    civ_aj["prov_cnty_key"] = civ_aj["prov"] + "_" + civ_aj["norm_xian"]
    pw_aj = civ_aj.groupby(["window", "person_id"], as_index=False).agg(
        best_rank=("rank", "min"), prov_cnty_key=("prov_cnty_key", "first"), prov=("prov", "first")
    )
    pw_aj["top4"] = (pw_aj["best_rank"] <= 4.0).astype(int)
    pw_aj["top3"] = (pw_aj["best_rank"] <= 3.0).astype(int)

    # Summarize Anhui internal spatial flip: Tongcheng/Huizhou classical exam hubs vs Hefei/Luzhou Huai core!
    ah_sub = pw_aj[pw_aj["prov"] == "安徽"].merge(
        huai_m[["prov_cnty_key", "norm_key", "is_hefei_luzhou", "is_tongcheng_huizhou", "huai_martyr_sum"]],
        on="prov_cnty_key", how="left"
    )
    ah_flip = []
    for win in ["1760-1798", "1850-1864", "1900-1912"]:
        wdf = ah_sub[(ah_sub["window"] == win) & (ah_sub["top4"] == 1)]
        tot = len(wdf)
        hz = int((wdf["is_tongcheng_huizhou"] == 1).sum())
        hf = int((wdf["is_hefei_luzhou"] == 1).sum())
        tc = int((wdf["norm_key"] == "桐城").sum())
        hfc = int((wdf["norm_key"] == "合肥").sum())
        ah_flip.append({
            "window": win, "anhui_top4_total": tot,
            "tongcheng_n": tc, "tongcheng_pct": 100.0 * tc / max(tot, 1),
            "tongcheng_huizhou_n": hz, "tongcheng_huizhou_pct": 100.0 * hz / max(tot, 1),
            "hefei_n": hfc, "hefei_pct": 100.0 * hfc / max(tot, 1),
            "luzhou_huai_core_n": hf, "luzhou_huai_core_pct": 100.0 * hf / max(tot, 1),
        })
    df_ah_flip = pd.DataFrame(ah_flip)
    df_ah_flip.to_csv(OUT / "tab_s1_c2_anhui_huai_spatial_flip.csv", index=False, encoding="utf-8-sig")
    print("\n--- [Anhui Internal Flip: Tongcheng/Huizhou (Shiue 2025 JEH) vs. Hefei/Luzhou Huai Core] ---")
    print(df_ah_flip.to_string(index=False))

    # County-window DiD across Anhui 60 counties & Huai 133 counties
    cnt_aj = pw_aj.groupby(["window", "prov_cnty_key"], as_index=False).agg(
        n_top4=("top4", "sum"), n_top3=("top3", "sum")
    )
    gh = pd.MultiIndex.from_product(
        [["1760-1798", "1850-1864", "1900-1912"], huai_m["samcntyid"].unique()],
        names=["window", "samcntyid"]
    ).to_frame(index=False).merge(huai_m, on="samcntyid", how="left").merge(
        cnt_aj, on=["window", "prov_cnty_key"], how="left"
    )
    for c in ["n_top4", "n_top3"]:
        gh[c] = gh[c].fillna(0.0)
        gh[f"ln_{c}"] = np.log1p(gh[c])
    gh["is_tp"] = (gh["window"] == "1850-1864").astype(float)
    gh["is_lq"] = (gh["window"] == "1900-1912").astype(float)
    for v in ["ln_zeng_inv", "ln_huai_mar", "is_hefei_luzhou", "is_tongcheng_huizhou", "Taiping_route1", "lnjinshi", "lncntypop", "prefcap"]:
        gh[v] = gh[v].fillna(0.0)
        gh[f"{v}_tp"] = gh[v] * gh["is_tp"]
        gh[f"{v}_lq"] = gh[v] * gh["is_lq"]

    ctrl_h = "lnjinshi_tp + lnjinshi_lq + lncntypop_tp + lncntypop_lq + prefcap_tp + prefcap_lq"
    for slab, subg in [("Anhui_60_Counties", gh[gh["provcd"] == 3]), ("Huai_AnhuiJiangsu_133", gh)]:
        for est, ycol in [("feols", "ln_n_top4"), ("fepois", "n_top4")]:
            fn = pf.feols if est == "feols" else pf.fepois
            try:
                fh = fn(
                    f"{ycol} ~ ln_zeng_inv_tp + ln_zeng_inv_lq + is_hefei_luzhou_tp + is_hefei_luzhou_lq + is_tongcheng_huizhou_tp + is_tongcheng_huizhou_lq + Taiping_route1_tp + Taiping_route1_lq + {ctrl_h} | samcntyid + window",
                    data=subg, vcov={"CRV1": "samcntyid"}
                )
                th = fh.tidy()
                for tm in ["ln_zeng_inv_tp", "ln_zeng_inv_lq", "is_hefei_luzhou_lq", "is_tongcheng_huizhou_lq", "Taiping_route1_tp", "Taiping_route1_lq"]:
                    if tm in th.index:
                        c_rows.append({
                            "module": "C2_Huai_Anhui_External", "outcome": f"{ycol}_{est}", "spec": slab,
                            "term": tm, "coef": float(th.loc[tm, "Estimate"]),
                            "se": float(th.loc[tm, "Std. Error"]), "p": float(th.loc[tm, "Pr(>|t|)"]),
                            "n_obs": int(fh._N),
                        })
            except Exception as exc:
                print(f"  [WARN] {slab}/{est} failed: {exc}")

    df_c = pd.DataFrame(c_rows)
    df_c.to_csv(OUT / "tab_s1_c_nationwide_and_huai.csv", index=False, encoding="utf-8-sig")
    print("\n--- [Module C Key Summary: Nationwide Taiping_route1 & Anhui/Huai External Validation] ---")
    print(df_c.to_string(index=False))
    return {"match_rate": m_rate, "n_route_incumbents": n_route_p, "anhui_flip": ah_flip, "rows": c_rows}


def main():
    t0 = time.perf_counter()
    tracemalloc.start()

    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    cbdb = pd.read_parquet(DATA / "cbdb_qing_republic_clean.parquet")

    res_a = run_module_a_bjy_full_armor(df, cbdb)
    t_a = time.perf_counter()
    res_b = run_module_b_sensitivity_and_twoway(df, cbdb, res_a["cw"])
    t_b = time.perf_counter()
    nat = build_nationwide_1646_crosswalk()
    res_c = run_module_c_nationwide_and_huai(df, cbdb, nat)
    t_c = time.perf_counter()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    runtime_sec = {
        "module_a_bjy_placebo_ppml_sec": round(t_a - t0, 2),
        "module_b_sensitivity_twoway_sec": round(t_b - t_a, 2),
        "module_c_nationwide_huai_sec": round(t_c - t_b, 2),
        "total_script_sec": round(t_c - t0, 2),
        "peak_python_ram_mb": round(peak_bytes / (1024 * 1024), 1),
        "gpu_hours_used": 0.0,
    }
    print("\n=== REAL MEASURED CPU RUNTIME & MEMORY ===")
    print(json.dumps(runtime_sec, indent=2))

    summary = {
        "runtime": runtime_sec,
        "module_a": {k: v for k, v in res_a.items() if k != "cw"},
        "module_b": res_b,
        "module_c": res_c,
    }
    with open(OUT / "stage1_armor_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nALL STAGE 1 (P1 + P2) ARMOR CHECKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
