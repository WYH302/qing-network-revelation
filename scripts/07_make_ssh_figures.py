# -*- coding: utf-8 -*-
"""
07_make_ssh_figures.py
======================
Builds three seamlessly re-paired multi-panel figures so all 6 main figures
map 1-to-1 sequentially onto Sections 4.1-4.5 (zero cross-section spoilers or
out-of-order citations) using the exact verified V2/V3 outputs in 05_outputs/tables/.
  - Figure 2 (Sec 4.2): fig2_summit_and_huibi.pdf/.png (A: Annual Switch, B: War vs Non-War Huibi, C: 4-Era Persistence)
  - Figure 4 (Sec 4.3): fig4_revelation_mechanisms.pdf/.png (A: Incumbents vs Parachuters, B: Network/Attrition Forest Plot)
  - Figure 5 (Sec 4.4): fig5_gatekeeping_and_visibility.pdf/.png (A: 4-Tier Office Purchase, B: CBDB Sinica, C: CBDB Wikipedia)
Figures 1, 3, and 6 remain untouched and already visually audited.
"""

import math
import warnings
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
TAB = ROOT / "05_outputs" / "tables"
FIG1 = ROOT / "05_outputs" / "figures"
FIG2 = ROOT / "06_paper" / "figures"
FIG1.mkdir(parents=True, exist_ok=True)
FIG2.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.78,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Okabe-Ito colorblind-safe palette (consistent across all 6 figures)
C_NAVY = "#0072B2"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_TEAL = "#009E73"
C_PLUM = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#7F7F7F"

PROVS_18 = {
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
}
WAR_7 = {"广西", "湖南", "湖北", "江西", "安徽", "江苏", "浙江"}
PROV_EN = {
    "直隶": "Zhili", "山东": "Shandong", "山西": "Shanxi", "河南": "Henan",
    "陕西": "Shaanxi", "甘肃": "Gansu", "江苏": "Jiangsu", "安徽": "Anhui",
    "浙江": "Zhejiang", "江西": "Jiangxi", "福建": "Fujian", "湖北": "Hubei",
    "湖南": "Hunan", "广东": "Guangdong", "广西": "Guangxi", "四川": "Sichuan",
    "云南": "Yunnan", "贵州": "Guizhou",
}


def wilson_ci(p: float, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, p - max(0.0, center - half)), max(0.0, min(1.0, center + half) - p)


def save_both(fig, stem: str):
    for d in [FIG1, FIG2]:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved {stem}.pdf/.png")


def make_fig2_summit_and_huibi():
    ann = pd.read_csv(TAB / "fig2_annual_summit_series.csv")
    era = pd.read_csv(TAB / "tab2a_era_regional_shares.csv")
    tp = ann[ann["year"].between(1850, 1864)].copy()

    ban_56 = float(tp.loc[tp["year"] == 1856, "dufu_banner_sh"].values[0]) * 100
    ban_64 = float(tp.loc[tp["year"] == 1864, "dufu_banner_sh"].values[0]) * 100
    hn_62 = float(tp.loc[tp["year"] == 1862, "dufu_hunan_sh_han"].values[0]) * 100

    # War vs Non-War annual series from clean parquet (identical to 06_make_v3_figures.py)
    df = pd.read_parquet(DATA / "cgedq_clean.parquet")
    dufu = df[df["year"].between(1850, 1864) & (df["is_dufu"] == 1) & df["person_id"].notna()].copy()
    dp = dufu.groupby(["year", "person_id"], as_index=False).agg(
        prov=("prov", "first"), post_prov=("post_prov", "first"), banner=("is_banner", "max")
    )
    dp = dp[dp["post_prov"].isin(PROVS_18)].copy()
    dp["in_war"] = dp["post_prov"].isin(WAR_7).astype(int)
    yrs = sorted(dp["year"].unique())
    th_ann = []
    for y in yrs:
        for wv, wlab in [(1, "war"), (0, "nonwar")]:
            g = dp[(dp["year"] == y) & (dp["in_war"] == wv)]
            gh = g[(g["banner"] == 0) & g["prov"].isin(PROVS_18)]
            th_ann.append({
                "year": y, "th": wlab,
                "ban": float(g["banner"].mean()) * 100 if len(g) else np.nan,
                "hn": float((gh["prov"] == "湖南").mean()) * 100 if len(gh) else np.nan,
            })
    th_df = pd.DataFrame(th_ann)

    fig = plt.figure(figsize=(11.2, 8.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.08, 0.96], hspace=0.46, wspace=0.26)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # Panel A: Annual Two-Phase Switch (1850-1864)
    axA.axvspan(1851, 1859.5, color="#EEF6F3", alpha=0.75, zorder=0)
    axA.axvspan(1859.5, 1864.4, color="#FFF1E6", alpha=0.80, zorder=0)
    axA.axvline(1859.5, color="#444444", ls="--", lw=1.0)
    axA.plot(tp["year"], tp["dufu_banner_sh"] * 100, color=C_TEAL, lw=2.2, marker="o", ms=4.5, label="Bannermen (% of all execs)")
    axA.plot(tp["year"], tp["dufu_hunan_sh_han"] * 100, color=C_NAVY, lw=2.2, marker="s", ms=4.5, label="Hunan (% of Han execs)")
    axA.plot(tp["year"], tp["dufu_jz_sh_han"] * 100, color=C_AMBER, lw=1.9, ls="-.", marker="^", ms=4.3, label="Jiangsu & Zhejiang (% of Han)")

    axA.annotate(f"Phase I retrenchment:\nBannermen peak {ban_56:.1f}% (1856)",
                 xy=(1856, ban_56 + 0.8), xytext=(1850.3, 57.8),
                 fontsize=7.1, fontweight="bold", color="#00664B",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    axA.text(1859.75, 58.2, "1860 collapse:\nJiangnan Camp falls",
             fontsize=7.0, fontweight="bold", color="#333333", va="top")
    axA.annotate(f"Phase II breakthrough:\nHunan {hn_62:.1f}% (1862);\nBannermen {ban_64:.1f}% (1864)",
                 xy=(1862, hn_62 + 1.0), xytext=(1860.0, 38.2),
                 fontsize=6.7, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_NAVY, alpha=0.95, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))
    axA.set_xlim(1849.6, 1864.5)
    axA.set_ylim(0, 66)
    axA.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    axA.set_xlabel("Year (1853 edition absent from public release)")
    axA.set_ylabel("Share of provincial executives (%)")
    axA.set_title("Empire-Wide Two-Phase Summit Switch (1850–1864)")
    axA.grid(axis="y", linestyle=":", alpha=0.45)
    axA.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD",
               loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, fontsize=7.0)
    axA.text(-0.13, 1.05, "A", transform=axA.transAxes, fontsize=11.5, fontweight="bold")

    # Panel B: War Theater vs. 11 Non-War Provinces under Law of Avoidance
    axB.axvspan(1859.5, 1864.5, color="#F3E8E2", alpha=0.55, zorder=0)
    w_s = th_df[th_df["th"] == "war"].sort_values("year")
    nw_s = th_df[th_df["th"] == "nonwar"].sort_values("year")
    axB.plot(w_s["year"], w_s["ban"], color=C_VERM, marker="o", lw=2.0, ms=4.3, ls="-", label="Bannermen — 7 War Provs")
    axB.plot(nw_s["year"], nw_s["ban"], color=C_VERM, marker="s", lw=1.8, ms=4.0, ls="--", alpha=0.82, label="Bannermen — 11 Non-War Provs")
    axB.plot(w_s["year"], w_s["hn"], color=C_NAVY, marker="^", lw=2.0, ms=4.6, ls="-", label="Hunan (% Han) — 7 War Provs")
    axB.plot(nw_s["year"], nw_s["hn"], color=C_TEAL, marker="D", lw=1.8, ms=4.0, ls="--", label="Hunan (% Han) — 11 Non-War")
    axB.axvline(1859.5, color="#555555", ls=":", lw=1.0)
    axB.text(1854.5, 58.8, "Phase I retrenchment\nacross all 18 provinces", ha="center", va="top", fontsize=6.9, color=C_VERM, fontweight="bold")
    axB.text(1862.0, 58.8, "Phase II\nbreakdown", ha="center", va="top", fontsize=6.9, color=C_DARK, fontweight="bold")

    axB.annotate("Non-war Banner:\n52.2% → 10.8%", xy=(1864, 10.81), xytext=(1853.6, 2.3),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
                 fontsize=6.8, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERM, alpha=0.95, lw=0.6))
    axB.annotate("Hunan in 11\nNon-War Provs:\n25.8% (1864)", xy=(1864, 25.81), xytext=(1858.0, 34.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
                 fontsize=6.6, color=C_TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.96, lw=0.6), zorder=6)
    axB.set_xlim(1849.6, 1864.6)
    axB.set_ylim(0, 62)
    axB.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    axB.set_xlabel("Year (Law of Avoidance: 0 Hunan execs in Hunan)")
    axB.set_ylabel("Share of provincial executives (%)")
    axB.set_title("War Theater vs. 11 Non-War Provinces (Huibi Spillover)")
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD",
               loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, fontsize=7.0)
    axB.text(-0.13, 1.05, "B", transform=axB.transAxes, fontsize=11.5, fontweight="bold")

    # Panel C: Four-Era Long-Run Persistence (1760-1911)
    eras = ["1_Qianlong", "2_Taiping_P1", "3_Taiping_P2", "4_LateQing"]
    elabs = ["1760–1798 (High Qing)", "1850–1859 (Taiping Phase I)", "1860–1864 (Taiping Phase II)", "1900–1911 (Late Qing)"]
    x = np.arange(4)

    def get_s(pgrp, col):
        return np.array([era[(era["era"] == e) & (era["pgrp"] == pgrp)][col].values[0] * 100 for e in eras])

    hn_civ = get_s("Hunan", "dufu_sh_han")
    ah_civ = get_s("Anhui", "dufu_sh_han")
    jz_civ = get_s("Jiangsu_Zhejiang", "dufu_sh_han")
    ha_mil = get_s("Hunan", "mil3_sh_han") + get_s("Anhui", "mil3_sh_han")

    w = 0.22
    axC.bar(x - w, hn_civ, width=w, color=C_NAVY, label="Hunan (Civil Summit, Dufu–Sidao)")
    axC.bar(x - w, ah_civ, width=w, bottom=hn_civ, color="#56B4E9", label="Anhui (Civil Summit, Dufu–Sidao)")
    axC.bar(x, jz_civ, width=w, color=C_AMBER, label="Jiangsu + Zhejiang (Civil Summit)")
    axC.bar(x + w, ha_mil, width=w, color=C_VERM, label="Hunan + Anhui (Senior Military, Rank ≤ 3a)")

    for i in range(4):
        axC.text(x[i] - w, hn_civ[i] + ah_civ[i] + 1.0, f"{hn_civ[i]+ah_civ[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_NAVY)
        axC.text(x[i], jz_civ[i] + 1.0, f"{jz_civ[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color="#9C6B00")
        axC.text(x[i] + w, ha_mil[i] + 1.0, f"{ha_mil[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_VERM)

    axC.set_xticks(x)
    axC.set_xticklabels(elabs, fontsize=8.4)
    axC.set_ylabel("Share of Han top officials (%)")
    axC.set_ylim(0, 52)
    axC.set_title("Long-Run Regional Reallocation and Post-War Lock-In Across Four Regimes (34 Full-Coverage Years)")
    axC.grid(axis="y", linestyle=":", alpha=0.45)
    axC.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD",
               loc="upper right", ncol=2, fontsize=7.5)
    axC.text(-0.06, 1.05, "C", transform=axC.transAxes, fontsize=11.5, fontweight="bold")

    save_both(fig, "fig2_summit_and_huibi")


def make_fig4_revelation_mechanisms():
    t4b = pd.read_csv(TAB / "tab4b_civil_parachuters_by_prov.csv")
    t3 = pd.read_csv(TAB / "tab3_incumbent_did_main.csv")
    v1 = pd.read_csv(TAB / "tab_v3_1b_attrition_and_bounds.csv")
    v2 = pd.read_csv(TAB / "tab_v3_2_incumbent_heterogeneity.csv")
    q1 = pd.read_csv(TAB / "tab_qje_1_incumbent_horserace.csv")
    s1c = pd.read_csv(TAB / "tab_s1_c_nationwide_and_huai.csv")

    def get_row(df_src, **cond):
        m = np.ones(len(df_src), dtype=bool)
        for k, v in cond.items():
            m &= (df_src[k] == v)
        r = df_src[m].iloc[0]
        se_col = "se_county" if "se_county" in df_src.columns else "se"
        p_col = "p_county" if "p_county" in df_src.columns else "p"
        return float(r["coef"]), float(r[se_col]), float(r[p_col])

    items = [
        ("Hunan Baseline (Main Panel)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="hn_p2"), C_NAVY),
        ("Hunan Zero-Attrition LOCF ITT\n(Full Horizon, N = 82,319)", *get_row(v1, spec="2_Full_LOCF_ITT_NegRank", term="hn_p2"), C_NAVY),
        ("Hunan High Zeng-Network Counties\n(Bai, Jia & Yang 2023: ties ≥ 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_high_p2"), C_VERM),
        ("Hunan Low/Zero Zeng Counties\n(Bai, Jia & Yang 2023: ties < 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_low_p2"), C_GRAY),
        ("Non-Hunan Zeng-Connected Counties\n(17 Other Provinces, Placebo)", *get_row(s1c, module="C1_National_TaipingRoute_Incumbent", outcome="neg_rank", spec="2_NonHunan_Zeng_vs_Hunan", term="nonhn_zeng_p2"), C_GRAY),
        ("Exact Taiping March-Route Counties\n(60 Battle-Route Counties)", *get_row(s1c, module="C1_National_TaipingRoute_Incumbent", outcome="neg_rank", spec="1_With_TaipingRoute_And_Controls", term="route_p2"), C_GRAY),
        ("Hunan Local Rank 6a–7a Entrants\n(Magistrates / Hanlin / Sec.)", *get_row(v2, panel="D_StartRank", subgroup="Local_Rank_6a_to_7a (n_HN=60)", outcome="neg_rank", term="hn_p2"), C_TEAL),
        ("Hunan Purchased Incumbents Only\n(Juanna/Jiansheng, n = 41)", *get_row(v2, panel="B_Channel", subgroup="Purchase_Only (n_HN=41)", outcome="neg_rank", term="hn_p2"), C_PLUM),
        ("Jiangsu–Zhejiang Occupied Core\n(Taiping Occupation Theater)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="jz_p2"), C_AMBER),
    ]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.2, 5.75), gridspec_kw={"width_ratios": [0.92, 1.28]})
    fig.subplots_adjust(wspace=0.66)

    # Panel A: Incumbents vs Civil Parachuters by Native Province
    n_ent = int(t4b["entrant_post1850"].sum())
    n_inc = int(t4b["incumbent_1850"].sum())
    t4b["prov_en"] = t4b["prov"].map(PROV_EN)
    top8 = t4b.sort_values("ent_share", ascending=False).head(8).iloc[::-1]
    y_pos = np.arange(len(top8))
    h = 0.36
    axA.barh(y_pos + h / 2, top8["ent_share"] * 100, height=h, color=C_VERM, label=f"Post-1850 Civil Parachuters (N = {n_ent})")
    axA.barh(y_pos - h / 2, top8["inc_share"] * 100, height=h, color=C_NAVY, alpha=0.86, label=f"1850 Civil Incumbents (N = {n_inc})")
    for idx_i, (_, r) in enumerate(top8.iterrows()):
        axA.text(r["ent_share"] * 100 + 0.45, idx_i + h / 2, f"{r['ent_share']*100:.1f}%", va="center", fontsize=6.9, fontweight="bold", color=C_VERM)
        axA.text(r["inc_share"] * 100 + 0.45, idx_i - h / 2, f"{r['inc_share']*100:.1f}%", va="center", fontsize=6.7, color=C_NAVY)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(top8["prov_en"], fontsize=8.2)
    axA.set_xlabel("Share of Han civil summit (Rank ≤ 3a, %)")
    axA.set_xlim(0, 26.5)
    axA.set_title("Wartime Civil Summit: Incumbents vs. Parachuters")
    axA.grid(axis="x", linestyle=":", alpha=0.45)
    axA.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD",
               loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=7.4)
    axA.text(-0.20, 1.05, "A", transform=axA.transAxes, fontsize=11.5, fontweight="bold")

    # Panel B: Forest Plot (Attrition, Networks & Channel Heterogeneity)
    y_f = np.arange(len(items))[::-1]
    axB.axvline(0, color="#333333", ls="--", lw=0.9)
    for yp, (lab, c, se, pv, col) in zip(y_f, items):
        ci = 1.96 * se
        axB.errorbar(c, yp, xerr=ci, fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=3.5, ms=6.0, zorder=4)
        star = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        txt = f"{c:+.3f}{star} (p={pv:.3f})" if pv >= 0.001 else f"{c:+.3f}*** (p<0.001)"
        axB.text(c, yp + 0.23, txt, ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold",
                 bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=5)

    axB.set_yticks(y_f)
    axB.set_yticklabels([x[0] for x in items], fontsize=7.4)
    axB.set_ylim(-0.6, len(items) - 0.1)
    axB.set_xlim(-0.55, 1.65)
    axB.set_xlabel("Phase II (1860–64) Rank Gain (−rank steps, 95% CI clustered by county)")
    axB.set_title("Incumbent Ascent: Networks, Attrition & Purchase")
    axB.grid(axis="x", linestyle=":", alpha=0.45)
    axB.text(-0.42, 1.05, "B", transform=axB.transAxes, fontsize=11.5, fontweight="bold")

    save_both(fig, "fig4_revelation_mechanisms")


def make_fig5_gatekeeping_and_visibility():
    t4a = pd.read_csv(TAB / "tab4a_hierarchical_gatekeeping.csv")
    t6 = pd.read_csv(TAB / "tab6a_cbdb_visibility_exact.csv")
    tp = t6[t6["window"] == "1850-1864"].copy()

    fig = plt.figure(figsize=(11.2, 8.0))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.96, 1.04], hspace=0.42, wspace=0.25)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    # Panel A: Hierarchical Gatekeeping Across Four Civil Tiers (1760-1912)
    tiers = [
        "1_Magistrate (Rank 7a)",
        "2_Prefect (Rank 4b)",
        "3_Intendant (Rank 4a)",
        "5_All_Civil_Summit (Rank<=3a)",
    ]
    tlabs = ["County Magistrate\n(Rank 7a)", "Prefect\n(Rank 4b)", "Circuit Intendant\n(Rank 4a)", "Han Civil Summit\n(Rank ≤ 3a)"]
    wins = ["1760-1798", "1850-1864", "1900-1912"]
    wcols = [C_NAVY, C_VERM, C_PLUM]
    wlabs = ["1760–1798 (High Qing)", "1850–1864 (Taiping War)", "1900–1912 (Late Qing)"]
    x = np.arange(len(tiers))
    w = 0.24
    for i, (win, col, lab) in enumerate(zip(wins, wcols, wlabs)):
        vals = [t4a[(t4a["tier"] == tr) & (t4a["window"] == win)]["han_purchase"].values[0] * 100 for tr in tiers]
        bars = axA.bar(x + (i - 1) * w, vals, width=w, color=col, label=lab)
        for j, (bar, v) in enumerate(zip(bars, vals)):
            axA.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    v_summit_tp = t4a[(t4a["tier"] == "5_All_Civil_Summit (Rank<=3a)") & (t4a["window"] == "1850-1864")]["han_purchase"].values[0] * 100
    axA.annotate(f"Wartime summit gate sealed:\nonly {v_summit_tp:.1f}% purchased at Han Rank ≤ 3a (1850–64)",
                 xy=(3.0, v_summit_tp + 2.5), xytext=(1.88, 24.5),
                 fontsize=7.6, fontweight="bold", color=C_VERM,
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_VERM, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.95))
    axA.set_xticks(x)
    axA.set_xticklabels(tlabs, fontsize=8.4)
    axA.set_ylabel("Purchased-qualification share (% Han)")
    axA.set_ylim(0, 34.5)
    axA.set_title("Hierarchical Gatekeeping: Venality at the Base, Merit at the Wartime Summit (1760–1912)")
    axA.grid(axis="y", linestyle=":", alpha=0.45)
    axA.legend(frameon=False, loc="upper right", ncol=3, fontsize=7.8)
    axA.text(-0.06, 1.05, "A", transform=axA.transAxes, fontsize=11.5, fontweight="bold")

    # Panels B & C: CBDB Independent Archival Visibility (1850-1864)
    tiers_v = ["3_Local(5a-7a)", "2_Mid(3b-4b)", "1_Top(<=3a)"]
    tlabs_v = ["Local Tier\n(Rank 5a–7a)", "Middle Tier\n(Rank 3b–4b)", "Executive Summit\n(Rank ≤ 3a)"]
    chans = ["Exam", "MilMerit", "Purchase"]
    ccols = [C_NAVY, C_TEAL, C_PLUM]
    clabs = ["Civil Examination (Jinshi/Juren)", "Military Merit / Recommendation", "Office Purchase (Juanna/Jiansheng)"]
    xv = np.arange(len(tiers_v))
    wv = 0.25

    for ax_sub, col_y, title, panel_lab, ymax in [
        (axB, "sinica", "Academia Sinica Imperial Archive Match (1850–64)", "B", 99),
        (axC, "wiki", "Chinese Wikipedia Historical Eminence (1850–64)", "C", 78),
    ]:
        for i, (ch, col, lab) in enumerate(zip(chans, ccols, clabs)):
            vals, lo_e, hi_e = [], [], []
            for tr in tiers_v:
                row = tp[(tp["tier"] == tr) & (tp["channel"] == ch)]
                if len(row):
                    p_val = float(row[col_y].values[0])
                    n_val = int(row["n"].values[0])
                    d_lo, d_hi = wilson_ci(p_val, n_val)
                    vals.append(p_val * 100)
                    lo_e.append(d_lo * 100)
                    hi_e.append(d_hi * 100)
                else:
                    vals.append(0.0)
                    lo_e.append(0.0)
                    hi_e.append(0.0)
            bars = ax_sub.bar(xv + (i - 1) * wv, vals, width=wv, color=col, label=lab,
                              yerr=[lo_e, hi_e], capsize=2.5, error_kw={"lw": 0.85, "ecolor": "#333333"})
            for bar, v, e_hi in zip(bars, vals, hi_e):
                y_txt = min(v + e_hi + 1.5, ymax - 5.2)
                ax_sub.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
        ax_sub.set_xticks(xv)
        ax_sub.set_xticklabels(tlabs_v, fontsize=8.0)
        ax_sub.set_ylabel("Exact (Name + Province) CBDB match (%)")
        ax_sub.set_ylim(0, ymax)
        ax_sub.set_title(title)
        ax_sub.grid(axis="y", linestyle=":", alpha=0.45)
        if panel_lab == "B":
            ax_sub.legend(frameon=False, loc="upper left", fontsize=7.3)
        ax_sub.text(-0.13, 1.05, panel_lab, transform=ax_sub.transAxes, fontsize=11.5, fontweight="bold")

    save_both(fig, "fig5_gatekeeping_and_visibility")


if __name__ == "__main__":
    print("Generating sequentially aligned Social Science History figures...")
    make_fig2_summit_and_huibi()
    make_fig4_revelation_mechanisms()
    make_fig5_gatekeeping_and_visibility()
    print("ALL 3 RE-PAIRED FIGURES SAVED!")
