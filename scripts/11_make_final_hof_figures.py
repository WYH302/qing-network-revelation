# -*- coding: utf-8 -*-
"""11_make_final_hof_figures.py
Unified top-journal figure suite for The History of the Family submission.
- Cohesive restrained academic palette across all 6 figures (no raw RGB primaries or rainbow colormaps).
- Pure black (#000000) typography everywhere; bold centered (a)/(b)/(c) subpanel titles.
- Moderate refined line widths (1.6-1.75 pt); zero cluttered callout boxes or occluding insets.
- Non-occluding terracotta-framed zoom-in inset in Figure 1(a) spotlighting the 1835-1868 Taiping cliff.
- Exports vector PDF + 300 DPI PNG, lossless LZW TIFF, and high-quality JPEG.
"""
from __future__ import annotations

import math
import warnings
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("QING_HEROES_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "03_analysis_data"
TAB = ROOT / "05_outputs" / "tables"
RAW_QC = ROOT / "01_raw_data" / "qing_collapse" / "QingCollapse-main" / "QingDatasets"

OUT_OUT = ROOT / "05_outputs" / "figures"
OUT_TEX = ROOT / "06_paper_hof" / "figures"
OUT_SUB = ROOT / "08_submission_hof" / "05_Figures_300DPI"
for d in (OUT_OUT, OUT_TEX, OUT_SUB):
    d.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#000000",
    "axes.labelsize": 8.4,
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "legend.fontsize": 7.4,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.78,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Unified restrained academic palette (Nature / QJE / JEH aesthetic)
C_NAVY = "#1B4F72"
C_TERRA = "#B84A39"
C_TEAL = "#2A7B6F"
C_OCHRE = "#C48B28"
C_STEEL = "#6FA3C7"
C_PLUM = "#7E5577"
C_SLATE = "#7A848E"
C_LIGHT = "#D5DCE2"
BLACK = "#000000"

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


def save_all(fig: plt.Figure, stem: str, fig_num: int):
    pdf_tex = OUT_TEX / f"{stem}.pdf"
    pdf_out = OUT_OUT / f"{stem}.pdf"
    png_out = OUT_OUT / f"{stem}.png"
    pdf_sub = OUT_SUB / f"Figure_{fig_num}.pdf"
    png_sub = OUT_SUB / f"Figure_{fig_num}.png"
    tiff_sub = OUT_SUB / f"Figure_{fig_num}.tiff"
    jpg_sub = OUT_SUB / f"Figure_{fig_num}.jpg"

    for p in (pdf_tex, pdf_out, pdf_sub):
        fig.savefig(p, bbox_inches="tight", facecolor="white")
    for p in (png_out, png_sub):
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    with Image.open(png_sub) as im:
        rgb = im.convert("RGB")
        rgb.save(tiff_sub, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
        rgb.save(jpg_sub, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))
    print(f"  [OK] Figure {fig_num} ({stem}) exported to PDF/PNG/TIFF/JPG")


# =========================================================================
# FIGURE 1: Macro Structural Crisis (with 1835-1868 Zoom-in Inset) & Stagnation
# =========================================================================
def make_fig1():
    pop = pd.read_csv(RAW_QC / "clio_pop_data.csv")
    pop = pop[(pop["Year"] >= 1700) & (pop["Year"] <= 1912)].dropna(subset=["Data"]).copy()
    pop["pop_m"] = pd.to_numeric(pop["Data"], errors="coerce") / 1000.0

    fisc = pd.read_csv(RAW_QC / "qing_fiscal_balance.csv")
    fisc = fisc[(fisc["Year"] >= 1700) & (fisc["Year"] <= 1912)].dropna(subset=["Balance"]).copy()
    fisc["bal_m"] = pd.to_numeric(fisc["Balance"], errors="coerce") / 1000.0

    spd = pd.read_csv(TAB / "tab1_civil_mobility_windows.csv")
    wins = ["1760–1798\n(High Qing)", "1850–1864\n(Taiping War)", "1900–1912\n(Late Qing)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.05), gridspec_kw={"width_ratios": [1.44, 1.0, 1.04]})
    fig.subplots_adjust(wspace=0.52)

    # (a) Macro Demographic & Fiscal Stress + Zoom-in Inset (1830-1870)
    ax = axes[0]
    for a, b, col in [(1760, 1798, "#EBF2F7"), (1850, 1864, "#F8ECEA"), (1900, 1912, "#F1EDF2")]:
        ax.axvspan(a, b, color=col, alpha=0.85, zorder=0)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")

    l1 = ax.plot(pop["Year"], pop["pop_m"], color=C_NAVY, lw=1.7, marker="o", ms=3.0, label="Population (M, left)")
    ax.set_ylabel("Population (millions)", color=BLACK)
    ax.tick_params(axis="y", colors=BLACK)
    ax.set_ylim(100, 505)
    ax.set_xlim(1692, 1918)
    ax.set_xlabel("Year", color=BLACK)
    ax.set_title("(a) Macro Demographic and Fiscal Stress", pad=8, color=BLACK, fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(BLACK)
    ax2.grid(False)
    l2 = ax2.plot(fisc["Year"], fisc["bal_m"], color=C_TERRA, lw=1.6, ls="--", marker="s", ms=2.8, label="Fiscal balance (M taels, right)")
    ax2.axhline(0, color="#666666", lw=0.65, ls=":")
    ax2.set_ylabel("Central fiscal balance (M taels)", color=BLACK, labelpad=6)
    ax2.tick_params(axis="y", colors=BLACK)
    ax2.set_ylim(-100, 38)

    # Subtle terracotta highlight rectangle on Taiping crisis window (1835-1870)
    rect = Rectangle((1835, 345), 35, 80, linewidth=0.95, edgecolor=C_TERRA, facecolor="none", ls="-", zorder=4)
    ax.add_patch(rect)

    # Non-occluding zoom-in inset strictly in x=[1700, 1763] open sky (zero occlusion of 1768 fiscal peak!)
    axins = ax.inset_axes([0.055, 0.57, 0.275, 0.34])
    pop_z = pop[(pop["Year"] >= 1825) & (pop["Year"] <= 1875)]
    fisc_z = fisc[(fisc["Year"] >= 1825) & (fisc["Year"] <= 1875)]
    axins.axvspan(1850, 1864, color="#F8ECEA", alpha=0.85, zorder=0)
    axins.plot(pop_z["Year"], pop_z["pop_m"], color=C_NAVY, lw=1.35, marker="o", ms=2.2)
    axins.set_xlim(1828, 1872)
    axins.set_ylim(345, 425)
    axins.set_xticks([1830, 1850, 1870])
    axins.set_yticks([360, 410])
    axins.tick_params(axis="both", labelsize=5.7, colors=BLACK, pad=1.2, length=2.0)
    axins.set_title("Zoom: 1830–70", fontsize=6.2, fontweight="bold", color=BLACK, pad=2)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C_TERRA)
        sp.set_linewidth(0.85)
    axins2 = axins.twinx()
    axins2.plot(fisc_z["Year"], fisc_z["bal_m"], color=C_TERRA, lw=1.2, ls="--", marker="s", ms=1.9)
    axins2.axhline(0, color="#777777", lw=0.45, ls=":")
    axins2.set_ylim(-55, 18)
    axins2.set_yticks([-40, 0])
    axins2.tick_params(labelsize=5.5, colors=BLACK, pad=1.2, length=2.0)
    for sp in axins2.spines.values():
        sp.set_edgecolor(C_TERRA)
        sp.set_linewidth(0.85)

    ax.text(1779, 476, "High\nQing", ha="center", fontsize=6.4, color=BLACK, fontweight="bold")
    ax.text(1857, 476, "Taiping", ha="center", fontsize=6.7, color=BLACK, fontweight="bold")
    ax.text(1906, 476, "Late\nQing", ha="center", fontsize=6.4, color=BLACK, fontweight="bold")

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True,
              facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.9)

    # (b) Declining Substantive Civil Mobility
    ax = axes[1]
    x = np.arange(3)
    w = 0.35
    y_up = spd["share_net_rise"].values * 100
    e_up = spd["se_net_rise"].values * 196
    y_jp = spd["share_jump15"].values * 100
    e_jp = spd["se_jump15"].values * 196

    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")
    b1 = ax.bar(x - w / 2, y_up, width=w, color=C_NAVY, label="Any net rank rise",
                yerr=e_up, capsize=2.4, error_kw={"lw": 0.85, "ecolor": BLACK})
    b2 = ax.bar(x + w / 2, y_jp, width=w, color=C_OCHRE, label="Leapfrog (≥1.5 grades)",
                yerr=e_jp, capsize=2.4, error_kw={"lw": 0.85, "ecolor": BLACK})
    for bars, vals, errs in [(b1, y_up, e_up), (b2, y_jp, e_jp)]:
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.55, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLACK)
    ax.set_xticks(x)
    ax.set_xticklabels(wins, fontsize=7.4, color=BLACK)
    ax.set_ylabel("Multi-year civil officials (%)", color=BLACK)
    ax.set_ylim(0, 29.0)
    ax.set_title("(b) Declining Civil Mobility", pad=8, color=BLACK, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)

    # (c) Rising Brevet & Symbolic Inflation
    ax = axes[2]
    y_br = spd["row_brevet_higher"].values * 100
    y_ho = spd["row_honors"].values * 100
    y_ac = spd["row_acting"].values * 100

    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")
    b1 = ax.bar(x - 0.27, y_br, width=0.25, color=C_TEAL, label="Brevet > duty rank")
    b2 = ax.bar(x, y_ho, width=0.25, color=C_PLUM, label="Imperial honors")
    b3 = ax.bar(x + 0.27, y_ac, width=0.25, color=C_SLATE, label="Acting appointment")
    for idx_b, (bars, vals) in enumerate([(b1, y_br), (b2, y_ho), (b3, y_ac)]):
        for j, (bar, v) in enumerate(zip(bars, vals)):
            extra = 0.11 if (idx_b == 1 and j == 1) else 0.0
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.035 + extra, f"{v:.2f}%",
                    ha="center", va="bottom", fontsize=6.4, color=BLACK)
    ax.set_xticks(x)
    ax.set_xticklabels(wins, fontsize=7.4, color=BLACK)
    ax.set_ylabel("Civil administrative postings (%)", color=BLACK)
    ax.set_ylim(0, 1.88)
    ax.set_title("(c) Brevet and Symbolic Inflation", pad=8, color=BLACK, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=7.1)

    save_all(fig, "fig1_macro_and_stagnation", 1)


# =========================================================================
# FIGURE 2: Two-Phase Summit Switch, Huibi Spillover, & Long-Run Lock-In
# =========================================================================
def make_fig2():
    ann = pd.read_csv(TAB / "fig2_annual_summit_series.csv")
    era = pd.read_csv(TAB / "tab2a_era_regional_shares.csv")
    tp = ann[ann["year"].between(1850, 1864)].copy()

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

    fig = plt.figure(figsize=(11.2, 7.9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 0.96], hspace=0.46, wspace=0.25)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # (a) Empire-Wide Two-Phase Switch (clean minimal annotations, no colliding boxes)
    axA.axvspan(1851, 1859.5, color="#EDF4F2", alpha=0.80, zorder=0)
    axA.axvspan(1859.5, 1864.5, color="#F8ECEA", alpha=0.80, zorder=0)
    axA.axvline(1859.5, color="#444444", ls="--", lw=0.9)
    axA.plot(tp["year"], tp["dufu_banner_sh"] * 100, color=C_TEAL, lw=1.75, marker="o", ms=4.0, label="Bannermen (% of all execs)")
    axA.plot(tp["year"], tp["dufu_hunan_sh_han"] * 100, color=C_NAVY, lw=1.75, marker="s", ms=4.0, label="Hunan (% of Han execs)")
    axA.plot(tp["year"], tp["dufu_jz_sh_han"] * 100, color=C_OCHRE, lw=1.6, ls="-.", marker="^", ms=3.9, label="Jiangsu & Zhejiang (% of Han)")

    axA.text(1855.2, 60.5, "Phase I: Retrenchment", ha="center", va="top", fontsize=7.3, fontweight="bold", color=BLACK)
    axA.text(1862.0, 60.5, "Phase II: Switch", ha="center", va="top", fontsize=7.3, fontweight="bold", color=BLACK)
    axA.annotate("48.1% (1856)", xy=(1856, 48.8), xytext=(1856, 53.5), ha="center",
                 fontsize=6.9, fontweight="bold", color=BLACK,
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.75))
    axA.annotate("31.2% (1862)", xy=(1862, 32.0), xytext=(1862.1, 39.2), ha="center",
                 fontsize=6.9, fontweight="bold", color=BLACK,
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.75))
    axA.text(1863.9, 8.6, "12.9%", ha="right", fontsize=6.8, fontweight="bold", color=BLACK)

    axA.set_xlim(1849.6, 1864.5)
    axA.set_ylim(0, 64)
    axA.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    axA.set_xlabel("Year (1853 edition absent)", color=BLACK)
    axA.set_ylabel("Share of provincial executives (%)", color=BLACK)
    axA.set_title("(a) Empire-Wide Two-Phase Switch (1850–1864)", pad=8, color=BLACK, fontweight="bold")
    axA.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    axA.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
               loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2, fontsize=7.0)

    # (b) War Theater vs. 11 Non-War Provinces (clean, ZERO overlapping boxes!)
    axB.axvspan(1859.5, 1864.5, color="#F8ECEA", alpha=0.75, zorder=0)
    w_s = th_df[th_df["th"] == "war"].sort_values("year")
    nw_s = th_df[th_df["th"] == "nonwar"].sort_values("year")
    axB.plot(w_s["year"], w_s["ban"], color=C_TERRA, marker="o", lw=1.7, ms=3.8, ls="-", label="Bannermen — 7 War Provs")
    axB.plot(nw_s["year"], nw_s["ban"], color=C_TERRA, marker="s", lw=1.55, ms=3.6, ls="--", alpha=0.85, label="Bannermen — 11 Non-War")
    axB.plot(w_s["year"], w_s["hn"], color=C_NAVY, marker="^", lw=1.7, ms=4.0, ls="-", label="Hunan (% Han) — 7 War Provs")
    axB.plot(nw_s["year"], nw_s["hn"], color=C_TEAL, marker="D", lw=1.55, ms=3.6, ls="--", label="Hunan (% Han) — 11 Non-War")
    axB.axvline(1859.5, color="#444444", ls="--", lw=0.9)

    axB.text(1854.6, 59.5, "Phase I (All 18 Provs)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=BLACK)
    axB.text(1862.0, 59.5, "Phase II", ha="center", va="top", fontsize=7.2, fontweight="bold", color=BLACK)
    axB.text(1864.15, 26.8, "25.8%", ha="left", va="center", fontsize=6.8, fontweight="bold", color=BLACK)
    axB.text(1864.15, 10.6, "10.8%", ha="left", va="center", fontsize=6.8, fontweight="bold", color=BLACK)
    axB.text(1856.0, 53.5, "52.2%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=BLACK)

    axB.set_xlim(1849.6, 1865.6)
    axB.set_ylim(0, 63)
    axB.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    axB.set_xlabel("Year (0 Hunan execs in Hunan under huibi)", color=BLACK)
    axB.set_ylabel("Share of provincial executives (%)", color=BLACK)
    axB.set_title("(b) War Theater vs. 11 Non-War Provinces", pad=8, color=BLACK, fontweight="bold")
    axB.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    axB.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
               loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2, fontsize=7.0)

    # (c) Long-Run Regional Reallocation Across Four Regimes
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
    axC.bar(x - w, ah_civ, width=w, bottom=hn_civ, color=C_STEEL, label="Anhui (Civil Summit, Dufu–Sidao)")
    axC.bar(x, jz_civ, width=w, color=C_OCHRE, label="Jiangsu + Zhejiang (Civil Summit)")
    axC.bar(x + w, ha_mil, width=w, color=C_TERRA, label="Hunan + Anhui (Senior Military, Rank ≤ 3a)")

    for i in range(4):
        axC.text(x[i] - w, hn_civ[i] + ah_civ[i] + 1.0, f"{hn_civ[i]+ah_civ[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color=BLACK)
        axC.text(x[i], jz_civ[i] + 1.0, f"{jz_civ[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color=BLACK)
        axC.text(x[i] + w, ha_mil[i] + 1.0, f"{ha_mil[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color=BLACK)

    axC.set_xticks(x)
    axC.set_xticklabels(elabs, fontsize=8.3, color=BLACK)
    axC.set_ylabel("Share of Han top officials (%)", color=BLACK)
    axC.set_ylim(0, 52)
    axC.set_title("(c) Long-Run Regional Reallocation and Post-War Lock-In (34 Full-Coverage Years)", pad=8, color=BLACK, fontweight="bold")
    axC.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    axC.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
               loc="upper right", ncol=2, fontsize=7.4)

    save_all(fig, "fig2_summit_and_huibi", 2)


# =========================================================================
# FIGURE 3: Incumbent Panel Event Study & Exact 18-Province Fisher RI
# =========================================================================
def make_fig3():
    es = pd.read_csv(TAB / "fig3a_incumbent_event_study.csv")
    ri = pd.read_csv(TAB / "fig3b_incumbent_ri_18provs.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # (a) Event Study
    ax = axes[0]
    hn = es[(es["group"] == "Hunan") & (es["outcome"] == "jump15")].sort_values("year")
    jz = es[(es["group"] == "Jiangsu_Zhejiang") & (es["outcome"] == "jump15")].sort_values("year")

    ax.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    ax.axhline(0, color="#444444", lw=0.75)
    ax.axvline(1853.5, color=C_TERRA, ls="--", lw=0.95)
    ax.text(1853.75, 40.8, "1854: Xiang Army\ncounteroffensive", fontsize=7.2, color=BLACK, fontweight="bold", va="top")

    ax.fill_between(hn["year"], (hn["coef"] - 1.96 * hn["se"]) * 100, (hn["coef"] + 1.96 * hn["se"]) * 100, color=C_NAVY, alpha=0.14)
    ax.plot(hn["year"], hn["coef"] * 100, color=C_NAVY, lw=1.75, marker="o", ms=4.2, label="Hunan 1850 incumbents (Mobilization core)")

    ax.fill_between(jz["year"], (jz["coef"] - 1.96 * jz["se"]) * 100, (jz["coef"] + 1.96 * jz["se"]) * 100, color=C_OCHRE, alpha=0.14)
    ax.plot(jz["year"], jz["coef"] * 100, color=C_OCHRE, lw=1.6, ls="--", marker="^", ms=4.1, label="Jiangsu & Zhejiang incumbents (Occupied)")

    ax.set_xlim(1849.6, 1864.4)
    ax.set_ylim(-12.5, 43.5)
    ax.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    ax.set_xlabel("Year (1850 reference; 1863 excluded)", color=BLACK)
    ax.set_ylabel("Multi-grade leapfrog probability (pp, Δrank ≥ 1.5)", color=BLACK)
    ax.set_title("(a) Incumbent Leapfrogging: Mobilization vs. Occupation", pad=8, color=BLACK, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", loc="lower right", fontsize=7.1)

    # (b) 18-Province Exact RI
    ax = axes[1]
    ri_j = ri[ri["outcome"] == "jump15"].sort_values("p2_coef", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ri_j))
    bar_cols = [
        C_NAVY if p == "Hunan" else
        C_STEEL if p == "Anhui" else
        C_OCHRE if p in ("Jiangsu", "Zhejiang") else
        C_LIGHT for p in ri_j["province_en"]
    ]
    ax.grid(axis="x", linestyle=":", alpha=0.38, color="#888888")
    ax.barh(y_pos, ri_j["p2_coef"] * 100, color=bar_cols, edgecolor="#333333", linewidth=0.42, height=0.72)
    ax.axvline(0, color=BLACK, lw=0.75)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ri_j["province_en"], fontsize=7.5, color=BLACK)
    ax.set_xlabel("Phase II (1860–1864) leapfrog DID coefficient (pp)", color=BLACK)
    ax.set_title("(b) Exact 18-Province Randomization Inference", pad=8, color=BLACK, fontweight="bold")
    hn_val = float(ri_j.loc[ri_j["province_en"] == "Hunan", "p2_coef"].values[0]) * 100
    ax.text(hn_val + 0.55, 17, "#1/18\n(p = 0.056)", va="center", ha="left", fontsize=7.0, fontweight="bold", color=BLACK)
    ax.set_xlim(-13.5, 22.5)

    save_all(fig, "fig3_incumbent_event_study", 3)


# =========================================================================
# FIGURE 4: Lateral Civil Parachuters & Mechanism Decomposition Forest Plot
# =========================================================================
def make_fig4():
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

    # Disciplined 3-tone academic coding: Terracotta (focal positive), Navy (purchased penalty), Slate (null/placebo)
    items = [
        ("Hunan Baseline (Main Panel)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="hn_p2"), C_TERRA),
        ("Hunan Zero-Attrition LOCF ITT\n(Full Horizon, N = 82,319)", *get_row(v1, spec="2_Full_LOCF_ITT_NegRank", term="hn_p2"), C_TERRA),
        ("Hunan High Zeng-Network Counties\n(Bai, Jia, & Yang 2023: ties ≥ 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_high_p2"), C_TERRA),
        ("Hunan Low/Zero Zeng Counties\n(Bai, Jia, & Yang 2023: ties < 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_low_p2"), C_SLATE),
        ("Non-Hunan Zeng-Connected Counties\n(17 Other Provinces, Placebo)", *get_row(s1c, module="C1_National_TaipingRoute_Incumbent", outcome="neg_rank", spec="2_NonHunan_Zeng_vs_Hunan", term="nonhn_zeng_p2"), C_SLATE),
        ("Exact Taiping March-Route Counties\n(60 Battle-Route Counties)", *get_row(s1c, module="C1_National_TaipingRoute_Incumbent", outcome="neg_rank", spec="1_With_TaipingRoute_And_Controls", term="route_p2"), C_SLATE),
        ("Hunan Local Rank 6a–7a Entrants\n(Magistrates / Hanlin / Sec.)", *get_row(v2, panel="D_StartRank", subgroup="Local_Rank_6a_to_7a (n_HN=60)", outcome="neg_rank", term="hn_p2"), C_TERRA),
        ("Hunan Purchased Incumbents Only\n(Juanna/Jiansheng, n = 41)", *get_row(v2, panel="B_Channel", subgroup="Purchase_Only (n_HN=41)", outcome="neg_rank", term="hn_p2"), C_NAVY),
        ("Jiangsu–Zhejiang Occupied Core\n(Taiping Occupation Theater)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="jz_p2"), C_SLATE),
    ]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.2, 5.75), gridspec_kw={"width_ratios": [0.92, 1.28]})
    fig.subplots_adjust(wspace=0.66)

    # (a) Incumbents vs Civil Parachuters
    n_ent = int(t4b["entrant_post1850"].sum())
    n_inc = int(t4b["incumbent_1850"].sum())
    t4b["prov_en"] = t4b["prov"].map(PROV_EN)
    top8 = t4b.sort_values("ent_share", ascending=False).head(8).iloc[::-1]
    y_pos = np.arange(len(top8))
    h = 0.36
    axA.grid(axis="x", linestyle=":", alpha=0.38, color="#888888")
    axA.barh(y_pos + h / 2, top8["ent_share"] * 100, height=h, color=C_TERRA, label=f"Post-1850 Civil Parachuters (N = {n_ent})")
    axA.barh(y_pos - h / 2, top8["inc_share"] * 100, height=h, color=C_NAVY, alpha=0.90, label=f"1850 Civil Incumbents (N = {n_inc})")
    for idx_i, (_, r) in enumerate(top8.iterrows()):
        axA.text(r["ent_share"] * 100 + 0.45, idx_i + h / 2, f"{r['ent_share']*100:.1f}%", va="center", fontsize=6.9, fontweight="bold", color=BLACK)
        axA.text(r["inc_share"] * 100 + 0.45, idx_i - h / 2, f"{r['inc_share']*100:.1f}%", va="center", fontsize=6.7, color=BLACK)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(top8["prov_en"], fontsize=8.2, color=BLACK)
    axA.set_xlabel("Share of Han civil summit (Rank ≤ 3a, %)", color=BLACK)
    axA.set_xlim(0, 26.5)
    axA.set_title("(a) Civil Summit: Incumbents vs. Parachuters", pad=8, color=BLACK, fontweight="bold")
    axA.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
               loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, fontsize=7.4)

    # (b) Forest Plot (Pure black labels + restrained 3-tone coding)
    y_f = np.arange(len(items))[::-1]
    axB.grid(axis="x", linestyle=":", alpha=0.38, color="#888888")
    axB.axvline(0, color=BLACK, ls="--", lw=0.85)
    for yp, (lab, c, se, pv, col) in zip(y_f, items):
        ci = 1.96 * se
        axB.errorbar(c, yp, xerr=ci, fmt="o", color=col, ecolor=col, elinewidth=1.55, capsize=3.2, ms=5.4, zorder=4)
        star = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        txt = f"{c:+.3f}{star} (p = {pv:.3f})" if pv >= 0.001 else f"{c:+.3f}*** (p < 0.001)"
        axB.text(c, yp + 0.24, txt, ha="center", va="bottom", fontsize=6.7, color=BLACK, fontweight="bold",
                 bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=5)

    axB.set_yticks(y_f)
    axB.set_yticklabels([x[0] for x in items], fontsize=7.4, color=BLACK)
    axB.set_ylim(-0.6, len(items) - 0.1)
    axB.set_xlim(-0.66, 1.65)
    axB.set_xlabel("Phase II (1860–1864) rank gain (−rank steps, 95% CI)", color=BLACK)
    axB.set_title("(b) Incumbent Ascent: Networks, Attrition, and Purchase", pad=8, color=BLACK, fontweight="bold")

    save_all(fig, "fig4_revelation_mechanisms", 4)


# =========================================================================
# FIGURE 5: Hierarchical Gatekeeping & Independent CBDB Visibility
# =========================================================================
def make_fig5():
    t4a = pd.read_csv(TAB / "tab4a_hierarchical_gatekeeping.csv")
    t6 = pd.read_csv(TAB / "tab6a_cbdb_visibility_exact.csv")
    tp = t6[t6["window"] == "1850-1864"].copy()

    fig = plt.figure(figsize=(11.2, 7.9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.96, 1.04], hspace=0.42, wspace=0.25)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    # (a) Hierarchical Gatekeeping
    tiers = [
        "1_Magistrate (Rank 7a)",
        "2_Prefect (Rank 4b)",
        "3_Intendant (Rank 4a)",
        "5_All_Civil_Summit (Rank<=3a)",
    ]
    tlabs = ["County Magistrate\n(Rank 7a)", "Prefect\n(Rank 4b)", "Circuit Intendant\n(Rank 4a)", "Han Civil Summit\n(Rank ≤ 3a)"]
    wins = ["1760-1798", "1850-1864", "1900-1912"]
    wcols = [C_NAVY, C_TERRA, C_PLUM]
    wlabs = ["1760–1798 (High Qing)", "1850–1864 (Taiping War)", "1900–1912 (Late Qing)"]
    x = np.arange(len(tiers))
    w = 0.24
    axA.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    for i, (win, col, lab) in enumerate(zip(wins, wcols, wlabs)):
        vals = [t4a[(t4a["tier"] == tr) & (t4a["window"] == win)]["han_purchase"].values[0] * 100 for tr in tiers]
        bars = axA.bar(x + (i - 1) * w, vals, width=w, color=col, label=lab)
        for bar, v in zip(bars, vals):
            axA.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BLACK)

    v_summit_tp = t4a[(t4a["tier"] == "5_All_Civil_Summit (Rank<=3a)") & (t4a["window"] == "1850-1864")]["han_purchase"].values[0] * 100
    axA.annotate(f"Wartime summit sealed ({v_summit_tp:.1f}%)",
                 xy=(3.0, v_summit_tp + 2.6), xytext=(2.48, 22.8), ha="center",
                 fontsize=7.5, fontweight="bold", color=BLACK,
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.85))

    axA.set_xticks(x)
    axA.set_xticklabels(tlabs, fontsize=8.3, color=BLACK)
    axA.set_ylabel("Purchased-qualification share (% Han)", color=BLACK)
    axA.set_ylim(0, 34.5)
    axA.set_title("(a) Hierarchical Gatekeeping Across Four Civil Tiers (1760–1912)", pad=8, color=BLACK, fontweight="bold")
    axA.legend(frameon=False, loc="upper right", ncol=3, fontsize=7.6)

    # (b) & (c) Independent CBDB Visibility
    tiers_v = ["3_Local(5a-7a)", "2_Mid(3b-4b)", "1_Top(<=3a)"]
    tlabs_v = ["Local Tier\n(Rank 5a–7a)", "Middle Tier\n(Rank 3b–4b)", "Executive Summit\n(Rank ≤ 3a)"]
    chans = ["Exam", "MilMerit", "Purchase"]
    ccols = [C_NAVY, C_TEAL, C_PLUM]
    clabs = ["Civil Examination (Jinshi/Juren)", "Military Merit / Recommendation", "Office Purchase (Juanna/Jiansheng)"]
    xv = np.arange(len(tiers_v))
    wv = 0.25

    for ax_sub, col_y, title, ymax, show_leg in [
        (axB, "sinica", "(b) Academia Sinica Archive Match (1850–1864)", 99, True),
        (axC, "wiki", "(c) Chinese Wikipedia Eminence (1850–1864)", 78, False),
    ]:
        ax_sub.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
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
                              yerr=[lo_e, hi_e], capsize=2.4, error_kw={"lw": 0.8, "ecolor": BLACK})
            for bar, v, e_hi in zip(bars, vals, hi_e):
                y_txt = min(v + e_hi + 1.8, ymax - 5.0)
                ax_sub.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{v:.1f}%",
                            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=BLACK)
        ax_sub.set_xticks(xv)
        ax_sub.set_xticklabels(tlabs_v, fontsize=8.0, color=BLACK)
        ax_sub.set_ylabel("Exact (Name + Province) CBDB match (%)", color=BLACK)
        ax_sub.set_ylim(0, ymax)
        ax_sub.set_title(title, pad=8, color=BLACK, fontweight="bold")
        if show_leg:
            ax_sub.legend(frameon=False, loc="upper left", fontsize=7.2)

    save_all(fig, "fig5_gatekeeping_and_visibility", 5)


# =========================================================================
# FIGURE 6: Birth-Cohort Reveal vs. Make & Exact 153-Pair Fisher RI
# =========================================================================
def make_fig6():
    ev = pd.read_csv(TAB / "tab_v3_5b_cbdb_decade_event_study.csv")
    ri = pd.read_csv(TAB / "fig6b_cbdb_153pair_ri.csv")
    sin_ev = ev[ev["outcome"] == "sh_n_sin"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.25)

    # (a) 1720s-1880s Birth-Cohort Shares
    ax1.axvspan(1806, 1835, color="#EBF2F7", alpha=0.85, zorder=0)
    ax1.axvspan(1835, 1845, color="#EFEFEF", alpha=0.85, zorder=0)
    ax1.axvspan(1845, 1865, color="#F8ECEA", alpha=0.85, zorder=0)
    ax1.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")

    for grp, col, mk, ls, lab in [
        ("Hunan", C_NAVY, "o", "-", "Hunan (Xiang mobilization)"),
        ("Anhui", C_TERRA, "s", "-", "Anhui (Huai mobilization)"),
        ("Jiangsu_Zhejiang", C_OCHRE, "^", "--", "Jiangsu & Zhejiang (Occupied core)"),
    ]:
        s = sin_ev[sin_ev["group"] == grp].sort_values("decade")
        ax1.plot(s["decade"], s["raw_group_share"] * 100, color=col, marker=mk, lw=1.7, ms=4.1, ls=ls, label=lab)

    ax1.text(1820.5, 49.8, "Reveal\n(1810–1839)", ha="center", va="top", fontsize=7.0, color=BLACK, fontweight="bold")
    ax1.text(1840.0, 41.2, "1840s", ha="center", va="top", fontsize=6.6, color=BLACK, fontweight="bold")
    ax1.text(1855.5, 49.8, "Make\n(1850–1869)", ha="center", va="top", fontsize=7.0, color=BLACK, fontweight="bold")

    ax1.annotate("Hunan: 20.2%", xy=(1820, 20.4), xytext=(1766, 22.8), ha="center",
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.8),
                 fontsize=7.0, color=BLACK, fontweight="bold")
    ax1.annotate("Anhui: 13.3%", xy=(1830, 12.8), xytext=(1830, 3.6), ha="center",
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.8),
                 fontsize=7.0, color=BLACK, fontweight="bold")

    ax1.set_xlim(1715, 1886)
    ax1.set_ylim(0, 52.5)
    ax1.set_xticks(range(1720, 1890, 20))
    ax1.set_xlabel("Birth decade (independent CBDB figures, 1720–1889)", color=BLACK)
    ax1.set_ylabel("Share of Academia Sinica figures (%)", color=BLACK)
    ax1.set_title("(a) Birth-Cohort Test: Reveal vs. Make (1720–1889)", pad=8, color=BLACK, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2)

    # (b) Exact 153-Pair RI Histogram (ZERO overlap with bars or vertical line!)
    vals = ri["pair_reveal_minus_make"].values * 100
    ha_val = float(ri.loc[ri["is_anhui_hunan"] == 1, "pair_reveal_minus_make"].iloc[0]) * 100
    ax2.grid(axis="y", linestyle=":", alpha=0.38, color="#888888")
    ax2.hist(vals, bins=22, color=C_LIGHT, edgecolor="#555555", linewidth=0.55, alpha=0.92, label="All 153 province pairs")
    ax2.axvline(0, color="#555555", ls=":", lw=0.85)
    ax2.axvline(ha_val, color=C_TERRA, lw=1.9, label=f"(Anhui, Hunan): +{ha_val:.2f} pp")
    ax2.annotate("(Anhui, Hunan)\n#1 / 153 (p = 0.0065)",
                 xy=(ha_val - 0.08, 12.2), xytext=(6.25, 20.6), ha="right",
                 arrowprops=dict(arrowstyle="->", color=BLACK, lw=0.85),
                 fontsize=6.7, color=BLACK, fontweight="bold")
    ax2.set_xlim(-8.4, 7.6)
    ax2.set_ylim(0, 26.5)
    ax2.set_xlabel("Pair-average (Reveal − Make) DID estimate (pp)", color=BLACK)
    ax2.set_ylabel("Number of province pairs (total = 153)", color=BLACK)
    ax2.set_title("(b) Exact 153-Pair Randomization Inference", pad=8, color=BLACK, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.1)

    save_all(fig, "fig6_cbdb_make_vs_reveal", 6)


if __name__ == "__main__":
    print("Building unified publication-grade figures (Figures 1-6)...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("ALL 6 FIGURES BUILT & EXPORTED!")
