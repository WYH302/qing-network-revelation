# -*- coding: utf-8 -*-
"""
06_make_v3_figures.py
=====================
Generates V3 upgraded Figure 6 (1720-1889 extended CBDB birth-cohort Reveal vs. Make with 1840s transition)
and brand-new Figure 7 (QJE Network / Attrition / Channel Forest Plot + Empire-Wide War vs Non-War Theater Switch).
Saves vector PDF + 300 DPI PNG to both 05_outputs/figures/ and 06_paper/figures/.
"""

import warnings
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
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
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#7F7F7F"

PROVS_18 = {
    "直隶", "江苏", "安徽", "山西", "山东", "河南", "陕西", "甘肃",
    "浙江", "江西", "湖北", "湖南", "四川", "福建", "广东", "广西", "云南", "贵州",
}
WAR_7 = {"广西", "湖南", "湖北", "江西", "安徽", "江苏", "浙江"}


def save_both(fig, stem: str):
    for d in [FIG1, FIG2]:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved {stem}.pdf/.png")


def make_fig6_v3():
    ev = pd.read_csv(TAB / "tab_v3_5b_cbdb_decade_event_study.csv")
    ri = pd.read_csv(TAB / "fig6b_cbdb_153pair_ri.csv")
    sin_ev = ev[ev["outcome"] == "sh_n_sin"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.26)

    # Panel A: 1720s-1880s Birth-Cohort Shares (with 1840s transition clearly shaded gray)
    ax1.axvspan(1806, 1835, color="#DCEBF7", alpha=0.55, zorder=0)
    ax1.axvspan(1835, 1845, color="#EBEBEB", alpha=0.65, zorder=0)
    ax1.axvspan(1845, 1865, color="#FCE4D6", alpha=0.55, zorder=0)

    for grp, col, mk, ls, lab in [
        ("Hunan", C_BLUE, "o", "-", "Hunan (Xiang mobilization)"),
        ("Anhui", C_VERM, "s", "-", "Anhui (Huai mobilization)"),
        ("Jiangsu_Zhejiang", C_AMBER, "^", "--", "Jiangsu & Zhejiang (Occupied core)"),
    ]:
        s = sin_ev[sin_ev["group"] == grp].sort_values("decade")
        ax1.plot(s["decade"], s["raw_group_share"] * 100, color=col, marker=mk, lw=2.0, ms=4.6, ls=ls, label=lab)

    ax1.text(1818.5, 49.5, "REVEAL\n(1810–39:\nAged 12–54)", ha="center", va="top", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax1.text(1840.0, 40.5, "1840s\nTrans.", ha="center", va="top", fontsize=6.4, color="#555555", fontweight="bold")
    ax1.text(1857.0, 49.5, "MAKE\n(1850–69:\nWar-born)", ha="center", va="top", fontsize=6.8, color=C_VERM, fontweight="bold")

    ax1.annotate("Hunan peak:\n20.2% (1820s)", xy=(1820, 20.18), xytext=(1768, 25.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
                 fontsize=7.0, color=C_BLUE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, alpha=0.92, lw=0.6))
    ax1.annotate("Anhui peak:\n13.3% (1830s)", xy=(1830, 13.29), xytext=(1814, 2.2),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
                 fontsize=7.0, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERM, alpha=0.92, lw=0.6))

    ax1.set_xlim(1715, 1886)
    ax1.set_ylim(0, 52)
    ax1.set_xticks(range(1720, 1890, 20))
    ax1.set_xlabel("Birth decade (independent CBDB figures, Qing + Republic, 1720–1889)")
    ax1.set_ylabel("Share of Academia Sinica archival figures (%)")
    ax1.set_title("Birth-Cohort Test: Reveal vs. Make (1720–1889)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    ax1.text(-0.11, 1.05, "A", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    # Panel B: Exact 153-Pair RI Histogram
    vals = ri["pair_reveal_minus_make"].values * 100
    ha_val = float(ri.loc[ri["is_anhui_hunan"] == 1, "pair_reveal_minus_make"].iloc[0]) * 100
    ax2.hist(vals, bins=22, color="#BDBDBD", edgecolor="#666666", linewidth=0.6, alpha=0.85, label="All 153 province pairs")
    ax2.axvline(0, color="#444444", ls=":", lw=0.9)
    ax2.axvline(ha_val, color=C_VERM, lw=2.3, label=f"(Anhui, Hunan): +{ha_val:.2f} pp")
    ax2.annotate("(Anhui, Hunan): Rank #1 / 153\nBaseline (plotted): +6.67 pp (p = 0.0065)\nClean ref + trends: +8.54 pp (#1/153)\nExact 1850–64 Make: +8.42 pp (#1/153)",
                 xy=(ha_val, 3.8), xytext=(6.40, 17.5),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
                 fontsize=6.1, color=C_VERM, fontweight="bold", ha="right",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERM, alpha=0.96, lw=0.7), zorder=6)
    ax2.set_xlim(-8.3, 7.3)
    ax2.set_ylim(0, 26.8)
    ax2.set_xlabel("Pair-average (Reveal − Make) DID estimate (pp)")
    ax2.set_ylabel("Number of province pairs (total = 153)")
    ax2.set_title("Exact 153-Pair Randomization Inference")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    ax2.text(-0.13, 1.05, "B", transform=ax2.transAxes, fontsize=11, fontweight="bold")

    save_both(fig, "fig6_cbdb_make_vs_reveal")


def make_fig7_v3():
    # Pull exact numbers from V3 & QJE CSVs for Panel A (Forest Plot)
    t3 = pd.read_csv(TAB / "tab3_incumbent_did_main.csv")
    v1 = pd.read_csv(TAB / "tab_v3_1b_attrition_and_bounds.csv")
    v2 = pd.read_csv(TAB / "tab_v3_2_incumbent_heterogeneity.csv")
    q1 = pd.read_csv(TAB / "tab_qje_1_incumbent_horserace.csv")

    def get_row(df_src, **cond):
        m = np.ones(len(df_src), dtype=bool)
        for k, v in cond.items():
            m &= (df_src[k] == v)
        r = df_src[m].iloc[0]
        se_col = "se_county" if "se_county" in df_src.columns else "se"
        p_col = "p_county" if "p_county" in df_src.columns else "p"
        return float(r["coef"]), float(r[se_col]), float(r[p_col])

    items = [
        ("Hunan Baseline (Main Panel)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="hn_p2"), C_BLUE),
        ("Hunan Full-Horizon LOCF ITT\n(Zero Attrition, N = 82,319)", *get_row(v1, spec="2_Full_LOCF_ITT_NegRank", term="hn_p2"), C_BLUE),
        ("Hunan High Zeng-Network Counties\n(BJY 2023 QJE: Zeng ties ≥ 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_high_p2"), C_VERM),
        ("Hunan Low/Zero Zeng Counties\n(BJY 2023 QJE: Zeng ties < 3)", *get_row(q1, spec="2_Nationwide_ZengHigh3_vs_Low", outcome="neg_rank", term="hn_zeng_low_p2"), C_GRAY),
        ("Hunan Local Rank 6a–7a Entrants\n(Magistrates / Hanlin / Sec.)", *get_row(v2, panel="D_StartRank", subgroup="Local_Rank_6a_to_7a (n_HN=60)", outcome="neg_rank", term="hn_p2"), C_TEAL),
        ("Hunan Purchased Incumbents Only\n(Juanna/Jiansheng, n = 41)", *get_row(v2, panel="B_Channel", subgroup="Purchase_Only (n_HN=41)", outcome="neg_rank", term="hn_p2"), C_PURP),
        ("Jiangsu–Zhejiang Occupied Core\n(Taiping Occupation Theater)", *get_row(t3, outcome="neg_rank", spec="2_Disaggregated_Phase12", term="jz_p2"), C_AMBER),
    ]

    # Compute exact annual Bannerman & Hunan shares split by War Theater (7 provs) vs Non-War Empire (11 provs)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.05]})
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Horizontal Forest Plot
    y_pos = np.arange(len(items))[::-1]
    ax1.axvline(0, color="#333333", ls="--", lw=0.9)
    for yp, (lab, c, se, pv, col) in zip(y_pos, items):
        ci = 1.96 * se
        ax1.errorbar(c, yp, xerr=ci, fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=3.5, ms=6.2, zorder=4)
        star = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        txt = f"{c:+.2f}{star} (p={pv:.3f})" if pv >= 0.001 else f"{c:+.2f}*** (p<0.001)"
        # Place text slightly above the dot so zero overlap with CI bar
        ax1.text(c, yp + 0.25, txt, ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.4)
    ax1.set_ylim(-0.6, len(items) - 0.15)
    ax1.set_xlim(-0.55, 1.65)
    ax1.set_xlabel("Phase II (1860–1864) Rank Gain (−rank steps, 95% CI clustered by county)")
    ax1.set_title("Mechanism Decomposition: Networks, Attrition & Purchase")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.text(-0.28, 1.04, "A", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    # Panel B: War Theater vs Non-War Empire Bannerman Collapse & Hunan Takeover (1850-1864)
    ax2.axvspan(1859.5, 1864.5, color="#F3E8E2", alpha=0.55, zorder=0)
    w_s = th_df[th_df["th"] == "war"].sort_values("year")
    nw_s = th_df[th_df["th"] == "nonwar"].sort_values("year")

    ax2.plot(w_s["year"], w_s["ban"], color=C_VERM, marker="o", lw=2.0, ms=4.5, ls="-", label="Bannermen — 7 War-Theater Provs")
    ax2.plot(nw_s["year"], nw_s["ban"], color=C_VERM, marker="s", lw=1.8, ms=4.2, ls="--", alpha=0.80, label="Bannermen — 11 Non-War Provs")
    ax2.plot(w_s["year"], w_s["hn"], color=C_BLUE, marker="^", lw=2.0, ms=4.8, ls="-", label="Hunan (% Han) — 7 War Provs")
    ax2.plot(nw_s["year"], nw_s["hn"], color=C_TEAL, marker="D", lw=1.8, ms=4.2, ls="--", label="Hunan (% Han) — 11 Non-War Provs")

    ax2.axvline(1859.5, color="#555555", ls=":", lw=1.0)
    ax2.text(1854.5, 58.0, "Phase I Retrenchment:\nBannermen surge nationwide", ha="center", va="top", fontsize=6.9, color=C_VERM, fontweight="bold")
    ax2.text(1862.0, 58.0, "Phase II\nBreakdown", ha="center", va="top", fontsize=6.9, color=C_DARK, fontweight="bold")

    # Key endpoint callouts (placed in clean open white pockets)
    ax2.annotate("Non-war Banner:\n52.2% → 10.8%", xy=(1864, 10.81), xytext=(1854.0, 2.2),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
                 fontsize=6.7, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERM, alpha=0.95, lw=0.6))
    ax2.annotate("Hunan in 11\nNon-War Provs:\n25.8% (1864)", xy=(1864, 25.81), xytext=(1857.2, 34.5),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
                 fontsize=6.7, color=C_TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.95, lw=0.6))

    ax2.set_xlim(1849.6, 1864.6)
    ax2.set_ylim(0, 61)
    ax2.set_xticks([1850, 1852, 1854, 1856, 1858, 1860, 1862, 1864])
    ax2.set_xlabel("Year (1853 edition absent; Law of Avoidance: 0 Hunan execs in Hunan)")
    ax2.set_ylabel("Share of provincial executives (dufu–sidao, %)")
    ax2.set_title("War Theater vs. 11 Non-War Provinces (1850–1864)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    ax2.text(-0.14, 1.04, "B", transform=ax2.transAxes, fontsize=11, fontweight="bold")

    save_both(fig, "fig7_qje_network_and_huibi")


if __name__ == "__main__":
    print("Generating V3 publication figures...")
    make_fig6_v3()
    make_fig7_v3()
    print("DONE.")
