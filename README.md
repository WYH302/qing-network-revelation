# Two-Tier Network Revelation: Crisis, Elite Networks, and Career Mobility in Qing China (1760–1912)

<p align="center">
  <strong>Do Hard Times Make Heroes, or Only Reveal Them? Life-Course Timing, Elite Networks, and Career Mobility in Qing China, 1760–1912</strong><br>
  <em>Replication Code, Multi-Archive Record-Audit Protocol, and Retained Aggregate Outputs</em>
</p>

<p align="center">
  <a href="#english-documentation">English</a> ·
  <a href="#中文说明">中文说明</a> ·
  <a href="#research-pipeline-overview">Architecture</a> ·
  <a href="#honest-notes-pitfalls--observations">Lessons & Pitfalls</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#citation">Citation</a>
</p>

---

<a id="english-documentation"></a>
## English Documentation

### 1. Project Overview

Political folklore frequently claims that *"hard times create strong men"* (*luanshi chu yingxiong*, 乱世出英雄). Yet this adage blends three distinct mechanisms: early-life developmental forging (*Make*), vacancy-chain acceleration across ordinary career ladders, and selective top-tail opening (*Reveal*) mediated by pre-existing elite and kin networks.

This repository provides the deterministic, CPU-only Python replication package accompanying our manuscript submitted to ***The History of the Family***. By linking **1,261,637 aligned bureaucratic postings** from CGED-Q Public Release V12 (1760–1912), **135,160 independent biographies** and **35,646 kinship edges** from CBDB (Release 2026-11-28), macro demographic-fiscal records (Orlandi et al., 2023), and **1,646 county mobilization panels** (Bai, Jia, & Yang, 2023), we test how the Taiping Rebellion (1851–1864) reshaped bureaucratic mobility across administrative tiers and birth cohorts.

> **Main empirical takeaway:** Catastrophic crisis neither forged leaders in childhood nor sped up ordinary career ladders (which slowed from 23.2% to 18.4% and 12.4%). Instead, it produced **two-tier network revelation**: the court auctioned local county magistracies to fund survival (tripling purchased shares from 7.9% to 24.7% while leaving buyers with minimal archival visibility and thinner elite kin ties), while the 1860 military collapse shattered Bannerman retrenchment at the executive summit (48.1% down to 12.9%) and revealed already-adult Hunanese incumbents and lateral gentry entrants embedded in pre-war examination and kin networks. Across 170 years of independent biographies, eminence spiked solely among pre-war adult cohorts (born 1810–1839) and disappeared among war-born cohorts (1850–1869).

We share this codebase humbly and openly. Historical record linkage and cliometric identification always involve subtle institutional edge cases, and we warmly welcome critiques, bug reports, robustness suggestions, and extensions via GitHub Issues or Pull Requests.

---

<a id="research-pipeline-overview"></a>
### 2. Research Pipeline Overview

![Two-Tier Network Revelation Architecture](assets/architecture_overview.png)

<details>
<summary><strong>Click to preview key empirical figures from the manuscript</strong></summary>

| Macro Stress & Civil Stagnation (Figure 1) | Two-Phase Summit Switch & Huibi Spillover (Figure 2) |
| :---: | :---: |
| ![Figure 1](assets/figures/Figure_1.png) | ![Figure 2](assets/figures/Figure_2.png) |

| Hierarchical Gatekeeping & CBDB Visibility (Figure 5) | 170-Year Birth-Cohort Reveal vs. Make (Figure 6) |
| :---: | :---: |
| ![Figure 5](assets/figures/Figure_5.png) | ![Figure 6](assets/figures/Figure_6.png) |

</details>

---

<a id="honest-notes-pitfalls--observations"></a>
### 3. Honest Notes: Research Journey, Pitfalls, and Observations

Rather than presenting only polished final tables, we want to document **four real traps** we hit during data auditing so future researchers working with the 2026 CGED-Q and CBDB releases do not lose weeks to the same issues:

1. **The 21 Hidden Blank Rows in CGED-Q Public Release V12 (1900–1908):**  
   The August 2026 person-linked roster has `1,261,658` rows, whereas the October 2026 LLM-parsed title table has `1,261,637` rows. Naively truncating the tail or merging on `(year, seq)` silently misaligns late-Qing records by up to 21 rows—literally fabricating purchased governors-general! Inspecting the raw files revealed 21 completely empty rows scattered between rows `547,347` and `830,494`. Dropping those exact 21 blank rows restores a `100.0000%` year-aligned bijection.
2. **The Appended Senior Military Command Illusion:**  
   Because *Jinshenlu* editions only append senior garrison commanders (Rank 6 and above), pooling civil and military rows makes 92.4% of wartime military-merit officers appear on the roster already at Rank ≤ 3a—an artifact that already stands at 75.9% even in peaceful High Qing! Separating civil, local educational (*jiaoguan*), and military tracks is essential before claiming wartime upward jumps.
3. **The Circular CBDB Import Trap (August 2024 Bulk Import):**  
   In August 2024, CBDB imported `103,765` Qing officials directly from CGED-Q (mostly without birth years or independent biographies). Treating raw CBDB presence as "historical eminence" is therefore circular. Filtering `BIOG_SOURCE_DATA` against `TEXT_CODES` cleanly strips out roster imports (`c_textid = 67147`) and Wikidata stubs (`68942`), isolating genuine archival visibility (Academia Sinica Name Authority, Chinese Wikipedia, independent biographies, and authored works).
4. **Why Our First Wartime DID Looked Like a Null Result:**  
   Pooling all seven war-affected provinces in a standard staggered DID originally yielded a flat zero (`+0.040` rank steps, `p = 0.20`). Disaggregating mobilizing counter-insurgency hubs (Hunan, Anhui) from Taiping-occupied fiscal cores (Jiangsu, Zhejiang) immediately revealed why: conflict pulled the two regions in opposite directions, and county-level linkage proved that raw battlefield exposure did nothing without Zeng Guofan's pre-war mobilization network.

---

<a id="quick-start"></a>
### 4. Environment Setup & Quick Start

All scripts run deterministically on a standard CPU workstation (**~15.5 minutes end-to-end**, **336 MB peak RAM**, **0.00 GPU hours**, zero stochastic variance).

```bash
# 1. Create a clean virtual environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install verified dependencies
pip install -r requirements.txt
```

#### Public Data Sources (Download Separately)
Because raw historical archives exceed GitHub file limits and carry their own citations, please download them directly from their official open repositories and place them under `01_raw_data/` (see `config.yaml`):
- **CGED-Q Public Release V12** (Campbell, Chen, Ren, & Lee, 2026): Harvard Dataverse, `https://doi.org/10.7910/DVN/GMQWVZ`
- **CBDB SQLite Release 2026-11-28**: Harvard University / Academia Sinica / Peking University, `https://projects.iq.harvard.edu/cbdb`
- **County Mobilization Panels** (Bai, Jia, & Yang, 2023): Harvard Dataverse, `https://doi.org/10.7910/DVN/0H4HG2`
- **Qing Macro Demographic-Fiscal Series** (Orlandi et al., 2023): `https://doi.org/10.1371/journal.pone.0289748`

#### Running the Pipeline
```bash
# Optional: point to a custom data/output root (defaults to repository root)
export QING_HEROES_ROOT=/path/to/your/workspace

# Run the complete deterministic pipeline end-to-end
python scripts/run_all.py

# Or regenerate only the 6 publication figures from retained results/tables/ CSVs
python scripts/11_make_final_hof_figures.py
```

#### Repository Layout
```text
.
├── assets/
│   ├── architecture_overview.png   # Overview pipeline diagram (300 DPI)
│   └── figures/                    # Final publication figures (Figures 1–6)
├── results/
│   └── tables/                     # Retained aggregate empirical CSV outputs
├── scripts/
│   ├── 01_build_clean_datasets.py      # Record audit & 3-hazard reconciliation
│   ├── 02_run_all_econometrics.py      # Macro, summit TWFE DID & 1850 incumbents
│   ├── 04_run_v3_armor_extensions.py   # Attrition LOCF, huibi & CBDB 1720-1889
│   ├── 05_qje_network_horserace.py     # Hunan 75-county network & exam-tie bridge
│   ├── 08_run_ssh_final_checks.py      # Baseline balance, saturated FE & Fisher tests
│   ├── 09_run_stage1_armor_checks.py   # Two-way clustering, PPML & 1,646-county routes
│   ├── 10_run_kin_network_module.py    # High Qing official lineages & CBDB KIN_DATA
│   ├── 11_make_final_hof_figures.py    # Unified 300-DPI figure exporter
│   └── run_all.py                      # Full end-to-end orchestrator
├── tests/
│   └── test_repository_integrity.py    # Automated syntax, data & path-sanitization checks
├── config.yaml
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

<a id="中文说明"></a>
## 中文说明

### 1. 项目简介

俗语常说“乱世出英雄”，结构人口史理论也将人口膨胀、财政危机与统治精英大换血联系在一起。然而这一直觉实际上混杂了三种截然不同的社会流动与生命历程机制：一是童年逆境“锻造”天才（**Make**），二是危机打开常规晋升空缺链（**Vacancy-Chain Acceleration**），三是政权存亡压力打破顶层民族与资历壁垒、让原本潜伏在战前科举与宗族网络中的成年人才破格“显影”（**Reveal**）。

本仓库收录了投稿 ***The History of the Family*** 论文的全部确定性 Python 复现代码、多库记录审计协议与汇总结果表。研究将 **2026 年 10 月发布的 CGED-Q（清代《缙绅录》公开版 V12，1,261,637 条对齐任职记录）**、**2026-11-28 版 CBDB（中国历代人物传记资料库，剥离批量导入后保留 135,160 位独立传记人物与 35,646 条亲属边）**、清代宏观人口财政序列与 **1,646 县太平天国动员数据** 打通，实证揭示了危机下的**“双层网络显影”（Two-Tier Network Revelation）**均衡：

- **常规文官晋升持续放缓**：跨 69,297 名多年度文官轨迹，常规净升迁比例从乾隆盛世的 `23.2%` 单调降至太平天国时期的 `18.4%` 与晚清的 `12.4%`，朝廷以虚衔加级和荣誉赏赐替代实质晋升。
- **高层督抚经历两阶段急剧切换**：战争初期（1851–1859）朝廷反而收紧信任圈，旗人督抚两司比例从 `22.2%` 翻倍至 `48.1%`；直到 1860 年江南大营溃败后才被迫在战区与 11 个非战区省份全面转向，旗人骤降至 `12.9%`，湖南籍文官跃升至汉人督抚的 `31.2%`（在回避制度下出任 14 个外省大员），并与淮军集团共同锁定权力格局直至 1911 年。
- **底层大规模卖官与顶层严密把关**：战时捐纳/监生在知县层面翻了三倍（`7.9% -> 24.7%`），但在战时汉人正三品以上高层收缩至 `2.9%`，且买官者在 CBDB 中的史册显影度比科举正途低 18–29 倍、个体精英亲属网络显著更稀薄。
- **170 年出生世代检验确认“显影”而非“锻造”**：合并清代与民国传记，湖南与安徽的历史显影峰值严格集中在战前已成年的 **1810–1839 出生世代**（全帝国 153 对省份随机化检验稳居第 1，`p = 0.0065`），而战时出生的 **1850–1869 世代**呈现零效应或负向趋势；个体亲属网络使成年显影效应放大两倍以上，却从未给战时出生世代带来红利。

### 2. 真实踩坑记录与一点体会（诚恳分享）

做量化历史研究，最花时间、也最容易“写错故事”的往往不是回归命令，而是底层史料与数据库的隐蔽陷阱。这里坦诚记录我们在项目推进中亲身踩过并修复的 4 个深坑，供同行参考避雷，也恳请各位历史学、社会学与计量史学老师同学批评指正：

1. **CGED-Q V12 晚清 21 个隐藏空行导致的错位假象**：2026 年 8 月人物编号表（`1,261,658` 行）与 10 月大模型解析职名表（`1,261,637` 行）相差 21 行。如果直接截断尾部或按“年+序号”粗暴拼接，1900–1912 年的任职记录会错位最多 21 行，凭空造出“捐纳总督”的假象。逐行排查定位并精准剔除 1900–1908 年间散落的 21 个全空行后，年份对齐度恢复 `100.0000%`。
2. **《缙绅录》武职附卷截断陷阱**：清代《缙绅录》只收录六品以上中高级武官（偏重总兵、副将、提督），导致即便在和平的乾隆盛世，武职军功出身者一入册就在正三品及以上的比例也高达 `75.9%`（太平时期 `92.4%`）。若不严格区分文职、教官与武职附卷，极易把“名录截断”误判为“战时破格火箭升迁”。
3. **CBDB 2024 年 8 月批量导入导致的循环论证风险**：新版 CBDB 已批量导入超过 10 万条 CGED-Q 清代官僚记录。若直接用“是否在 CBDB 中出现”衡量历史留名度，实际上是在用《缙绅录》验证《缙绅录》。必须通过 `BIOG_SOURCE_DATA` 剥离批次 `67147` 与自动生成的 Wikidata 词条 `68942`，才能还原真正独立的史册显影度。
4. **最初的“零结果”如何变成核心突破**：最初把 7 个太平天国波及省份合并做双重差分时，1850 年在册存量文官的晋升系数几乎为零（`+0.040`，`p = 0.20`）。直到拆开“团练反攻动员核心（湖南、安徽）”与“战火沦陷区（江苏、浙江）”并接入县域网络后，才真正看清：暴力冲突本身不会制造英雄，决定谁在乱世破格显影的是战前既有的精英动员网络与宗族谱系。

### 3. 快速运行（纯 CPU 确定性复现）

整套流水线不依赖任何 GPU，普通笔记本或台式机约 **15.5 分钟**即可完成全链路零方差复现（峰值内存 `336 MB`）：

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

原始公开数据请按上文 Harvard Dataverse 与 CBDB 链接自行下载并放入 `01_raw_data/` 目录；若只需核验汇总结果或复现 6 张主图，仓库中 `results/tables/` 已保留全部汇总 CSV，直接运行 `python scripts/11_make_final_hof_figures.py` 即可生成。

---

<a id="citation"></a>
## Citation / 引用格式

If you find the empirical design, record-audit protocol, or replication scripts helpful, please cite:

```bibtex
@article{wu2026qingheroes,
  author  = {Wu, Yonghao},
  title   = {Do Hard Times Make Heroes, or Only Reveal Them? Life-Course Timing, Elite Networks, and Career Mobility in {Qing} {China}, 1760--1912},
  journal = {Manuscript submitted to The History of the Family},
  year    = {2026}
}
```

### Contact & Feedback
- **Author:** Yonghao Wu (`yonghaowu369@gmail.com`)
- **Affiliation:** School of Electronic Science and Engineering (School of Microelectronics), South China Normal University, Foshan, Guangdong, China
- Issues, methodological critiques, and replication feedback are sincerely welcomed.
