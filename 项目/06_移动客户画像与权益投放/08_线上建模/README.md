# 运营商客户画像与权益投放 · 线上建模与策略产出

> 基于 AutoML Studio 线上应用（v1.6 基线 / v1.9 复验 / v2.1 打分链路）对项目样本做建模选型、外部批验证与投放策略测算。
> 数据：中国移动福建公司脱敏样本（5 万 × 2 批）；主口径为 24 特征单模 HistGBDT + isotonic 校准。

## 先读哪份

| 文档 | 内容 |
|---|---|
| `00_项目规划.md` | **总纲**：任务定义与业务价值、环节对齐、上线/应用/迭代规划 |
| `02_投放策略与优化说明.md` | **主交付**：分档投放表、C/R 阈值决策、规则卡兜底、执行与监控、配置选择理由与分析边界 |
| `01_线上建模与配置对照报告.md` | 过程记录：数据口径对齐、体检、配置对照、异常排查、本地复现与外部验证 |
| `06_测试集验证与显著性判断.md` | 训练集结论在测试批上的验证、配对 bootstrap 显著性、未验证项 |

## 核心结论

外部批 49,958 人上 AUC **0.7403**（24 特征单模 HistGBDT，isotonic 校准），前 5% 名单命中 **61.81%**（随机 24.66% 的 2.51 倍），单目标客触达成本 4.85 元；融合结果在外部批 AUC 0.7413，较单模 +0.0010，p=0.090 不显著，因此采用单模 + 独立外部批复核。

> **v2.1 复验（2026-11-12）**：线上 24 特征 4 模型融合 valid 0.742436、外部批 AUC 0.741282（与本地复算逐位一致）；自检逐行 max|Δ|=0。融合增益不显著，交付结论不变。

## 目录

```
08_线上建模/
├── 00_项目规划.md               任务定义、环节对齐、业务侧规划（先读）
├── 00_prep_data.py              按数据契约构造 24 特征 + 标签（口径自检）
├── 10_run_online.py             线上驱动：上传 → 轮询监控 → 归档产物
├── 12_final_test_metrics.py     最终模型测试批全指标（AUC/AP/KS/Top-K）
├── 13_significance_test.py      配对 bootstrap 显著性（单模 vs 融合）
├── 20_score_and_validate.py     本地同族复现、5 折 OOF、外部批验证、校准（24f）
├── 22_policy_24f.py             分档表、C/R 阈值表、深度 3 规则卡、分数 PSI（24f）
├── 23_口径独立性核查.py         标定位置与跨批可移植性核查（阈值/分档/规则卡）
├── train/                       建模表（24 特征 / 打分底表 / 外部批）
├── artifacts/                   线上产物（result / report / log / profile）
├── out/                         策略产物（分档表、阈值表、规则卡、带分数名单）
└── _archive_26f/                旧版 26 特征口径产物（仅版本追溯）
```

## 复现路径

```bash
python 00_prep_data.py            # → train/*.csv（正例率须为 0.24252）
python 10_run_online.py --csv train/train_mobile24.csv --tag run1   # 外部依赖：线上 host + AutoML_Studio 工程，仅留档
python 20_score_and_validate.py   # → out/local_validation.json、ext_scored_24f.csv
python 22_policy_24f.py           # → out/policy_table_24f.csv 等
python 13_significance_test.py    # → 配对 bootstrap（外部依赖：线上 v2.1 任务号 + AutoML_Studio 工程，仅留档）
python 23_口径独立性核查.py       # → out/independence_check.json（标定位置与跨批漂移）
```

> 外部依赖（未随仓库交付，不可在本仓库内独立复现，仅作留档）：`10_run_online.py`、`11_verify_v17.py`、`12_final_test_metrics.py`、`12_verify_mobile_raw.py`、`13_significance_test.py` 依赖外部 `AutoML_Studio` 工程（`pipeline/scorer.py`，本机位于仓库根目录 `AutoML_Studio/`，已 gitignore，可用环境变量 `AUTOML_STUDIO_PIPELINE` 覆盖）与线上 WorkBuddy 应用 host（含 sharecode / job id）。本地可复算结论以 `20_score_and_validate.py`、`22_policy_24f.py`、`23_口径独立性核查.py` 为准。

## 关键口径

1. **阈值与分档仅基于训练批 5 折 OOF 确定**，外部批仅作一次性评估、不再调参。项目统一采用人数口径（前 5%）而非绝对分数：人数口径零参数、跨批稳定；分数区间仅作系统配置参考，换批需按当批分位重算（OOF 的 P95=0.5659 搬到外部批只切出 3.39% 的人）。口径独立性核查见 `23_口径独立性核查.py`。
2. **单次验证集上的 ±0.005 属于噪声**（换种子实测），小于该幅度的提升不作为选型依据。
3. **命中率为代理标签**（当月线下活动 ≥3 项），不代表券核销或增量；可报告单个目标客触达成本，不计算 ROI。

## 与本项目主口径的关系

本项目主口径为独立测试批 18 特征主种子单模 XGBoost（AUC 0.7435 / Top5% 62.29% / Top1% 74.60%，见 `06_主口径/_输出/主口径表.csv`）。本目录是投放视角的补充实验：用线上应用做配置对照，并用独立外部批复核。链 A 24f OOF（AUC 0.7392）与 18f bagging 测试批（AUC 0.7441 / Top1% 75.20%）作为参考对照；各口径的对象与协议不同（单次切分 / OOF / 外部批 / bagging），分别报告、不混引。
