# 14_江浙沪喜茶订单经营分析

> 基于江浙沪喜茶订单数据集（2025 年，天池 235565）的完整经营分析项目：数据契约与质量门禁 → SQL 口径对账 → 一维/二维聚合 → 时间/产品/区域门店/渠道专题与统计检验 → 探索建模附页 → 14 张静态图 + Power BI 6 页签工程（PBIP/PBIR/TMDL）+ ECharts 离线看板 + Jupyter Notebook 汇报与复核 + Excel 对账模板。所有结论以 `out/01–05` JSON 与 `out/lists/*.csv` 为单一真值源。

## 1. 数据源与合规声明

| 项目 | 说明 |
|---|---|
| 数据集 | 江浙沪喜茶订单数据集（天池 235565），2025-01-01 至 2025-12-31 |
| 原始文件 | 本地 `数据源/江浙沪喜茶订单_天池235565/江浙沪喜茶订单数据集.csv`（UTF-8 BOM，96,027 行 × 11 列，11,853,116 字节） |
| SHA256 | `8AFF4ED1ADFBF564A6BD84BFB4CBDD5C2391E3E09C09B186B3D2170AB93E304C` |
| 是否入库 | **原始 CSV 不入库、不分发**；仓库只保留代码、文档、汇总指标（JSON/CSV 聚合表）、图表与看板 |
| 路径覆盖 | 可用环境变量 `HEYTEA_CSV` 覆盖数据源路径，默认指向工作区 `数据源/` 下对应 CSV |

公开或展示时仅呈现汇总指标、图表与来源说明，见 `00_需求与数据契约/口径与边界说明.md`。

## 2. 核心结果速览

| 主题 | 关键结果 |
|---|---|
| 规模 | 销售记录 96,027 条；销量 110,275 杯；销售金额 1,668,952.42 元；推定订单 95,956 组；行均金额 17.38 元；成交均价代理 15.13 元/杯 |
| 质量 | 15 项门禁全部通过；SQLite 24/24 个视图断言通过（18 个汇总视图逐行核对、6 张二维交叉表逐单元格核对），`all_ok=true`；R-F-M 237/237 分格一致；MySQL 5.7.36 存储过程执行 PASS（`ads_metrics` 7 项指标） |
| 订单键 | 唯一订单ID仅 80,465 个：12,356 个订单ID出现多行、12,315 跨日期、37 跨门店、2,276 跨渠道；组合键 95,956 组，71 组同键 2 行（金额占 0.15%） |
| 时间 | 7–8 月合计 451,147.91 元（占 27.03%）；日类型主口径：普通周末 89 天日均 6,894.29 元为普通工作日（243 天，3,593.70 元）的 1.92 倍；法定节假日 28 天日均 5,222.57 元、调休上班 5 天日均 7,172.04 元；晚间时段占 37.46%；同星期匹配节假日指数 1.094（未匹配 1.166），仅春节各窗口高于同星期普通日（节中 1.964），其余节日节中 0.74–0.83 |
| 产品 | 多肉葡萄占 22.93%；CR5 61.39%、CR10 80.34%；ABC 主阈值 A 9 个占 77.14%；22 个非低样本产品四象限（金额占比切点 3.13%、成交均价切点 15.43 元）：高贡献高均价 6 个占 36.78%、高贡献低均价 5 个占 46.70%；铺货率中位 98.73%（78/79），铺货率≥中位且贡献≥中位 10 个，仅爆芋泥波波冰（77/79，差 2 家）处于低于中位铺货率·高于中位贡献，扩铺空间有限 |
| 区域门店 | 上海 63.85% / 江苏 29.08% / 浙江 7.07%；分省单店活跃日记录数（有效门店均值/中位）：上海 6.05/5.32、江苏 2.83/2.69、浙江 1.67/1.68（全量浙江 1.59/1.60）；浙江全量 22 店活跃天数中位 198 天（有效 19 店 225 天），低份额首先与采集覆盖稀疏一致；有效门店 79 家，高效率高宽度 34 家占 69.14% |
| 渠道 | 堂食 48.80%、美团 28.45%、小程序 9.50%、京东 8.82%、饿了么 4.43%；评分卡 5 个渠道下名次不稳定，采用梯队表述：美团/饿了么（差距不稳定）、京东/堂食、小程序（仅代表选定 4 指标下的讨论参考） |
| 稳定性 | IQR 规则仅对记录数 ≥30 行的 106/118 个产品×渠道细胞生效，标记 1,804 行（1.88%）后渠道价格排序不变（产品 Spearman 0.9983）；单杯口径下渠道价格排序与全量一致（产品 Spearman 0.9852） |
| 探索建模（附页） | 多杯识别：验证集选 XGBoost，测试 PR-AUC 0.2366 略低于随机森林/LightGBM 的 0.2415，区分力弱；门店日销预测：选 LightGBM，测试 WAPE 0.4926，比上周同日 −26.81%，比 28 日移动平均 −12.5%，存在 0 填充/真实滞后/偏低估问题；均仅作 P2 探索附页 |

完整论述见 `08_结果分析/03_分析报告.md`。

## 3. 交付物导航

| 交付物 | 路径 |
|---|---|
| 需求口径文档（交付对齐版） | `00_需求与数据契约/需求口径文档_v1.0.md` |
| 字段字典 | `00_需求与数据契约/字段字典.md` |
| 口径与边界说明（含方法范围与 5 项待确认假设） | `00_需求与数据契约/口径与边界说明.md` |
| 数据质量报告 | `08_结果分析/01_数据质量报告.md` |
| 异常清单与处理说明 | `08_结果分析/02_异常清单与处理说明.md` |
| 结构化分析报告 | `08_结果分析/03_分析报告.md` |
| **汇报与复核 Notebook（已执行，34 单元：22 代码 / 12 Markdown，含 3 类核心口径复算）** | `09_分析过程/江浙沪喜茶订单经营分析.ipynb` |
| Notebook HTML 预览（图片与表格内嵌，交互图依赖同目录 `assets/echarts_global.js`） | `09_分析过程/江浙沪喜茶订单经营分析.html` |
| **Power BI 看板工程（PBIP/PBIR/TMDL，6 页签、15 张表、85 个视觉对象）** | `07_BI看板/PowerBI/喜茶经营分析.pbip` |
| **Power BI 页面截图（6 页，Power BI Desktop 真实刷新后截图）** | `07_BI看板/PowerBI/screenshots/`（`01_总览.png` … `06_口径与探索.png`，1166×726） |
| Power BI 构建脚本（pbi-cli 3.12.0 + Power BI Desktop） | `07_BI看板/build_powerbi.py` |
| **ECharts 离线 BI 看板（6 页签，本地单页 HTML）** | `07_BI看板/喜茶经营看板.html` |
| BI 看板需求说明（双看板口径、页面结构、构建与验证） | `10_交付文档/BI看板需求说明.md` |
| **Excel 对账与评审模板** | `10_交付文档/对账与评审模板.xlsx` |
| Excel 模板说明 | `10_交付文档/Excel对账模板说明.md` |
| 静态图表 14 张 | `06_可视化/figs/fig01_*.png` … `fig14_模型评价.png` |
| 一维/二维聚合表 | `out/lists/一维_*.csv`、`二维_*.csv`、`00_总览KPI.csv` 等 |
| 指标结果 JSON（单一真值源） | `out/01_数据质量与数据契约.json` … `out/05_探索建模.json` |
| SQL 口径脚本 | `02_SQL口径/02_聚合口径.sql`（SQLite 24 视图）、`02_SQL口径/03_MySQL存储过程.sql`（本机 MySQL 5.7.36 已执行，PASS） |

## 4. 目录结构

```
14_江浙沪喜茶订单经营分析/
├── README.md
├── requirements.txt
├── .gitignore                       忽略 data/、缓存；白名单放行 Excel 模板
├── 00_需求与数据契约/
│   ├── 需求口径文档_v1.0.md
│   ├── 字段字典.md
│   └── 口径与边界说明.md
├── 01_数据准备/                     s1_质量门禁与数据契约.py（打质控 JSON、DWD/维度/SQLite）
├── 02_SQL口径/                      02_聚合口径.sql（SQLite 24 视图）、03_MySQL存储过程.sql（本机 MySQL 5.7.36 已验证）、s2_SQL口径对账.py
├── 03_聚合分析/                     s3_总览与一二级聚合.py
├── 04_进阶分析/                     s4_专题分析与检验.py（评分卡、检验、R-F-M、聚类、敏感性）
├── 05_探索建模/                     s5_探索建模.py（多杯识别、门店日销预测）
├── 06_可视化/                       s6_图表.py、figs/fig01–fig14（PNG）
├── 07_BI看板/                       build_dashboard.py、template.html、喜茶经营看板.html、build_powerbi.py、assets/；PowerBI/ 含 喜茶经营分析.pbip / .Report / .SemanticModel、screenshots/（6 页真实截图）与 data/（导入 CSV 与 .pbi 缓存不入库）
├── 08_结果分析/                     01_数据质量报告.md、02_异常清单与处理说明.md、03_分析报告.md
├── 09_分析过程/                     江浙沪喜茶订单经营分析.ipynb / .html、build_notebook.py、assets/
├── 10_交付文档/                     BI看板需求说明.md、Excel对账模板说明.md、对账与评审模板.xlsx、make_excel_template.py、check_truth_drift.py
├── lib/                             paths.py、util.py、contract.py、clean.py
├── out/                             01–05 指标 JSON + lists/ 一维/二维聚合 CSV（入库）
└── data/                            DWD/维度 parquet、heytea_2025.sqlite（不入库，本地重建）
```

## 5. 数据层与口径要点

- **ODS**：原始 CSV 11 列原样保留（本地）；**DWD**：`data/dwd_sales_line.parquet` 33 列（清洗 + 时间/时段/节假日/数量价带/订单键/门店有效标记）；**DIM**：dim_store / dim_product / dim_date；**DWS**：`out/lists` 一维/二维聚合表；**ADS**：`out/01–05` JSON 指标结果（报告、看板、Excel、Notebook 共同引用）。
- **粒度与主键**：一行 = 一条销售记录；推定订单 = `订单ID|销售日期|销售时间|门店名称` 去重；**不把订单ID当年度唯一订单主键**。
- **样本规则**：有效门店 = 活跃天数 ≥ 90 天（79 家，覆盖 99.86% 金额）；门店效率、R-F-M 代理、K-Means 默认只用有效门店；低样本（记录数 <300 或覆盖月份 <3）不参与四象限与铺货矩阵切分，也不用于头部排名结论；产品 ABC 全量列示，低样本产品均落 C 类，不影响 A/B 阈值；门店缺失日不按 0 填充（日销预测除外并单独披露）。
- **边界**：无成本、标价、退款、折扣、用户标识 → 不做利润、复购、转化、客户价值与因果结论；所有价格为「成交均价代理 = 销售金额 / 销售数量」。

## 6. 方法适用性与建模说明

| 方法 | 处理 |
|---|---|
| SQL 聚合、集中度（CRn/HHI/熵）、ABC、四象限（22 个非低样本产品）、交叉表 | P0 主分析 |
| 卡方检验、Cramér's V、Bootstrap CI | P0 关联与稳定性描述，不作因果 |
| 渠道评分卡（熵权 / CRITIC / 等权 + bootstrap 名次） | P1 讨论参考，梯队表述；剔除共线指标，披露权重、CI 重叠与权重敏感性 |
| 门店 R-F-M 代理、K-Means | 探索附页：R 退化（59/79 家同日）、M 即金额、阈值无依据；K=2 轮廓系数 0.21、bootstrap ARI 0.5305、与门店四象限重复，不作主结论 |
| 用户 RFM / CLV / AARRR / 漏斗 / 复购 / KNN | 无用户标识或不适用，明确不纳入交付 |
| 多杯记录识别、门店日销售预测 | P2 探索附页，时间切分验证（train 1–8 月 / valid 9–10 月 / test 11–12 月），固定种子 42；披露 0 填充、真实滞后与偏低估 |

## 7. 复现步骤

环境：Python 3.12（本机 `C:\Users\feng\AppData\Local\Programs\Python\Python312\python.exe`），依赖见 `requirements.txt`。在项目根目录（本 README 所在目录）依次执行：

```powershell
$env:PYTHONIOENCODING = "utf-8"
# 可选：$env:HEYTEA_CSV = "D:\...\江浙沪喜茶订单数据集.csv"

python 01_数据准备/s1_质量门禁与数据契约.py          # 质量门禁、DWD/维度 parquet、SQLite
python 02_SQL口径/s2_SQL口径对账.py                 # SQL 24 视图 24/24 核对与 Pandas 对账
# MySQL：需本机 MySQL 5.7+，并将 data/dwd_sales_line.parquet 导入 heytea_2025.dwd_sales_line；
# 执行 02_SQL口径/03_MySQL存储过程.sql 后 CALL sp_refresh_ads_metrics(@status) → PASS（ads_metrics 7 项）
python 03_聚合分析/s3_总览与一二级聚合.py            # 一维/二维聚合、out/03 JSON
python 04_进阶分析/s4_专题分析与检验.py              # 评分卡、检验、R-F-M、聚类、敏感性
python 05_探索建模/s5_探索建模.py                    # P2 两类探索模型
python 06_可视化/s6_图表.py                          # 14 张 PNG
python 07_BI看板/build_dashboard.py                  # ECharts 离线看板 喜茶经营看板.html
# Power BI：需本机安装 Power BI Desktop 与 pbi-cli 3.12.0，并设置 PBI_CLI_EXE 指向 pbi.exe
$env:PBI_CLI_EXE = "$env:USERPROFILE\venvs\pbi-cli\Scripts\pbi.exe"   # 按本机 pbi-cli 安装位置修改
python 07_BI看板/build_powerbi.py                    # 15 张导入 CSV + PBIP/PBIR/TMDL 工程并执行 validate
python 10_交付文档/make_excel_template.py            # 对账与评审模板.xlsx
python 09_分析过程/build_notebook.py                 # 执行并导出 ipynb + html
python 10_交付文档/check_truth_drift.py --include-xlsx   # 只读校验：单一真值漂移、禁用表述与 xlsx 口径
```

- `对账与评审模板.xlsx` 已由 `make_excel_template.py` 重建并入库；`check_truth_drift.py` 默认只扫文本与 JSON，加 `--include-xlsx` 会同时校验磁盘上的 xlsx（若在 Excel 中手动改动并保存后，需重新运行该命令确认口径一致）。

- Power BI 工程由 pbi-cli 3.12.0（`MinaSaad1/pbi-cli`）生成，pbi-cli 与 Power BI Desktop 不随仓库分发；构建后若首次打开 PBIP 提示数据未加载，需执行刷新（15 张表）或在项目根目录逐表执行 `pbi partition refresh <表名> --table <表名>`，保存后即可本地离线查看。`build_powerbi.py` 会重新生成 `07_BI看板/PowerBI/data/` 下 15 张 CSV（不入库），并删除旧的 `.pbip/.Report/.SemanticModel` 后重建。
- 随机过程固定种子：`lib/paths.py` 中 `SEED = 42`；bootstrap 次数与重抽样规则见 `out/04` JSON。
- `data/` 全部产物可由 s1 重建；`out/`、`figs/`、看板、Excel 模板、Notebook 可由上述脚本重建。脚本内部使用 `Path(__file__).resolve()` 锚点与相对路径，不依赖当前工作目录。
- 验证建议：`python -m py_compile` 全量语法检查、JSON/ipynb 解析检查、运行 `python -X utf8 10_交付文档/check_truth_drift.py --include-xlsx` 检查关键数字、禁用表述与 xlsx 口径、`pbi report --path 07_BI看板/PowerBI/喜茶经营分析.Report validate --full`、`git status` 确认 `data/`、原始 CSV 与 `.pbi` 缓存未入库。

## 8. 设计决策与限制

1. **单一真值**：所有报告/看板/Notebook/Excel 数字均来自 `out/01–05` JSON 与 `out/lists/*.csv`，SQL 24/24 视图断言与 Pandas 对账通过；R-F-M 视图用秩等频五分位处理并列（`NTILE` 在 R 并列时与 Pandas 不一致）。
2. **低样本与覆盖披露**：低样本 16 条清单化；浙江覆盖稀疏与 3 家 <90 天门店在报告、看板、Notebook 同步警示；产品四象限与铺货矩阵仅纳入 22 个非低样本产品，产品 ABC 全量列示 24 个产品（低样本均落 C 类）。
3. **方法克制**：拒绝无字段支撑的「订单数=唯一订单ID」「利润」「复购/转化」及因果表述；R-F-M 代理、K-Means、P2 模型均降至探索附页；渠道评分卡不宣称精确名次；业务建议拆分为可直接验证与待补充数据后的假设。
4. **工具说明**：BI 看板采用双实现：主交付为 **Power BI PBIP/PBIR/TMDL 工程**（6 页、15 张导入表、85 个视觉对象 = 26 个图表类视觉对象 + 28 个 KPI 卡片 + 14 个切片器 + 17 个表格/矩阵，由 `07_BI看板/build_powerbi.py` 调用 pbi-cli 3.12.0 生成，已通过 PBIR validate、15/15 表刷新与 Power BI Desktop 6 页检查；6 页真实界面截图归档于 `07_BI看板/PowerBI/screenshots/`）；同时保留 **ECharts 本地单页 HTML 看板**作为无 Desktop 环境的便携复核版本。两套看板共用同一口径与指标真值源，页面结构、筛选、构建与验证详见 `10_交付文档/BI看板需求说明.md`。
5. **待确认业务口径**：销售金额是否实收、渠道含义、订单ID重复原因、门店缺失日期含义、P2 优先场景共 5 项，暂按文档假设执行，并在 `10_交付文档/对账与评审模板.xlsx`「业务评审清单」中留痕确认。