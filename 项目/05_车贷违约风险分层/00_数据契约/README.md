# 数据契约与口径说明（项目 05 · 车贷违约风险分层）

> 数字真值源：`out/01_数据勘探.json` ~ `out/10_风险分层与准入策略.json`。本文件定义字段口径、质量审计结论与建模边界；若文档与 `out/*.json` 不一致，以 JSON 为准。

## 一、数据源与规模

| 项 | 值 |
|---|---|
| 原始文件 | `数据源/车贷违约_天池87219/data.csv` + `feature_des.xlsx`（本地数据源，不入库） |
| 规模 | 199,717 行 × 54 列（49 个整型 + 5 个浮点型） |
| 缺失 / 重复 | 单元格缺失 0；整行重复 0；`customer_id` 唯一 199,717 |
| 目标 | `loan_default`：0 = 未违约/未逾期，1 = 违约/逾期；正例 35,428，正例率 **17.74%**（中等不平衡，不做重采样） |
| 时间轴 | `disbursed_date` 唯一取值 2019（无月/日与多期快照）→ **无时间轴** |
| 唯一评估协议 | 5 折分层交叉验证 OOF（shuffle, seed=42），无时间切分 |

## 二、字段口径与重要更正

### 2.1 字段分组

- **当前本笔**：`disbursed_amount`（本笔放款额）、`asset_cost`（车价）、`ltv`、`loan_to_asset_ratio`（= `disbursed_amount / asset_cost`，实测一致率 100%）。
- **历史账户汇总（主账户 / 子账户 / total）**：`*_loan_no`（申请/存量笔数）、`*_active_loan_no`、`*_inactive_loan_no`、`*_overdue_no`、`*_sanction_loan`（授信/批准额度）、`*_disbursed_loan`、`*_outstanding_loan`（未结清余额）、`*_monthly_payment`。总授信 = 主+子、总放款 = 主+子、总未结清 = 主+子、总逾期 = 主+子、总月供 = 主+子、总笔数 = 主+子，均 100% 一致；`total_inactive_loan_no` 不满足可加（一致率仅 64.73%），弃用。
- **征信/行为历史**：`credit_score`、`credit_history`、`average_age`（字段说明为平均贷款期限，非客户年龄）、`Credit_level`、`enquirie_no`、`last_six_month_new_loan_no`、`last_six_month_defaulted_no`。
- **人口/标识**：`age`（= 2019 − `year_of_birth`，一致率 100%）、`employment_type`、`area_id`、`branch_id`、`supplier_id`、`manufacturer_id`、`employee_code_id`、`Driving_flag`、`passport_flag`、`mobileno_flag`、`idcard_flag`、`customer_id`。
- **字段说明中不存在「核销额」**：`sanction_loan` 是授信/批准额度（sanctioned），不是坏账核销金额；`disbursed_loan` 是放款额，`outstanding_loan` 是未结清余额。若业务所说「核销额」指坏账核销金额，本数据不支持，需补 `charge_off_amount` / `charge_off_flag`。

### 2.2 质量审计结论（`out/01_数据勘探.json`）

| 问题 | 实测 | 处理 |
|---|---|---|
| 常量列 | `mobileno_flag` 全 1、`idcard_flag` 全 1、`disbursed_date` 恒 2019 | 丢弃，不进特征 |
| 无征信记录占位 | `credit_score=0` 99,692 行（49.92%）、`credit_history=0` 101,552（50.85%）、`average_age=0` 101,753（50.95%），三者高度重合 | 0 置 NaN，新增 `has_credit_record` 指示；分箱单独列「0_无记录」 |
| 信用等级未评级 | `Credit_level=-1` 110,733 行（55.44%） | 新增 `unrated`，`-1` 不参与等级大小 |
| `tenure` 字段异常 | `main_account_tenure` 60.42% 为 0、与 main 放款额 72.89% 相等、含 1e9 哨兵；`sub_account_tenure` 98.45% 为 0；字段说明写「还款期数」，实测形态像金额 | 两列弃用，不做特征 |
| 哨兵 1e9 | `main_account_sanction_loan` / `main_account_disbursed_loan` / `total_sanction_loan` / `total_disbursed_loan` / `main_account_tenure` 各 1 行 | 异常行保留但由比率截断与对数处理吸收；文档明示 |
| 负未结清 | `total_outstanding_loan < 0` 409 行（0.20%），最低 -6,678,296 | 新增 `negative_outstanding` 标记，计算使用率时余额截断为 0 |
| 比率列口径 | `outstanding_disburse_ratio`（说明公式=total_disbursed/total_outstanding）与 `disburse_to_sactioned_ratio` 与公式基本一致（舍入到两位小数，一致率 99.85%/100%），但分母 0 时有 1.0 或 4 万+ 哨兵；`active_to_inactive_act_ratio` 与说明公式不一致（一致率 11.39%） | 三列均不进模型，改用基础字段自算 `utilization` / `disbursed_to_sanction` / `active_share` |
| `ltv` vs `loan_to_asset_ratio` | 相关 0.995，但 `ltv` 平均高约 2.29pp（疑似含附加费用），仅部分一致 | 模型只保留 `loan_to_asset_ratio` 作 LTV 代理 |
| 总额 vs 本笔 | `total_disbursed_loan == disbursed_amount` 仅 1 行相等 | `total_*` 是客户历史汇总口径，`disbursed_amount` 是本笔口径，不混用 |
| 目标与逾期历史 | `total_overdue_no>0` 与标签一致率 75.87%；`main_account_overdue_no` 76.17%、`sub_account_overdue_no` 81.86%、`last_six_month_defaulted_no` 78.01% | 不是标签副本；但可能与目标同期观测，不能作因果/时序解读；单独设 E 组（剔除逾期历史）做稳健性 |
| 日期 | `disbursed_date` 恒为 2019 | 不能做时间切分、时间外验证或滚动率 |

### 2.3 特征工程口径（`out/05_特征工程.json`）

- 清洗与派生：log1p 放款额/车价/月供；LTV 用 `loan_to_asset_ratio`；`sanction_to_asset`、`monthly_payment_burden`、`active_share`、`active_no/inactive_no`（主+子自算）；征信三列 0→NaN + `has_credit_record`；`credit_level_clean` + `unrated`；`enquiry_per_loan`、`recent_new_per_loan`、`overdue_per_loan`；`utilization` = clip(outstanding,0)/total_disbursed（`total_disbursed_loan>0` 的 82,790 行可定义，覆盖 41.45%；其中 331 行负未结清被截断为 0；业务分档表排除 331 行负值后按 82,459 行展示；其余 116,927 行缺失不是真实 0）；`negative_outstanding`。
- 39 维主特征，5 个特征集：
  - A 资产与申请（18 维）；B +征信历史（28 维）；C +额度使用（31 维）；D 全量主模型（39 维）；E 剔除逾期历史（32 维，做同源/同期稳健性）。
- 不进主模型：`customer_id`、`branch_id`、`supplier_id`、`employee_code_id`（高基数标识，仅做业务离散度审计）；`total_*` 中未分解的汇总列（避免与主+子完全共线；模型使用 `total_account_loan_no` 计总笔数及由基础字段自算的比率）；`tenure` 与 3 个不可靠比率列。

## 三、评估协议与统计边界

1. **无时间轴**：全部指标来自 5 折分层 OOF（seed=42），预测值与评估集同分布；无时间外验证、无线上表现、无跨期稳定性结论。上线前需补时间外验证/影子运行。
2. **双口径并列**：AUC / KS / PR-AUC / Brier / ECE 同时报告；Top-K 精确率/lift/捕获。
3. **bootstrap CI**：行级有放回重抽样（一行=一客户，无重复客户），只反映评估集抽样不确定性，不含模型重训方差。
4. **配对检验**：主模型 vs Logistic / 组合规则用同一重抽样索引计算 ΔAUC / ΔTop10 精确率 CI。
5. **模型与特征解释**：gain 份额与置换重要性口径不同；高相关特征会分摊 gain，不做因果解读。置换重要性仅第 1 折模型 + 第 1 折验证集、5 次打乱，±SD 只是打乱随机性。
6. **业务检验**：两比例 z 检验、卡方与 Logistic 均为横截面观察性关联；Logistic 用 HC1 稳健标准误但不解决时间先后与遗漏变量，不是因果；多重比较未校正，p 值仅探索性。
7. **无利润/ROI**：数据无利息、成本、LGD、回收率、额度占用成本，不做 ROI/利润/盈亏平衡；准入建议只是风险排序分层。
8. **滚动率**：数据结构不支持真实滚动率与迁移矩阵（缺多期月末 DPD 状态），只在 `out/04_滚动率与核销口径.json` 中说明并给出静态替代，不构造伪迁移矩阵。
9. **标签与逾期字段边界**：`loan_default` 定义来自字段说明「客户是否逾期」；逾期历史字段与标签相关但不相同，且无法确认观测先后，所有相关表述为「关联/预测」而非「导致」。
