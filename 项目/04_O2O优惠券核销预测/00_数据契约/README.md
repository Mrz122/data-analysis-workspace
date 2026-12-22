# 数据契约（项目 04 · O2O 优惠券核销预测）

> 本文件锁定数据来源、标签口径、特征时点与不可混引的外部口径。任何数字改动先改这里再重跑脚本。

## 一、数据来源与声明

- 数据集：天池「生活大实惠：O2O 优惠券使用预测」（dataId=59），2016 年 1–7 月。
- 本地路径：`数据源/O2O_优惠券/raw/`（`数据源/` 被 `.gitignore` 忽略，不入库）。脚本统一经 `lib/paths.py` 推导，默认 `仓库根/数据源/O2O_优惠券`，可用环境变量 `O2O_DATA_DIR` 覆盖。
- **来源声明**：原始 CSV 来自第三方 GitHub 镜像而非天池官方直下，镜像的三重校验与字段核对见 `数据源/O2O_优惠券/README_溯源与验证.md`。
- **采样偏差声明**：官方对 offline 表做过有偏采样（非全量随机抽样），本数据得到的核销率、分布与 lift 只描述该数据内部结构，不外推为 2016 年真实平台总体水平，也不做当期外推。

## 二、源表

| 表 | 文件 | 行数 | 字段 | 用途 |
|---|---|---|---|---|
| offline 训练表 | `ccf_offline_stage1_train.csv` | 1,754,884 | `User_id, Merchant_id, Coupon_id, Discount_rate, Distance, Date_received, Date` | 主表：领券样本与全部标签 |
| online 行为表 | `ccf_online_stage1_train.csv` | 11,429,826 | 同上 + `Action`（无 `Distance`） | 仅背景补充，不进入特征与建模 |
| test 表 | `ccf_offline_stage1_test_revised.csv` | 113,640 | `User_id, Merchant_id, Coupon_id, Discount_rate, Distance, Date_received`（无 `Date`） | 测试集打分（无标签，只报结构/分布） |

offline 结构（`out/01_数据勘探.json`）：

- 领券行（`Coupon_id` 非空）：**1,053,282**；普通消费行（`Coupon_id` 空）：701,602。
- 唯一值：用户 539,438、商户 8,415、券模板 `Coupon_id` 9,738。
- `Distance` 缺失 106,003 行（10.06%）；`Date` 缺失 977,900 行（恰等于未核销领券行数）。
- 时间范围：`Date_received` 20160101–20160615，`Date` 20160101–20160630。
- 整行重复：37,893 行（全部落在领券行）。**本项目保留全部领券行，不去重**——同一自然日同一用户/商户/券的多条领券记录按独立领券事件计入历史聚合。

online 结构（仅背景）：点击/浏览 Action=0 9,401,780（82.26%）、购买 Action=1 1,372,148（12.00%）、领券 Action=2 655,898（5.74%）；含 `Coupon_id` 872,357 行（其中 `"fixed"` 131,546 行，对应直接折扣券）；用户 762,858、商户 7,999。

## 三、标签口径（15 日核销）

- 仅对领券行打标：`gap = Date - Date_received`，按**自然日**差值计算（YYYYMMDD 字符串先转日期，禁止整数直接相减）。
- 正例：`0 ≤ gap ≤ 15`（含领券当天核销）；负例：无 `Date` 或 `gap > 15`。
- 结果：正例 **64,395**（6.11%），负例 988,887（其中窗外核销 `gap > 15` 10,987 行，计负例）；无负 gap。
- gap 分布（75,382 条有核销日期的领券行）：均值 7.82、中位 6、P25=2、P75=10、最大 96；当日核销 5,847 行。
- **窗口完整性核查**：领券止于 20160615，消费止于 20160630，期末 − 领券上界 = 15 天；≥20160616 的领券行 = 0 → 15 日窗口完整，不存在期末截断，以 `out/02_业务分析.json` 的 `window_check` 为准。

## 四、字段编码

**Discount_rate 双格式**（`lib/data.py: parse_discount`，45 个唯一值，解析失败 0）：

| 原始写法 | 行数 | 解析 |
|---|---|---|
| 满减 `x:y` | 1,020,010 | `is_full=1`；`full_amt=x`（门槛 5–300）；`reduce_amt=y`；`discount_ratio=y/x`（自付比例 0.01–0.95） |
| 纯折扣 `0.8` | 33,272 | `is_full=0`；`discount_ratio=0.8`；`full_amt/reduce_amt` 为空 |

`discount_ratio` 两类统一语义为「自付比例」，越低名义让利越大；但满减的 `y/x` 与直接折扣的折扣率是两种业务含义，不能把跨类型的 `discount_ratio` 档位直接解释为折扣力度效应（见 `02_业务分析.json` 的 `discount_type` 与 `discount_ratio_bucket`）。

**Distance**：有序距离编码 0–10（0 ≈ 用户与商户距离 <500m，10 ≈ >5km），缺失 10.06%。保留 `NaN` 并增加 `distance_missing` 标志位；树模型原生处理缺失，不填 11（仅基线规则用 `fillna(11)` 表示最远）。

**测试集结构**（`out/01_数据勘探.json`、`out/07_测试集打分.json`）：

- 113,640 行，20160701–20160731，无 `Date`；`Distance` 缺失 12,064 行（10.62%）；用户 76,309、商户 1,559、券模板 2,050。
- 与 offline 的重叠：用户出现过的行占比 100%（未出现用户仅 4 行）、商户 100%、**券模板仅 16.36%**（验证窗为 85.14%）。
- 打分时的测试集结构：`c_prior_received == 0` 占 **83.64%**，`u_prior_received == 0` 4.92%，`u_prior_consume_days == 0` 35.94%，`is_full` 97.74%。

## 五、特征时点与防泄漏

领券样本宽表 23 个主特征，分五组（无时间特征 `weekday`，对照消融证明其无增益）：

| 组 | 个数 | 特征 |
|---|---|---|
| 静态券面与距离 | 6 | `is_full, full_amt, reduce_amt, discount_ratio, Distance, distance_missing` |
| 用户历史 | 7 | `u_prior_received, u_prior_redeem_cnt, u_prior_redeem_rate, u_prior_consume_days, u_prior_consume_cnt, u_days_since_last_consume, u_days_since_last_receive` |
| 商户历史 | 4 | `m_prior_received, m_prior_redeem_cnt, m_prior_redeem_rate, m_days_since_last_receive` |
| 券模板历史 | 3 | `c_prior_received, c_prior_redeem_cnt, c_prior_redeem_rate` |
| 用户×商户历史 | 3 | `um_prior_received, um_prior_redeem_cnt, um_prior_redeem_rate` |

四条泄漏防线：

1. `Date`（核销日期）与标签同源，不进入特征；`Date_received` 只用于切分和历史时点对齐，不做数值特征。
2. **严格前置（prior-only）**：领券历史只计 `Date_received` 严格早于当前领券日的记录；消费/核销事件只计 `Date` 严格早于当前领券日的事件（按自然日序号 `pd.merge_asof(direction="backward", allow_exact_matches=False)` 对齐）——当天发生的消费/领券不计入当天，避免同日互看。测试集 7 月日期不在 offline 历史日期中，领券次数同样走 `merge_asof` 而非日期等值连接，保证 7 月行能取到截至 6 月的全部先验历史。
3. 不使用 `User_id / Merchant_id / Coupon_id` 数值作为特征，仅作为实体历史聚合的键。
4. 按领券日时间切分：训练 `Date_received ≤ 20160520`（848,036 行，正例率 5.44%），验证 `20160521–20160615`（205,246 行，正例率 8.90%）。

## 六、指标口径

- **全局 AUC**：跨全部领券行按模型分数排序的 ROC AUC（`0.8227`），对应「跨券选人」的投放排序能力。
- **官方口径分组 AUC**：对每个 `Coupon_id` 分组内单独计算 AUC，再对同时含正负样本的组取**宏平均**（`0.5854`）。同时报告按组内行数加权均值（`0.6610`）、中位与 P25/P75、有效组数/覆盖行占比、组内 ≥10 行 / ≥2 正例的大组敏感性。两个口径回答不同问题：全局 AUC 受「不同券模板基础核销率差异」影响，分组 AUC 只衡量同一张券下选人的能力，两者同时报告。
- **Top-K 投放**：按模型分数降序取前 K% 行，报告精确率（命中/触达）、lift（相对验证窗基线 8.90%）、捕获率（命中/全部正例）。
- **抽样不确定性**（`out/10_稳健性与诊断.json`）：行级 bootstrap 1000 次给出全局 AUC、Top10 精确率/lift/捕获、固定阈值 0.0664 的 95% CI；分组 AUC 按 `Coupon_id` 整组 cluster bootstrap 1000 次；配对 bootstrap 500 次比较主模型与静态券面模型 / 业务组合规则的 ΔAUC、ΔTop10 精确率。所有区间只刻画该验证窗内的抽样波动，不消除时间漂移与数据采样偏差。**口径限制**：主指标与配对检验为行级重抽样，未按用户聚类（同一用户多行被视作独立），区间可能略偏窄；只有分组 AUC 做了 `Coupon_id` 整组 cluster bootstrap。
- **阈值舍入口径**（`out/05`、`out/06`、`out/10`）：`out/05` 以未舍入决策阈值（约 0.06639037）算出触达 86,169 行、召回 83.96%；`out/06` 与 `out/10` 用展示阈值 0.0664 重算得 86,155 行、召回 83.95%。两者相差 14 个边界行（0.01pp），报告主口径统一取 0.0664 的 83.95%，引用 `out/05` 时注明未舍入口径。
- **时间外推稳健性**（`out/10_稳健性与诊断.json`）：3 个滚动窗（W1 训练≤03-20 / 验证 03-21~04-20；W2 训练≤04-20 / 验证 04-21~05-20；W3 即主切分），每窗同参重训。**其中 W3 就是主切分，额外独立时间外推证据仅 W1、W2 两窗；扩展训练窗相互包含、彼此重叠，不作为独立重复实验。** 主表 4.33× 是 W3 点估计，跨窗结果用于说明时间外推范围，不能把单窗点估计当未来保证。
- **特征解释口径**（`out/10_稳健性与诊断.json`）：除 LightGBM gain 外，补验证窗置换重要性（AUC 下降，单列打乱 5 次）与全样本 Spearman 共线检查。gain 份额会被相关特征分摊，单项 gain 不解读为独立贡献；置换重要性的 ±SD 仅反映 5 次打乱的随机波动，不是抽样标准误或置信区间，也不作相邻名次的精确比较；高相关特征目前只诊断不删除。
- **业务差异检验**（`out/11_业务差异检验.json`）：分组核销率差异用两比例 z 检验与卡方检验（探索性、未校正 p 值，Bonferroni 参考阈值 0.01），并用全样本控制变量 Logistic 回归（月份固定效应、距离分类、券面与历史计数）看关联方向；均为观察性关联，不是因果效应。**口径限制**：Logit 使用全样本（含验证窗），默认按行独立估计标准误，未按用户/商户聚类，p 值与 OR 置信区间偏乐观，只用于判断方向与量级。
- **增量与因果边界**：所有 lift / 精确率均为**预测性命中**，不是发放优惠券带来的因果 uplift；无成本字段，不计算 ROI 或利润。

## 七、复现入口

脚本均以自身位置锚定路径，在项目目录下按顺序执行即可（Windows 下 `PYTHONIOENCODING=utf-8` 仅为避免控制台中文乱码，不影响结果）：

```
python 01_数据准备/s1_勘探.py          # → out/01_数据勘探.json
python 02_业务分析/s2_业务分析.py      # → out/02_业务分析.json
python 02_业务分析/s2b_四象限.py       # → out/08_四象限.json + out/data/quadrant_*.csv
python 02_业务分析/s2c_漏斗与RF.py     # → out/09_漏斗与RF分层.json + out/data/valid_rf_segments.csv
python 03_特征工程/s3_特征宽表.py      # → out/03_特征工程.json + out/data/features_coupon.parquet
python 02_业务分析/s2d_业务差异检验.py # → out/11_业务差异检验.json（需先跑 s3）
python 04_模型构建/s4_基线.py          # → out/04_基线.json
python 04_模型构建/s5_建模.py          # → out/05_模型评估.json + out/data/valid_scores.parquet
python 04_模型构建/s5b_稳健性与诊断.py # → out/10_稳健性与诊断.json（需先跑 s5）
python 05_投放策略/s6_投放策略.py      # → out/06_投放策略.json
python 08_可视化/s7_图表.py            # → 08_可视化/figs/ 图 01–10
python 04_模型构建/s8_测试集打分.py    # → out/07_测试集打分.json + out/data/submission_o2o.csv
python 08_可视化/s7b_补充图表.py       # → 08_可视化/figs/ 图 11–13
```

补充说明：`s2c` 读取 `out/02_业务分析.json` 的 online 汇总，需先运行 `s2`；`s2d` 读取特征宽表，需先运行 `s3`；`s5b` 依赖 `out/05`、`valid_scores.parquet`、`lgbm_main.pkl`，需先运行 `s5`；`s2b`/`s2c` 输出分别为 `out/08`、`out/09`，与 `s8_测试集打分.py` 的 `out/07` 互不覆盖。
