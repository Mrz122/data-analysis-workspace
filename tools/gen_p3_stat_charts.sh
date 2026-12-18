#!/usr/bin/env bash
# 信贷专题 · 统计建模与模型验证（单变量 IV / 可解释基线 / 校准 / 决策 / 稳定性）
set -u
PY="D:/Project/AppRedirect/workbuddy/binaries/python/envs/smartcharts/Scripts/python.exe"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$REPO_ROOT/tools/dsh-smart-charts/skills/smart-charts/scripts/cli.py"
SRC="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/04_统计建模/_src"
OUT="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/04_统计建模"

run() { echo "===== $1 ====="; "$PY" "$CLI" "$2" "${@:3}" --output-dir "$OUT" 2>&1 | tail -c 900; echo; }

# 1) 单变量信息量（IV）
run "STAT-1 IV" "$SRC/chart_iv.csv" bar \
  --title "前 8 个字段里只有 2 个够得上「强」：两个外部评分各 0.33、0.31" \
  --subtitle "评估集 302,511 行 / WOE 等频分箱 / IV 阈值 0.02 弱、0.1 中等、0.3 强 / 27 个字段中按 IV 降序取前 8" \
  --x-axis feature --y-axis iv \
  --x-name "原始字段" --y-name "IV（信息量）" \
  --annotation "EXT_S3 0.331、EXT_S2 0.305 两个外部评分跨过「强」的门槛，第三名 EXT_S1 就掉到 0.150。再往后的 19 个字段 IV 全在 0.051 以下，收入、车、房、子女数这些「直觉特征」单独看几乎不携带信息。"

# 2) 可解释基线 vs GBDT
run "STAT-2 模型对比" "$SRC/chart_models.csv" bar \
  --title "逻辑回归评分卡 0.7368：比 GBDT 基线低 0.035，比最终模型低 0.052" \
  --subtitle "同一评估集 / 同一五折划分 / 逻辑回归用折内 WOE 编码，无泄露 / AUC ×10000" \
  --x-axis model --y-axis auc_k \
  --x-name "模型" --y-name "OOF AUC（×10000）" \
  --annotation "17 个字段的线性组合拿到 0.7368，已经是 GBDT 基线的 95.5%、最终模型的 93.4%——大头信息就藏在单变量的单调关系里。剩下那 0.052 来自非线性与交互，代价是丢掉系数可解释性，所以两条轨道都值得留。"

# 3) 概率校准
run "STAT-3 校准" "$SRC/chart_calibration.csv" line \
  --title "三个模型的预测概率都贴着实际违约率，最大偏差 0.35 个百分点" \
  --subtitle "按预测概率 1% 宽分桶 / 横轴为桶的下界（%）/ 纵轴为该桶实际违约率 / 其余为空格不连线" \
  --x-axis bucket --y-axis final base lr \
  --x-name "预测违约概率档（%）" --y-name "该档实际违约率（%）" \
  --transform-code 'result = df.copy(); result["bucket"] = result["bucket"].astype(int).astype(str)' \
  --series-names "最终模型" "基线模型" "逻辑回归评分卡" \
  --annotation "三条线几乎重合在对角线上：最终模型 ECE 0.35pp、基线 0.35pp、逻辑回归 0.13pp。GBDT 没做 Platt/Isotonic 修正也能直接用概率定价——因为训练用的是对数损失，本来就优化概率。"

# 4) 决策曲线
run "STAT-4 决策曲线" "$SRC/chart_dca.csv" line \
  --title "风险阈值超过 8.03% 后，全批的净收益转负，模型仍然为正" \
  --subtitle "决策曲线分析 / 净收益 = 捕获率 − 误伤率 × 阈值odds / 纵轴为每 100 名申请人的净真阳性数" \
  --x-axis threshold_pct --y-axis model_final model_base treat_all \
  --x-name "风险阈值（%）" --y-name "每 100 人净收益" \
  --transform-code 'result = df.copy(); result["threshold_pct"] = result["threshold_pct"].round(0).astype(int).astype(str)' \
  --series-names "最终模型" "基线模型" "全部批准（不筛选）" \
  --annotation "阈值 8.03% 是不筛选的盈亏平衡点，越过它「全批」的净收益就变负；模型线在这个点之后仍然明显为正，且一直压着基线。这条线回答的是「把阈值定在多少才划算」，比 AUC 更接近审批决策。"

# 5) 跨期稳定性
run "STAT-5 跨期" "$SRC/chart_segments.csv" bar \
  --title "客群违约率从 9.26% 降到 6.81%，GBDT 两段的 AUC 只差 0.3~1.9 个千分点" \
  --subtitle "按 DAYS_ID_PUBLISH 中位数把评估集切成早/近两段 / 各约 15.1 万笔 / AUC ×10000" \
  --x-axis segment --y-axis lr base final \
  --x-name "申请时段" --y-name "AUC（×10000）" \
  --series-names "逻辑回归评分卡" "基线模型" "最终模型" \
  --annotation "两段客群的实际违约率差了 2.45 个百分点，但两个 GBDT 模型的 AUC 只差 0.32、1.85 个千分点（逻辑回归差 1.81 个，且近期更低，对客群变化更敏感）。风险水平在变、排序能力没变——这才是模型能跨期使用的前提。"

# 6) 五折稳定性
run "STAT-6 五折" "$SRC/chart_folds.csv" line \
  --title "五折 AUC 波动：最终模型 ±0.0025，略小于基线 ±0.0028" \
  --subtitle "StratifiedKFold(5, shuffle, seed=42) / 每折内独立算 WOE 与训练 / AUC ×10000" \
  --x-axis fold --y-axis lr base final \
  --x-name "交叉验证折" --y-name "AUC（×10000）" \
  --series-names "逻辑回归评分卡" "基线模型" "最终模型" \
  --annotation "最终模型五折标准差 0.0025，比基线的 0.0028 略小（约 0.86 倍）——加特征没有换来「某折特别好运」。逻辑回归 0.0036 波动最大，符合线性模型对划分更敏感的经验。"

# 7) 分数分布漂移
run "STAT-7 PSI" "$SRC/chart_psi.csv" bar \
  --title "早期 12.7% 挤在最高风险档、近期只剩 7.3%：人群整体左移" \
  --subtitle "最终模型 OOF 分数十等分 / 早期与近期各 50% 样本的占比对比 / PSI<0.1 视为稳定" \
  --x-axis bin --y-axis early_pct late_pct \
  --x-name "分数分档（D1 低风险 → D10 高风险）" --y-name "占比（%）" \
  --series-names "早期申请（前 50%）" "近期申请（后 50%）" \
  --annotation "早期申请有 12.74% 落在最高风险档 D10，近期只剩 7.26%；最低档 D1 则从 7.62% 升到 12.38%——整个人群向低风险端移动。这正好解释了违约率为什么从 9.26% 降到 6.81%：不是模型变强，是进件客群变好了。PSI 0.0924 已贴近 0.1 警戒线，值得按月监控。"

# 8) 外推：AUC 双口径（OOF vs 时间外推测试集）
run "STAT-8 AUC双口径" "$SRC/chart_auc_scope.csv" bar \
  --title "换测试集：GBDT 稳住了（-0.15 个千分点），评分卡掉 13 个千分点" \
  --subtitle "最近 5,000 笔申请（违约 10.50%）/ 纵轴为距 0.70 的千分点，36.8 即 AUC 0.7368" \
  --x-axis model --y-axis oof_auc hold_auc \
  --x-name "模型" --y-name "AUC（距 0.70 的千分点）" \
  --label all \
  --series-names "五折 OOF（302,511 笔）" "时间外推测试集（5,000 笔）" \
  --transform-code 'result = df.copy(); result["oof_auc"] = ((result["oof_auc"] - 0.70) * 1000).round(2); result["hold_auc"] = ((result["hold_auc"] - 0.70) * 1000).round(2)' \
  --annotation "GBDT 从 89.35 走到 89.20（-0.15 个千分点，z=-0.02，噪声级）；评分卡从 36.75 掉到 23.73（-13.0 个千分点）。线性模型对客群变化更敏感——它吃的是单变量单调关系，客群一换、分布一偏，排序就跟着走。测试集 AUC 的 95% CI 是 [0.770, 0.809]，任何小于 0.02 的差异在这份测试集上都读不出来。"

# 9) 外推：校准偏差双口径
run "STAT-9 校准双口径" "$SRC/chart_calib_scope.csv" bar \
  --title "评估集上偏差在 ±0.5pp 内，换到外推窗中高风险段低估 0.9~3.0pp" \
  --subtitle "按预测分数五等分 / 偏差 = 实际违约率 − 平均预测 / 正值代表低估风险" \
  --x-axis bin --y-axis oof_gap hold_gap \
  --x-name "预测分数分位（Q5 = 最高风险）" --y-name "校准偏差（百分点）" \
  --label all \
  --series-names "五折 OOF" "时间外推测试集" \
  --annotation "OOF 上五档偏差在 -0.13 ~ +0.42 之间，基本贴住；外推窗上 Q1/Q2 仍然略高估（-0.58 / -0.51），Q3 以上系统性低估（+0.92 ~ +2.98pp，最高风险的 Q5 差 2.98pp）。模型对「谁是坏客户」判断没问题（AUC 只差 -0.16 个千分点），把「多坏」低估了——因为测试集违约率 10.50%，比训练池高 2.47pp，它从没见过这么差的客群。"
