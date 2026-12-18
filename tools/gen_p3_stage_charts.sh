#!/usr/bin/env bash
# 项目3 信贷 —— 全链路缺失的四段：EDA / 预处理 / 特征维度 / 评估
set -u
PY="D:/Project/AppRedirect/workbuddy/binaries/python/envs/smartcharts/Scripts/python.exe"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$REPO_ROOT/tools/dsh-smart-charts/skills/smart-charts/scripts/cli.py"
SRC="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/03_交互可视化/_src"
OUT="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/03_交互可视化"

run() { echo "===== $1 ====="; "$PY" "$CLI" "$2" "${@:3}" --output-dir "$OUT" 2>&1 | tail -c 1200; echo; }

# ── EDA ────────────────────────────────────────────────
run "EDA-1 教育" "$SRC/stage_eda_edu.csv" bar \
  --title "学历越低违约越高：Lower secondary 10.87%，Higher education 只有 5.32%" \
  --subtitle "HomeCredit 评估集 302,511 行 / 整体违约率 8.03% / 每组样本≥500" \
  --x-axis name --y-axis rate_pct \
  --x-name "教育程度" --y-name "违约率 (%)" \
  --sort value \
  --annotation "从 Lower secondary 到 Higher education，违约率单调减半（10.87% → 5.32%），中间的 Secondary 覆盖 21.5 万人、违约率 8.90%。教育不是强变量，但方向确定、样本充足，适合作为基础分层和交互项。"

run "EDA-2 年龄" "$SRC/stage_eda_age.csv" bar \
  --title "20 到 24 岁违约 12.31%，60 岁以上只有 4.91%——年龄是最稳的单因子" \
  --subtitle "按生日换算年龄后九等分 / 每档 1.2 万~4.3 万人 / 单调递减，无反转" \
  --x-axis name --y-axis rate_pct \
  --x-name "年龄段" --y-name "违约率 (%)" \
  --annotation "九个年龄档完全单调：12.31% 一路降到 4.91%，差 2.5 倍。这种单调性是建模里少见的确定性信号——哪怕不做模型，按年龄粗分也能拿到一部分区分度。"

run "EDA-3 缺失" "$SRC/stage_eda_missing.csv" bar \
  --title "41 个原始字段缺失过半，最狠的 COMMONAREA 三兄弟都缺 69.88%" \
  --subtitle "121 个原始申请字段 / 缺失率 Top15 / 评估集 302,511 行" \
  --x-axis name --y-axis miss_pct \
  --x-name "原始字段" --y-name "缺失率 (%)" \
  --annotation "缺失集中在「房屋信息」一族：COMMONAREA、LIVINGAPARTMENTS、FLOORSMIN、YEARS_BUILD 的 AVG/MEDI/MODE 三胞胎同时缺 67%~70%。它们高度共线，直接整族丢掉比逐个插补更划算——这也是后面宽表只留 303 列的原因之一。"

# ── 数据预处理 ──────────────────────────────────────────
run "PREP-1 哨兵值" "$SRC/stage_prep_sentinel.csv" bar \
  --title "18.2% 的 DAYS_EMPLOYED 是占位值 365243：不处理等于把「没工作」当成「在职 1000 年」" \
  --subtitle "HomeCredit 原始表经典陷阱 / 55,130 人 / 两类人群的实际违约率" \
  --x-axis name --y-axis rate_pct \
  --x-name "DAYS_EMPLOYED 取值" --y-name "违约率 (%)" \
  --annotation "55,130 条（18.2%）的 DAYS_EMPLOYED = 365243，是「无业/未申报」的占位符而不是真实天数。直接当数值用会把 1000 年工龄喂进模型；正确做法是转 NaN + 单独留一个 ANOM 标记列。这两类人违约率 5.38% vs 8.62%，标记本身就有信息量。"

run "PREP-2 多表聚合" "$SRC/stage_prep_tables.csv" bar \
  --title "6 张明细表 5,813 万行，压成一张 303 列的用户级宽表" \
  --subtitle "bureau_balance / installments / POS / credit_card / previous / bureau 全量 / 单位万行" \
  --x-axis label --y-axis rows \
  --x-name "数据表" --y-name "行数（万行）" \
  --transform-code 'result = df.copy(); result["rows"] = (result["rows"] / 10000).round(1); result = result.sort_values("rows", ascending=False).reset_index(drop=True)' \
  --annotation "明细 5,813 万行全部按 SK_ID_CURR 聚合成统计量（均值/最大/标准差/近 3-12 个月切片），每张表产出 20~80 列。最大的 bureau_balance 2,730 万行来自 3 列月度账单，只贡献了少量聚合特征——行数多不等于信息多。"

# ── 特征工程 ────────────────────────────────────────────
run "FEAT-1 RFE 曲线" "$SRC/stage_feat_rfe.csv" line \
  --title "301 维砍到 128 维，早停 AUC 只掉 0.0002——冗余远多于信号" \
  --subtitle "折内 RFE / 五折平均 / 纵轴为训练折早停集 AUC × 10000（7921 = 0.7921）" \
  --x-axis n_feat --y-axis auc \
  --x-name "保留特征数" --y-name "早停集 AUC（×10000）" \
  --transform-code 'result = df.sort_values("n_feat", ascending=False).reset_index(drop=True); result["auc"] = (result["auc"] * 10000).round(1)' \
  --annotation "从 301 维砍到 128 维，平均 AUC 0.79209 → 0.79188，只掉 2 个万分点；砍到 54 维才开始明显掉，41 维以下陡降。结论：真正有效的信息集中在百维左右，剩下的多是共线冗余。"

# ── 评估 ────────────────────────────────────────────────
run "EVAL-1 十分位" "$SRC/stage_eval_decile.csv" bar \
  --title "最高风险十分位违约 30.13%，是整体（8.03%）的 3.75 倍" \
  --subtitle "评估集按模型分降序十等分 / 每档约 3 万人 / 最终模型 254 维" \
  --x-axis d --y-axis rate_pct \
  --x-name "风险十分位（1 = 最高风险）" --y-name "实际违约率 (%)" \
  --transform-code 'result = df[df["model"] == "最终模型"].copy(); result = result.sort_values("d").reset_index(drop=True); result["d"] = result["d"].astype(int).astype(str)' \
  --annotation "排序完全单调：最高十分位 30.13%，最低 0.85%，差约 35 倍。这是风控最认的一张图——它不是看 AUC 的小数点，而是直接回答「把最差的 10% 拒掉，能拦住多少坏账、留下的是什么人」。"

run "EVAL-2 KS" "$SRC/stage_eval_ks.csv" line \
  --title "KS 0.4367（基线 0.4072）：拒绝最差 30.1% 时拦截 70.23% 违约" \
  --subtitle "按模型分从高到低累积 / 横轴为拒绝比例 / 两条曲线的最大间距即 KS" \
  --x-axis reject_pct --y-axis tpr_final fpr_final \
  --x-name "拒绝比例 (%)" --y-name "累积占比 (%)" \
  --series-names "违约客户被拦住的累积比例" "正常客户被误伤的累积比例" \
  --annotation "两条线在拒绝 30.1% 处拉得最开：违约捕获 70.23% 减正常客户误伤 26.56% = 43.67 个点，即 KS 0.4367；基线模型 KS 0.4072。风控看 KS 是因为它对「阈值定在哪」更敏感——AUC 是全局排序，KS 直接对应一个可执行的切点。"
echo "ALL DONE"
