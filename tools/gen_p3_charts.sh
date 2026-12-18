#!/usr/bin/env bash
# 项目3 信贷违约预测 —— 建模全程交互图
set -u
PY="D:/Project/AppRedirect/workbuddy/binaries/python/envs/smartcharts/Scripts/python.exe"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$REPO_ROOT/tools/dsh-smart-charts/skills/smart-charts/scripts/cli.py"
SRC="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/03_交互可视化/_src"
OUT="$REPO_ROOT/项目/03_HomeCredit信贷违约预测/03_交互可视化"

run() { echo "===== $1 ====="; "$PY" "$CLI" "$2" "${@:3}" --output-dir "$OUT" 2>&1 | tail -c 1500; echo; }

# 1) 迭代增量瀑布
run "P3-1 迭代链" "$SRC/iter_chain.csv" waterfall \
  --title "0.77156 到 0.78935：五个阶段攒出 +0.0178 AUC" \
  --subtitle "HomeCredit 评估集 302,511 行 / 五折 CV 同口径 OOF / 违约率 8.03%" \
  --x-axis stage --y-axis delta \
  --transform-code 'result = df.dropna(subset=["delta"])[["stage","delta"]].copy(); result["delta"] = result["delta"].astype(float); result = result.reset_index(drop=True)' \
  --annotation "AUC 从 0.77156 爬到 0.78935，+0.0178 全部由四个可单独归因的批次贡献。前两步（时间窗 +0.0087、比率分箱 +0.0056）吃掉八成增益，后面调参+剔除无效块补 +0.0023——特征比调参值钱。"

# 2) P1 单块归因
run "P3-2 P1单块归因" "$SRC/p1_blocks.csv" bar \
  --title "五个特征块里两块为负：p1b 掉 0.00033、p1d 掉 0.00025，被物理剔除" \
  --subtitle "相对 v3 基线的单块增量 / 同评估集同五折同早停协议" \
  --x-axis block --y-axis auc_delta \
  --y-name "AUC 增量" \
  --annotation "p1e 位置卡单独就值 +0.00115，p1a 几乎为零，p1b/p1d 是负的。所以最终把这两块 47 维物理删掉——重跑后 OOF 反而 +0.00015（0.78920→0.78935），属噪声级，剔除无代价。"

# 3) 利润曲线
run "P3-3 利润曲线" "$SRC/profit_curve.csv" line \
  --title "最优通过率 79% 时利润率 4.11%，全放行回放仅 2.65%" \
  --subtitle "历史排序模拟 / r=8% LGD=65% / 通过率 50%~100%" \
  --x-axis approval_rate --y-axis profit_pct_base profit_pct_final \
  --series-names "基线模型" "最终模型" \
  --transform-code 'result = df.copy(); result["profit_pct_base"] = result["profit_pct_base"] * 100; result["profit_pct_final"] = result["profit_pct_final"] * 100; result["approval_rate"] = result["approval_rate"] * 100' \
  --annotation "通过率 79% 附近是利润峰值：最终模型 4.11%，基线峰值 3.96%；全放行端点最终模型 2.65%、基线 2.60%（按样本实际坏账率代入 EV 的静态基准 2.14%，与曲线口径不同）。模型相对基线峰值 +0.15pp，筛选本身在全放行回放口径下约 +1.47pp——排序能力和决策规则在峰值附近对齐。"

# 4) SHAP Top20
run "P3-4 SHAP Top20" "$SRC/shap_top.csv" bar \
  --title "外部征信聚合列 ext_mean 独占 18%，自建特征拿下 Top20 的 8 席" \
  --subtitle "TreeSHAP / 1.7 万未训练样本 / 占 Top20 总贡献比" \
  --x-axis feature --y-axis share_of_top20 \
  --y-name "占 Top20 贡献比 (%)" \
  --transform-code 'result = df.copy(); result["share_of_top20"] = result["share_of_top20"] * 100; result = result.sort_values("share_of_top20", ascending=False).reset_index(drop=True)' \
  --annotation "ext_mean 一个聚合列就占 18%，反超任何单列征信；Top20 里自建特征 8 席、合计约 47%。解释层和批次归因对得上——唯一有增益的 p1e 块，成员也留在了榜上。"

# 5) Optuna 收敛
run "P3-5 调参收敛" "$SRC/optuna_trials.csv" line \
  --title "40 次贝叶斯搜索：前 3 次就到 0.7846，后面 37 次只换来 0.005" \
  --subtitle "Optuna TPE / 3 折调参 800 轮 / 纵轴为各试验 OOF AUC" \
  --x-axis number --y-axis value \
  --y-name "OOF AUC" \
  --transform-code 'result = df[df["state"] == "COMPLETE"][["number","value"]].copy(); result = result.sort_values("number").reset_index(drop=True)' \
  --annotation "第 3 次试验已经到 0.78457，40 次跑完最高 0.7892——边际收益肉眼可见地衰减。调参值钱的部分在前 10 次，后面在磨小数点。"

# 6) 配对 bootstrap 分布
run "P3-6 bootstrap分布" "$SRC/bootstrap_deltas.csv" histogram \
  --title "2000 次配对重采样，Δ 全部落在 0 右侧：95% CI [+0.0165, +0.0192]" \
  --subtitle "分层配对 bootstrap / 固定 n1、n0 / 同一重采样索引喂两模型" \
  --x-axis delta \
  --x-name "AUC 差值 Δ" \
  --annotation "2000 次里没有一次 Δ ≤ 0，区间整体在 0 右侧且离得很远（Δ/SE≈25.8）。配对设计把方差压到非配对的 0.33 倍——同一批样本喂两个模型，差的只是模型本身。"

echo "ALL DONE"
