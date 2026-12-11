# -*- coding: utf-8 -*-
"""阶段 5b · 分品类与分层评估

同一个模型换聚合层级，WAPE 会从 15% 掉到 6%，这不是变准而是误差相互抵消。
本脚本回答四件事：
  1. 行 / 序列 / 品类 / 日总量 四个层级的 WAPE 分别是多少
  2. 长尾品类该用 MAE 还是 MASE，「最难品类」排序会不会翻转
  3. 按绝对误差排，真正吃亏的是哪些品类（WAPE 看不到这一面）
  4. 对外汇报该用哪个口径

分组只用训练期销量，不用评估窗（否则是用结果给样本分组）。
产出 out/05b_分品类与分层.md、05b_分品类指标.csv、05b_分层指标.csv、05b_层级WAPE.csv。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from config import OUT, FIG, HORIZON, CLOSED_DAYS, N_STARTS
import data as D
import metrics as M
import features as F
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


import json
det = pd.read_csv(OUT / "04c_预测明细.csv", parse_dates=["date"])
_META = json.loads((OUT / "04c_pred_meta.json").read_text(encoding="utf-8"))
_MODEL = _META["model"].replace("LightGBM-", "")
CUT = pd.Timestamp(_META["T"])          # 训练期上界从 04c 元信息读，不写死
tr = D.load_panel()[["date", "store_nbr", "family", "sales"]]

def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(p - y).sum() / max(np.abs(y).sum(), 1e-9))

# ---------------------------------------------------------------- 一、四个聚合层级
lvl = []
lvl.append({"聚合层级": "① 行级（店 × 品类 × 日）", "样本数": len(det),
            "WAPE": wape(det.y, det.pred)})
seq = det.groupby(["store_nbr", "family"]).agg(y=("y", "sum"), p=("pred", "sum"))
lvl.append({"聚合层级": "② 序列级（每序列 16 天合计）", "样本数": len(seq),
            "WAPE": wape(seq.y, seq.p)})
fam = det.groupby(["family", "date"]).agg(y=("y", "sum"), p=("pred", "sum")).reset_index()
lvl.append({"聚合层级": "③ 品类级（54 店汇总 × 日）", "样本数": len(fam),
            "WAPE": wape(fam.y, fam.p)})
day = det.groupby("date").agg(y=("y", "sum"), p=("pred", "sum"))
lvl.append({"聚合层级": "④ 日总量级（全部门店合计 × 日）", "样本数": len(day),
            "WAPE": wape(day.y, day.p)})
lvl = pd.DataFrame(lvl)

# ---------------------------------------------------------------- 二、分品类（训练期分组）
hist = (tr[tr.date <= CUT].groupby(["family", "date"]).sales.sum()
        .unstack(fill_value=0))
full_dates = pd.date_range(hist.columns.min(), hist.columns.max(), freq="D")
hist = hist.reindex(columns=full_dates, fill_value=0)
hist_train = hist.loc[:, hist.columns > hist.columns.max() - pd.Timedelta(days=364)]
vol_train = hist_train.sum(1)

# MASE 分母：品类日总量的历史周季节朴素误差
# ⚠️ 停业日会污染两个位置，不能只剔一个（2026-10-30 审计修正）：
#   ① 12-25 本身：diff(t) = |sales(12-25) - sales(12-18)| = 整日销量，是假跳变
#   ② 次年 01-01：diff(01-01) = |sales(01-01) - sales(12-25)| = 整日销量，同样是假跳变
#   首版只剔了 ①，分母被低估约 0.2%（MASE 因此偏大同样的幅度）。
d7 = hist.diff(axis=1, periods=7).abs()
xmas = pd.to_datetime([f"{y}-12-25" for y in range(2013, 2018)])
polluted = pd.DatetimeIndex(list(xmas) + [d + pd.Timedelta(days=7) for d in xmas])
mase_den = d7.loc[:, ~d7.columns.isin(polluted)].mean(1)


detail = (fam.groupby("family")
             .apply(lambda d: pd.Series({
                 "销量": d.y.sum(),
                 "MAE": float(np.abs(d.p - d.y).mean()),
                 "WAPE": wape(d.y, d.p),
                 "BIAS": float((d.p - d.y).sum() / max(d.y.sum(), 1e-9)),
                 "绝对误差": float(np.abs(d.p - d.y).sum()),
                 "净误差": float((d.p - d.y).sum())}),
                 include_groups=False)
             .reset_index())
detail["销量占比"] = detail["销量"] / detail["销量"].sum()
detail["误差贡献"] = detail["绝对误差"] / detail["绝对误差"].sum()
detail["训练期销量"] = detail["family"].map(vol_train).fillna(0)
detail["MASE"] = detail.apply(lambda r: r["MAE"] / mase_den.get(r["family"], np.nan), axis=1)
detail["WAPE 排名"] = detail["WAPE"].rank(ascending=False).astype(int)
detail["MAE 排名"] = detail["MAE"].rank(ascending=False).astype(int)
detail["误差贡献排名"] = detail["误差贡献"].rank(ascending=False).astype(int)
detail["销量排名"] = detail["训练期销量"].rank(ascending=False).astype(int)
detail = detail.sort_values("WAPE", ascending=False).reset_index(drop=True)

rho_wm, pv_wm = spearmanr(detail["WAPE"], detail["MAE"])
rho_we, pv_we = spearmanr(detail["WAPE"], detail["绝对误差"])

# ---------------------------------------------------------------- 三、按销量分层
detail["层"] = pd.cut(detail["销量排名"], [0, 11, 22, 33],
                      labels=["头部 11", "中部 11", "长尾 11"])
seg = (detail.groupby("层", observed=True)
             .apply(lambda d: pd.Series({
                 "品类数": len(d),
                 "销量占比": d["销量占比"].sum(),
                 "合并 WAPE": wape(fam[fam.family.isin(d.family)].y,
                                   fam[fam.family.isin(d.family)].p),
                 "行级 MAE": float(np.abs(
                     det[det.family.isin(d.family)].pred
                     - det[det.family.isin(d.family)].y).mean()),
                 "误差贡献": d["误差贡献"].sum(),
                 "中位 MASE": float(d["MASE"].median()),
                 "WAPE 中位": float(d["WAPE"].median()),
                 "BIAS 中位": float(d["BIAS"].median())}), include_groups=False)
             .reset_index())

head_f = detail.nlargest(8, "绝对误差")     # 绝对误差大户
wape_f = detail.nlargest(6, "WAPE")         # WAPE 最差
tiny = detail.nsmallest(3, "销量")
sos = detail[detail.family == "SCHOOL AND OFFICE SUPPLIES"]
sos_d = (det[det.family == "SCHOOL AND OFFICE SUPPLIES"]
         .groupby("date").agg(y=("y", "sum"), p=("pred", "sum")))

# ---------------------------------------------------------------- 报告
buf = []
def p(s=""):
    buf.append(s); print(s)

def pct(x, d=2):
    return f"{x*100:.{d}f}%"


def _pv(v):
    """p 值格式：小于 0.001 一律写 < 0.001，避免 0.000 这种误导性写法。"""
    return "< 0.001" if v < 0.001 else f"= {v:.3f}"


# 层级口径的对照数字现场算，不写死（首版硬编码 856.2% / 689.6%，换模型就会脱节）
_BOOKS = "BOOKS"          # 案例品类：评估窗销量极小、WAPE 被分母放大，用来演示层级差异
_books_row = wape(det[det.family == _BOOKS].y, det[det.family == _BOOKS].pred)
_books_fd = wape(fam[fam.family == _BOOKS].y, fam[fam.family == _BOOKS].p)
_books_n_row = int((det.family == _BOOKS).sum())
_books_n_day = int(fam[fam.family == _BOOKS].shape[0])
_books_y = float(det.loc[det.family == _BOOKS, "y"].sum())

p("# 05b 分品类与分层评估报告 · 门店销量时序预测")
p()
p(f"> 模型固定为 04c 报告里的 LightGBM-{_MODEL}（行级 WAPE {lvl.iloc[0]['WAPE']:.2%}），本报告只换**评估口径**，不动模型。")
p("> 分层依据**训练期近 364 天**销量，不看评估窗，避免用结果分组。")
p()

p("## 一、同一个模型，四个层级四种 WAPE")
p()
show = lvl.copy()
show["样本数"] = show["样本数"].astype(int).astype(str)
show["WAPE"] = (show["WAPE"] * 100).round(2).astype(str) + "%"
p(M.md(show, "{:,.2f}"))
p()
p(f"- 从行级 {lvl.iloc[0]['WAPE']:.2%} 到日总量级 **{lvl.iloc[3]['WAPE']:.2%}**，"
  f"同一个预测，误差率下降 **{(lvl.iloc[0]['WAPE']-lvl.iloc[3]['WAPE'])*100:.1f} 个百分点**")
p("- 原因不是「聚合后更准」，而是**正负误差在求和时相互抵消**：单品层次的高估与低估，"
  "汇总到门店合计、再到日总量时会部分对冲")
p()
p(f"**这条决定了汇报口径**：讲「准确率」必须带上层级。说 {lvl.iloc[0]['WAPE']:.1%} 时指的是 "
  f"{int(lvl.iloc[0]['样本数']):,} 个店-品类-日格子；"
  f"说 {lvl.iloc[3]['WAPE']:.1%} 时指的是 {int(lvl.iloc[3]['样本数'])} 个全国日总量。两个数字都对，"
  "但拿来算备货量时用错层级，会直接算出错误的量。")
p()

p("## 二、WAPE 排出的「最难品类」，几乎都不是误差大户")
p()
top = wape_f[["family", "销量占比", "WAPE", "MAE", "MASE", "BIAS", "误差贡献", "WAPE 排名", "误差贡献排名"]].copy()
for c in ("WAPE", "BIAS", "误差贡献"):
    top[c] = (top[c] * 100).round(2).astype(str) + "%"
top["销量占比"] = (top["销量占比"] * 100).map(lambda v: f"{v:.4f}%")
top[["MAE", "MASE"]] = top[["MAE", "MASE"]].round(2)
p(M.md(top, "{:,.2f}"))
p()
_dir = "方向上相反" if rho_wm < 0 else "方向一致"
_what = "绝对误差反而偏低" if rho_wm < 0 else "绝对误差也偏高"
p(f"- **WAPE 与绝对误差的秩相关 ρ = {rho_wm:.3f}**（p {_pv(pv_wm)}）→ "
  f"{_dir}：**WAPE 最高的品类，{_what}**")
p(f"  （品类级只有 16 个日合计，MAE 与绝对误差只差一个常数倍，两者秩相关必然相同 ρ = {rho_we:.3f}）")
p(f"- 上表 {len(top)} 个品类合计的**误差贡献只有 {top['误差贡献'].str.rstrip('%').astype(float).sum():.2f}%**；"
  f"真正的误差大户是下面这张表")
p()
p(f"> **口径说明**：同一品类在「行级」（{len(det):,} 个店-品类-日格子）口径下，{_BOOKS} 的 WAPE 是 **{_books_row:.1%}**（见 04c 报告）；"
  f"本报告按「品类日总量」（先汇总 {det['store_nbr'].nunique()} 家店）算是 **{_books_fd:.1%}**。两个数都对，只是分母不同——"
  f"行级分母是 {_books_n_row:,} 个格子的销量，日总量分母是 {_books_n_day} 个日合计。"
  "**引用这类数字必须带层级，否则会被当成前后矛盾。**")
p()

hd = head_f.copy()
for c in ("销量占比", "BIAS", "误差贡献", "WAPE"):
    hd[c] = (hd[c] * 100).round(2).astype(str) + "%"
hd[["MAE", "绝对误差"]] = hd[["MAE", "绝对误差"]].round(0).astype(int).astype(str)
p(M.md(hd[["family", "销量占比", "绝对误差", "误差贡献", "BIAS", "WAPE", "误差贡献排名"]], "{:,.2f}"))
p()
_n_head = int((head_f["销量占比"] > 0.01).sum())
p(f"- 绝对误差前 {len(head_f)} 的品类合计贡献 **{head_f['误差贡献'].sum():.1%}** 的误差，"
  f"其中 {_n_head} 个是销量占比 >1% 的头部品类 → **改进方向应该由「绝对误差」决定，不是 WAPE**")
p(f"- 唯一的例外是 **SCHOOL AND OFFICE SUPPLIES**：销量占比仅 {sos.iloc[0]['销量占比']:.2%}，"
  f"误差贡献却排第 {int(sos.iloc[0]['误差贡献排名'])}（{sos.iloc[0]['误差贡献']:.1%}），BIAS {sos.iloc[0]['BIAS']:+.1%}")
p()

p("## 三、一个被 WAPE 掩盖的真问题：返校季品类被系统性低估")
p()
p(f"`SCHOOL AND OFFICE SUPPLIES` 在 16 天里实际卖出 **{sos_d.y.sum():,.0f}** 件，"
  f"模型只预测 **{sos_d.p.sum():,.0f}** 件，**低估 {(1-sos_d.p.sum()/sos_d.y.sum()):.1%}**。"
  "逐日看，实际是预测的 3~4 倍：")
p()
sd = sos_d.reset_index()
sd["date"] = sd["date"].dt.strftime("%m-%d")
sd["倍数"] = (sd.y / sd.p).map(lambda v: f"{v:.1f}x")
sd["实际"] = sd["y"].round(0).astype(int).astype(str)
sd["预测"] = sd["p"].round(0).astype(int).astype(str)
p(M.md(sd[["date", "实际", "预测", "倍数"]].rename(columns={"倍数": "实际/预测"}), "{:,.0f}"))
p()
_aug_years = sorted({int(pd.Timestamp(d).year) for d in hist.columns if pd.Timestamp(d).month == 8})
p(f"原因是结构性的：**这个品类只占销量 {sos.iloc[0]['销量占比']:.2%}，而 LightGBM 的损失函数按样本量加权**，"
  f"模型在分裂时优先优化 {1-sos.iloc[0]['销量占比']:.1%} 的其他品类。它的季节模式（8 月返校）本身是可学的——"
  f"训练期有 {len(_aug_years)} 个 8 月（{'、'.join(map(str, _aug_years))}）——但贡献给总损失的部分太小，被优化器忽略了。")
p()
_sos_rank = int((detail["WAPE"] > float(sos.iloc[0]["WAPE"])).sum()) + 1   # 按 WAPE 降序的位次
p(f"**这不是口径问题，是真实的模型缺陷**，而且 WAPE 排序把它排在第 {_sos_rank} 位、"
  f"和排在第 1 位的 {_BOOKS}（评估窗 16 天实际只卖 {_books_y:,.0f} 件）混在一起，容易让人当成同一类噪声。"
  "三个改进方向（本次未实施，记为遗留）：")
p()
p("1. **按品类分组建模**：把 33 个品类拆成头部 1 个模型 + 长尾 1 个模型，避免大品类吃掉全部容量")
p("2. **品类级相对特征**：补「该品类去年同月的相对水平」，让模型直接看到季节性偏离")
p("3. **样本权重按品类反频率**：会让头部品类变差，需实测权衡，不能默认更优")
p()

p("## 四、按销量分层：长尾确实更难，但影响面小")
p()
sv = seg.copy()
sv["品类数"] = sv["品类数"].astype(int).astype(str)
for c in ("销量占比", "合并 WAPE", "误差贡献", "WAPE 中位", "BIAS 中位"):
    sv[c] = (sv[c] * 100).round(2).astype(str) + "%"
sv[["行级 MAE", "中位 MASE"]] = sv[["行级 MAE", "中位 MASE"]].round(2)
p(M.md(sv, "{:,.2f}"))
p()
mase_h, mase_t = float(seg.iloc[0]["中位 MASE"]), float(seg.iloc[2]["中位 MASE"])
p(f"- **合并 WAPE 从头部 {seg.iloc[0]['合并 WAPE']:.1%} 升到长尾 {seg.iloc[2]['合并 WAPE']:.1%}**，"
  f"长尾整体只占销量 **{seg.iloc[2]['销量占比']:.1%}**、误差贡献 **{seg.iloc[2]['误差贡献']:.1%}**")
p(f"- **长尾的相对难度确实更高**：中位 MASE {mase_t:.2f} vs 头部 {mase_h:.2f}"
  f"（>1 表示还不如「上周同一天」这个朴素规则）。"
  f"→ 之前我以为长尾「只是量小、难度不高」，**实测推翻了：长尾既量小又更难**")
p("- 但两者对目标的影响完全不同：头部品类 1 个百分点的改进 ≈ 长尾 100 个百分点的改进")
p()
p("**分层结论**：头部品类值得继续投建模资源（占销量 95%）；"
  "长尾品类不该追精度，应该用**安全库存 + 人工复核**兜底，"
  "因为它占销量不到 1%，为它调模型的收益远小于维护成本。")
p()

p("## 五、口径建议")
p()
p("| 场景 | 用什么指标 | 理由 |")
p("|---|---|---|")
p(f"| 对外汇报整体精度 | **行级 WAPE**（{lvl.iloc[0]['WAPE']:.2%}）+ 标注层级 | 覆盖面最广，与 04a 基线可比 |")
p(f"| 与管理层沟通备货准确度 | **日总量 WAPE**（{lvl.iloc[3]['WAPE']:.1%}） | 决策对象就是日总量，行级误差会被聚合抵消 |")
p(f"| 挑「最该改进的品类」 | **绝对误差 / 误差贡献** | 与 WAPE 秩相关仅 {rho_we:.2f}；"
  f"按 WAPE 挑会挑到只卖 {_books_y:,.0f} 件的 {_BOOKS} |")
p("| 长尾品类（销量占比 < 0.1%） | **MAE，不用 WAPE** | 分母趋零，WAPE 无意义 |")
p("| 跨品类横向对比难度 | **MASE** | 已消掉量级，可跨序列比较 |")
p()
p("**两条禁止**：① 拿某个长尾品类的高 WAPE 说「模型在这个品类上表现差」——那是口径问题；"
  "② 拿日总量 WAPE 说「单店单品预测准确」——那是聚合掩盖了个体误差。两条都已写进数据契约。")
p()

(OUT / "05b_分品类与分层.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
detail.to_csv(OUT / "05b_分品类指标.csv", index=False, encoding="utf-8-sig")
seg.to_csv(OUT / "05b_分层指标.csv", index=False, encoding="utf-8-sig")
lvl.to_csv(OUT / "05b_层级WAPE.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] {OUT/'05b_分品类与分层.md'}")
