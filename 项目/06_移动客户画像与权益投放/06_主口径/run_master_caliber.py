# -*- coding: utf-8 -*-
"""项目 06 · 链路 × 特征数 × 指标 唯一主口径表。

把三条既有链在同一冻结测试批（`data/mobile_fujian_test.csv`，剔除 ≥91 岁后 49,958 行）上
各跑一次推理，落到同一张主口径表，避免不同口径的 AUC / Top-K 命中率被并排混引。

三条链（口径来源均可在仓库内脚本/产物中追溯）：
  A. pipeline 24f OOF 口径：`pipeline.py`，24 特征，种子 20261029，5 折分层 OOF（训练批 49,976）；
     原声称 AUC 0.7392 来自训练批 OOF。本脚本复跑同一套 24f 预处理与 XGBoost 参数，
     先复算 OOF 作对照，再全量拟合一次对冻结测试批推理（复现口径，非原 OOF 口径）。
  B. 08–10 的 18f 测试批口径：`03_特征工程/run_04_holdout.py` 产物 `te_pred_final.npy`
     （18 特征，主种子 20261029，XGBoost，训练批全量训练后预测独立测试批）；
     另附 `05_模型评估/_输出/te_pred_bag5.npy`（5 种子 bagging）作稳健性参照。
  C. 线上 24f 外部批口径：`08_线上建模/20_score_and_validate.py` 产物 `ext_score_24f.npy`
     （24 特征，种子 42，HistGBDT + isotonic 校准，外部留批 49,958）。

口径纪律：
  - 不强行统一口径；不可横比的链路在表内显式标注并写明样本量 / 特征数 / 种子 / 标签口径差异。
  - 所有新数字由本脚本实跑（或对仓库内既有预测产物复算指标）产出，落到 `_输出/` 下；
    文档只引用产物，不手写无出处的数字。
  - 仅使用仓库内相对路径（`Path(__file__).resolve().parents[n]`），不出现盘符 / 用户名 / 绝对路径。

跑法：在仓库根目录执行 `python 项目/06_移动客户画像与权益投放/06_主口径/run_master_caliber.py`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------- 路径锚点
ROOT = Path(__file__).resolve().parents[1]          # 项目 06 目录
OUT = ROOT / "06_主口径" / "_输出"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 常量（与 pipeline.py / protocol.py 对齐）
AGE_LO, AGE_HI = 16, 90
SEED_A = 20261029
SEED_C = 42
OFFLINE = ["是否经常逛商场的人", "当月是否逛过福州仓山万达", "当月是否到过福州山姆会员店",
           "当月是否看电影", "当月是否景点游览", "当月是否体育场馆消费"]
APP = ["当月网购类应用使用次数", "当月物流快递类应用使用次数", "当月金融理财类应用使用总次数",
       "当月视频播放类应用使用次数", "当月飞机类应用使用次数", "当月火车类应用使用次数",
       "当月旅游资讯类应用使用次数"]
TELE = ["用户实名制是否通过核实", "是否大学生客户", "是否黑名单客户", "是否4G不健康客户",
        "用户网龄（月）", "用户最近一次缴费距今时长（月）", "缴费用户当前是否欠费缴费",
        "用户话费敏感度", "当月通话交往圈人数"]
DERIVED = ["消费波动", "余额可撑月数", "缴费覆盖比", "APP总次数", "APP广度", "社交密度"]
FEAT_24 = ["年龄_修正", "年龄异常"] + TELE + APP + DERIVED

XGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED_A, eval_metric="logloss", verbosity=0)


def _label(df: pd.DataFrame) -> np.ndarray:
    return (df[OFFLINE].sum(axis=1) >= 3).astype(int).to_numpy()


def load_raw(which: str) -> tuple[pd.DataFrame, np.ndarray]:
    """读原始批次，剔除 ≥91 岁兜底值，返回 (清洗前 df, 标签)。"""
    name = "mobile_fujian_train.csv" if which == "train" else "mobile_fujian_test.csv"
    df = pd.read_csv(ROOT / "data" / name, encoding="utf-8")
    df = df[df["用户年龄"] <= AGE_HI].reset_index(drop=True)
    return df, _label(df)


def build_24f(df: pd.DataFrame, age_med: float | None = None,
               ratio_meds: dict | None = None) -> tuple[pd.DataFrame, float, dict]:
    """复现 pipeline.py 的 24 特征预处理（年龄三段式、ARPU 比率、聚合特征）。"""
    d = df.copy()
    d["年龄异常"] = (d["用户年龄"] < AGE_LO).astype(int)
    d["年龄_修正"] = d["用户年龄"].where(d["用户年龄"].between(AGE_LO, AGE_HI), np.nan)
    med = float(d["年龄_修正"].median()) if age_med is None else age_med
    d["年龄_修正"] = d["年龄_修正"].fillna(med)

    arpu = d["用户近6个月平均消费值（元）"]
    ok = arpu >= 1
    d["消费波动"] = np.where(ok, d["用户账单当月总费用（元）"] / arpu.where(ok), np.nan)
    d["余额可撑月数"] = np.where(ok, d["用户当月账户余额（元）"] / arpu.where(ok), np.nan)
    d["缴费覆盖比"] = np.where(ok, d["缴费用户最近一次缴费金额（元）"] / arpu.where(ok), np.nan)
    meds = {}
    for c in ["消费波动", "余额可撑月数", "缴费覆盖比"]:
        m = float(d[c].median()) if ratio_meds is None else ratio_meds[c]
        meds[c] = m
        d[c] = d[c].fillna(m)
    d["APP总次数"] = np.log1p(d[APP].sum(axis=1))
    d["APP广度"] = (d[APP] > 0).sum(axis=1)
    d["社交密度"] = d["当月通话交往圈人数"] / (d["用户网龄（月）"] + 1)
    return d[FEAT_24], med, meds


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """AUC、Top1% / Top5% 命中率（名单宽度按 round(n×份额) 取整，与既有产物口径一致）。"""
    n = len(y)
    order = np.argsort(-p)
    k1 = int(round(n * 0.01))
    k5 = int(round(n * 0.05))
    return {
        "AUC": round(float(roc_auc_score(y, p)), 4),
        "Top1%": round(float(y[order[:k1]].mean()), 4),
        "Top5%": round(float(y[order[:k5]].mean()), 4),
        "base_rate": round(float(y.mean()), 4),
        "n": int(n),
        "pos": int(y.sum()),
    }


def chain_a(df_tr: pd.DataFrame, y_tr: np.ndarray, df_te: pd.DataFrame, y_te: np.ndarray) -> dict:
    """链 A：pipeline 24f。复算训练批 5 折 OOF（对照 0.7392），并全量拟合对测试批推理。"""
    Xtr, age_med, ratio_meds = build_24f(df_tr)
    Xte, _, _ = build_24f(df_te, age_med=age_med, ratio_meds=ratio_meds)
    Xtr = Xtr.values.astype(float)
    Xte = Xte.values.astype(float)

    oof = np.zeros(len(y_tr))
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=SEED_A).split(Xtr, y_tr):
        m = xgb.XGBClassifier(**XGB_PARAMS)
        m.fit(Xtr[tr_i], y_tr[tr_i])
        oof[va_i] = m.predict_proba(Xtr[va_i])[:, 1]
    oof_auc = round(float(roc_auc_score(y_tr, oof)), 4)

    m = xgb.XGBClassifier(**XGB_PARAMS)
    m.fit(Xtr, y_tr)
    p_te = m.predict_proba(Xte)[:, 1]
    np.save(OUT / "chainA_24f_test_pred.npy", p_te)

    res = metrics(y_te, p_te)
    res["oof_auc"] = oof_auc
    res["oof_n"] = int(len(y_tr))
    return res


def load_npy(rel: str) -> np.ndarray:
    return np.load(ROOT / rel)


def main() -> int:
    df_tr, y_tr = load_raw("train")
    df_te, y_te = load_raw("test")
    print(f"冻结测试批 n={len(y_te)} 正例 {int(y_te.sum())}（{y_te.mean():.4f}）｜"
          f"训练批 n={len(y_tr)} 正例 {int(y_tr.sum())}（{y_tr.mean():.4f}）")

    # ---- 链 A：pipeline 24f OOF（复跑 + 测试批推理）
    a = chain_a(df_tr, y_tr, df_te, y_te)
    print(f"链 A 24f：OOF AUC={a['oof_auc']}（对照声称 0.7392）｜测试批推理 "
          f"AUC={a['AUC']} Top5%={a['Top5%']} Top1%={a['Top1%']}")

    # ---- 链 B：18f 主种子单模（既有产物复算）
    b_pred = load_npy("03_特征工程/_输出/te_pred_final.npy")
    b = metrics(y_te, b_pred)
    print(f"链 B 18f 单模：AUC={b['AUC']} Top5%={b['Top5%']} Top1%={b['Top1%']}"
          f"（对照声称 0.7435 / 62.29% / 74.60%）")

    # ---- 链 B 参照：18f 5 种子 bagging
    bb_pred = load_npy("05_模型评估/_输出/te_pred_bag5.npy")
    bb = metrics(y_te, bb_pred)
    print(f"链 B 参照 18f bag5：AUC={bb['AUC']} Top5%={bb['Top5%']} Top1%={bb['Top1%']}"
          f"（对照声称 0.7441 / 61.85% / 75.20%）")

    # ---- 链 C：线上 24f 外部批（既有产物复算；标签取外部留批表）
    ho = pd.read_csv(ROOT / "08_线上建模" / "train" / "score_holdout_test.csv", encoding="utf-8")
    y_c = ho["label"].astype(int).to_numpy()
    c_pred = load_npy("08_线上建模/out/ext_score_24f.npy")
    assert len(c_pred) == len(y_c) == len(y_te), (len(c_pred), len(y_c), len(y_te))
    c = metrics(y_c, c_pred)
    print(f"链 C 24f 外部批：AUC={c['AUC']} Top5%={c['Top5%']} Top1%={c['Top1%']}"
          f"（对照声称 0.7403 / 61.81% / 71.60%）")

    label_note = "标签＝六线下场景求和 ≥3；训练批正例率 24.25%，测试/外部批 24.66%，三链标签口径一致"

    rows = [
        {
            "链路ID": "A",
            "链路名": "pipeline 24f OOF（复跑测试批推理）",
            "特征数": 24,
            "随机种子数": SEED_A,
            "训练样本口径": f"训练批 {len(y_tr):,} 行；原口径为 5 折分层 OOF（折内未早停，XGBoost 400 轮）；"
                            f"本表测试批数字为全量拟合单模复现，非原 OOF 口径",
            "测试批口径": f"冻结测试批 {len(y_te):,} 行（本次复跑推理）；原声称 0.7392 的评估批是训练批 OOF，"
                          f"不是独立测试批",
            "标签口径": label_note,
            "AUC": a["AUC"], "Top5%命中率": a["Top5%"], "Top1%命中率": a["Top1%"],
            "OOF参考AUC": a["oof_auc"],
            "原文档声称AUC": 0.7392, "原文档声称Top5%": 0.6137, "原文档声称Top1%": 0.7074,
            "是否可横比": "不可横比",
            "不可横比原因": "① 评估批不同：链 A 原指标出自训练批 5 折 OOF（模型在同批数据上选特征/调参），"
                            "链 B/C 出自独立测试批；② 特征数 24 vs 18/24；③ 训练口径不同（5 折 OOF / 全量 XGB / "
                            "80-20 切分 + isotonic 校准）；④ 链 A 本次测试批数字为全量拟合复现，不能与 B/C 的"
                            "测试批 AUC 直接归因比较。标签口径三链一致。",
            "预测产物": "06_主口径/_输出/chainA_24f_test_pred.npy",
        },
        {
            "链路ID": "B",
            "链路名": "08–10 的 18f 测试批（主种子单模）",
            "特征数": 18,
            "随机种子数": SEED_A,
            "训练样本口径": f"训练批 {len(y_tr):,} 行；XGBoost，轮数取训练批 CV best_iter 中位数；"
                            f"测试批未参与特征构造/筛选/调参/选种子",
            "测试批口径": f"独立测试批 {len(y_te):,} 行（正例 {int(y_te.sum())}），全程未参与任何选择步骤",
            "标签口径": label_note,
            "AUC": b["AUC"], "Top5%命中率": b["Top5%"], "Top1%命中率": b["Top1%"],
            "OOF参考AUC": None,
            "原文档声称AUC": 0.7435, "原文档声称Top5%": 0.6229, "原文档声称Top1%": 0.7460,
            "是否可横比": "与 C 同批受限可横比；与 A 不可横比",
            "不可横比原因": "与链 C 评估批同为 49,958 独立测试批、标签口径一致，排序指标可在同批上对照；"
                            "但特征数（18 vs 24）、种子（20261029 vs 42）、模型族（XGBoost vs HistGBDT+isotonic）"
                            "不同，差值不能单归于特征或模型。与链 A 不可横比（评估批/训练口径不同，见链 A 行）。",
            "预测产物": "03_特征工程/_输出/te_pred_final.npy",
        },
        {
            "链路ID": "B-bag",
            "链路名": "18f 5 种子 bagging（稳健性参照，不单独作为报告指标）",
            "特征数": 18,
            "随机种子数": "20261029 / 1 / 7 / 42 / 2026",
            "训练样本口径": f"训练批 {len(y_tr):,} 行；5 个种子各自 CV 定轮数后全量训练，预测取算术平均",
            "测试批口径": f"独立测试批 {len(y_te):,} 行",
            "标签口径": label_note,
            "AUC": bb["AUC"], "Top5%命中率": bb["Top5%"], "Top1%命中率": bb["Top1%"],
            "OOF参考AUC": None,
            "原文档声称AUC": 0.7441, "原文档声称Top5%": 0.6185, "原文档声称Top1%": 0.7520,
            "是否可横比": "参照行，不参与主口径横比",
            "不可横比原因": "bagging 仅为降低单次训练波动的稳健性措施；种子级分析显示 Top1% 增益在 500 人分母下"
                            "不可区分于抽样噪声，不单独作为报告指标。",
            "预测产物": "05_模型评估/_输出/te_pred_bag5.npy",
        },
        {
            "链路ID": "C",
            "链路名": "线上 24f 外部批（HistGBDT + isotonic 校准）",
            "特征数": 24,
            "随机种子数": SEED_C,
            "训练样本口径": f"score_base {len(y_tr):,} 行；80/20 分层切分（39,980 / 9,996）复现线上切分；"
                            f"isotonic 校准在全训练批 5 折拟合；外部批只验证不调参",
            "测试批口径": f"外部留批 {len(y_c):,} 行（与冻结测试批同一原始文件、同序）",
            "标签口径": label_note,
            "AUC": c["AUC"], "Top5%命中率": c["Top5%"], "Top1%命中率": c["Top1%"],
            "OOF参考AUC": None,
            "原文档声称AUC": 0.7403, "原文档声称Top5%": 0.6181, "原文档声称Top1%": 0.7160,
            "是否可横比": "与 B 同批受限可横比；与 A 不可横比",
            "不可横比原因": "与链 B 评估批同为 49,958 独立测试批、标签口径一致，可同批对照；"
                            "但特征数（24 vs 18）、种子（42 vs 20261029）、模型族与校准方式不同。"
                            "链 C 定位为线上补充实验的复核口径，非项目主结论。与链 A 不可横比。",
            "预测产物": "08_线上建模/out/ext_score_24f.npy",
        },
    ]

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "主口径表.csv", index=False, encoding="utf-8-sig")

    # ---- 声称值对照（新实跑值 vs 既有文档声称值）
    cmp_rows = []
    for r in rows:
        # 链 A 的声称值出自训练批 OOF：对照用 OOF 参考 AUC；测试批复现数字单列，不与 OOF 声称值混算差值。
        if r["链路ID"] == "A":
            cmp_rows.append({
                "链路ID": r["链路ID"], "链路名": r["链路名"],
                "对照口径": "训练批 OOF（复跑）",
                "实跑AUC": r["OOF参考AUC"], "声称AUC": r["原文档声称AUC"],
                "AUC差(实跑-声称)": round(r["OOF参考AUC"] - r["原文档声称AUC"], 4),
                "测试批复现AUC": r["AUC"], "测试批复现Top5%": r["Top5%命中率"], "测试批复现Top1%": r["Top1%命中率"],
                "声称Top5%": r["原文档声称Top5%"], "声称Top1%": r["原文档声称Top1%"],
            })
        else:
            cmp_rows.append({
                "链路ID": r["链路ID"], "链路名": r["链路名"],
                "对照口径": "独立测试批",
                "实跑AUC": r["AUC"], "声称AUC": r["原文档声称AUC"],
                "AUC差(实跑-声称)": round(r["AUC"] - r["原文档声称AUC"], 4),
                "测试批复现AUC": None, "测试批复现Top5%": None, "测试批复现Top1%": None,
                "实跑Top5%": r["Top5%命中率"], "声称Top5%": r["原文档声称Top5%"],
                "实跑Top1%": r["Top1%命中率"], "声称Top1%": r["原文档声称Top1%"],
            })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(OUT / "声称值对照.csv", index=False, encoding="utf-8-sig")

    payload = {
        "冻结测试批": {"n": int(len(y_te)), "pos": int(y_te.sum()), "base_rate": round(float(y_te.mean()), 4),
                  "来源": "data/mobile_fujian_test.csv（剔除 ≥91 岁）"},
        "训练批": {"n": int(len(y_tr)), "pos": int(y_tr.sum()), "base_rate": round(float(y_tr.mean()), 4)},
        "主口径表": rows,
        "报告主口径": {
            "链路ID": "B",
            "口径": "独立测试批 49,958 行 · 18 特征主种子单模 XGBoost（种子 20261029）",
            "指标": {"AUC": b["AUC"], "Top5%命中率": b["Top5%"], "Top1%命中率": b["Top1%"]},
            "选择理由": [
                "评估批是独立文件，未参与特征构造、筛选、调参与选种子，是本项目纪律下唯一无偏的泛化估计；",
                "与 19_TOP_K 成本曲线报告、19_topk_tables.json 等报告产物同源，数字可逐位复算；",
                "单模可由 run_04_holdout.py 一键复跑，不引入 bagging 种子方差争议；",
                "链 A 的 0.7392 是训练批 OOF（内部交叉验证），链 C 是线上补充实验复核，均不作为报告主口径。",
            ],
        },
        "横比结论": "B 与 C 同属 49,958 独立测试批、标签一致，仅作同批排序对照；特征数/种子/模型族/校准口径未对齐，"
                  "差值不可单归于特征或模型。A 为训练批 OOF 口径，与 B/C 不可横比。",
    }
    (OUT / "主口径表.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n主口径表已落盘：")
    print(table[["链路ID", "特征数", "AUC", "Top5%命中率", "Top1%命中率", "是否可横比"]].to_string(index=False))
    print(f"\n产物目录：{OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
