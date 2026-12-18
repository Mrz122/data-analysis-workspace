# -*- coding: utf-8 -*-
"""策略侧复现与外部验证（24 特征口径）。

线上应用负责「选型与验证」，但它不落模型也不出分数，无法直接给投放名单。
所以这里用**与应用同族的 HistGBDT（max_iter=400, lr=0.05, seed=42）**在同一切分上复现，
先确认能与线上对齐，再：
  ① 5 折 OOF 估稳定性（单次切分噪声）
  ② 在 mobile_fujian_test.csv（49,958 行同分布留出集）上做外部验证
  ③ 用校准后的概率给出 C/R 保本线与分档投放表

纪律：
  - 阈值与分档只用训练批 5 折 OOF 定，外部集只做验证，不回头调参
  - 概率要校准，否则 p ≥ C/R 的推导不成立
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = pathlib.Path(__file__).resolve().parent
TR = HERE / "train"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
COST_PER_CONTACT = 3.0          # 与 02_报告/output/10_触达成本.csv 一致：人均 3 元
SEED = 42


def histgb():
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, early_stopping=False, random_state=42)


def load():
    tr = pd.read_csv(TR / "score_base.csv", encoding="utf-8")
    ho = pd.read_csv(TR / "score_holdout_test.csv", encoding="utf-8")
    cols = [c for c in tr.columns
            if c not in ("用户编码", "label", "线下广度", "信用分")]
    return tr, ho, cols


def lift_table(y, p, fracs=(0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)):
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    n = len(y)
    base = y.mean()
    rows = []
    for f in fracs:
        k = max(1, int(round(n * f)))
        hit = y[:k].mean()
        rows.append(dict(top=f, n=k, hit=round(float(hit), 4),
                         lift=round(float(hit / base), 3),
                         cover=round(float(y[:k].sum() / y.sum()), 4),
                         cost_per_target=round(COST_PER_CONTACT / hit, 2) if hit > 0 else None))
    return rows


def main():
    tr, ho, cols = load()
    y_tr = tr["label"].values
    res = {}

    # ---------- 1. 复现线上切分（80/20, stratify, seed=42）
    idx = np.arange(len(tr))
    itr, iva = train_test_split(idx, test_size=0.2, stratify=y_tr, random_state=SEED)
    res["split"] = dict(train=int(len(itr)), valid=int(len(iva)),
                        note="线上记录 train 39,980 / valid 9,996")
    X = tr[cols].values
    m = histgb().fit(X[itr], y_tr[itr])
    res["repro_valid_auc"] = round(float(roc_auc_score(y_tr[iva], m.predict_proba(X[iva])[:, 1])), 6)

    # ---------- 2. 5 折 OOF（稳定性 + 阈值口径）
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y = tr["label"].values
    oof = np.zeros(len(y))
    for a, b in skf.split(X, y):
        mm = histgb().fit(X[a], y[a])
        oof[b] = mm.predict_proba(X[b])[:, 1]
    res["oof"] = dict(
        auc=round(float(roc_auc_score(y, oof)), 6),
        brier=round(float(brier_score_loss(y, oof)), 5),
        mean_pred=round(float(oof.mean()), 4), base_rate=round(float(y.mean()), 4))

    # ---------- 3. 校准（isotonic, 5 折）后在全训练批拟合，外部集验证
    cal = CalibratedClassifierCV(histgb(), method="isotonic", cv=5).fit(X, y)
    p_ho = cal.predict_proba(ho[cols].values)[:, 1]
    y_ho = ho["label"].values
    res["external"] = dict(
        n=int(len(y_ho)), pos_rate=round(float(y_ho.mean()), 4),
        auc=round(float(roc_auc_score(y_ho, p_ho)), 6),
        brier=round(float(brier_score_loss(y_ho, p_ho)), 5),
        mean_pred=round(float(p_ho.mean()), 4),
        lift=lift_table(y_ho, p_ho))
    np.save(OUT / "ext_score_24f.npy", p_ho)
    ho[["用户编码", "label", "线下广度"]].assign(score=p_ho).to_csv(
        OUT / "ext_scored_24f.csv", index=False, encoding="utf-8")
    res["oof_lift"] = lift_table(y, oof)
    np.save(OUT / "oof_score_24f.npy", oof)

    # ---------- 4. C/R 保本线（外部集）：命中率即该档可承受的 C/R 上限
    res["policy_note"] = dict(cost_per_contact=COST_PER_CONTACT,
                              rule="p ≥ C/R 时投放净收益为正；命中率 = 该档保本 C/R 上限")
    thr_rows = []
    for cr in (0.15, 0.20, 0.2425, 0.30, 0.40, 0.50):
        sel = p_ho >= cr
        thr_rows.append(dict(C_over_R=cr, share=round(float(sel.mean()), 4),
                             n=int(sel.sum()),
                             hit=round(float(y_ho[sel].mean()), 4) if sel.any() else None,
                             net_per_contact=round(float(y_ho[sel].mean() - cr), 4) if sel.any() else None))
    res["threshold_scan_24f_external"] = thr_rows

    (OUT / "local_validation.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("split", "repro_valid_auc", "oof", "external")},
                     ensure_ascii=False, indent=2)[:2600])
    print("\n== 外部集分档（24f）==")
    print(pd.DataFrame(res["external"]["lift"]).to_string(index=False))
    print("\n== 阈值扫描（24f, 外部集）==")
    print(pd.DataFrame(thr_rows).to_string(index=False))


if __name__ == "__main__":
    main()
