# -*- coding: utf-8 -*-
"""S8 测试集打分：全量 offline 训练同参 LightGBM，给 test 表打分并输出投放清单与风险描述。

产出:
  out/data/submission_o2o.csv（不入库）
  out/07_测试集打分.json
测试集无真实核销标签，只报告分数分布、阈值触达与冷启动结构，不报告任何 AUC/精确率。
"""
import sys
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA  # noqa: E402
from data import load_offline, load_test, parse_discount, build_coupon_base  # noqa: E402
from features import build_history_features, MAIN_FEATURES  # noqa: E402
from util import save_json  # noqa: E402

P = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)
t0 = time.time()

off = load_offline()
cp = build_coupon_base(off)
hist_tr = build_history_features(cp, off)
X_tr = pd.concat([cp[MAIN_FEATURES[:6]].reset_index(drop=True), hist_tr.reset_index(drop=True)], axis=1)[MAIN_FEATURES]
y_tr = cp["label"].to_numpy()

clf = lgb.LGBMClassifier(**P)
clf.fit(X_tr, y_tr)
joblib.dump(clf, DATA / "lgbm_full.pkl")

test = load_test()
tdisc = parse_discount(test["Discount_rate"])
for c in tdisc.columns:
    test[c] = tdisc[c].values
test["distance_missing"] = test["Distance"].isna().astype("int8")
hist_te = build_history_features(test, off)
X_te = pd.concat([test[MAIN_FEATURES[:6]].reset_index(drop=True), hist_te.reset_index(drop=True)], axis=1)[MAIN_FEATURES]
prob = clf.predict_proba(X_te)[:, 1]
test["prob"] = prob

sub = test[["User_id", "Coupon_id", "Date_received"]].copy()
sub["Date_received"] = sub["Date_received"].astype("int64")
sub["prob"] = prob
sub.to_csv(DATA / "submission_o2o.csv", index=False, encoding="utf-8")

rep = {
    "train_rows_full": int(len(cp)),
    "train_positive_full": int(cp["label"].sum()),
    "train_rate_full": round(float(cp["label"].mean()), 4),
    "test_rows": int(len(test)),
    "params": {k: v for k, v in P.items() if k != "n_jobs"},
    "score_quantiles": {str(q): round(float(np.quantile(prob, q)), 4)
                        for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)},
    "score_mean": round(float(prob.mean()), 4),
    "threshold_reach": [],
    "test_structure": {
        "c_prior_received_eq0_share": round(float((hist_te["c_prior_received"] == 0).mean()), 4),
        "u_prior_received_eq0_share": round(float((hist_te["u_prior_received"] == 0).mean()), 4),
        "u_prior_consume_days_eq0_share": round(float((hist_te["u_prior_consume_days"] == 0).mean()), 4),
        "distance_missing_share": round(float(test["Distance"].isna().mean()), 4),
        "is_full_share": round(float(test["is_full"].mean()), 4),
        "date_received_range": [int(test["Date_received"].min()), int(test["Date_received"].max())],
    },
    "note": "测试集无 Date 列，无法计算 AUC/精确率等有监督指标；此处只给分布与结构。"
            "全量 offline 重训模型与验证主模型同参（仅在训练窗上多用了 05-21~06-15）。"
            "测试集仅 16.36% 的行券模板有历史（验证窗 85.14%），券历史特征大面积缺失，"
            "上线前需看验证窗「券模板无历史」子群（AUC 0.8313，Top10 lift 4.94）作为退化参照，"
            "但不能当作测试集真实表现承诺。",
    "elapsed_s": round(time.time() - t0, 1),
}
for t in [0.02, 0.05, 0.0664, 0.10, 0.20, 0.30, 0.50]:
    sel = prob >= t
    rep["threshold_reach"].append({
        "threshold": t,
        "reach_rows": int(sel.sum()),
        "reach_share": round(float(sel.mean()), 4),
    })

save_json(rep, OUT / "07_测试集打分.json")
print("saved 07_测试集打分.json and submission_o2o.csv in %.1fs" % (time.time() - t0))
print("full train", rep["train_rows_full"], "rate", rep["train_rate_full"])
print("test quantiles", rep["score_quantiles"])
print("test structure", rep["test_structure"])
print("threshold reach", [(r["threshold"], r["reach_share"]) for r in rep["threshold_reach"]])
