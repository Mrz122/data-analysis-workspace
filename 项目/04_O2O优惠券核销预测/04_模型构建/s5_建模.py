# -*- coding: utf-8 -*-
"""S5 建模：时间切分 + 特征组消融 + 主模型全面评估（全局 AUC / 官方分组 AUC / Top-K / 阈值）。

产出 out/05_模型评估.json、out/data/valid_scores.parquet、out/data/lgbm_main.txt
"""
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
from paths import OUT, DATA, TRAIN_END  # noqa: E402
from features import ABLATION, MAIN_FEATURES  # noqa: E402
from metrics import grouped_auc, topk_table  # noqa: E402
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

feat = pd.read_parquet(DATA / "features_coupon.parquet")
train = feat[feat["Date_received"] <= TRAIN_END].reset_index(drop=True)
valid = feat[feat["Date_received"] > TRAIN_END].reset_index(drop=True)
y_tr = train["label"].to_numpy()
y_va = valid["label"].to_numpy()
base_rate = float(y_va.mean())
ks = (0.05, 0.10, 0.20, 0.30, 0.50)

rep = {
    "params": {k: v for k, v in P.items() if k != "n_jobs"},
    "split": {
        "train_rows": int(len(train)), "train_rate": round(float(y_tr.mean()), 4),
        "train_range": [int(train["Date_received"].min()), int(train["Date_received"].max())],
        "valid_rows": int(len(valid)), "valid_rate": round(base_rate, 4),
        "valid_range": [int(valid["Date_received"].min()), int(valid["Date_received"].max())],
    },
}

# ---------- 1. 特征组消融 ----------
ablation = []
scores_main = None
model_main = None
for name, cols in ABLATION.items():
    t0 = time.time()
    clf = lgb.LGBMClassifier(**P)
    clf.fit(train[cols], y_tr)
    prob = clf.predict_proba(valid[cols])[:, 1]
    auc = float(roc_auc_score(y_va, prob))
    ga = grouped_auc(y_va, prob, valid["Coupon_id"].values)
    tk = topk_table(y_va, prob, (0.10, 0.20))
    ablation.append({
        "配置": name, "n_features": len(cols),
        "features": cols,
        "auc_global": round(auc, 4),
        "official_group_auc_macro": ga["official_group_auc_macro"],
        "top10_precision": tk[0]["precision"],
        "top10_lift": tk[0]["lift"],
        "top10_capture": tk[0]["capture"],
        "top20_capture": tk[1]["capture"],
        "train_seconds": round(time.time() - t0, 1),
    })
    print(name, "n_feat", len(cols), "AUC", round(auc, 4), "groupAUC", ga["official_group_auc_macro"],
          "top10 lift", tk[0]["lift"])
    if name == "E_全量主模型":
        scores_main = prob
        model_main = clf

rep["ablation"] = ablation
valid["score"] = scores_main

# ---------- 2. 主模型评估 ----------
ga = grouped_auc(y_va, scores_main, valid["Coupon_id"].values)
pred_05 = (scores_main >= 0.5).astype(int)
tp = int(((pred_05 == 1) & (y_va == 1)).sum())
fp = int(((pred_05 == 1) & (y_va == 0)).sum())
fn = int(((pred_05 == 0) & (y_va == 1)).sum())
tn = int(((pred_05 == 0) & (y_va == 0)).sum())
prec = tp / (tp + fp) if (tp + fp) else 0.0
rec = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
conf_05 = {
    "threshold": 0.5, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    "accuracy": round((tp + tn) / len(y_va), 4),
    "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
}

# 按「精确率 >= 2x 基线」选阈值：取满足条件的最大触达量
order = np.argsort(-scores_main, kind="mergesort")
ys = y_va[order]
cum_pos = np.cumsum(ys)
prec_at = cum_pos / np.arange(1, len(ys) + 1)
ok = np.where(prec_at >= 2 * base_rate)[0]
if len(ok):
    m2 = int(ok.max()) + 1
    thr2 = float(scores_main[order][m2 - 1])
    # 与该阈值实际覆盖保持一致（>=阈值）
    sel = scores_main >= thr2
    n_sel = int(sel.sum())
    p2 = float(y_va[sel].mean())
    r2 = float(y_va[sel].sum() / y_va.sum())
    thr_block = {
        "criterion": "precision >= 2x base_rate", "threshold": round(thr2, 4),
        "reach_rows": n_sel, "reach_share": round(n_sel / len(y_va), 4),
        "precision": round(p2, 4), "lift": round(p2 / base_rate, 2), "recall": round(r2, 4),
    }
else:
    thr_block = None

# Top-K 表 + 距离规则对照
score_dist = -valid["Distance"].fillna(11.0).to_numpy(dtype="float64")
topk_model = topk_table(y_va, scores_main, ks)
topk_rule = topk_table(y_va, score_dist, ks)
topk_join = []
for a, b in zip(topk_model, topk_rule):
    row = dict(a)
    row["rule_distance_precision"] = b["precision"]
    row["rule_distance_lift"] = b["lift"]
    row["rule_distance_capture"] = b["capture"]
    topk_join.append(row)

# 十分位表（1 = 最高分 10%）
valid["decile"] = pd.qcut(valid["score"].rank(method="first", ascending=False), 10, labels=False) + 1
dec = []
total_pos = int(y_va.sum())
cum_cap = 0.0
for d in range(1, 11):
    sub = valid[valid["decile"] == d]
    pos_in = int(sub["label"].sum())
    rate = float(sub["label"].mean())
    cap = pos_in / total_pos
    cum_cap += cap
    dec.append({
        "decile": d, "rows": int(len(sub)),
        "score_min": round(float(sub["score"].min()), 4),
        "score_max": round(float(sub["score"].max()), 4),
        "avg_pred": round(float(sub["score"].mean()), 4),
        "actual_rate": round(rate, 4),
        "lift": round(rate / base_rate, 2),
        "capture_share": round(cap, 4),
        "cum_capture": round(cum_cap, 4),
    })

# 特征重要性（归一化 gain）
imp = model_main.booster_.feature_importance(importance_type="gain")
imp_sum = float(imp.sum()) or 1.0
importance = sorted(
    [{"feature": c, "gain": round(float(g), 1), "share": round(float(g) / imp_sum, 4)}
     for c, g in zip(MAIN_FEATURES, imp)],
    key=lambda x: -x["gain"],
)

# 验证窗分时段表现（时间漂移观察）
slices = []
for label, lo, hi in [("05-21~05-31", 20160521, 20160531), ("06-01~06-15", 20160601, 20160615)]:
    mask = (valid["Date_received"] >= lo) & (valid["Date_received"] <= hi)
    sub = valid[mask]
    if len(sub) and sub["label"].nunique() == 2:
        auc_s = float(roc_auc_score(sub["label"], sub["score"]))
        tk_s = topk_table(sub["label"].to_numpy(), sub["score"].to_numpy(), (0.10,))
        slices.append({"window": label, "rows": int(len(sub)), "rate": round(float(sub["label"].mean()), 4),
                       "auc": round(auc_s, 4), "top10_precision": tk_s[0]["precision"], "top10_lift": tk_s[0]["lift"]})
    else:
        slices.append({"window": label, "rows": int(len(sub)), "rate": round(float(sub["label"].mean()), 4)})
rep["time_slices"] = slices

# 冷启动 / 分群表现
def segment_stats(name, mask):
    sub = valid[mask]
    if len(sub) == 0 or sub["label"].nunique() < 2:
        return {"segment": name, "rows": int(len(sub)), "share": round(float(mask.mean()), 4),
                "rate": round(float(sub["label"].mean()), 4) if len(sub) else None}
    auc_s = float(roc_auc_score(sub["label"], sub["score"]))
    tk = topk_table(sub["label"].to_numpy(), sub["score"].to_numpy(), (0.10,))
    return {"segment": name, "rows": int(len(sub)), "share": round(float(mask.mean()), 4),
            "rate": round(float(sub["label"].mean()), 4), "auc": round(auc_s, 4),
            "top10_precision": tk[0]["precision"], "top10_lift": tk[0]["lift"]}


rep["segments"] = [
    segment_stats("领券前有消费历史", valid["u_prior_consume_days"] > 0),
    segment_stats("领券前无消费历史", valid["u_prior_consume_days"] == 0),
    segment_stats("领券前有领券历史", valid["u_prior_received"] > 0),
    segment_stats("领券前无领券历史", valid["u_prior_received"] == 0),
    segment_stats("券模板有历史", valid["c_prior_received"] > 0),
    segment_stats("券模板无历史", valid["c_prior_received"] == 0),
    segment_stats("距离缺失", valid["Distance"].isna()),
]

rep["main"] = {
    "n_features": len(MAIN_FEATURES),
    "auc_global": round(float(roc_auc_score(y_va, scores_main)), 4),
    "official_group_auc": ga,
    "logloss": round(float(log_loss(y_va, scores_main)), 4),
    "score_quantiles": {str(q): round(float(np.quantile(scores_main, q)), 4)
                        for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)},
    "confusion_0.5": conf_05,
    "threshold_precision_2x": thr_block,
    "topk": topk_join,
    "deciles": dec,
    "importance": importance,
}

cols_out = ["User_id", "Merchant_id", "Coupon_id", "Date_received", "label", "score", "decile",
            "Distance", "is_full", "full_amt", "reduce_amt", "discount_ratio", "weekday",
            "u_prior_received", "u_prior_redeem_cnt", "u_prior_redeem_rate",
            "u_prior_consume_days", "u_prior_consume_cnt", "u_days_since_last_consume",
            "c_prior_received", "c_prior_redeem_rate", "m_prior_received", "m_prior_redeem_rate"]
valid[cols_out].to_parquet(DATA / "valid_scores.parquet", index=False)
joblib.dump(model_main, DATA / "lgbm_main.pkl")

save_json(rep, OUT / "05_模型评估.json")
print("saved 05_模型评估.json")
print("main AUC", rep["main"]["auc_global"], "group AUC", ga["official_group_auc_macro"],
      "group weighted", ga["group_auc_weighted"], "groups", ga["n_groups_used"], "/", ga["n_groups_total"])
print("conf0.5", conf_05)
print("thr2x", thr_block)
print("topk", [(r["top_pct"], r["precision"], r["lift"], r["capture"], r["rule_distance_lift"]) for r in topk_join])
print("importance top8", [(x["feature"], x["share"]) for x in importance[:8]])
print("segments", [(s["segment"], s["rows"], s.get("rate"), s.get("auc"), s.get("top10_lift")) for s in rep["segments"]])
