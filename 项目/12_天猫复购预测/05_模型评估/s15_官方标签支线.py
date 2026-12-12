# -*- coding: utf-8 -*-
"""s15：用官方 train_format1 标签做一条独立支线（同源日志重算特征）。

官方任务：以 11-11 前的行为预测 11-12 是否在该商家购买。
产出：out/16_官方标签支线.json
"""
import json, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import paths

MONTH_DAYS = {5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
STARTS = {5: 0}
for m in range(6, 13):
    STARTS[m] = STARTS[m - 1] + MONTH_DAYS[m - 1]


def to_dayi(ts):
    ts = np.asarray(ts, dtype=np.int64)
    m, d = ts // 100, ts % 100
    start = np.array([STARTS.get(int(x), 0) for x in m])
    return start + d - 1 - STARTS[5] - 10          # 05-11 记为第 1 天


prof = pd.read_parquet(os.path.join(paths.DATA, "user_profile.parquet"))
buy = pd.read_parquet(os.path.join(paths.DATA, "buy_all.parquet"))
buy["dayi"] = to_dayi(buy["time_stamp"])

b_user = buy.groupby("user_id").agg(b_cnt=("item_id", "size"), b_days=("dayi", "nunique"),
                                    b_items=("item_id", "nunique"), b_sellers=("seller_id", "nunique"),
                                    b_cats=("cat_id", "nunique"), b_last=("dayi", "max"))
b_user = b_user.rename(columns={"b_cnt": "u_b_cnt", "b_days": "u_b_days", "b_items": "u_b_items",
                                "b_sellers": "u_b_sellers", "b_cats": "u_b_cats", "b_last": "u_b_last"})
b_seller = buy.groupby("seller_id").agg(s_cnt=("item_id", "size"), s_users=("user_id", "nunique"),
                                        s_items=("item_id", "nunique"), s_cats=("cat_id", "nunique"),
                                        s_days=("dayi", "nunique"))
pair = buy.groupby(["user_id", "seller_id"]).agg(p_cnt=("item_id", "size"), p_days=("dayi", "nunique"),
                                                 p_last=("dayi", "max"), p_first=("dayi", "min"))
# 11-11 当天该用户对该商家的行为次数（浏览/加购/收藏，不含购买）
d1111 = buy[buy["time_stamp"] == 1111]
d1111 = d1111.groupby(["user_id", "seller_id"]).size().rename("p_1111_rows")
# 该商家在 11-11 的热度
s1111 = d1111.groupby(level=1).size().rename("s_1111_pairs")

off = pd.read_csv(paths.TRAIN_CSV).rename(columns={"merchant_id": "seller_id"})
off["label"] = off["label"].astype(int)
X = off.copy()
X = X.merge(prof.drop(columns=["u_max_ts", "u_min_ts"]), on="user_id", how="left")
X = X.merge(prof[["user_id", "u_max_ts", "u_min_ts"]], on="user_id", how="left")
X = X.merge(b_user, on="user_id", how="left")
X = X.merge(b_seller.rename(columns={"s_cnt": "s_cnt", "s_users": "s_users"}), on="seller_id", how="left")
X = X.merge(pair.reset_index(), on=["user_id", "seller_id"], how="left")
X = X.merge(d1111.reset_index(), on=["user_id", "seller_id"], how="left")
X = X.merge(s1111.reset_index(), on="seller_id", how="left")
ui = pd.read_csv(paths.USER_CSV)[["user_id", "age_range", "gender"]]
X = X.merge(ui, on="user_id", how="left")

# ---- 官方候选对在全量日志上的行为画像（一次遍历，按对过滤）----
pk = np.sort(np.unique(X["user_id"].to_numpy(np.int64) * 10000 + X["seller_id"].to_numpy(np.int64)))
cols = ["user_id", "seller_id", "action_type", "time_stamp"]
dt = {"user_id": "int32", "seller_id": "int32", "action_type": "int8", "time_stamp": "int32"}
parts = []
for ch in pd.read_csv(paths.LOG_CSV, usecols=cols, dtype=dt, chunksize=4_000_000):
    k = ch["user_id"].to_numpy(np.int64) * 10000 + ch["seller_id"].to_numpy(np.int64)
    m = np.isin(k, pk)
    if not m.any():
        continue
    sub = ch[m].copy()
    sub["key"] = k[m]
    g = sub.groupby("key")
    parts.append(pd.DataFrame({
        "p_rows": g.size(),
        "p_browse": g["action_type"].apply(lambda s: int((s == 0).sum())),
        "p_cart": g["action_type"].apply(lambda s: int((s == 2).sum())),
        "p_fav": g["action_type"].apply(lambda s: int((s == 1).sum())),
        "p_max_ts": g["time_stamp"].max(),
        "p_act_days": g["time_stamp"].nunique(),
    }))
pair_act = pd.concat(parts)
pair_act = pair_act.groupby(level=0).agg({"p_rows": "sum", "p_browse": "sum", "p_cart": "sum",
                                          "p_fav": "sum", "p_max_ts": "max", "p_act_days": "max"})
X["key"] = X["user_id"].astype(np.int64) * 10000 + X["seller_id"].astype(np.int64)
X = X.merge(pair_act, left_on="key", right_index=True, how="left")

NOV11 = to_dayi([1111])[0]
X["u_last_lag"] = NOV11 - to_dayi(X["u_max_ts"].to_numpy())
X["u_first_lag"] = NOV11 - to_dayi(X["u_min_ts"].to_numpy())
X["p_last_lag"] = NOV11 - to_dayi(X["p_max_ts"].fillna(511).to_numpy())
X["p_first_lag"] = NOV11 - X["p_first"]
X["p_conv"] = X["p_rows"] / X["p_browse"].replace(0, np.nan)
X["p_browse_share"] = X["p_browse"] / X["p_rows"].replace(0, np.nan)
X["u_buy_per_day"] = X["u_b_cnt"] / X["u_days"].replace(0, np.nan)
X["u_browse_share"] = X["u_browse"] / X["u_rows"]
X["p_share_user_buys"] = X["p_cnt"] / X["u_b_cnt"]
X["p_per_day"] = X["p_1111_rows"] / (X["u_days"].replace(0, np.nan))

feats = ["age_range", "gender",
         "u_rows", "u_days", "u_buy", "u_browse", "u_cart", "u_fav", "u_last_lag", "u_first_lag",
         "u_b_cnt", "u_b_days", "u_b_items", "u_b_sellers", "u_b_cats", "u_buy_per_day", "u_browse_share",
         "p_cnt", "p_days", "p_last_lag", "p_first_lag", "p_share_user_buys", "p_1111_rows",
         "p_rows", "p_browse", "p_cart", "p_fav", "p_act_days", "p_conv", "p_browse_share",
         "s_cnt", "s_users", "s_items", "s_cats", "s_days", "s_1111_pairs"]
X[feats] = X[feats].fillna(-1)

y = X["label"].to_numpy()
oof = np.zeros(len(X))
folds = []
gkf = GroupKFold(n_splits=5)
for k, (tr, va) in enumerate(gkf.split(X, y, groups=X["user_id"])):
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
    m.fit(X.iloc[tr][feats], y[tr])
    oof[va] = m.predict_proba(X.iloc[va][feats])[:, 1]
    folds.append(roc_auc_score(y[va], oof[va]))

auc = roc_auc_score(y, oof)
fpr, tpr, _ = roc_curve(y, oof)
ks = float(np.max(tpr - fpr))
sel = np.linspace(0, len(fpr) - 1, 200).astype(int)

order = np.argsort(-oof)
res = {"task": "官方标签（11-11 前行为 → 11-12 是否购买）", "n": int(len(y)),
       "pos_rate": float(y.mean()), "users": int(X["user_id"].nunique()),
       "sellers": int(X["seller_id"].nunique()), "features": len(feats),
       "auc": float(auc), "ks": ks, "fold_auc": [float(v) for v in folds],
       "roc": {"fpr": fpr[sel].round(4).tolist(), "tpr": tpr[sel].round(4).tolist()}}

for frac in (0.01, 0.05, 0.10, 0.20):
    k = int(len(y) * frac)
    top = y[order[:k]]
    res[f"top{int(frac*100)}"] = {"capture": float(top.sum() / y.sum()), "lift": float(top.mean() / y.mean())}

dec = pd.qcut(pd.Series(oof).rank(method="first"), 10, labels=False)
res["deciles"] = [float(y[dec == i].mean()) for i in range(9, -1, -1)]

# 基线：只用「是否买过该商家 / 买过几次」
base_p = np.where(X["p_cnt"].fillna(0) > 0, 1, 0) + X["p_cnt"].fillna(0)
res["baseline_rule_auc"] = float(roc_auc_score(y, base_p))
res["baseline_pcnt_auc"] = float(roc_auc_score(y, X["p_cnt"].fillna(0)))

m.fit(X[feats], y)
imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
res["importance"] = {k: int(v) for k, v in imp.head(10).items()}

# 交集外部验证：主口径模型分数 vs 官方标签
oof10 = pd.read_parquet(os.path.join(paths.DATA, "oof_W10.parquet"))[["user_id", "seller_id", "label", "score"]]
inter = oof10.merge(off[["user_id", "seller_id", "label"]], on=["user_id", "seller_id"],
                    how="inner", suffixes=("_ours", "_off"))
res["external"] = {"n": int(len(inter)),
                   "auc_main_score_vs_official": float(roc_auc_score(inter["label_off"], inter["score"])),
                   "ours_pos": float(inter["label_ours"].mean()),
                   "off_pos": float(inter["label_off"].mean()),
                   "agree": float((inter["label_ours"] == inter["label_off"]).mean()),
                   "coverage_of_official": float(len(inter) / len(off)),
                   "coverage_of_ours": float(len(inter) / len(oof10))}

json.dump(res, open(os.path.join(paths.OUT, "16_官方标签支线.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1)[:2600])
