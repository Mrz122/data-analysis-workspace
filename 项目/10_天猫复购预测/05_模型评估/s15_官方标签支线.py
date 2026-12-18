# -*- coding: utf-8 -*-
"""s15：用官方 train_format1 标签做一条独立支线（同源日志重算特征）。

官方任务：以截至 11-11（11-12 前）的行为预测 11-12 是否在该商家购买。
口径说明：
- 日志 time_stamp 最大到 1112，但 11-12 仅 46 条浏览残行；官方标签为 11-12 是否成交，
  无法由本日志直接重建，因此本支线只做「截至 11-11 行为 → 11-12 官方标签」的独立检验。
- 所有行为特征只取 time_stamp <= 1111 的行（剔除 11-12 残行，避免标签日泄漏）。
- p_1111_nobuy / s_1111_nobuy_pairs 统计 11-11 当天非购买行为（浏览/加购/收藏）。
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
buy = buy[buy["time_stamp"] <= 1111].copy()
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

off = pd.read_csv(paths.TRAIN_CSV).rename(columns={"merchant_id": "seller_id"})
off["label"] = off["label"].astype(int)
X = off.copy()
X = X.merge(prof, on="user_id", how="left")
X = X.merge(b_user, on="user_id", how="left")
X = X.merge(b_seller, on="seller_id", how="left")
X = X.merge(pair.reset_index(), on=["user_id", "seller_id"], how="left")
ui = pd.read_csv(paths.USER_CSV)[["user_id", "age_range", "gender"]]
X = X.merge(ui, on="user_id", how="left")

# ---- 官方候选对在全量日志上的行为画像：只取 <=11-11（剔除 11-12 残行）----
pk = np.sort(np.unique(X["user_id"].to_numpy(np.int64) * 10000 + X["seller_id"].to_numpy(np.int64)))
cols = ["user_id", "seller_id", "action_type", "time_stamp"]
dt = {"user_id": "int32", "seller_id": "int32", "action_type": "int8", "time_stamp": "int32"}
parts, day_parts, seller_nb_parts = [], [], []
for ch in pd.read_csv(paths.LOG_CSV, usecols=cols, dtype=dt, chunksize=4_000_000):
    ch = ch[ch["time_stamp"] <= 1111]
    if len(ch) == 0:
        continue
    ts_all = ch["time_stamp"].to_numpy()
    act_all = ch["action_type"].to_numpy()
    nb_mask = (ts_all == 1111) & (act_all != 3)
    if nb_mask.any():
        nb = ch.loc[nb_mask, ["user_id", "seller_id"]].drop_duplicates()
        seller_nb_parts.append(nb.groupby("seller_id").size())
    k = ch["user_id"].to_numpy(np.int64) * 10000 + ch["seller_id"].to_numpy(np.int64)
    m = np.isin(k, pk)
    if not m.any():
        continue
    sub = ch.loc[m].copy()
    sub["key"] = k[m]
    act = act_all[m]
    ts = ts_all[m]
    sub["_browse"] = (act == 0).astype(np.int8)
    sub["_favorite"] = (act == 1).astype(np.int8)
    sub["_cart"] = (act == 2).astype(np.int8)
    sub["_nb1111"] = ((ts == 1111) & (act != 3)).astype(np.int8)
    g = sub.groupby("key", sort=False)
    agg = g[["_browse", "_favorite", "_cart", "_nb1111"]].sum()
    agg.columns = ["p_browse", "p_fav", "p_cart", "p_1111_nobuy"]
    agg["p_rows"] = g.size()
    agg["p_max_ts"] = g["time_stamp"].max()
    parts.append(agg)
    day_parts.append(np.unique(sub["key"].to_numpy(np.int64) * 10000 + ts.astype(np.int64)))

if parts:
    pair_act = pd.concat(parts).groupby(level=0).agg({
        "p_browse": "sum", "p_fav": "sum", "p_cart": "sum", "p_1111_nobuy": "sum",
        "p_rows": "sum", "p_max_ts": "max"})
    dk = np.unique(np.concatenate(day_parts))
    p_act_days = pd.Series(dk // 10000).value_counts().rename("p_act_days")
    p_act_days.index.name = "key"
    pair_act = pair_act.join(p_act_days, how="left")
else:
    pair_act = pd.DataFrame(columns=["p_browse", "p_fav", "p_cart", "p_1111_nobuy",
                                     "p_rows", "p_max_ts", "p_act_days"])
    pair_act.index.name = "key"

if seller_nb_parts:
    s_nb = pd.concat(seller_nb_parts).groupby(level=0).sum().rename("s_1111_nobuy_pairs")
else:
    s_nb = pd.Series(dtype=float, name="s_1111_nobuy_pairs")
s_nb.index.name = "seller_id"

X["key"] = X["user_id"].astype(np.int64) * 10000 + X["seller_id"].astype(np.int64)
X = X.merge(pair_act, left_on="key", right_index=True, how="left")
X = X.merge(s_nb, left_on="seller_id", right_index=True, how="left")

NOV11 = int(to_dayi([1111])[0])
X["u_last_lag"] = pd.Series(NOV11 - to_dayi(X["u_max_ts"].fillna(511).to_numpy()), index=X.index).where(X["u_max_ts"].notna(), -1)
X["u_first_lag"] = pd.Series(NOV11 - to_dayi(X["u_min_ts"].fillna(1111).to_numpy()), index=X.index).where(X["u_min_ts"].notna(), -1)
X["p_last_lag"] = pd.Series(NOV11 - to_dayi(X["p_max_ts"].fillna(511).to_numpy()), index=X.index).where(X["p_max_ts"].notna(), -1)
X["p_first_lag"] = (NOV11 - X["p_first"]).fillna(-1)
X["p_conv"] = X["p_rows"] / X["p_browse"].replace(0, np.nan)
X["p_browse_share"] = X["p_browse"] / X["p_rows"].replace(0, np.nan)
X["u_buy_per_day"] = X["u_b_cnt"] / X["u_days"].replace(0, np.nan)
X["u_browse_share"] = X["u_browse"] / X["u_rows"]
X["p_share_user_buys"] = X["p_cnt"] / X["u_b_cnt"]

feats = ["age_range", "gender",
         "u_rows", "u_days", "u_buy", "u_browse", "u_cart", "u_fav", "u_last_lag", "u_first_lag",
         "u_b_cnt", "u_b_days", "u_b_items", "u_b_sellers", "u_b_cats", "u_buy_per_day", "u_browse_share",
         "p_cnt", "p_days", "p_last_lag", "p_first_lag", "p_share_user_buys", "p_1111_nobuy",
         "p_rows", "p_browse", "p_cart", "p_fav", "p_act_days", "p_conv", "p_browse_share",
         "s_cnt", "s_users", "s_items", "s_cats", "s_days", "s_1111_nobuy_pairs"]
assert len(feats) == 36, len(feats)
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
res = {"task": "官方标签（截至 11-11 的行为 → 11-12 是否购买）",
       "spec": {"behavior_cutoff": "time_stamp <= 1111（剔除 11-12 残行）",
                "label_source": "官方 train_format1（11-12 是否购买，日志无法直接重建）"},
       "n": int(len(y)),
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
