# -*- coding: utf-8 -*-
"""严格前置（prior-only）特征构造。

所有历史特征只用「当前领券日之前」已发生的事件：
- 领券历史：Date_received 严格小于当前领券日；
- 消费/核销历史：消费日期 Date 严格小于当前领券日（当天消费不计入当天，避免同日互看）；
- 不使用当前行之后任何信息，也不使用 ID 数值化。
"""
import numpy as np
import pandas as pd

from data import ymd_to_day

FEATURES_STATIC = ["is_full", "full_amt", "reduce_amt", "discount_ratio", "Distance", "distance_missing"]
FEATURES_TIME = ["weekday"]
FEATURES_USER = [
    "u_prior_received", "u_prior_redeem_cnt", "u_prior_redeem_rate",
    "u_prior_consume_days", "u_prior_consume_cnt",
    "u_days_since_last_consume", "u_days_since_last_receive",
]
FEATURES_MERCHANT = ["m_prior_received", "m_prior_redeem_cnt", "m_prior_redeem_rate", "m_days_since_last_receive"]
FEATURES_COUPON = ["c_prior_received", "c_prior_redeem_cnt", "c_prior_redeem_rate"]
FEATURES_UM = ["um_prior_received", "um_prior_redeem_cnt", "um_prior_redeem_rate"]

ABLATION = {
    "A_券面距离": FEATURES_STATIC,
    "B_加时间(对照)": FEATURES_STATIC + FEATURES_TIME,
    "C_加用户历史": FEATURES_STATIC + FEATURES_USER,
    "D_加商户历史": FEATURES_STATIC + FEATURES_USER + FEATURES_MERCHANT,
    "E_全量主模型": FEATURES_STATIC + FEATURES_USER + FEATURES_MERCHANT + FEATURES_COUPON + FEATURES_UM,
}
MAIN_FEATURES = ABLATION["E_全量主模型"]


def _prior_receipt_count(target, receipts, keys, name):
    """目标行领券日之前（严格早于当前自然日）的领券事件累计次数。

    用 merge_asof 按日对齐，不依赖目标日期在历史日期里出现过（测试集 7 月日期不在 offline 中）。
    """
    cnt, _ = _asof_prior(target, receipts, keys, "Date_received")
    return cnt


def _asof_prior(target, events, keys, event_date_col, with_last=False):
    """返回每个目标行在领券日之前的事件累计次数（及最近事件的自然日序号）。"""
    left = target[keys + ["Date_received"]].copy()
    left["_day"] = ymd_to_day(left["Date_received"])
    left["_row"] = np.arange(len(left))
    ev = events[keys + [event_date_col]].dropna(subset=[event_date_col]).copy()
    ev["_ev_day"] = ymd_to_day(ev[event_date_col])
    ev = ev[ev["_ev_day"].notna()]
    g = ev.groupby(keys + ["_ev_day"], sort=False).size().reset_index(name="_n")
    g = g.sort_values("_ev_day").reset_index(drop=True)
    g["_cum"] = g.groupby(keys, sort=False)["_n"].cumsum()
    right = g[keys + ["_ev_day", "_cum"]].copy()
    left = left.sort_values("_day").reset_index(drop=True).copy()
    for k in keys:
        left[k] = left[k].astype(object)
        right[k] = right[k].astype(object)
    m = pd.merge_asof(
        left, right,
        left_on="_day", right_on="_ev_day",
        by=keys, direction="backward", allow_exact_matches=False,
    )
    m = m.sort_values("_row")
    cnt = m["_cum"].fillna(0).to_numpy(dtype="float64")
    if with_last:
        return cnt, m["_ev_day"].to_numpy(dtype="float64")
    return cnt, None


def build_history_features(target, history):
    """target: 待打分领券行（需含 User_id/Merchant_id/Coupon_id/Date_received）。

    history: offline 全表（含领券行与普通消费行；Date_received/Date/Coupon_id 原始列）。
    """
    h = history
    h_cp = h[h["Coupon_id"].notna()].copy()
    h_cp["label15"] = ((ymd_to_day(h_cp["Date"]) - ymd_to_day(h_cp["Date_received"]) >= 0) &
                       (ymd_to_day(h_cp["Date"]) - ymd_to_day(h_cp["Date_received"]) <= 15)).astype("int8")

    receipts = h_cp[["User_id", "Merchant_id", "Coupon_id", "Date_received"]]
    consume = h[h["Date"].notna()][["User_id", "Date"]]
    consume_days = consume.drop_duplicates(["User_id", "Date"])
    redeem = h_cp.loc[h_cp["label15"] == 1, ["User_id", "Merchant_id", "Coupon_id", "Date"]].rename(
        columns={"Date": "event_date"})

    d = ymd_to_day(target["Date_received"])
    res = pd.DataFrame(index=target.index)

    # 领券历史（Date_received 严格早于当前日）
    res["u_prior_received"] = _prior_receipt_count(target, receipts, ["User_id"], "u_prior_received")
    res["m_prior_received"] = _prior_receipt_count(target, receipts, ["Merchant_id"], "m_prior_received")
    res["c_prior_received"] = _prior_receipt_count(target, receipts, ["Coupon_id"], "c_prior_received")
    res["um_prior_received"] = _prior_receipt_count(target, receipts, ["User_id", "Merchant_id"], "um_prior_received")

    # 消费事件（Date 严格早于当前日）
    cnt, last = _asof_prior(target, consume, ["User_id"], "Date", with_last=True)
    res["u_prior_consume_cnt"] = cnt
    res["u_days_since_last_consume"] = d - last
    cnt, _ = _asof_prior(target, consume_days, ["User_id"], "Date")
    res["u_prior_consume_days"] = cnt

    # 近 15 日核销事件（Date 严格早于当前日）
    cnt, _ = _asof_prior(target, redeem, ["User_id"], "event_date")
    res["u_prior_redeem_cnt"] = cnt
    cnt, _ = _asof_prior(target, redeem, ["Merchant_id"], "event_date")
    res["m_prior_redeem_cnt"] = cnt
    cnt, _ = _asof_prior(target, redeem, ["Coupon_id"], "event_date")
    res["c_prior_redeem_cnt"] = cnt
    cnt, _ = _asof_prior(target, redeem, ["User_id", "Merchant_id"], "event_date")
    res["um_prior_redeem_cnt"] = cnt

    # 最近一次领券日期
    recv_u = receipts[["User_id", "Date_received"]].drop_duplicates().rename(columns={"Date_received": "event_date"})
    _, last = _asof_prior(target, recv_u, ["User_id"], "event_date", with_last=True)
    res["u_days_since_last_receive"] = d - last
    recv_m = receipts[["Merchant_id", "Date_received"]].drop_duplicates().rename(columns={"Date_received": "event_date"})
    _, last = _asof_prior(target, recv_m, ["Merchant_id"], "event_date", with_last=True)
    res["m_days_since_last_receive"] = d - last

    def _rate(num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.asarray(num, dtype="float64") / np.asarray(den, dtype="float64")
        return np.where(np.asarray(den) > 0, r, np.nan)

    res["u_prior_redeem_rate"] = _rate(res["u_prior_redeem_cnt"], res["u_prior_received"])
    res["m_prior_redeem_rate"] = _rate(res["m_prior_redeem_cnt"], res["m_prior_received"])
    res["c_prior_redeem_rate"] = _rate(res["c_prior_redeem_cnt"], res["c_prior_received"])
    res["um_prior_redeem_rate"] = _rate(res["um_prior_redeem_cnt"], res["um_prior_received"])

    return res.reset_index(drop=True)
