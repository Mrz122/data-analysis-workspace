# -*- coding: utf-8 -*-
"""按 项目6/00_数据契约/contract.py 的口径，构造线上建模用的 24 特征 + 标签表。

口径来源（逐条对齐，不自行发明）：
  - LABEL：六个线下场景标记求和 >= 3，name='线下活跃'
  - DERIVED：6 个派生特征（消费波动 / 余额可撑月数 / 缴费覆盖比 / APP总次数 / APP广度 / 社交密度）
  - FEATURES：通信侧 11 + 行为侧 7 + 派生 6 = 24
  - 泄漏清单：六个线下场景 + 近三个月月均商场出现次数 + 信用分 + 两个消费金额字段，均不入模
  - 年龄 >= 91 整行剔除（契约 KNOWN_ISSUES #8）

产物：
  train/train_mobile24.csv      24 特征 + label（上传应用用，无 ID）
  train/score_base.csv          用户编码 + 24 特征 + label + 六场景求和（本地打分用，不上传）
  out/prep_check.json           自检结果
"""
import json
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1] / "项目" / "06_移动客户画像与权益投放" / "00_数据"  # 相对定位，不写盘符
OUT_DIR = HERE / "train"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_LO, AGE_HI = 16, 90

OFFLINE = ["是否经常逛商场的人", "当月是否逛过福州仓山万达", "当月是否到过福州山姆会员店",
           "当月是否看电影", "当月是否景点游览", "当月是否体育场馆消费"]
APP = ["当月网购类应用使用次数", "当月物流快递类应用使用次数", "当月金融理财类应用使用总次数",
       "当月视频播放类应用使用次数", "当月飞机类应用使用次数", "当月火车类应用使用次数",
       "当月旅游资讯类应用使用次数"]
TELECOM = ["用户实名制是否通过核实", "是否大学生客户", "是否黑名单客户", "是否4G不健康客户",
           "用户网龄（月）", "用户最近一次缴费距今时长（月）", "缴费用户当前是否欠费缴费",
           "用户话费敏感度", "当月通话交往圈人数"]
DERIVED = ["消费波动", "余额可撑月数", "缴费覆盖比", "APP总次数", "APP广度", "社交密度"]
FEATURES = ["用户实名制是否通过核实", "年龄_修正", "年龄异常", "是否大学生客户", "是否黑名单客户",
            "是否4G不健康客户", "用户网龄（月）", "用户最近一次缴费距今时长（月）",
            "缴费用户当前是否欠费缴费", "用户话费敏感度", "当月通话交往圈人数"] + APP + DERIVED
LEAKAGE = OFFLINE + ["近三个月月均商场出现次数", "信用分",
                     "用户近6个月平均消费值（元）", "用户账单当月总费用（元）"]


def build(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    n0 = len(df)
    age_hi_n = int((df["用户年龄"] > AGE_HI).sum())
    df = df[df["用户年龄"] <= AGE_HI].reset_index(drop=True)

    # 年龄：哨兵值（0 岁 / 1–15 岁）置空 + 标记，中位数回填
    df["年龄异常"] = (df["用户年龄"] < AGE_LO).astype(int)
    df["年龄_修正"] = df["用户年龄"].where(df["用户年龄"].between(AGE_LO, AGE_HI), np.nan)
    age_med = float(df["年龄_修正"].median())
    df["年龄_修正"] = df["年龄_修正"].fillna(age_med)

    # 三个除以 ARPU 的比率：ARPU<1 时无业务定义，置 NaN 后中位数填充
    arpu = df["用户近6个月平均消费值（元）"]
    ok = arpu >= 1
    bad_arpu = int((~ok).sum())
    df["消费波动"] = np.where(ok, df["用户账单当月总费用（元）"] / arpu.where(ok), np.nan)
    df["余额可撑月数"] = np.where(ok, df["用户当月账户余额（元）"] / arpu.where(ok), np.nan)
    df["缴费覆盖比"] = np.where(ok, df["缴费用户最近一次缴费金额（元）"] / arpu.where(ok), np.nan)
    for c in ["消费波动", "余额可撑月数", "缴费覆盖比"]:
        df[c] = df[c].fillna(df[c].median())

    df["APP总次数"] = np.log1p(df[APP].sum(axis=1))
    df["APP广度"] = (df[APP] > 0).sum(axis=1)
    df["社交密度"] = df["当月通话交往圈人数"] / (df["用户网龄（月）"] + 1)

    breadth = df[OFFLINE].sum(axis=1)
    df["线下广度"] = breadth
    df["label"] = (breadth >= 3).astype(int)

    meta = dict(src=path.name, rows_in=n0, age_ge91_dropped=age_hi_n, rows_out=len(df),
                age_median=age_med, arpu_lt1=bad_arpu,
                pos_rate=round(float(df["label"].mean()), 5),
                label_pos=int(df["label"].sum()),
                breadth_dist={int(k): int(v) for k, v in breadth.value_counts().sort_index().items()})
    return df, meta


def main():
    tr, m_tr = build(SRC / "mobile_fujian_train.csv")
    te, m_te = build(SRC / "mobile_fujian_test.csv")

    # 自检：特征齐备、无泄漏、类型可读
    assert len(FEATURES) == 24, len(FEATURES)
    missing = [c for c in FEATURES + ["label"] if c not in tr.columns]
    assert not missing, missing
    leak_in = [c for c in LEAKAGE if c in FEATURES]
    assert not leak_in, leak_in
    assert abs(m_tr["pos_rate"] - 0.24252) < 0.001, m_tr["pos_rate"]

    tr[FEATURES + ["label"]].to_csv(OUT_DIR / "train_mobile24.csv", index=False, encoding="utf-8")
    tr[["用户编码"] + FEATURES + ["label", "线下广度", "信用分"]].to_csv(
        OUT_DIR / "score_base.csv", index=False, encoding="utf-8")
    te[["用户编码"] + FEATURES + ["label", "线下广度"]].to_csv(
        OUT_DIR / "score_holdout_test.csv", index=False, encoding="utf-8")

    chk = dict(train=m_tr, test=m_te,
               features=FEATURES, n_features=len(FEATURES),
               leakage_excluded=LEAKAGE,
               files={p.name: round(p.stat().st_size / 1024, 1)
                      for p in [OUT_DIR / "train_mobile24.csv",
                                OUT_DIR / "score_base.csv",
                                OUT_DIR / "score_holdout_test.csv"]})
    (HERE / "out" / "prep_check.json").write_text(
        json.dumps(chk, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: chk[k] for k in ("train", "test", "n_features", "files")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
