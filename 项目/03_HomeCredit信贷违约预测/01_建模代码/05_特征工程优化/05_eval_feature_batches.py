# -*- coding: utf-8 -*-
"""
Home Credit —— 特征批次同口径评估（v2 协议）

在**同一评估集**（剔除最近 5000 个申请后剩余 302,511 行）上，分别跑 v1 / v2 / v3
宽表的五折 CV，输出各批次净增量，使「特征收益」数字可比、可归因。

协议修正（2026-10-16 审计）：
  1. **折内早停**：原版用「被评估的那个验证折」做 early_stopping 的 valid_sets，
     等于用考卷调答案（乐观偏置）。现改为在**训练折内再切 10%** 作为早停集，
     验证折全程只用于预测，不参与任何选择。
  2. **类别权重**：支持 balance 三档（none / full=负正比 / sqrt），权重**只在训练折内统计**，
     早停集与验证折都不加权；可选，默认不加。
  3. **指标口径扩展**：同时报 AUC / PR-AUC / 少数类召回 / 预测均值 vs 实际违约率
     （只看 AUC 会误判「类权重无效」——加权主要改概率尺度与召回，不改排序）。
  4. **行序一致性断言**：三张宽表按 SK_ID_CURR 逐元素比对，防止隐式依赖「行号对齐」。

运行（在 05_特征工程优化 目录下）：
    python 05_eval_feature_batches.py
产出：../output/feature_batch_auc.txt
"""
import argparse
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

TARGET = "TARGET"
KEY = "SK_ID_CURR"
N_RECENT = 5000            # 与 L1 筛选口径一致，评估时剔除

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, verbose=-1, seed=42)

ES_FRAC = 0.10             # 训练折内切出的早停比例


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """哨兵处理已提前在 00_data_cleaning 做完；加 guard 防重复覆盖（否则 ANOM 会被清成全 0）。"""
    df = df.copy()
    if "DAYS_EMPLOYED" in df.columns and "DAYS_EMPLOYED_ANOM" not in df.columns:
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype("category")
    return df


def _pos_weight(y_tr: pd.Series, balance: str) -> float:
    pos = int(y_tr.sum())
    neg = len(y_tr) - pos
    spw = neg / max(pos, 1)
    if balance == "full":
        return spw
    if balance == "sqrt":
        return float(np.sqrt(spw))
    return 1.0


def cv_metrics(X: pd.DataFrame, y: pd.Series, tag: str, balance: str = "none",
               folds: int = 5, verbose: bool = True) -> dict:
    """五折 CV：折内早停；返回 AUC / PR-AUC / 召回 / 校准偏差。"""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    imp = np.zeros(X.shape[1])
    for tr, va in skf.split(X, y):
        itr, ies = train_test_split(tr, test_size=ES_FRAC, stratify=y.iloc[tr],
                                    random_state=42)
        spw = _pos_weight(y.iloc[itr], balance)
        w = None if spw == 1.0 else np.where(y.iloc[itr].to_numpy() == 1, spw, 1.0)
        ds_tr = lgb.Dataset(X.iloc[itr], y.iloc[itr], weight=w)
        ds_es = lgb.Dataset(X.iloc[ies], y.iloc[ies], reference=ds_tr)
        m = lgb.train(PARAMS, ds_tr, num_boost_round=2000, valid_sets=[ds_es],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        imp += m.feature_importance("gain")
    auc = roc_auc_score(y, oof)
    ap = average_precision_score(y, oof)
    sy = y.to_numpy()
    pred = (oof >= 0.5).astype(int)
    rec_pos = float(pred[sy == 1].mean())      # 违约样本召回
    rec_neg = float((pred[sy == 0] == 0).mean())
    out = dict(auc=auc, ap=ap, rec_pos=rec_pos, rec_neg=rec_neg,
               acc=accuracy_score(sy, pred), oof=oof,
               pred_mean=float(oof.mean()), base_rate=float(sy.mean()),
               imp=pd.Series(imp, index=X.columns))
    if verbose:
        print(f"{tag}: AUC={auc:.5f} PR-AUC={ap:.5f} 违约召回={rec_pos:.3f} "
              f"正常召回={rec_neg:.3f} 预测均值={out['pred_mean']:.4f}"
              f"(实际 {out['base_rate']:.4f}) (n={len(X)}, 特征 {X.shape[1]})")
    return out


def cv_auc(X: pd.DataFrame, y: pd.Series, tag: str) -> float:
    """兼容旧接口：只返回 AUC。"""
    return cv_metrics(X, y, tag)["auc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=os.path.join(_root, "output", "wide_table.csv"))
    ap.add_argument("--v2", default=os.path.join(_root, "output", "wide_table_v2.csv"))
    ap.add_argument("--v3", default=os.path.join(_root, "output", "wide_table_v3.csv"))
    ap.add_argument("--out", default=os.path.join(_root, "output"))
    ap.add_argument("--balance", default="none", choices=["none", "full", "sqrt"])
    args = ap.parse_args()

    # 以 v3 的时间列确定评估集（三张宽表行序一致，可共用同一索引）
    v3 = preprocess(pd.read_csv(args.v3))
    eval_idx = (v3.sort_values("DAYS_ID_PUBLISH", ascending=False)
                .head(N_RECENT).index)
    eval_idx = v3.index.difference(eval_idx)
    y = v3.loc[eval_idx, TARGET]
    print(f"评估集: {len(eval_idx)} 行（总 {len(v3)}，剔除最近 {N_RECENT} 个申请）")

    ref_keys = v3.loc[eval_idx, KEY].to_numpy()
    res = {}
    tables = [("v1", args.v1), ("v2 (+窗口)", args.v2), ("v3 (+P0)", args.v3)]
    for name, path in tables:
        if not os.path.exists(path):
            print(f"跳过（文件不存在）: {name}")
            continue
        df = preprocess(pd.read_csv(path))
        # 行序一致性断言：三张宽表必须按 SK_ID_CURR 逐元素一致（防隐式行号对齐）
        assert len(df) == len(v3), f"{name} 行数不一致"
        same = np.array_equal(df.loc[eval_idx, KEY].to_numpy(), ref_keys)
        assert same, f"{name} 的 SK_ID_CURR 行序与 v3 不一致——禁止用行号对齐"
        X = df.loc[eval_idx].drop(columns=[TARGET, KEY])
        res[name] = cv_metrics(X, y, name, balance=args.balance)

    lines = [f"评估集: {len(eval_idx)} 行（剔除最近 {N_RECENT} 个申请，三批次同口径）",
             f"协议: 五折 CV，早停集取自训练折内 10%（验证折不参与任何选择）；"
             f"类别权重={args.balance}",
             "-" * 62]
    prev = None
    for name, r in res.items():
        delta = f"  批次增量 {r['auc'] - prev:+.5f}" if prev is not None else ""
        lines.append(f"{name}: AUC {r['auc']:.5f}  PR-AUC {r['ap']:.5f}  "
                     f"违约召回 {r['rec_pos']:.3f}{delta}")
        prev = r["auc"]
    if "v1" in res and "v3 (+P0)" in res:
        lines.append("-" * 62)
        lines.append(f"窗口+P0 累计净增益: "
                     f"{res['v3 (+P0)']['auc'] - res['v1']['auc']:+.5f}")
    lines.append("注：同评估集、同 CV 划分、同早停协议，增量可直接相减归因。")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.out, "feature_batch_auc.txt"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
