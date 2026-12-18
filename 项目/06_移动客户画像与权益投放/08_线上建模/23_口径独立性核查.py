"""口径独立性核查：哪些结论需要标定、标定在哪、跨批是否可移植。

背景：外部测试批被当作「上线后第一批新客户」后，原来「分档表属测试集内自证」
的定性需要重新审查——因为「自证」与否取决于**用了哪个口径**：
  · 人数比例（前 5%）是零参数定义，无需标定；
  · 绝对分数阈值（≥0.527）需要按批标定，跨批会漂；
  · 规则卡的结构在训练集定，效果可在 valid 与外部批各测一次；
  · C/R 表的名单宽度可以由 OOF 定、外部批只执行测量。

本脚本输出四组对照，供 `06_测试集验证与显著性判断.md` §三.5 引用。
数据依赖：train/score_base.csv、train/score_holdout_test.csv、
          out/oof_score_24f.npy、out/ext_scored_24f.csv
运行：python 23_口径独立性核查.py
"""
from pathlib import Path

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
TR = ROOT / "train"
OUT = ROOT / "out"
SEED = 42
COST = 3.0


def load():
    tr = pd.read_csv(TR / "score_base.csv", encoding="utf-8")
    ho = pd.read_csv(TR / "score_holdout_test.csv", encoding="utf-8")
    cols = [c for c in tr.columns
            if c not in ("用户编码", "label", "线下广度", "信用分")]
    oof = np.load(OUT / "oof_score_24f.npy")
    ext = pd.read_csv(OUT / "ext_scored_24f.csv", encoding="utf-8")
    return tr, ho, cols, oof, ext


def part_a_abs_threshold(y, oof, yh, sh):
    """A. 绝对阈值直接跨批：OOF 定 → 外部批用。"""
    rows = []
    for cr in (0.15, 0.20, 0.2425, 0.30, 0.40, 0.50, 0.60):
        sa, sb = oof >= cr, sh >= cr
        ha = float(y[sa].mean()) if sa.any() else float("nan")
        hb = float(yh[sb].mean()) if sb.any() else float("nan")
        rows.append(dict(C_over_R=cr, oof_share=round(float(sa.mean()), 4),
                         oof_hit=round(ha, 4), ext_share=round(float(sb.mean()), 4),
                         ext_hit=round(hb, 4), delta_hit=round(hb - ha, 4)))
    return pd.DataFrame(rows)


def part_b_share_transfer(y, oof, yh, sh):
    """B. 只传递名单宽度（OOF 定 share → 外部批按同比例取 Top-K）。"""
    rows = []
    for cr in (0.15, 0.20, 0.2425, 0.30, 0.40, 0.50, 0.60):
        sa = oof >= cr
        share = float(sa.mean())
        ha = float(y[sa].mean())
        k = int(round(len(sh) * share))
        top = np.argsort(-sh)[:k]
        hb = float(yh[top].mean())
        rows.append(dict(C_over_R=cr, share=round(share, 4), n_ext=k,
                         oof_hit=round(ha, 4), ext_hit=round(hb, 4),
                         delta_hit=round(hb - ha, 4)))
    return pd.DataFrame(rows)


def part_c_s_tier(y, oof, yh, sh):
    """C. S 档（前 5%）三种定法。"""
    thr_oof = float(np.quantile(oof, 0.95))
    sel_a = sh >= thr_oof
    thr_ext = float(np.quantile(sh, 0.95))
    sel_b = sh >= thr_ext
    k = int(round(len(sh) * 0.05))
    top = np.argsort(-sh)[:k]
    df = pd.DataFrame([
        dict(method="OOF P95 作绝对阈值", cover=round(float(sel_a.mean()), 4),
             hit=round(float(yh[sel_a].mean()), 4),
             cost=round(COST / float(yh[sel_a].mean()), 2)),
        dict(method="外部批自身 P95", cover=round(float(sel_b.mean()), 4),
             hit=round(float(yh[sel_b].mean()), 4),
             cost=round(COST / float(yh[sel_b].mean()), 2)),
        dict(method="纯人数比例 Top-5%", cover=round(len(top) / len(sh), 4),
             hit=round(float(yh[top].mean()), 4),
             cost=round(COST / float(yh[top].mean()), 2)),
    ])
    # 阈值列用 object dtype，保留 None（避免落盘成 NaN，非法 JSON）
    df.insert(1, "threshold", pd.Series(
        [round(thr_oof, 4), round(thr_ext, 4), None], dtype=object))
    return df


def part_d_rule_card(tr, ho, cols, y, X, Xh, yh):
    """D. 规则卡三方：train 拟合选叶 → valid 测 → 外部批测。"""
    idx = np.arange(len(tr))
    itr, iva = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=150,
                                random_state=SEED).fit(X[itr], y[itr])
    leaf_tr = dt.apply(X[itr])
    rows = [(int(l), int((leaf_tr == l).sum()), float(y[itr][leaf_tr == l].mean()))
            for l in np.unique(leaf_tr)]
    rows = [r for r in rows if r[1] >= 150]
    rows.sort(key=lambda r: -r[2])
    pick = [r[0] for r in rows[:2]]

    def ev(Xa, ya, tag):
        lv = dt.apply(Xa)
        sel = np.isin(lv, pick)
        return dict(stage=tag, cover=round(float(sel.mean()), 4), n=int(sel.sum()),
                    hit=round(float(ya[sel].mean()), 4),
                    lift=round(float(ya[sel].mean() / ya.mean()), 2))

    out = [ev(X[itr], y[itr], "训练折（选叶子所在）"),
           ev(X[iva], y[iva], "验证折 valid 20%"),
           ev(Xh, yh, "外部批 49,958")]
    # 现有实现（全量训练集拟合）作对照
    dt2 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=150,
                                 random_state=SEED).fit(X, y)
    l2 = dt2.apply(X)
    r2 = [(int(l), int((l2 == l).sum()), float(y[l2 == l].mean())) for l in np.unique(l2)]
    r2 = [r for r in r2 if r[1] >= 150]
    r2.sort(key=lambda r: -r[2])
    pick2 = [r[0] for r in r2[:2]]
    lh = dt2.apply(Xh)
    sel2 = np.isin(lh, pick2)
    ctrl = dict(pick=pick2, cover_ext=round(float(sel2.mean()), 4),
                hit_ext=round(float(yh[sel2].mean()), 4))
    return pd.DataFrame(out), pick, ctrl


def main():
    tr, ho, cols, oof, ext = load()
    y = tr["label"].values
    X = tr[cols].values
    Xh = ho[cols].values
    yh = ext["label"].values
    sh = ext["score"].values

    print("=" * 72)
    print("样本：训练批 %d（正例 %.4f）｜外部批 %d（正例 %.4f）"
          % (len(y), y.mean(), len(yh), yh.mean()))
    print("AUC：OOF %.4f ｜ 外部 %.4f"
          % (roc_auc_score(y, oof), roc_auc_score(yh, sh)))
    print("=" * 72)

    a = part_a_abs_threshold(y, oof, yh, sh)
    print("\n[A] 绝对阈值直接跨批（OOF 未校准 → 外部已校准）")
    print(a.to_string(index=False))

    b = part_b_share_transfer(y, oof, yh, sh)
    print("\n[B] 只传递名单宽度（OOF 定 share → 外部按同比例 Top-K）")
    print(b.to_string(index=False))

    c = part_c_s_tier(y, oof, yh, sh)
    print("\n[C] S 档（前 5%）三种定法")
    print(c.to_string(index=False))

    d, pick, ctrl = part_d_rule_card(tr, ho, cols, y, X, Xh, yh)
    print("\n[D] 规则卡三方（train 拟合选叶 → valid → 外部批）｜选中叶子 %s" % pick)
    print(d.to_string(index=False))
    print("    对照：全量训练集拟合的树，叶子 %s，外部批覆盖 %.4f 命中 %.4f"
          % (ctrl["pick"], ctrl["cover_ext"], ctrl["hit_ext"]))

    # 落盘
    out = OUT / "independence_check.json"
    payload = dict(
        a_abs_threshold=a.to_dict("records"),
        b_share_transfer=b.to_dict("records"),
        c_s_tier=c.to_dict("records"),
        d_rule_card=d.to_dict("records"),
        d_rule_card_fullfit=ctrl,
    )
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写入 %s" % out)


if __name__ == "__main__":
    main()
