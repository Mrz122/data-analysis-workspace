# -*- coding: utf-8 -*-
"""策略产出：分档投放表 + C/R 阈值决策 + 深度 3 规则卡 + 稳定性 PSI。

输入：20_score_and_validate.py 产出的 OOF 分数与外部集分数
输出：out/policy_table.csv、out/rule_card.csv、out/policy_summary.json
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
TR = HERE / "train"
RAW = HERE.parents[1] / "00_数据"    # 项目/06_移动客户画像与权益投放/00_数据
AMOUNT = ["用户近6个月平均消费值（元）", "用户账单当月总费用（元）"]
COST = 3.0


def load():
    tr = pd.read_csv(TR / "score_base.csv", encoding="utf-8")
    raw = pd.read_csv(RAW / "mobile_fujian_train.csv", encoding="utf-8-sig")
    raw = raw[raw["用户年龄"] <= 90].reset_index(drop=True)
    tr = pd.concat([tr, raw[AMOUNT]], axis=1)
    cols = [c for c in tr.columns
            if c not in ("用户编码", "label", "线下广度", "信用分")]
    return tr, cols


def psi(base: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    qs = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.digitize(base, qs[1:-1]), 0, len(qs) - 2)
    n = np.clip(np.digitize(new, qs[1:-1]), 0, len(qs) - 2)
    pb = np.bincount(b, minlength=len(qs) - 1) / len(base)
    pn = np.bincount(n, minlength=len(qs) - 1) / len(new)
    pb, pn = np.clip(pb, 1e-6, None), np.clip(pn, 1e-6, None)
    return float(np.sum((pn - pb) * np.log(pn / pb)))


def main():
    tr, cols = load()
    y = tr["label"].values
    oof = np.load(OUT / "oof_score_26f.npy")
    ext = np.load(OUT / "ext_score_26f.npy")
    ho = pd.read_csv(TR / "score_holdout_test.csv", encoding="utf-8")
    y_ext = ho["label"].values
    base = float(y_ext.mean())

    # ---------- 1. 稳定性：训练批 OOF 分数 → 外部集分数的 PSI
    score_psi = psi(oof, ext)

    # ---------- 2. 分档（按外部集分数五分位，S 最高）
    labels = ["S(前5%)", "A(5-20%)", "B(20-40%)", "C(40-70%)", "D(70-100%)"]
    cuts = [0.05, 0.20, 0.40, 0.70]
    order = np.argsort(-ext)
    rank = np.empty(len(ext), dtype=int)
    rank[order] = np.arange(len(ext))
    share = rank / len(ext)
    tier = np.where(share < cuts[0], labels[0],
                    np.where(share < cuts[1], labels[1],
                             np.where(share < cuts[2], labels[2],
                                      np.where(share < cuts[3], labels[3], labels[4]))))
    ti = pd.DataFrame({"tier": tier, "y": y_ext, "score": ext})
    rows = []
    cum_n = cum_hit = 0
    for t in labels:
        d = ti[ti.tier == t]
        cum_n += len(d)
        cum_hit += int(d.y.sum())
        rows.append(dict(
            tier=t, n=int(len(d)), share=round(len(d) / len(ti), 4),
            score_lo=round(float(d.score.min()), 4), score_hi=round(float(d.score.max()), 4),
            hit=round(float(d.y.mean()), 4), lift=round(float(d.y.mean() / base), 2),
            cover=round(float(d.y.sum() / ti.y.sum()), 4),
            cum_cover=round(cum_hit / ti.y.sum(), 4),
            cost_per_target=round(COST / float(d.y.mean()), 2),
            hit_per_1k=round(float(d.y.mean()) * 1000, 1),
            budget_10k=round(10000 / COST, 0)))
    pol = pd.DataFrame(rows)
    pol.to_csv(OUT / "policy_table.csv", index=False, encoding="utf-8")

    # ---------- 3. C/R 阈值决策（外部集）
    thr = []
    for cr in (0.15, 0.20, 0.2425, 0.30, 0.40, 0.50, 0.60):
        sel = ext >= cr
        thr.append(dict(C_over_R=cr, share=round(float(sel.mean()), 4), n=int(sel.sum()),
                        hit=round(float(y_ext[sel].mean()), 4) if sel.any() else None,
                        net_per_head=round(float(y_ext[sel].mean() - cr), 4) if sel.any() else None))
    thr = pd.DataFrame(thr)

    # ---------- 4. 深度 3 规则卡（与项目既有口径一致：CART 叶子翻成 IF-THEN）
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=150, random_state=42)
    dt.fit(tr[cols].values, y)
    leaves = dt.apply(tr[cols].values)
    rule_rows = []
    path = dt.decision_path(tr[cols].values)
    feat, thr_v = dt.tree_.feature, dt.tree_.threshold
    for leaf in np.unique(leaves):
        mask = leaves == leaf
        if mask.sum() < 150:
            continue
        # 还原从根到叶的条件
        node = int(np.where(dt.tree_.children_left == -1)[0][0])
        nodes = [n for n in range(dt.tree_.node_count)
                 if dt.tree_.children_left[n] == -1 and n == leaf]
        node = nodes[0]
        conds = []
        nid = 0
        # 用决策路径反推：遍历所有内部节点，判断 leaf 在其左/右子树
        def descendants(n, side=None):
            out = []
            if dt.tree_.children_left[n] != -1:
                out.append((dt.tree_.children_left[n], "left"))
                out.append((dt.tree_.children_right[n], "right"))
            return out

        def path_to(n, target, acc):
            if n == target:
                return acc
            for child, side in descendants(n):
                r = path_to(child, target, acc + [(n, side)])
                if r is not None:
                    return r
            return None

        acc = path_to(0, node, [])
        for parent, side in acc:
            f = feat[parent]
            t = thr_v[parent]
            conds.append(f"{cols[f]} {'<=' if side == 'left' else '>'} {t:.1f}")
        hit_tr = float(y[mask].mean())
        rule_rows.append(dict(rule=f"IF {' AND '.join(conds)}", leaf=int(leaf),
                              n_train=int(mask.sum()),
                              share_train=round(float(mask.mean()), 4),
                              hit_train=round(hit_tr, 4)))
    rc = pd.DataFrame(rule_rows).sort_values("hit_train", ascending=False)

    ho_x = pd.read_csv(TR / "score_holdout_test.csv", encoding="utf-8")
    raw_te = pd.read_csv(RAW / "mobile_fujian_test.csv", encoding="utf-8-sig")
    raw_te = raw_te[raw_te["用户年龄"] <= 90].reset_index(drop=True)
    ho_x = pd.concat([ho_x, raw_te[AMOUNT]], axis=1)
    leaf_ext = dt.apply(ho_x[cols].values)

    stat = []
    for _, row in rc.iterrows():
        mte = leaf_ext == row["leaf"]
        if mte.sum() == 0:
            continue
        stat.append(dict(leaf=int(row["leaf"]), rule=row["rule"],
                         n_train=int(row["n_train"]), hit_train=float(row["hit_train"]),
                         n_ext=int(mte.sum()), hit_ext=round(float(y_ext[mte].mean()), 4),
                         cover_ext=round(float(y_ext[mte].sum() / y_ext.sum()), 4)))
    st = pd.DataFrame(stat).sort_values('hit_train', ascending=False)
    pick = st[st['hit_train'] >= 0.40].head(3)
    if pick.empty:
        pick = st.head(3)
    sel_ext = np.isin(leaf_ext, pick.leaf.values)
    card = dict(rules=pick.rule.tolist(), leaves=pick.to_dict("records"),
                coverage_ext=round(float(sel_ext.mean()), 4), n_ext=int(sel_ext.sum()),
                hit_ext=round(float(y_ext[sel_ext].mean()), 4))
    rc.to_csv(OUT / "rule_card_all_leaves.csv", index=False, encoding="utf-8")
    pick.to_csv(OUT / "rule_card.csv", index=False, encoding="utf-8")

    # 同覆盖下模型 vs 规则卡
    k = int(sel_ext.sum())
    top_idx = np.argsort(-ext)[:k]
    same_cov = dict(n=k, model_hit=round(float(y_ext[top_idx].mean()), 4),
                    card_hit=card["hit_ext"], base=round(base, 4))

    summary = dict(score_psi=round(score_psi, 6), base_rate=round(base, 4),
                   tier_table=pol.to_dict("records"), threshold=thr.to_dict("records"),
                   rule_card=card, same_coverage=same_cov,
                   cost_per_contact=COST)
    (OUT / "policy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("分数 PSI(训练OOF→外部)", round(score_psi, 6))
    print("\n== 分档投放表（外部集）==")
    print(pol.to_string(index=False))
    print("\n== C/R 阈值决策 ==")
    print(thr.to_string(index=False))
    print("\n== 规则卡（训练集叶子，外部集验证）==")
    for r in card["rules"]:
        print("  ", r)
    print("  覆盖", card["coverage_ext"], "人数", card["n_ext"], "外部集命中", card["hit_ext"])
    print("\n== 同覆盖对比 ==")
    print("  ", same_cov)


if __name__ == "__main__":
    main()
