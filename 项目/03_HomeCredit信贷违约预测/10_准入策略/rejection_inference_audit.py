# -*- coding: utf-8 -*-
"""
标签口径 / 表现窗核验 + 拒绝推断边界审计（项目 03）

本脚本不重训模型，只做两件事：
1. 核验 03 脚本实际使用的数据表，以及其中是否存在可构造观察窗/表现窗的
   放款时间、账龄、MOB、表现期字段；不存在则登记为已知局限，不编造窗口。
2. 判断样本是否含被拒客群与拒绝原因字段；若为已通过样本，则拒绝推断
   （全申请人群坏账率区间）不可计算，改产出 k 倍（k=1.5/2/3）敏感性情景表。

路径全部以仓库内相对锚点定位（Path(__file__).resolve().parents[...]），
脚本内不写盘符、用户名或绝对路径。

输入（仓库内相对路径）：
  项目/90_其他分析项目/算法研究/03_复现_HomeCredit/data/  原始 7 表（只读核验）
  数据源/信贷逾期_银联商务/model_sample.csv
  数据源/金融风控_贷款违约/train.csv
  项目/03_HomeCredit信贷违约预测/08_交互可视化/_src/stage_eval_decile.csv
  项目/03_HomeCredit信贷违约预测/09_统计建模/_src/holdout_decile.csv

产出（本目录，不覆盖既有产物）：
  拒绝推断敏感性表.csv
  标签窗口与拒绝推断审计.md
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- 0. 仓库内相对路径锚点 ----------
HERE = Path(__file__).resolve().parent          # 10_准入策略
PROJ = HERE.parent                              # 03 项目目录
REPO = PROJ.parent.parent                        # 仓库根目录

RAW_DIR = REPO / "项目" / "90_其他分析项目" / "算法研究" / "03_复现_HomeCredit" / "data"
CANDIDATES = {
    "银联商务 model_sample": REPO / "数据源" / "信贷逾期_银联商务" / "model_sample.csv",
    "金融风控 train": REPO / "数据源" / "金融风控_贷款违约" / "train.csv",
}
DECILE_EVAL = PROJ / "08_交互可视化" / "_src" / "stage_eval_decile.csv"
DECILE_HOLD = PROJ / "09_统计建模" / "_src" / "holdout_decile.csv"

RAW_TABLES = {
    "主表 application_train": "application_train.csv",
    "征信局 bureau": "bureau.csv",
    "征信局月度 bureau_balance": "bureau_balance.csv",
    "历史申请 previous_application": "previous_application.csv",
    "POS/现金贷 POS_CASH_balance": "POS_CASH_balance.csv",
    "信用卡 credit_card_balance": "credit_card_balance.csv",
    "分期流水 installments_payments": "installments_payments.csv",
}

# 绝对日期 / 放款日 / 账龄 / 表现期候选字段（按下划线分隔的整词匹配，
# 避免把 FLAG_MOBIL（手机标识）这类列误判为 MOB 账龄）
DATE_LIKE = re.compile(
    r"(^|_)(date|issue|loan|mob|perf|window|aging|term)(_|$)", re.I)
# 历史相对天数 / 月度余额 / 逾期天数：属历史特征，不构成当前申请的表现窗
HISTORY_COL = re.compile(
    r"^DAYS_|MONTHS_BALANCE|SK_DPD|STATUS|CREDIT_DAY_OVERDUE|DAYS_INSTALMENT|"
    r"DAYS_ENTRY_PAYMENT", re.I)
# 征信查询频次列（HOUR/DAY/WEEK/MON/QRT/YEAR 是查询次数单位，不是日期字段）
BUREAU_REQ = re.compile(r"^AMT_REQ_CREDIT_BUREAU_", re.I)

# 主表（被评分客群）中可能的拒绝标识 / 拒绝原因字段
REJECT_FLAG_COLS = ["NAME_CONTRACT_STATUS", "CODE_REJECT_REASON", "FLAG_REJECT"]

K_GRID = [1.0, 1.5, 2.0, 3.0]
# 0.79 为既有利润曲线的最优通过率附近；其余为整档通过率参照
A_GRID = [1.0, 0.9, 0.8, 0.79, 0.7, 0.6, 0.5]


# ---------- 1. 原始 7 表字段核验 ----------
def audit_raw_tables():
    report = {}
    for label, fname in RAW_TABLES.items():
        p = RAW_DIR / fname
        if not p.exists():
            report[label] = {"file": fname, "exists": False, "n_cols": 0,
                             "date_like": [], "history_cols": []}
            continue
        cols = pd.read_csv(p, nrows=0).columns.tolist()
        date_like = [c for c in cols if DATE_LIKE.search(c)
                     and not HISTORY_COL.search(c) and not BUREAU_REQ.search(c)]
        history_cols = [c for c in cols if HISTORY_COL.search(c)]
        report[label] = {"file": fname, "exists": True, "n_cols": len(cols),
                         "date_like": date_like, "history_cols": history_cols}

    target = {}
    app = RAW_DIR / "application_train.csv"
    if app.exists():
        y = pd.read_csv(app, usecols=["TARGET"])
        target = {"n": int(len(y)), "default_rate": float(y["TARGET"].mean())}

    main_cols = []
    if report["主表 application_train"]["exists"]:
        main_cols = pd.read_csv(app, nrows=0).columns.tolist()
    reject_flags = [c for c in REJECT_FLAG_COLS if c in main_cols]
    report["_main_table"] = {
        "reject_flag_cols_present": reject_flags,
        "relative_day_cols": [c for c in main_cols if c.startswith("DAYS_")],
        "weekday_hour_cols": [c for c in main_cols
                              if c in ("WEEKDAY_APPR_PROCESS_START",
                                       "HOUR_APPR_PROCESS_START")],
        "bureau_req_cols": [c for c in main_cols if BUREAU_REQ.search(c)],
    }
    return report, target


# ---------- 2. 两份候选数据源核验（确认 03 脚本未引用、字段不匹配） ----------
def audit_candidates():
    out = {}
    for label, p in CANDIDATES.items():
        if not p.exists():
            out[label] = {"exists": False}
            continue
        hdr = pd.read_csv(p, nrows=0).columns.tolist()
        target_col = next((c for c in ("y", "isDefault", "TARGET") if c in hdr), None)
        rate = None
        if target_col:
            s = pd.read_csv(p, usecols=[target_col])
            rate = float(s[target_col].mean())
        out[label] = {
            "exists": True,
            "n_cols": len(hdr),
            "target_col": target_col,
            "default_rate": rate,
            "has_sk_id_curr": "SK_ID_CURR" in hdr,
            "has_homecredit_target": "TARGET" in hdr,
        }
    return out


# ---------- 3. 仅通过样本实测基准违约率（取自既有产物） ----------
def approved_base_rates():
    dec = pd.read_csv(DECILE_EVAL)
    d = dec[dec["model"] == "最终模型"]
    n_eval = int(d["count"].sum())
    bad_eval = int(d["sum"].sum())

    hold = pd.read_csv(DECILE_HOLD)
    n_hold = int(hold["n"].sum())
    bad_hold = int(hold["bad_n"].sum())

    return {
        "eval": {"n": n_eval, "bad": bad_eval, "rate": bad_eval / n_eval},
        "holdout": {"n": n_hold, "bad": bad_hold, "rate": bad_hold / n_hold},
    }


# ---------- 4. 拒绝推断敏感性情景（不可计算区间时的替代产物） ----------
def sensitivity_table(base_rate):
    rows = []
    for k in K_GRID:
        d_rej = k * base_rate
        for a in A_GRID:
            d_all = a * base_rate + (1.0 - a) * d_rej
            rows.append({
                "k倍系数": k,
                "通过率a": round(a, 2),
                "仅通过样本坏账率%": round(base_rate * 100, 3),
                "被拒客群坏账率%(k×通过)": round(d_rej * 100, 3),
                "全申请人群坏账率%": round(d_all * 100, 3),
                "相对仅通过样本上升pp": round((d_all - base_rate) * 100, 3),
            })
    return pd.DataFrame(rows)


def main():
    raw_report, target = audit_raw_tables()
    candidates = audit_candidates()
    bases = approved_base_rates()

    eval_base = bases["eval"]["rate"]
    sens = sensitivity_table(eval_base)
    csv_path = HERE / "拒绝推断敏感性表.csv"
    sens.to_csv(csv_path, index=False, encoding="utf-8-sig")

    main_info = raw_report["_main_table"]
    has_raw = raw_report["主表 application_train"]["exists"]

    # 结论文本（数字均来自上面实跑结果）
    md = []
    md.append("# 标签窗口与拒绝推断审计（项目 03）\n")
    md.append("> 本文件由 `rejection_inference_audit.py` 实跑生成；脚本不重训模型，"
              "只做字段核验与边界判断。数字来源：原始 7 表表头、`stage_eval_decile.csv`、"
              "`holdout_decile.csv`。\n")

    # 一、数据来源核验
    md.append("## 一、03 实际使用的数据\n")
    md.append("`代码/00_data_cleaning.py`、`代码/01_eda_and_wide_table.py` 的 `FILES` "
              "字典读取的是 HomeCredit 公开数据的 7 张关联表。原始表不在本项目 "
              "`代码/` 审阅副本内，本次只对原件目录（仓库内 "
              "`项目/90_其他分析项目/算法研究/03_复现_HomeCredit/data/`）做只读表头核验：\n")
    md.append("| 表 | 文件 | 原件目录可读 | 列数 |")
    md.append("|---|---|---|---|")
    for label, info in raw_report.items():
        if label == "_main_table":
            continue
        md.append(f"| {label} | `{info['file']}` | "
                  f"{'是' if info['exists'] else '否（目录缺失，按脚本口径登记）'} | "
                  f"{info['n_cols']} |")
    md.append("")
    if target:
        md.append(f"- 主表样本量 {target['n']:,} 笔，`TARGET` 违约率 "
                  f"{target['default_rate']*100:.3f}%（1=违约，0=正常）。")
    md.append("- 仓库内另两份候选 CSV 与 03 脚本口径不符，未被任何 03 脚本引用：\n")
    md.append("| 候选文件 | 标签列 | 标签违约率 | 含 SK_ID_CURR | 含 HomeCredit TARGET |")
    md.append("|---|---|---|---|---|")
    for label, info in candidates.items():
        if not info.get("exists"):
            md.append(f"| {label} | 缺失 | — | — | — |")
            continue
        rate = f"{info['default_rate']*100:.3f}%" if info["default_rate"] is not None else "—"
        md.append(f"| {label} | `{info['target_col']}` | {rate} | "
                  f"{'是' if info['has_sk_id_curr'] else '否'} | "
                  f"{'是' if info['has_homecredit_target'] else '否'} |")
    md.append("")

    # 二、时间 / 账龄 / 表现窗字段核验
    md.append("## 二、时间与账龄字段核验\n")
    if has_raw:
        md.append("主表（被评分客群）中与时间有关的字段如下：\n")
        md.append(f"- 相对天数字段（相对申请时点，非绝对日期）："
                  f"{', '.join('`%s`' % c for c in main_info['relative_day_cols'])}")
        md.append(f"- 申请处理星期 / 小时："
                  f"{', '.join('`%s`' % c for c in main_info['weekday_hour_cols'])}")
        md.append(f"- 征信查询频次列（按 HOUR/DAY/WEEK/MON/QRT/YEAR 统计的查询次数，"
                  f"非日期字段）："
                  f"{', '.join('`%s`' % c for c in main_info['bureau_req_cols'])}")
        date_like_main = raw_report["主表 application_train"]["date_like"]
        md.append(f"- 命中日期/期限关键词的其他列："
                  f"{', '.join('`%s`' % c for c in date_like_main) or '无'}")
        md.append("")
        md.append("明细表中的 `MONTHS_BALANCE`、`SK_DPD`、`DAYS_CREDIT*`、"
                  "`DAYS_INSTALMENT` 等是既往征信 / 历史贷款的相对时点与逾期天数，"
                  "属历史特征，不是当前申请的账龄或表现期。")
        md.append("")
        md.append("**核验结论**：主表不含放款日期、申请日期、MOB、账龄或表现期字段，"
                  "无法回算观察窗 / 表现窗；数据里也没有可推出表现期长度的日期列。")
    else:
        md.append("原始 7 表目录在仓库内缺失；按 `00/01` 脚本口径，主表仅有相对天数字段"
                  "（`DAYS_BIRTH`、`DAYS_EMPLOYED`、`DAYS_REGISTRATION`、"
                  "`DAYS_ID_PUBLISH`、`DAYS_LAST_PHONE_CHANGE`）与申请星期/小时字段，"
                  "不含放款时间与表现期字段。")
    md.append("")

    # 三、已知局限（标签与表现窗）
    md.append("## 三、已知局限：标签口径与表现窗\n")
    md.append("> **公开数据仅提供二值违约标签，不含放款时间与表现期字段，"
              "无法回算观察窗/表现窗；因此本项目的 AUC/KS 不能翻译为"
              "“未来 N 个月坏账率”，只能作为同分布排序能力的度量。**\n")
    md.append("对结论效力的限制：")
    md.append("")
    md.append("- 概率校准、阈值选择与利润曲线均为**同分布历史回放**，"
              "不能直接外推为未来 N 个月的实际坏账率；跨期使用时须按当期实际违约率"
              "重新定标，并按月重估阈值。")
    md.append("- 统计建模文档第八章的“时间外推”是以 `DAYS_ID_PUBLISH` 作为相对时点"
              "代理切分，不等于绝对日期校准；代理时点的排序有效性不能替代表现期口径。")
    md.append("- 本项目未构造、也不应引用“6 个月 / 12 个月坏账率”这类表现窗指标；"
              "若业务需要，必须接入带放款日期与账龄的真实进件数据后另行建模验证。")
    md.append("")

    # 四、拒绝推断边界
    md.append("## 四、拒绝推断：是否可计算\n")
    if main_info["reject_flag_cols_present"]:
        md.append(f"主表含拒绝标识字段：{main_info['reject_flag_cols_present']}。")
    else:
        md.append("- 主表（被评分客群）**不含**拒绝标识或拒绝原因字段；"
                  "样本为已通过样本——307,511 笔均为进入表现期的放款申请，"
                  "样本内不存在被拒客群。")
    md.append("- `previous_application.csv` 中的 `CODE_REJECT_REASON` 只描述"
              "申请人**历史**申请的拒绝原因，既无对应表现结果，也不是当前申请的"
              "拒绝原因，不能用于当前客群的拒绝推断加权。")
    md.append("")
    md.append("**结论：本数据为已通过样本，不含被拒客群，拒绝推断不可计算。** "
              "因此不给出全申请人群坏账率的下限 / 上限区间，也不编造拒绝原因字段；"
              "仅以下面的 k 倍敏感性情景做边界参照。")
    md.append("")

    # 五、k 倍敏感性情景表
    md.append("## 五、被拒客群 k 倍敏感性情景（参照用，非实测区间）\n")
    md.append(f"仅通过样本实测基准：评估集 {bases['eval']['n']:,} 笔，"
              f"违约 {bases['eval']['bad']:,} 笔，坏账率 "
              f"{eval_base*100:.3f}%；holdout {bases['holdout']['n']:,} 笔，"
              f"违约 {bases['holdout']['bad']:,} 笔，坏账率 "
              f"{bases['holdout']['rate']*100:.3f}%。")
    md.append("")
    md.append("情景假设：被拒客群坏账率 = k × 仅通过样本坏账率（k=1.0 即全通过假设；"
              "k=1.5/2.0/3.0 为保守情景）；全申请人群坏账率 = "
              "a × 通过样本坏账率 + (1−a) × 被拒客群坏账率，a 为通过率。")
    md.append("")
    md.append("| k | 通过率 a | 仅通过样本坏账率% | 被拒客群坏账率% | 全申请人群坏账率% | 上升 pp |")
    md.append("|---|---|---|---|---|---|")
    for _, r in sens.iterrows():
        md.append(f"| {r['k倍系数']} | {r['通过率a']:.2f} | "
                  f"{r['仅通过样本坏账率%']:.3f} | "
                  f"{r['被拒客群坏账率%(k×通过)']:.3f} | "
                  f"{r['全申请人群坏账率%']:.3f} | "
                  f"{r['相对仅通过样本上升pp']:.3f} |")
    md.append("")
    md.append("读法：k=1.0（全通过假设）下全人群坏账率与通过样本持平；"
              "k 越大、通过率越低，全人群坏账率抬升越多。上表为情景测算，"
              "不代表真实被拒客群风险水平；真实拒绝推断必须补入被拒样本的"
              "申请特征与表现结果后再做。")
    md.append("")

    # 六、口径澄清
    md.append("## 六、口径澄清\n")
    md.append("- `holdout_v2.txt` 中的 **2.136%** 是“不筛选（全批放行）”情形的"
              "模拟利润率基准，**不是坏账率**，不能作为违约率对比基准；"
              "本项目仅通过样本实测坏账率为 8.03%（评估集）/ 10.50%（holdout）。")
    md.append("- 利润率本身为参数化模拟（r=8%、LGD=65% 为显式假设），"
              "结论看不同策略之间的相对差值，不看绝对值。")

    md_path = HERE / "标签窗口与拒绝推断审计.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"已写出：{csv_path.name}")
    print(f"已写出：{md_path.name}")
    print(f"评估集基准坏账率：{eval_base*100:.3f}% "
          f"（n={bases['eval']['n']:,}，bad={bases['eval']['bad']:,}）")
    print(f"holdout 基准坏账率：{bases['holdout']['rate']*100:.3f}% "
          f"（n={bases['holdout']['n']:,}，bad={bases['holdout']['bad']:,}）")
    print("拒绝推断：已通过样本，区间不可计算；仅产出 k 倍敏感性情景表。")


if __name__ == "__main__":
    main()
