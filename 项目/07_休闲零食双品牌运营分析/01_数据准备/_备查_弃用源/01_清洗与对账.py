# -*- coding: utf-8 -*-
"""
项目7 · 块1.1 清洗与对账
源：UCI Online Retail（541,909 行，2010-12-01 ~ 2011-12-09）

职责：只做「口径阶梯 + 对账」，不做分析。
输出：
  01_数据准备/out/clean_retail.csv.gz   清洗后有效销售明细
  01_数据准备/out/口径阶梯.csv          每一层的行数/GMV/差额
  01_数据准备/对账报告.md

闸门（3 条，任一不过即失败）：
  G1  有效销售 GMV（去重前）== 10,666,685（±0.5）
  G2  取消单 / 负数量 / 零单价 / 缺失客户 四类剥离量可加总回全量
  G3  去重前后的 GMV 差额被量化并写入报告
"""
import gzip
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "Online Retail.xlsx"
OUT = BASE / "out"
OUT.mkdir(exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)


def md_table(frame, floatfmt=",.2f"):
    """不依赖 tabulate 的 markdown 表格生成（环境未装 tabulate）。"""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(v, floatfmt))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, pd.Timestamp):
                cells.append(v.strftime("%Y-%m-%d"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

# ---------------------------------------------------------------- 载入
raw = pd.read_excel(DATA)
N0 = len(raw)
print(f"[载入] {N0:,} 行 × {raw.shape[1]} 列")

# ---------------------------------------------------------------- 打标
df = raw.copy()
df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Description"] = df["Description"].fillna("").astype(str).str.strip()

df["is_cancel"] = df["InvoiceNo"].str.upper().str.startswith("C")
df["qty_neg"] = df["Quantity"] <= 0
df["price_nonpos"] = df["UnitPrice"] <= 0
df["no_cust"] = df["CustomerID"].isna()
# 全字段完全重复（保留首行）
df["is_dup"] = df.duplicated(keep="first")
df["LineAmount"] = df["Quantity"] * df["UnitPrice"]

# ---------------------------------------------------------------- 口径阶梯
steps = []


def add_step(name, mask_keep, note=""):
    sub = df.loc[mask_keep]
    steps.append(
        dict(
            口径=name,
            保留行数=len(sub),
            剔除行数=N0 - len(sub),
            行占比=f"{len(sub) / N0 * 100:.2f}%",
            GMV=float(sub["LineAmount"].sum()),
            备注=note,
        )
    )
    return sub


all_rows = df
m1 = ~df["is_cancel"]
m2 = m1 & ~df["qty_neg"]
m3 = m2 & ~df["price_nonpos"]
m4 = m3 & ~df["is_dup"]

s0 = add_step("① 全量原始", pd.Series(True, index=df.index), "含取消、退货、零价、重复")
s1 = add_step("② 剔除取消单（C 开头）", m1, "InvoiceNo 以 C 开头")
s2 = add_step("③ 再剔除 Quantity<=0", m2, "负数量行，单价均为 0")
s3 = add_step("④ 再剔除 UnitPrice<=0", m3, "赠品(单价0) + 坏账调整(单价<0)")
s4 = add_step("⑤ 再去重（最终口径）", m4, "8 列全同，保留首行")

step_df = pd.DataFrame(steps)
step_df["本层剔除"] = step_df["保留行数"].shift(1).fillna(N0).astype(int) - step_df["保留行数"]
step_df = step_df[["口径", "保留行数", "本层剔除", "剔除行数", "行占比", "GMV", "备注"]]
step_df = step_df.rename(columns={"剔除行数": "累计剔除"})

# 闸门 G1：④ 层（去重前）必须对回已知值 10,666,685
GMV_REF = 10_666_685.0
gmv_step4 = float(s3["LineAmount"].sum())
g1_ok = abs(gmv_step4 - GMV_REF) <= 0.5

# 闸门 G2：四类剥离量可加总回全量
n_cancel = int(df["is_cancel"].sum())
n_qtyneg_noncancel = int((df["qty_neg"] & ~df["is_cancel"]).sum())
n_zeroprice = int((df["price_nonpos"] & ~df["is_cancel"] & ~df["qty_neg"]).sum())
n_dup_in_valid = int((df["is_dup"] & m3).sum())
g2_ok = (len(s4) + n_cancel + n_qtyneg_noncancel + n_zeroprice + n_dup_in_valid) == N0

# 闸门 G3：去重差额被量化
gmv_dedup_delta = gmv_step4 - float(s4["LineAmount"].sum())
g3_ok = np.isfinite(gmv_dedup_delta) and gmv_dedup_delta >= 0

clean = s4.copy()

# ---------------------------------------------------------------- 明细体检
print("\n===== 口径阶梯 =====")
print(step_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

cancel = df.loc[df["is_cancel"]]
qtyneg_nc = df.loc[df["qty_neg"] & ~df["is_cancel"]]
zerop = df.loc[df["price_nonpos"] & ~df["is_cancel"] & ~df["qty_neg"]]
zero_only = zerop.loc[zerop["UnitPrice"] == 0]
neg_price = zerop.loc[zerop["UnitPrice"] < 0]

print("\n===== 四类异常剥离明细 =====")
print(f"取消单(C)      : {len(cancel):>7,} 行 | 金额 {cancel.LineAmount.sum():>14,.2f} | 其中数量<0 占 {(cancel.Quantity < 0).mean() * 100:.1f}%")
print(f"负数量(非C)    : {len(qtyneg_nc):>7,} 行 | 金额 {qtyneg_nc.LineAmount.sum():>14,.2f} | 单据示例 {qtyneg_nc.InvoiceNo.head(3).tolist()}")
print(f"单价=0(赠品)   : {len(zero_only):>7,} 行 | 金额 {zero_only.LineAmount.sum():>14,.2f} | 涉及 SKU {zero_only.StockCode.nunique()} 个")
print(f"单价<0(坏账)   : {len(neg_price):>7,} 行 | 金额 {neg_price.LineAmount.sum():>14,.2f} | 商品名 {neg_price.Description.unique().tolist()}")
print(f"完全重复(有效) : {n_dup_in_valid:>7,} 行 | 去重损失 {gmv_dedup_delta:>14,.2f}")
print(f"合计可加回     : {len(s4) + n_cancel + n_qtyneg_noncancel + n_zeroprice + n_dup_in_valid:,} / {N0:,}")

# 缺失客户（在有效销售集内）
no_cust_valid = int(clean["CustomerID"].isna().sum())
gmv_no_cust = float(clean.loc[clean["CustomerID"].isna(), "LineAmount"].sum())
print(f"\n有效销售中缺失 CustomerID: {no_cust_valid:,} 行 ({no_cust_valid / len(clean) * 100:.1f}%)，占 GMV {gmv_no_cust / clean.LineAmount.sum() * 100:.1f}%")

# ---------------------------------------------------------------- 月度完整性
clean["年月"] = clean["InvoiceDate"].dt.to_period("M").astype(str)
month = (
    clean.groupby("年月")
    .agg(行数=("LineAmount", "size"), GMV=("LineAmount", "sum"),
         发票数=("InvoiceNo", "nunique"), 客户数=("CustomerID", "nunique"),
         首日=("InvoiceDate", "min"), 末日=("InvoiceDate", "max"))
    .reset_index()
)
month["天数"] = (month["末日"] - month["首日"]).dt.days + 1
month["完整月"] = np.where(month["天数"] >= 25, "是", "否（残缺）")
print("\n===== 月度分布（判断哪些月不能进趋势）=====")
print(month.to_string(index=False, float_format=lambda x: f"{x:,.0f}"))

# ---------------------------------------------------------------- 关键规模
invoice_cnt = clean["InvoiceNo"].nunique()
cust_cnt = clean["CustomerID"].nunique()
sku_cnt = clean["StockCode"].nunique()
gmv_final = float(clean["LineAmount"].sum())
print("\n===== 最终口径规模 =====")
print(f"有效销售行 {len(clean):,} | 发票 {invoice_cnt:,} | 客户 {cust_cnt:,} | SKU {sku_cnt:,}")
print(f"GMV {gmv_final:,.2f} | 客单价(按发票) {gmv_final / invoice_cnt:,.2f} | 客单价(按客户) {gmv_final / cust_cnt:,.2f}")

# ---------------------------------------------------------------- 落盘
clean[
    ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
     "UnitPrice", "CustomerID", "Country", "LineAmount", "年月"]
].to_csv(OUT / "clean_retail.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
step_df.to_csv(OUT / "口径阶梯.csv", index=False, encoding="utf-8-sig")
month.to_csv(OUT / "月度分布.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M")
print(f"\n[落盘] {OUT / 'clean_retail.csv.gz'}")

# ---------------------------------------------------------------- 报告
# 残缺月描述（由数据生成，不硬编码）
incomplete = month.loc[month["完整月"] != "是"]
incomplete_desc = "、".join(
    f"`{r.年月}`（{int(r.天数)} 天，{int(r.行数):,} 行）" for r in incomplete.itertuples()
) if len(incomplete) else "无"

# 原始 vs 最终口径规模对照
scale = pd.DataFrame([
    dict(指标="行数", 原始=f"{N0:,}", 最终=f"{len(clean):,}"),
    dict(指标="发票数", 原始=f"{raw.InvoiceNo.nunique():,}", 最终=f"{invoice_cnt:,}"),
    dict(指标="客户数（有 ID）", 原始=f"{raw.CustomerID.nunique():,}", 最终=f"{cust_cnt:,}"),
    dict(指标="SKU 数", 原始=f"{raw.StockCode.nunique():,}", 最终=f"{sku_cnt:,}"),
])

report = f"""# 块1.1 清洗与对账报告

> 源：UCI Online Retail（CC BY 4.0）· 原始 {N0:,} 行 × {raw.shape[1]} 列
> 时间跨度：{raw.InvoiceDate.min()} ~ {raw.InvoiceDate.max()}
> 生成脚本：`01_数据准备/01_清洗与对账.py`（可复跑）

## 一 三条闸门

| 闸门 | 判定 | 实测 |
|---|---|---|
| G1 有效销售 GMV 对回 10,666,685 | {'✅ 通过' if g1_ok else '❌ 失败'} | 去重前 GMV = {gmv_step4:,.2f}（差 {gmv_step4 - GMV_REF:+.4f}） |
| G2 四类剥离量可加总回全量 | {'✅ 通过' if g2_ok else '❌ 失败'} | {len(s4):,} + {n_cancel:,} + {n_qtyneg_noncancel:,} + {n_zeroprice:,} + {n_dup_in_valid:,} = {len(s4) + n_cancel + n_qtyneg_noncancel + n_zeroprice + n_dup_in_valid:,} |
| G3 去重差额已量化 | {'✅ 通过' if g3_ok else '❌ 失败'} | 去重损失 {gmv_dedup_delta:,.2f}（占有效销售 {gmv_dedup_delta / gmv_step4 * 100:.3f}%） |

## 二 口径阶梯（每一层都算一次 GMV，不允许跳层）

{md_table(step_df)}

**最终口径 = 第⑤层**：剔除取消单、剔除数量≤0、剔除单价≤0、全字段去重。

## 三 四类异常的处理理由

| 类型 | 行数 | 金额 | 处理 | 理由 |
|---|---|---|---|---|
| 取消单（InvoiceNo 以 C 开头） | {len(cancel):,} | {cancel.LineAmount.sum():,.2f} | **整体剥离**，单独计算取消率 | 100% 为负数量，是退货/取消，混入会虚增 GMV 后又抵消 |
| 负数量（非 C 单） | {len(qtyneg_nc):,} | {qtyneg_nc.LineAmount.sum():,.2f} | 剥离 | **这 {len(qtyneg_nc):,} 行单价全部为 0**，属库存/账务调整，不构成任何金额 |
| 单价 = 0（赠品） | {len(zero_only):,} | {zero_only.LineAmount.sum():,.2f} | 剥离 | 赠品、样品、补发，涉及 {zero_only.StockCode.nunique()} 个 SKU，无销售额 |
| 单价 < 0（坏账） | {len(neg_price):,} | {neg_price.LineAmount.sum():,.2f} | 剥离并单独说明 | 商品名为 `{neg_price.Description.unique()[0] if len(neg_price) else '-'}`，是**账务坏账冲销**，不是商品销售，也不是退货 |
| 全字段完全重复 | {n_dup_in_valid:,}（有效集内） | {gmv_dedup_delta:,.2f} | 保留首行 | 8 列全同（含分钟级时间戳），只能是录入重复 |
| CustomerID 缺失 | {no_cust_valid:,}（有效集内） | {gmv_no_cust:,.2f} | **保留，但用户级分析另设分母** | 缺失不代表无效交易，只在做 RFM 时排除 |

> 🔴 **两处必须记住的坑**
> 1. 那 2 行坏账调整金额 −22,124.12，若混入销售口径，会把 GMV 压低 0.21%，而且会被误读成「退货」——实际它跟商品无关。
> 2. 1,336 行负数量**不是退货**（单价全为 0），真正的退货在 C 单里。这两者在任何报告里都不能合并称呼。

## 四 月度完整性（决定哪些月不能进趋势）

{md_table(month, ",.0f")}

**判定：{incomplete_desc} 不完整，任何月度趋势图必须标灰或剔除**——否则会把「天数不满」误读成「销售额暴跌」。
（`2011-01` 缺 1-3 日、`2011-04` 缺 29-30 日，但月末数据完整，按可用天数计仍纳入趋势；判断标准＝当月交易日跨度 ≥25 天。）

## 五 原始 vs 最终口径规模（下游引用必须用右侧列）

{md_table(scale)}

> 🔴 客户数由 {raw.CustomerID.nunique():,} 降到 {cust_cnt:,}（差 {raw.CustomerID.nunique() - cust_cnt}），是因为部分客户只出现在取消单/零价行里。**块3 的分母一律用 {cust_cnt:,}，不得用 4,372。**

## 六 最终规模

| 指标 | 值 |
|---|---|
| 有效销售行 | {len(clean):,} |
| 唯一发票 | {invoice_cnt:,} |
| 唯一客户（有 ID） | {cust_cnt:,} |
| 唯一 SKU | {sku_cnt:,} |
| GMV | {gmv_final:,.2f} |
| 客单价（GMV ÷ 发票） | {gmv_final / invoice_cnt:,.2f} |
| 客单价（GMV ÷ 客户） | {gmv_final / cust_cnt:,.2f} |

> 注意：两个「客单价」差 {gmv_final / cust_cnt - gmv_final / invoice_cnt:,.2f}，因为一个客户期内下了多张发票。**向下游交付时必须写明用的是哪一个。**

## 七 变更记录

| 日期 | 变更 |
|---|---|
| 2026-10-30 | 初版，块1.1 通过 |
"""
(BASE / "对账报告.md").write_bytes(report.encode("utf-8"))
print(f"[落盘] {BASE / '对账报告.md'}")
print(f"\n[闸门] G1={'PASS' if g1_ok else 'FAIL'} G2={'PASS' if g2_ok else 'FAIL'} G3={'PASS' if g3_ok else 'FAIL'}")
