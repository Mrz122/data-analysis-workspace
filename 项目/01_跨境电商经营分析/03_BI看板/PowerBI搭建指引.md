# Power BI 看板搭建指引（照做即可）

> 目标：基于 `2_metrics/output/fact_orders.csv`（订单级宽表，96,478行）从零搭出一个达L2标准的电商经营分析看板。
> 预计耗时：首次 2-3 小时，重做 30 分钟内。

---

## 0. 准备

- 安装 Power BI Desktop（微软官网免费）：https://powerbi.microsoft.com/zh-cn/desktop/
- 数据文件：`2_metrics/output/fact_orders.csv`（UTF-8 BOM，中文注释无乱码）
- 为什么接宽表而不是聚合表：BI 的正确姿势是"明细进、聚合出"——聚合交给 DAX，这样切片器才能实时联动。`monthly_kpi.csv` 等聚合表留作核对 DAX 结果是否正确（这就是口径对账）。

## 1. 获取数据与清洗（Power Query）

1. 主页 → 获取数据 → 文本/CSV → 选 `fact_orders.csv` → 转换数据。
2. 在 Power Query 中检查列类型：

| 列 | 类型 |
|---|---|
| order_purchase_timestamp / order_delivered_customer_date / order_estimated_delivery_date | 日期时间 / 日期 |
| price_sum, freight_sum, order_gmv, payment_total, delivery_days | 小数 |
| item_cnt, review_score, is_delayed | 整数 |
| purchase_month | 文本（或删除此列，用时间戳的日期层次代替） |
| order_id, customer_unique_id, customer_state, payment_type | 文本 |

3. 新建自定义列 `purchase_date = Date.From([order_purchase_timestamp])`（类型：日期），后面时间智能要用。
4. 关闭并应用。

## 2. 建日期表（时间智能的前提）

建模 → 新建表：

```dax
DimDate =
ADDCOLUMNS(
    CALENDAR(DATE(2017,1,1), DATE(2018,8,31)),
    "Year", YEAR([Date]),
    "Month", FORMAT([Date], "YYYY-MM"),
    "MonthNum", MONTH([Date]),
    "YearMonth", YEAR([Date]) * 100 + MONTH([Date])
)
```

建模 → 标记为日期表（选 Date 列）；
建立关系：`DimDate[Date]` → `fact_orders[purchase_date]`（一对多）。

> 为什么从2017年开始：2016-09~12是平台冷启动期（合计仅267单，且2016-11整月缺失），放进看板会显著扭曲环比与坐标轴。

## 3. 写度量值（DAX）—— L2的核心考核点

建模 → 新建度量值，逐条粘贴：

```dax
总GMV = SUM(fact_orders[order_gmv])

订单数 = DISTINCTCOUNT(fact_orders[order_id])

客单价AOV = DIVIDE([总GMV], [订单数])

买家数 = DISTINCTCOUNT(fact_orders[customer_unique_id])

GMV环比% =
VAR PreGMV = CALCULATE([总GMV], DATEADD(DimDate[Date], -1, MONTH))
RETURN DIVIDE([总GMV] - PreGMV, PreGMV)

准时率% = 1 - DIVIDE(SUM(fact_orders[is_delayed]), [订单数])

平均配送天数 = AVERAGE(fact_orders[delivery_days])

平均评分 = AVERAGE(fact_orders[review_score])

差评率% = DIVIDE(
    CALCULATE([订单数], NOT ISBLANK(fact_orders[review_score]), fact_orders[review_score] <= 2),
    CALCULATE([订单数], NOT ISBLANK(fact_orders[review_score]))
)
```

## 4. 页面1「经营总览」布局

| 位置 | 视觉对象 | 字段 |
|---|---|---|
| 顶部一排 | 卡片图 ×4 | 总GMV、订单数、客单价AOV、GMV环比% |
| 左中 | 柱形图+折线图（组合图） | X=DimDate[Month]；柱=总GMV；线=GMV环比% |
| 右中 | 条形图（前10） | Y=category_en；X=总GMV；筛选器取前10 |
| 左下 | 环形图 | payment_type + 订单数 |
| 右下 | 堆积条形图 | Y=customer_state；X=总GMV |
| 右侧栏 | 切片器 ×3 | DimDate[Date]（时间线切片器）、customer_state、category_en |

## 5. 页面2「履约与口碑」

- 卡片：准时率%、平均配送天数、平均评分、差评率%
- 直方图：新建列 `配送区间 = IF(delivery_days<=7,"0-7天",IF(delivery_days<=15,"8-15天",IF(delivery_days<=25,"16-25天","25天以上")))`，柱形图按此列计数
- 折线图：X=Month，Y=准时率%（看履约是否随单量增长恶化）
- 矩阵：行=customer_state，值=订单数、准时率%、平均评分（条件格式：准时率低于90%标红）

## 6. 交互与收尾

1. 选中切片器 → 格式 → 多选开启；编辑交互：让州切片器不影响评分图（演示你懂交互控制）。
2. 视图 → 主题 → 自定义（主色用一个品牌色即可，别用默认彩虹）。
3. 每个图配清晰的中文标题；页面顶部放一行结论文字（如"GMV 2017-01 至黑五峰值月 2017-11 增长 9.05 倍，黑五单月峰值 115.3 万"——2017-01 首月 12.75 万至 2017-11 峰值 115.34 万，115.34/12.75≈9.05；统一写"9.05 倍"为到峰值的倍数，8.05 倍为净增长倍数；口径固定为 2017-01→2017-11 的 10 个月，20 个月为整个数据窗口；采用峰值月口径，末月受右删失影响偏低）。

## 7. 验收清单（对照 L2 标准）

- [ ] 点时间切片器，页1所有图联动刷新
- [ ] 点州切片器，KPI卡数字变化
- [ ] GMV环比%的数值与 `monthly_kpi.csv` 中的 gmv_mom_pct 一致（口径对账）
- [ ] 订单数总计 = 96,478（与宽表行数一致）
- [ ] 至少3个度量值是自己写的DAX，不是拖拽默认聚合
- [ ] 30分钟内能从空白文件复现

## 8. FineBI 备选（差异说明）

- 数据接入：直接连 `olist.db`（FineBI 支持 SQLite 数据连接）或导入 fact_orders.csv
- 度量值改用"计算指标"（粒度=聚合函数+过滤条件），环比用"同环比"快捷计算
- 切片器叫"过滤器"，联动默认全组件生效
- 建议：主做 Power BI，导出 PDF 后用 FineBI 复刻页面1各一张截图，文档可写"熟悉 Power BI 与 FineBI"。

---

## 数据边界（口径说明）

- **投放口径**：数据集不含广告字段，ROI/ROAS 不在本数据字段覆盖范围内；看板叙事采用"规模-履约-口碑"三角。
- **流量口径**：数据集不含 UV/流量字段；客单价与复购率为转化侧替代口径。
- **金额单位**：巴西雷亚尔（BRL）。
- **时间范围**：2016-09 ~ 2018-08；2016-11 缺失、2016-09/12、2016-10 数据稀疏。

---
---

# 第二部分：新增两页逐步操作（P0-A 交易失败 / P0-B 物流三段漏斗）

> 面向 Power BI 新手，每一步都写清"点哪里、拖什么、填什么"。页1/页2 已存在的问题同法解决。
> 新增页全部建立在**新表 `fact_orders_all`**（全量 99,441 单）上，**不动**页1/页2 用的 `fact_orders`（96,478 单 delivered）。

## 0. 先跑一条命令补数据源（必做，否则没有数据可画）

```bash
cd 06_可复现工程/1_sql
python 05_fail_logistics.py
```

产出 4 个文件到 `06_可复现工程/2_metrics/output/`：

| 文件 | 用途 |
|---|---|
| `fact_orders_all.csv` | **新表**：全量 99,441 单 + 状态 + 5 个时间戳 + 三段时长 + 3 个标记位 |
| `fail_summary.csv` | Python 基准：状态分布、失败率（对账用，不导入 BI） |
| `fail_by_category.csv` | Python 基准：失败率按品类（对账用，不导入 BI） |
| `logistics_stage_monthly.csv` | Python 基准：三段时长月度（对账用，不导入 BI） |

脚本会打印 9 项校验，**必须全部显示"一致"** 才继续（不一致说明上游数据被改过了）。

`fact_orders_all` 的关键列（后面要用）：

| 列 | 含义 |
|---|---|
| `order_status` | 8 种状态；`is_failed`=1 表示 canceled/unavailable；`is_in_transit`=1 表示滞留单 |
| `purchase_date` / `purchase_month` | 购买日期 / 购买月份（文本 YYYY-MM） |
| `approve_days` | 第1段：下单 → 支付审批确认 |
| `handover_days` | 第2段：审批 → 卖家交承运商 |
| `transit_days` | 第3段：交承运商 → 买家签收 |
| `stage_valid` | =1 表示三段时长（approve / handover / transit）齐全且均非负，任一为负或缺失即置 0。全量 99,441 单下 `stage_valid=1` 为 95,088（95.62%；未通过 4,353 = 任一为负 1,382 + 缺时间戳 2,980 − 重叠 9），已妥投 96,478 单下为 95,082（98.55%；未通过 1,396 = 任一为负 1,373（1,350 + 23）+ 缺时间戳 23，两类无重叠）；本表可用于两页，筛选后的分母随数据源而定 |
| `ship_on_time` | =1 表示卖家在承诺期限前发货（有 BLANK，注意坑） |

## A1. 把新表导进模型

1. 打开 `03_BI看板/数据分析结果.pbix`。
2. 上方功能区 **主页 → 获取数据 → 文本/CSV** → 选中 `fact_orders_all.csv` → 弹窗右下角点 **转换数据**（不要点"加载"）。
3. 进入 Power Query 编辑器，按下面核对列类型（点列标题左边的小图标即可改）：

| 列 | 类型 |
|---|---|
| order_purchase_timestamp / order_approved_at / order_delivered_carrier_date / order_delivered_customer_date / order_estimated_delivery_date / shipping_limit_date | 日期/时间 |
| purchase_date | 日期 |
| order_gmv / price_sum / freight_sum / approve_days / handover_days / transit_days | 小数 |
| is_failed / is_in_transit / is_delivered / is_observable / stage_valid / ship_on_time / item_cnt | 整数 |
| order_id / order_status / fail_type / purchase_month / category_en / customer_state / payment_type | 文本 |

4. 左上角 **主页 → 关闭并应用**。
5. 右侧"数据"窗格应出现新表 `fact_orders_all`；底部状态栏显示 99,441 行。

> **为什么必须新导一张表**：现有 `fact_orders` 只保留了 delivered，失败单和滞留单在第 1 步就被过滤掉了，直接在上面算失败率永远是 0。

### 关于空值：本表**全部保留，禁止填充**（常见误区，勿随意填充）

`fact_orders_all` 有 15 列存在空值，**没有一个是数据质量事故**，全部是业务事实（未审批 / 未发货 / 未妥投 / 无商品行 / 无支付记录）。逐列含义与处理：

| 列 | 空值数 | 空 = 什么 | 处理 |
|---|---|---|---|
| fail_type | 98,207 | 该单不是失败单（只有失败单才有值） | 保留（环形图改用 `order_status` 更省事） |
| transit_days / order_delivered_customer_date | 2,966 / 2,965 | 未签收 | 保留 |
| category_en | 2,212 | 该单没有商品行（unavailable 等）或类目未翻译 | 保留 |
| handover_days / order_delivered_carrier_date | 1,797 / 1,783 | 未交承运商 | 保留 |
| ship_on_time | 1,784 | 缺交承运商日期或缺承诺期限 → **按期状态标记为空** | 保留，**分母必须排空** |
| order_gmv / item_cnt / price_sum / freight_sum / shipping_limit_date | 775 | 该单没有任何商品行 | 保留 |
| order_approved_at / approve_days | 160 | 未审批（多为取消单） | 保留 |
| payment_type | 1 | 无支付记录 | 保留 |

**两条铁律**：

1. **不要用"替换值"把空值改成 0**——后果是实数级的：
   - `transit_days` 的 2,966 个空值填 0 → 平均干线运输时长从 **9.33 天掉到 9.05 天**（0 被算进了分母）；
   - `ship_on_time` 的 1,784 个空值填 0 → 按期发货率从 **90.93% 掉到 89.28%**；
   - `category_en` 填成"(未知)" → 品类维度凭空多出一个虚假大类。
2. **按期状态为空的单不能进分母**：这个在 **DAX 度量值**里用 `NOT ISBLANK` 显式排空（见 A3 的 `按期发货率%`），属**口径问题，不是数据清洗问题**。

**视觉层想让空单元格显示 0**：在视觉对象"格式 → 常规 → 空值显示"里设，**只改显示、不改数字**，和在第 1 步填 0 是两码事。

**唯一必须在 Power Query 里做的**：核对你那一步的**列类型**——尤其 `is_failed` / `is_in_transit` / `stage_valid` / `ship_on_time` 这类 0/1 标记位必须识别为"**整数**"；一旦被当成"文本"，DAX 里 `= 1` 永远为假，指标会全是 0 或空。核对完就可以**直接关闭并应用**。

## A2. 建模：三个计算列 + 明确不建关系

> **不建关系**：不要给新表建 `DimDate` 关系。`DimDate` 只到 2018-08-31，而新表购买日期到 2018-10，建了反而出现"未匹配行"。新页直接用自己表里的 `purchase_date`。

> **不需要建"购买日期"计算列**：`purchase_date`（日期）与 `purchase_month`（文本 `YYYY-MM`）**CSV 里已经有了**，直接拖去当切片器 / 坐标轴即可。
>
> ⚠️ **不要在 DAX 里写 `Date.From(...)`**——那是 **Power Query M 语法**。DAX 的函数名不能含点号，写 `Date.From` 会解析到 `.` 并报「**的语法不正确**」。若确实想从时间戳生成"仅日期"列，请在 **Power Query** 里做：选中 `order_purchase_timestamp` 列 → 转换 → 日期 → 仅日期。

> **如果已经建错了**：数据视图 → 选中 `购买日期` 列 → 右键 → 删除。

**计算列 1（订单状态中文标签，供图形显示）**：建模 → 新建列：

```dax
状态标签 = SWITCH(
    fact_orders_all[order_status],
    "delivered", "已妥投",
    "canceled", "已取消",
    "unavailable", "无货",
    "shipped", "在途-已发货",
    "invoiced", "在途-已开票",
    "processing", "在途-处理中",
    "created", "在途-已创建",
    "approved", "在途-已审批",
    "其他"
)
```

**计算列 2+3（金额分档，含排序辅助列——这是问题 18 的标准处理）**：

```dax
金额分档 = SWITCH(
    TRUE(),
    fact_orders_all[order_gmv] <= 50,   "1) ≤50",
    fact_orders_all[order_gmv] <= 100,  "2) 51-100",
    fact_orders_all[order_gmv] <= 200,  "3) 101-200",
    fact_orders_all[order_gmv] <= 500,  "4) 201-500",
    "5) >500"
)

金额分档排序 = SWITCH(
    TRUE(),
    fact_orders_all[order_gmv] <= 50,   1,
    fact_orders_all[order_gmv] <= 100,  2,
    fact_orders_all[order_gmv] <= 200,  3,
    fact_orders_all[order_gmv] <= 500,  4,
    5
)
```

建完后：**数据视图 → 点"金额分档"列 → 列工具 → 按列排序 → 选"金额分档排序"**（不做的结果：顺序会变成 1→3→5→2→4）。

## A3. 新增 DAX 度量值（建模 → 新建度量值，逐条粘贴）

> 名称都带"全量"后缀，避免和页1/页2 的旧度量值混。旧度量值作用于 `fact_orders`，不要用在新页。

```dax
订单数_全量 = DISTINCTCOUNT(fact_orders_all[order_id])

GMV_全量 = SUM(fact_orders_all[order_gmv])

失败订单数 = CALCULATE([订单数_全量], fact_orders_all[is_failed] = 1)

失败率% = DIVIDE([失败订单数], [订单数_全量])

取消率% = DIVIDE(CALCULATE([订单数_全量], fact_orders_all[order_status] = "canceled"), [订单数_全量])

无货率% = DIVIDE(CALCULATE([订单数_全量], fact_orders_all[order_status] = "unavailable"), [订单数_全量])

失败GMV = CALCULATE([GMV_全量], fact_orders_all[is_failed] = 1)

滞留单数 = CALCULATE([订单数_全量], fact_orders_all[is_in_transit] = 1)

滞留单占比% = DIVIDE([滞留单数], [订单数_全量])

平均支付确认时长 = AVERAGE(fact_orders_all[approve_days])

平均卖家备货时长 = AVERAGE(fact_orders_all[handover_days])

平均干线运输时长 = AVERAGE(fact_orders_all[transit_days])

平均全链路时长 = [平均支付确认时长] + [平均卖家备货时长] + [平均干线运输时长]

按期发货率% = DIVIDE(
    CALCULATE([订单数_全量], fact_orders_all[ship_on_time] = 1),
    CALCULATE([订单数_全量], NOT ISBLANK(fact_orders_all[ship_on_time]))
)
```

**每条写完立刻自检**（选中度量值 → 顶部"度量工具"能看到公式）：

| 度量值 | 无筛选时应显示 | 对账来源 |
|---|---|---|
| 订单数_全量 | 99,441 | orders 行数 |
| 失败订单数 | 1,234 | canceled 625 + unavailable 609 |
| 失败率% | 1.24% | `fail_summary.csv` |
| 滞留单数 / 占比% | 1,729 / 1.74% | `fail_summary.csv` |
| 失败GMV | **108,026 BRL**——注意只有 467/1234 失败单挂有商品行，所以这是"**可归因失败额**"，不是全量失败损失 |
| 平均支付确认时长 | 0.43 天（全量均值） |
| 平均卖家备货时长 | 2.81 天（全量均值） |
| 平均干线运输时长 | 9.33 天（全量均值） |
| 按期发货率% | 90.93% |

> **`按期发货率%` 是问题 15 的正确写法**：`ship_on_time` 有空值，分母必须 `NOT ISBLANK`。若仅写 `CALCULATE([订单数_全量], fact_orders_all[ship_on_time] = 1)` 做分子、`[订单数_全量]` 做分母，空值行会被算进分母，比率偏低。

## A4. 页面3「交易失败」——逐个视觉对象点

新建第 3 个页面，重命名"交易失败"。**每加一个视觉对象都是三步：① 点"可视化"窗格里的图标 ② 把字段拖进对应的"字段槽" ③ 到"格式"窗格调样式。**

| 序号 | 视觉对象 | 点哪个图标 | 拖什么字段 |
|---|---|---|---|
| 1 | 卡片图 ×4（顶部一排） | 卡片图 | 依次放：订单数_全量、失败率%、滞留单占比%、失败GMV |
| 2 | 100% 堆积条形图 | 100% 堆积条形图 | Y轴=状态标签；X轴=订单数_全量 |
| 3 | 矩阵 | 矩阵 | 行=category_en；值=订单数_全量、失败率%、**取消率%**（**不要放无货率%**，609 单无货里只有 6 单有商品行，按品类算出来全是 0.0x%，见 A8） |
| 4 | 条形图 | 簇状条形图 | Y轴=customer_state；X轴=失败率% |
| 5 | 环形图 | 环形图 | 图例=order_status（或 fail_type）；值=订单数_全量 |
| 6 | 矩阵 | 矩阵 | 行=金额分档；列=payment_type；值=失败率% |
| 7 | 切片器 ×3（右侧栏） | 切片器 | ① purchase_date（样式选"介于"）② customer_state ③ category_en |

**关键格式设置（易遗漏项）**：

- **条件格式的两个入口（新版都在，任选）**：
  - **入口一（推荐，版本无关）**：可视化窗格「值」框 → 鼠标移到 `失败率%` 字段胶囊上 → 点出现的 **˅** → **条件格式 → 背景色** → 对话框里 **格式样式改成"规则"** → **基于以下项 = 数字** → 「如果值 ≥」填 `0.01` → 选红色。
  - **入口二**：**格式**（画笔）→ **单元格元素** → 「将格式应用于」= `失败率%` → 「格式设置方式」= 背景色 → 打开开关 → 格式样式改"规则"。
  - ⚠️ **看不到输入框的原因**：格式样式默认是「渐变」而非「规则」。新版格式窗格顶部有搜索框，可直接搜 `背景色`。
- 控件 3（品类矩阵）：点矩阵右上角 **⋮ → 排序轴 → 按失败率% 降序**；再 **格式 → 单元格元素 → 失败率% → 背景色 → 开启 → 格式样式改"规则" → 规则值填 `0.01`（=1%；底层值是小数的 0.01，填 `1` 或 `"1%"` 都不会触发——同问题 19 规则：90% 对应 0.9）**。
- 控件 6（金额×支付矩阵）：先确认"金额分档"顺序正常（A2 的按列排序做了才对）。~~空值显示设置~~：**2026-10-12 实测更正**——现行版本「常规 → 数据格式」里**没有**"空值"项（只有 将设置应用于/格式/百分比格式/千位分隔符/小数位数）；且行/列两维度同表时矩阵只渲染实际存在的组合（auto-exist），空格基本不出现。**此步跳过。**
- 全部控件：**格式 → 常规 → 标题 → 打开，写中文标题**。

**页面级筛选器（必做）**：右侧"筛选器"窗格 → 把 `is_observable` 拖到"此页上的筛选器" → 选"1"。
> 作用：把距 ETL 截止不足 29 天的订单剔出（本数据集只影响 8 单，这是需要说明的口径纪律）。

**结论文本框**：插入 → 文本框，写：
> 全期失败率 1.24%（取消 0.63% + 无货 0.61%）；另有 1.74% 订单长期滞留未终态（中位滞留 322 天），单列口径不计入失败率。

## A5. 页面4「物流三段漏斗」——逐个视觉对象点

新建第 4 个页面，重命名"物流三段"。

| 序号 | 视觉对象 | 点哪个图标 | 拖什么字段 |
|---|---|---|---|
| 1 | 卡片图 ×4 | 卡片图 | 平均支付确认时长、平均卖家备货时长、平均干线运输时长、平均全链路时长 |
| 2 | 堆积柱形图（核心） | 堆积柱形图 | X轴=purchase_month；Y轴=三段时长三个度量值 |
| 3 | 折线图 | 折线图 | X轴=purchase_month；Y轴=按期发货率% |
| 4 | 矩阵（事件月分解） | 矩阵 | 行=purchase_month；值=三段时长 + 平均全链路时长 |
| 5 | 切片器 | 切片器 | purchase_month（列表切片器，多选） |

**必做设置**：

- **页面级筛选器**：把 `stage_valid` 拖到"此页上的筛选器" → 选"1"。
  > 全量 1,382 条、已妥投 1,373 条时间戳倒挂（备货 1,359 / 1,350 + 干线 23）会污染均值，统一过滤；本页数据源为 `fact_orders_all`，因此筛选后为 95,088 / 99,441。

**自检读数（页面筛选器 stage_valid=1 生效时）**：

| 卡片 | 应显示 |
|---|---|
| 平均支付确认 / 卖家备货 / 干线运输 | **0.40 / 2.85 / 9.36 天** |
| 平均全链路时长 | **12.62 天** |
| 按期发货率% | **90.85%**（分母 95,088） |

> ⚠️ 与 A3 自检表的 0.43/2.81/9.33 不同——那是**无筛选全量**口径；本页 stage_valid=1 会剔除负值时长行（95,088 单）。两组都对，报数先说口径。
> 矩阵/趋势图里 **2016-09、2016-10、2016-12、2018-09 是稀疏月**（4 / 324 / 1 / 12 单；2018-09 运输段空白 = 右删失），属正常——用控件 5 切片器勾掉即可。
- 控件 2：**格式 → Y轴 → 打开"显示为总计"之类不要开**；重点是 **格式 → 数据标签 → 打开**；X 轴按 `purchase_month` 文本会自动按 YYYY-MM 升序，若不升序：点 ⋮ → 排序轴 → 按"购买月份"升序。
- 控件 5：默认单选，**格式 → 选择 → 多选 → 打开**。

**结论文本框**：写：
> 2018-03 事件月的恶化集中在**干线运输**段（12.97 天 vs 2017-10 的 8.41 天），而支付确认（0.36 天）与卖家备货（2.98 天）几乎没动——慢在承运环节，不在卖家侧。

## A6. 对账验收（做完必跑，这是数据分析岗和"画图员"的差别）

打开 `06_可复现工程/2_metrics/output/` 下的基准 CSV 逐项比对：

- [ ] `订单数_全量` = 99,441（全量）/ **99,433**（页面筛选器开启时）
- [ ] `失败订单数` = 1,234（全量，取消 625 / 无货 609）/ **1,226**（页面筛选器开启时）
- [ ] `失败率%` = **1.23%**（页面筛选器 is_observable=1 开启时：1,226/99,433）；临时关掉页面筛选器应显示 1.24%（1,234/99,441，与 `fail_summary.csv`「全量失败率%」一致）。两组都对，报数先说口径
- [ ] `滞留单数`/占比 = 1,729 / 1.74%
- [ ] `失败GMV` = 108,026 BRL（并口头说明"仅 467 单可归因"）
- [ ] `按期发货率%` = **90.85%**（页4 stage_valid=1 生效时，分母 95,088）；全量口径（无页面筛选）为 90.93%
- [ ] 三段时长抽查 2018-03 = **0.355 / 2.979 / 12.970**（stage_valid=1 口径）。`logistics_stage_monthly.csv` 为「观察窗口内全量订单、未做 `stage_valid` 过滤」口径（99,433 单；2018-03 为 7,211 单，含 shipped / canceled / invoiced / processing 等 208 单在途与失败单），与页 4 的「delivered + `stage_valid=1`」口径必然有差，逐月允许 **±0.01 内差异**（基准 0.356 / 2.976 / 12.968 vs BI 0.355 / 2.979 / 12.970，差异来自该月被排除的 210 单 = 208 单非妥投 + 2 单未通过校验，属口径差不是错）；叙事数字（12.97 vs 8.41）两口径一致
- [ ] 品类失败率排序与 `fail_by_category.csv` 一致
- [ ] 点 3 个切片器，页3、页4 所有控件联动刷新

## A7. 新手坑索引（本项目全部踩过，直接照抄结论）

| 问题编号 | 核心结论 |
|---|---|
| 问题 15 | DAX 里 `BLANK <= 2` 返回 **TRUE**；条件比较的分母分子都要 `NOT ISBLANK` |
| 问题 16 | 数据源"源"步骤若写死列清单，CSV 新增字段会静默丢失；加字段后回来检查源步骤 |
| 问题 17 | **按行打标签用新建列，聚合算指标用新建度量值**；分箱做成度量值会报"无法确定单个值" |
| 问题 18 | 文本分箱列必须配"排序辅助列 + 按列排序"，否则顺序乱 |
| 问题 19 | 条件格式规则值匹配**底层小数**（90% 填 `0.9`、1% 填 `0.01`，不是 90 / 1） |
| 问题 20 | 环比是月份级指标，不能放无时间上下文的 KPI 卡 |
| 新增 | Python 的 `NaN` → Power BI 的 **BLANK**，参与比较会变 TRUE/FALSE 而非忽略；`AVERAGE` 会自动忽略 |
| 新增（2026-10-12） | **切片器是页面级筛选**：日期起点没拉满会静默切掉头部数据——实测起点停在 2016-12-29 时 341 单冷启动单被切掉（失败率 1.23%→1.19%，矩阵总计 99,433→99,092，失败GMV 精确差 5,529.38）。**数字对不上基准，先查切片器和页面筛选器再查度量值** |

## A8. 一条必须先接受的更正（数据事实，推翻了原假设）

写作前请先看这三个数，否则结论会写错：

1. **滞留单不是右删失**：1,729 单"在途"的**订单年龄中位数 322 天、最小 44 天、没有任何一单在 29 天内**。它们横跨 2017-05 ~ 2018-10 各月，是长期未终态的滞留单——**受 ETL 截止影响的只有末尾 8 单**。所以 P0-A 的正确口径不是"裁窗口"，而是"把 1,729 滞留单从失败里单列"。
2. **无货品类归因口径**：609 单 `unavailable` 中仅 **6 单（1.0%）** 挂有商品行，其余无 order_items、不归到品类；品类归因只覆盖 `canceled`（445/625 = 71.2%）。产出为"取消率按品类"，无货单不作品类归因。
3. **三段时长有 1,382 条负值**（交承运商早于审批 1,359 条 + 签收早于交承运商 23 条，属 Olist 系统时间戳倒挂；已妥投口径为 1,373 条 = 1,350 + 23），已用 `stage_valid` 标记，趋势图必须过滤。
