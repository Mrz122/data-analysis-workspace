# DESIGN.md · 老街口商品结构诊断与改良建议

> 场景：商务咨询（consulting）。受众＝品牌方运营负责人；用途＝对原参赛汇报材料的**改进版**；
> 5 章 11 张内容页 + 5 张章节扉页 + 封面 / 目录，共 18 页。

---

## 一 全局视觉约定

### ① 画布与安全区

- 画布 1280×720
- padding 上下 60 / 左右 60（硬下限）
- 内容区 1160×600（y 60–660）
- 页尾：顶边固定 **y = 670**，左 Source/Footnote 14px 灰，右页码 14px 灰；封面 / 目录 / 章节扉页不加页尾

### ② 配色

| 槽位 | Hex | 用途 |
|---|---|---|
| Navy 主色 | `#061F32` | 章节底、主标题、框架线、主色块 |
| 皇家蓝 | `#001965` | 图表第二系列、层级色 |
| Cyan | `#08A6F6` | 仅用于「本次改进 / 建议」标记，单页 ≤5% |
| 浅蓝 | `#99BDED` | 图表第三档 |
| 暗红 | `#5A0E13` | 仅用于错误 / 风险数据 |
| 橙 | `#F47B39` | 仅用于「待处理」象限 |
| 中性灰 | `#E7E6E6` / `#808080` / `#44546A` | 表底、脚注、分隔线 |
| 白 | `#FFFFFF` | 内页主底 |

配色比：Navy 系 20–35%，白 ≥50%，中性灰 ≤15%，强调色合计 ≤8%。禁金色、正红、紫粉、彩虹、阴影、3D。

### ③ 字体

`Arial, "Microsoft YaHei", "PingFang SC", sans-serif`

| 层级 | px | 字重 |
|---|---|---|
| 章节编号巨字 | 200 | Bold |
| 封面主标 | 72 | Bold |
| KPI 大数 | 76 | Bold |
| Action Title | 34–36 | Bold |
| 卡片小标 | 24 | Bold |
| 正文 | 19 | Regular |
| 数据标签 | 16 | Regular |
| 脚注 / 页码 | 14 | Regular |

单页「字体+字号+字重」组合 ≤4 种。

### ④ 视觉母题

**Action Title + 其下 1px 黑线**（线宽贯穿内容区 1160px，紧随标题底线 10px）。全篇每张内容页复用，不做其他装饰线。

### ⑤ 配图清单

**全篇不使用位图**，L1 视觉统一为「数据可视化类」（图表 + Table + SVG 结构图），符合 consulting 的 L1 二选一规则。

| 页 | 视觉 | 等级 |
|---|---|---|
| P7 | Chart 集群柱图（两店在同 5 个类目的份额） | L1 |
| P8 | Chart 横向条（件均价 vs 单位价）+ 规格结构条 | L1 |
| P9 | Table + SVG 供应链集中度条 | L1 |
| P11 | Chart 箱线示意（分位产出）+ KPI 卡 | L1 |
| P12 | 2×2 矩阵（SVG 轴 + 圆点） | L1 |
| P13 | Chart 横向条（贡献效率） | L1 |
| P16 | Chart 集群柱（首评 vs 追评） | L1 |

---

## 二 逐页字段

### P01 封面
- type: cover / role: hero / rhythm: peak
- layout: 白底 + 左侧 12px Navy 边条；左对齐标题与信息层
- title: 老街口商品结构诊断与改良建议
- visual: 无位图，Navy 色块 + 1px 细线信息层
- density: 字数约 60 / 图 0 / 留白约 45%
- anti_pattern: 禁止封面出现任何数据指标与口径注释；禁止满版照片
- description: 主标题「老街口商品结构诊断与改良建议」，副标「基于双品牌线上旗舰店截面数据与 4,000 条评价的对标分析」，信息层「数据快照 2022-07-16 / 良品铺子 2022-05-30」「分析口径：978 个在架商品 × 19 个二级类目」。不出现任何金额、倍数。

### P02 目录
- type: catalog / role: supporting / rhythm: transition
- layout: 3 列两行五格，左编号 + 章名 + 一句摘要
- density: 字数约 140 / 图 0 / 留白约 30%
- anti_pattern: 禁止统计装饰块、禁止「阅读顺序」复述条、禁止主线预告
- description: 五章：01 结论 / 02 结构 / 03 效率 / 04 口碑 / 05 建议；目录页码为 P04–05、P07–09、P11–13、P15–16、P18。

### P03 章节扉页 01
- type: section / role: transition / rhythm: transition
- layout: 满铺 `#062032`，左侧 200px 低透明白色「01」，右侧章名 44px
- description: 编号 01 + 「结论」+ 英文副标「The diagnosis in one page」

### P04 结论（执行摘要）
- type: content / role: hero / rhythm: peak
- layout: 三栏 Context / Complication / Resolution，栏间 1px 线
- title: 老街口的问题不是「品类太像」，而是「只有一条腿」
- density: 字数约 260 / 图 0 / 留白约 22%
- anti_pattern: 禁止三栏等宽做成卡片网格；禁止 icon 矩阵
- description: Context＝9 成销售额压在坚果炒货一个二级类目；Complication＝这个类目本身单位价最低（4.98 元/100g），集中没换来效率，单 SKU 产出全线落后 4.4~42.9 倍；Resolution＝不提「扩品类」，先做三件可在 90 天内验证的事：临期商品分层处理、详情页批次信息 48 小时内更新、上架 3~5 个价值型组合装测试客单提升。

### P05 双店画像
- type: content / role: supporting / rhythm: valley
- layout: 8 行 × 3 列表格 + 右侧一句读法
- title: 两家店卖的不是同一类东西，任何指标都不该直接排名
- density: 字数约 200 / 图 1 表 / 留白约 25%
- anti_pattern: 禁止把两店做成并列 KPI 卡（会被读成同一量纲）
- description: 表格 8 行：在架商品 408/570、二级类目 6/19、GMV 1,173 万/9,438 万、中位 SKU 月产出 2,938/49,042、单位价 4.98/14.00、件均价 29.92/36.38、工厂 12/178、保质期 240/180。

### P06 章节扉页 02「结构」

### P07 类目结构
- type: content / role: supporting / rhythm: valley
- title: 同一个类目，老街口压了 89.6%，良品只放 17.7%
- layout: 左 Chart 集群柱（5 个共有类目）+ 右 3 条判断
- density: 字数约 180 / 图 1 / 留白约 20%
- anti_pattern: 禁止用饼图（19 个类目饼图不可读）
- description: 5 个共有二级类目的两店份额对比；指出「重合只发生在类目名称层面」，结构上老街口其余 5 类合计只有 10.4%。

### P08 价格与规格
- type: content / role: hero / rhythm: peak
- title: 便宜是因为一件装得多，不是因为成本低
- layout: 左侧两个 KPI 大数（件均价 1.22 倍 / 单位价 2.81 倍）+ 右侧规格结构条
- density: 字数约 170 / 图 1 / 留白约 20%
- anti_pattern: 禁止把两个倍数并排等大（会掩盖 1.22 vs 2.81 的量级差）
- description: 件均价 29.92 vs 36.38（1.22 倍），单位价 4.98 vs 14.00（2.81 倍）；49.8% GMV 来自 700g+ vs 62.9% 来自 ≤300g。

### P09 供应链
- type: content / role: supporting / rhythm: valley
- title: 供应链集中度差 4.4 倍，两种打法不能互换
- layout: 左表格 6 行 + 右集中度横条（SVG）
- density: 字数约 190 / 图 1 / 留白约 22%
- anti_pattern: 禁止把 12 家和 178 家做成两个等大数字并列
- description: 12 厂 vs 178 厂；工厂 CR3 95.0% vs 21.8%；最大单厂 55.0% vs 10.3%；金华两厂覆盖老街口 91.9% GMV；保质期中位 240 vs 180 天。`省份 / 城市` 字段与 `厂址` 不一致，本页不做地理分布结论。

### P10 章节扉页 03「效率」

### P11 单 SKU 产出
- type: content / role: supporting / rhythm: valley
- title: 集中度是老街口的 5.8 倍，单 SKU 产出却全线落后
- layout: 左 KPI（16.7 倍 / 9.8 倍）+ 右同类目倍数条
- density: 字数约 180 / 图 1 / 留白约 20%
- anti_pattern: 禁止只说「良品效率高 16 倍」而不加口径限定
- description: 中位 2,938 vs 49,042（16.7 倍）；均值÷中位 9.8 vs 3.4；重叠类目单产倍数 4.44~42.88；并明确这是单 SKU 口径，对外优先引用价格带 / 货宽分层标准化结果（18.51 / 17.69 倍）。

### P12 库存四象限
- type: content / role: supporting / rhythm: valley
- title: 96 个低销高库商品只贡献 1.1% 销售额，先列为库存排查线索
- layout: 左 2×2 矩阵（SVG）+ 右线索说明与边界
- density: 字数约 170 / 图 1 / 留白约 22%
- anti_pattern: 禁止引用库存绝对值，禁止直接据此给出清货动作
- description: Q3 低销高库 96 个 SKU（23.5%）、GMV 1.1%、库存金额 39.0%；良品同格 18.9%/5.5%/31.1%。库存字段绝对值与金额口径异常，39.0% 仅作店内相对排序线索，需先交 WMS 核实真实批次与库存。

### P13 生命周期
- type: content / role: supporting / rhythm: valley
- title: 撑住老街口的是 4–6 年的老爆款，1–2 年档几乎不产出
- layout: 左 Chart 横向条（贡献效率）+ 右一句风险
- density: 字数约 175 / 图 1 / 留白约 20%
- anti_pattern: 禁止把贡献效率写成「周转率」
- description: 4-6 年 11.8% SKU 贡献 39.1% GMV（效率 3.32），1-2 年 0.35，新品 0.91；良品 2-4 年 1.39。

### P14 章节扉页 04「口碑」

### P15 好评率失效
- type: content / role: supporting / rhythm: valley
- title: 4,000 条评价 100% 好评——这个指标没有分辨力
- layout: 左 3 个统计块 + 右口径警告
- density: 字数约 160 / 图 0 / 留白约 28%
- anti_pattern: 禁止把 100% 好评写成「口碑好」
- description: 4,000 条去重、中评 0 / 差评 0、商家回复率 0.07%、每店仅 1 个商品有评价（样本非随机）。

### P16 追评信号
- type: content / role: hero / rhythm: peak
- title: 同一批商品：只看首评说好吃，只看追评说有问题
- layout: 左 Chart 集群柱（首评 vs 追评）+ 右两条推论
- density: 字数约 190 / 图 1 / 留白约 18%
- anti_pattern: 禁止把 3.9 倍与 0.66 倍画成同向
- description: 品质缺陷 3.9%→15.3%（3.9 倍），口味好吃 50.5%→33.1%（0.66 倍）；追评间隔中位 19 天，65% 发生在 7 天后。

### P17 章节扉页 05「建议」

### P18 三条建议
- type: content / role: supporting / rhythm: valley
- title: 三条经营动作，每一条都能在 90 天内验证
- layout: 3 列编号条目（01/02/03），每列标题 + 现状 + 动作 + 判定阈值
- density: 字数约 280 / 图 0 / 留白约 20%
- anti_pattern: 禁止写「提升品牌力」这类无法证伪的建议
- description: ①临期商品分层处理（27.0% 商品已耗半数保质期，库存占比 − GMV 占比 +18.0pp；先由仓库核实批次，>70% 停补清仓、50%~70% 停补调拨、30%~50% 降低补货频率）；②详情页批次信息治理（页面货龄中位 60 天 vs 8 天；48 小时内更新，>30 天纳入日报，下月降至 30 天以内）；③价值型组合装测试（价值型组合占捆绑装数量 38.4%、GMV 5.9% vs 良品 83.9%、35.6%；有成交 SKU 口径：老街口 393 / 良品 569；上架 3~5 个，30 天内验证件单价高于单品且件每人 ≥1.5）。

