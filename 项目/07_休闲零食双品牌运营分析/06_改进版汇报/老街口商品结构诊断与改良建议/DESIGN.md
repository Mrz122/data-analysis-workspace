# DESIGN.md · 老街口商品结构诊断与改良建议

> 场景：商务咨询（consulting）。受众＝品牌方运营负责人；用途＝对原参赛汇报材料的**改进版**；
> 6 章 14 张内容页 + 6 张章节扉页 + 封面 / 目录 / 封底，共 23 页。

---

## 一 全局视觉约定

### ① 画布与安全区

- 画布 1280×720
- padding 上下 60 / 左右 60（硬下限）
- 内容区 1160×600（y 60–660）
- 页尾：顶边固定 **y = 670**，左 Source/Footnote 14px 灰，右页码 14px 灰；封面 / 目录 / 章节 / 封底不加页尾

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
| P21/P22 | Table | L3（对照表允许仅表格） |

---

## 二 逐页字段

### P01 封面
- type: cover / role: hero / rhythm: peak
- layout: 左 40% Navy 实心块 + 右白底信息
- title: 老街口商品结构诊断与改良建议
- visual: 无位图，Navy 色块 + 1px 细线信息层
- density: 字数约 60 / 图 0 / 留白约 45%
- anti_pattern: 禁止封面出现任何数据指标与口径注释；禁止满版照片
- description: 主标题「老街口商品结构诊断与改良建议」，副标「基于双品牌截面数据与 4,000 条评价的对标分析」，信息层「数据快照 2022-07-16 / 良品铺子 2022-05-30」「分析口径：358 个在架商品 × 19 个二级类目」。不出现任何金额、倍数。

### P02 目录
- type: catalog / role: supporting / rhythm: transition
- layout: 2×3 六格，左编号 + 章名 + 一句摘要
- density: 字数约 140 / 图 0 / 留白约 30%
- anti_pattern: 禁止统计装饰块、禁止「阅读顺序」复述条、禁止主线预告
- description: 六章：01 结论 / 02 结构 / 03 效率 / 04 口碑 / 05 建议 / 06 复核，每章带页码。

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
- description: Context＝9 成销售额压在坚果炒货一个二级类目；Complication＝这个类目本身单位价最低（4.98 元/100g），集中没换来效率，单 SKU 产出全线落后 4.4~42.9 倍；Resolution＝不提「做差异化」，先做三件事：口径换到元/100g、品控指标换成追评缺陷率、清掉低销高库的 96 个 SKU。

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
- title: 供应链能力决定了两种打法，互换就是拿命赌
- layout: 左表格 6 行 + 右集中度横条（SVG）
- density: 字数约 190 / 图 1 / 留白约 22%
- anti_pattern: 禁止把 12 家和 178 家做成两个等大数字并列
- description: 12 厂 / 1 城 / 2 省 vs 178 厂 / 57 城 / 23 省；工厂 CR3 95.0% vs 21.8%；最大单厂 55.0% vs 10.3%；老街口金华两厂覆盖 91.9% GMV。

### P10 章节扉页 03「效率」

### P11 单 SKU 产出
- type: content / role: supporting / rhythm: valley
- title: 集中度是老街口的 5.8 倍，单 SKU 产出却全线落后
- layout: 左 KPI（16.7 倍 / 9.8 倍）+ 右同类目倍数条
- density: 字数约 180 / 图 1 / 留白约 20%
- anti_pattern: 禁止只说「良品效率高 16 倍」而不加口径限定
- description: 中位 2,938 vs 49,042（16.7 倍）；均值÷中位 9.8 vs 3.4；重叠类目单产倍数 4.44~42.88；并明确这是单 SKU 口径。

### P12 库存四象限
- type: content / role: supporting / rhythm: valley
- title: 39% 的库存金额压在只贡献 1.1% GMV 的 96 个商品上
- layout: 左 2×2 矩阵（SVG）+ 右处置建议
- density: 字数约 170 / 图 1 / 留白约 22%
- anti_pattern: 禁止引用库存绝对值（口径异常）
- description: Q3 低销高库 96 个 SKU（23.5%），GMV 1.1%，库存金额 39.0%；良品同格 18.9%/5.5%/31.1%。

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
- title: 三条建议，每条都能用现有数据在 90 天内证伪
- layout: 3 列编号条目（01/02/03），每列标题 + 现状 + 动作 + 判定阈值
- density: 字数约 280 / 图 0 / 留白约 20%
- anti_pattern: 禁止写「提升品牌力」这类无法证伪的建议
- description: ①口径换到元/100g（现状 4.98，判定：新品定价不得低于同规格中位）；②品控指标换成追评缺陷率（基线 6.55%，判定：8 周内下降）；③清 Q3 库存（96 个 SKU，39.0% 库存金额）。

### P19 90 天路线
- type: content / role: supporting / rhythm: valley
- title: 90 天，三个动作，各自有明确的中止条件
- layout: 横向 4 段时间轴
- density: 字数约 200 / 图 1 / 留白约 25%
- anti_pattern: 禁止写成无负责人的口号式计划
- description: 第 1–2 周建口径与基线；第 3–6 周 Q3 清单分批清理；第 7–12 周追评监控上线并设阈值；每步带中止条件。

### P20 章节扉页 06「复核」

### P21 原版 6 处修订
- type: content / role: supporting / rhythm: valley
- title: 对原材料的复核：6 处可复算的问题，5 处是「口径错一层」
- layout: 6 行表格（位置 / 问题 / 严重度 / 影响）
- density: 字数约 240 / 图 1 表 / 留白约 18%
- anti_pattern: 禁止把「不可核验项」和「错误」混在一张表里
- description: 金额 ×2.00、表头同口径不同、权重合计 1.1、情感判反、F 用评价次数、重合方向反。

### P22 金额 2 倍证据
- type: content / role: supporting / rhythm: valley
- title: 14 个三级类目的金额，全部是实测的 2.00 倍
- layout: 左表格（5 行示例 + 中位）+ 右三条交叉证据
- density: 字数约 200 / 图 1 表 / 留白约 20%
- anti_pattern: 禁止只给结论不给复算路径
- description: 瓜子 7,438,133 vs 3,719,066；中位 2.00；三条证据（二级合计 2.01 倍、占比列分母正确、销量仅 1.01 倍）。

### P23 封底
- type: ending / role: hero / rhythm: peak
- description: 一行结论 + 数据来源说明，不加致谢套话式长段。
