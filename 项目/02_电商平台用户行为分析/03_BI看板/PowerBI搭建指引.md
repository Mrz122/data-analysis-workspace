# Power BI 转化诊断看板搭建指引（一页，新手向）

> 目标：一页看板讲清「漏斗瓶颈在哪 + 谁流失」。数据集已备好，从明细开始算，不喂聚合结果。

## 一、数据准备（已完成）

| 文件 | 用途 |
|---|---|
| dataset\fact_sessions_clean.csv | 99,998 行全量明细（仅剔 age>100，13 列），看板唯一数据源 |
| dataset\benchmark_funnel.csv | 漏斗对账基准 |
| dataset\benchmark_by_source.csv | 分渠道对账基准 |

## 二、获取数据

1. Power BI Desktop → 主页 → Excel 工作簿（或文本/CSV）
2. 选择 `fact_sessions_clean.csv` → 转换数据（Power Query）
3. 检查：13 列类型应为整数（new_user、age、total_pages_visited、home_page、listing_page、product_page、payment_page、confirmation_page）或文本（sex、market、device、operative_system、source）；确认无缺失后 → 关闭并应用
4. 单表模型，**无需建关系**。把 source / device / new_user 建议设为切片器字段

字段口径备忘：new_user 1=新用户；market 1-4 为市场编号；转化列=confirmation_page（0/1）。

## 三、DAX 度量值清单（逐条新建）

```dax
总会话数 = COUNTROWS(fact_sessions_clean)

整体转化率 = AVERAGE(fact_sessions_clean[confirmation_page])

列表页到达率 = AVERAGE(fact_sessions_clean[listing_page])

商品页到达率 = AVERAGE(fact_sessions_clean[product_page])

支付页到达率 = AVERAGE(fact_sessions_clean[payment_page])

列表页流失率 = 1 - [列表页到达率]

商品页流失率 = 1 - DIVIDE([支付页到达率], [商品页到达率])

支付页流失率 = 1 - DIVIDE([整体转化率], [支付页到达率])

新用户转化率 = CALCULATE([整体转化率], fact_sessions_clean[new_user] = 1)

老用户转化率 = CALCULATE([整体转化率], fact_sessions_clean[new_user] = 0)

Direct转化率 = CALCULATE([整体转化率], fact_sessions_clean[source] = "Direct")

Ads转化率 = CALCULATE([整体转化率], fact_sessions_clean[source] = "Ads")

平均浏览页数 = AVERAGE(fact_sessions_clean[total_pages_visited])

高浏览未转化数 = CALCULATE(COUNTROWS(fact_sessions_clean),
    fact_sessions_clean[total_pages_visited] >= 15,
    fact_sessions_clean[confirmation_page] = 0)
```

## 四、页面布局（自上而下）

1. **KPI 卡片行**：总会话数 99,998 ｜ 整体转化率 2.40% ｜ 支付页到达率 6.86% ｜ 高浏览未转化数 4,362
2. **漏斗图视觉对象**（可视化面板"漏斗"）：类别=逐级用度量值或直接拖 listing_page/product_page/payment_page/confirmation_page 求和 → 验证 73.89% → 49.62% → 6.86% → 2.40%
3. **分渠道转化率条形图**：轴=source，值=整体转化率 → 应见 Direct 3.03% / Seo 1.55% / Ads 1.65%
4. **新老客对比簇状柱形图**：轴=new_user，值=整体转化率 → 2.83% vs 1.47%
5. **年龄分组柱状图**：新建计算列 `年龄组 = IF([age]<=20,"17-20", IF([age]<=25,"21-25", IF([age]<=30,"26-30", IF([age]<=35,"31-35","36+"))))`，轴=年龄组 → 4.06% 递减到 36+ 的 0.92%
6. **设备×系统矩阵**：行=device，列=operative_system，值=整体转化率，开启条件格式（数据条）

切片器：source（Direct/Seo/Ads）、device、new_user。

## 五、对账验收（搭建完必做）

| 指标 | 看板应显示 | 基准文件 |
|---|---|---|
| 总会话数 | 99,998 | benchmark_funnel.csv |
| 整体转化率 | 2.40% | benchmark_funnel.csv |
| Direct 转化率 | 3.03%（sessions 56,686） | benchmark_by_source.csv |
| 老用户转化率 | 2.83% | SQL Q3 |

**踩坑提示**：数字与基准不符时，先检查每个切片器是否处于静默选中状态（点画布空白处清除筛选），再查度量值条件——项目1已验证此排错顺序有效。

## 六、边界声明（评审口径）

看板仅呈现**可复现的会话内行为**：无时间趋势页、无留存页（数据无时间戳无ID）、无GMV/ARPU（无金额字段）。被问到时直接讲边界，比硬凑页面加分。
