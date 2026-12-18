# 数据集完整度审计：shopping_behavior_updated (1).csv

- 文件大小：0.40 MB
- sheet / 文件数：1

## main

- 行数：**3,900**
- 列数：**18**

### 关键字段缺失率（>20% 需要单独声明）

| 列名 | 类型 | 缺失率 | 缺失行数 | 唯一值 |
|---|---|---|---|---|
| Customer ID | int64 | 0.00% | 0 | 3,900 |
| Age | int64 | 0.00% | 0 | 53 |
| Gender | object | 0.00% | 0 | 2 |
| Item Purchased | object | 0.00% | 0 | 25 |
| Category | object | 0.00% | 0 | 4 |
| Purchase Amount (USD) | int64 | 0.00% | 0 | 81 |
| Location | object | 0.00% | 0 | 50 |
| Size | object | 0.00% | 0 | 4 |
| Color | object | 0.00% | 0 | 25 |
| Season | object | 0.00% | 0 | 4 |
| Review Rating | float64 | 0.00% | 0 | 26 |
| Subscription Status | object | 0.00% | 0 | 2 |
| Shipping Type | object | 0.00% | 0 | 6 |
| Discount Applied | object | 0.00% | 0 | 2 |
| Promo Code Used | object | 0.00% | 0 | 2 |
| Previous Purchases | int64 | 0.00% | 0 | 50 |
| Payment Method | object | 0.00% | 0 | 6 |
| Frequency of Purchases | object | 0.00% | 0 | 7 |

**结论**：无字段缺失率超过 20%。

### 时间轴

- ❌ **没有可识别的时间列** → 不能做趋势、留存、同期群、任何时序结论

### 用户维度

- 用户列：`Customer ID`，去重 **3,900** 个
- 人均记录数：**1.00**
- ⚠️ 人均仅略高于 1 → **基本是一单一用户，做不了复购/留存**

### 金额与数量

- 金额列：`Purchase Amount (USD)`
- ❌ 无数量列 → 件单价 / 销量（件）不可算
- 金额取值：min 20.00 / median 60.00 / max 100.00

### 主键与重复

- 全行重复：**0**（0.00%）
- 首列 `Customer ID` 重复：0

### 分类字段取值分布

- `Gender`：Male(2,652) / Female(1,248)
- `Item Purchased`：Blouse(171) / Pants(171) / Jewelry(171) / Shirt(169) / Dress(166) / Sweater(164) / Jacket(163) / Coat(161)
- `Category`：Clothing(1,737) / Accessories(1,240) / Footwear(599) / Outerwear(324)
- `Location`：Montana(96) / California(95) / Idaho(93) / Illinois(92) / Alabama(89) / Minnesota(88) / New York(87) / Nevada(87)
- `Size`：M(1,755) / L(1,053) / S(663) / XL(429)
- `Color`：Olive(177) / Yellow(174) / Silver(173) / Teal(172) / Green(169) / Black(167) / Cyan(166) / Violet(166)
