# 粗钢长期预测：评审与参考实现

## 文件

| 文件 | 用途 |
|---|---|
| `REVIEW.md` | 对现有模型与预测表的评审意见（先读这个） |
| `audit_published_table.py` | 对 `粗钢产量逐年预测表_2027_2047.xlsx` 的机械化体检，可进 CI |
| `crude_steel_model.py` | 存量-流量饱和模型 + 蒙特卡洛集合预测的参考实现 |
| `outputs/` | 运行产物 |

## 用法

```bash
pip install numpy pandas openpyxl

# 体检现有预测表（当前 1 项通过 / 6 项不通过）
python audit_published_table.py 粗钢产量逐年预测表_2027_2047.xlsx

# 跑参考模型
python crude_steel_model.py
```

## 产出

- `outputs/steel_forecast_tidy.csv` — **唯一事实源**。所有图、表、PPT 都应从这里读数，
  不要在演示文稿里写字面数字。列：`scenario, year, p05..p95, model_p50,
  overlay_pct, overlay_reason`。
- `outputs/steel_diagnostics.csv` — 人均在用钢存量、废钢可得量、电炉占比上限、
  供给上限是否绑定。用于体检路径是否物理可行。
- `outputs/steel_backtest.csv` — 伪样本外回测，含带漂移随机游走基准。
- `outputs/published_path_check.csv` — 现有修正表路径隐含的人均存量。

## 换数据

历史数据目前是**占位值**，脚本启动会告警。放入 `data/` 即自动优先读取，
CSV 格式为两列 `year,value`：

- `data/production_mt.csv` — 粗钢产量，Mt（国家统计局 / worldsteel）
- `data/net_exports_mt.csv` — 净出口，粗钢当量 Mt（海关钢材进出口折算）
- `data/population_mn.csv` — 人口，百万人（统计局 + 联合国 WPP 中方案，需含预测年）

## 调参入口

`SCENARIOS` 里的 `s_star_mean` 是**整个模型最敏感的假设**，评审时应优先质疑它，
而不是曲线形状。跨国参照：日本 ~13、德国 ~13、美国 ~12、韩国 ~14 吨/人。

主观判断走 `JUDGMENT_OVERLAY`，不要直接改模型参数去凑目标数字——
overlay 会在输出里留下 `model_p50` 与 `overlay_reason`，可追溯。

## 已知限制

回测显示该模型在**高速增长期不适用**（2005 年截断点 APE 45%），
在饱和/后峰值区间表现较好（2015 年截断、10 年期 APE 10.9% vs 随机游走 27.9%）。
2026–2047 属于后者，但这个限制必须写进方法说明。
