# -*- coding: utf-8 -*-
"""
废钢平衡校验：独立验证存量-流量模型的报废量估计。

这是整套方法里**唯一能独立验证寿命假设**的检验。分部门 Weibull 寿命
（建筑40年、机械25年、汽车15年…）本身无法直接观测，但它决定了报废量 D_t，
而 D_t 又必须和钢厂实际消耗的废钢对得上。对不上就说明寿命假设错了。

平衡式：

  废钢供给 = 老废钢(报废回收)          D_t × 回收率
           + 新废钢(制造环节成材损耗)   C_t × (1 - η)
           + 进口废钢

  废钢需求 = 电炉产量 × 电炉炉料比      ≈ 1.05 t/t
           + 转炉产量 × 转炉废钢比      ≈ 0.15 t/t

电炉产量按粗钢产量 × 10% 计（中国口径）；电炉产能由开工率反推：
  电炉产能 = 电炉产量 / 开工率

用法：
    python validate_scrap_balance.py <原始xlsx目录>
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from crude_steel_model import HERE, OUT, SCENARIOS, historical_stock, load_history

EAF_SHARE = 0.10        # 电炉钢占粗钢比重（中国）
EAF_CHARGE = 1.05       # 电炉每吨钢的废钢炉料
BOF_SCRAP = 0.15        # 转炉每吨钢的废钢配比
SCRAP_RECOVERY = 0.85   # 老废钢回收率


def load_utilization(src: str) -> pd.Series:
    d = pd.read_excel(os.path.join(src, "电炉占比.xlsx"), header=0).iloc[:, -2:]
    d.columns = ["ds", "v"]
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    d = d.dropna()
    return d.groupby(d["ds"].dt.year)["v"].mean() / 100.0


def balance(src: str) -> pd.DataFrame:
    hist = load_history()
    sc = SCENARIOS[0]
    stock, disc, _ = historical_stock(hist, sc.sectors, sc.yield_mean)
    disc = pd.Series(disc, index=hist.index)
    util = load_utilization(src)

    rows = []
    for y in sorted(set(util.index) & set(hist.index)):
        P = float(hist.loc[y, "production"])
        C = P - float(hist.loc[y, "net_exports_total"])      # 表观消费
        u = float(util[y])
        eaf = P * EAF_SHARE
        bof = P - eaf

        old_scrap = float(disc[y]) * SCRAP_RECOVERY
        new_scrap = max(C, 0.0) * (1.0 - sc.yield_mean)
        supply = old_scrap + new_scrap
        demand = eaf * EAF_CHARGE + bof * BOF_SCRAP

        rows.append({
            "year": y,
            "产量Mt": round(P, 1),
            "电炉开工率%": round(u * 100, 1),
            "电炉产量Mt": round(eaf, 1),
            "反推电炉产能Mt": round(eaf / u, 1) if u > 0 else np.nan,
            "老废钢Mt": round(old_scrap, 1),
            "新废钢Mt": round(new_scrap, 1),
            "废钢供给Mt": round(supply, 1),
            "废钢需求Mt": round(demand, 1),
            "供需比": round(supply / demand, 3) if demand > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "."
    df = balance(src)
    print(df.to_string(index=False))

    r = df["供需比"]
    print(f"\n供需比：均值 {r.mean():.3f}，区间 {r.min():.3f}–{r.max():.3f}")
    print("解读：比值接近 1 说明寿命假设与实际废钢流吻合。")
    print("      持续 <1 → 寿命定得太长（报废偏少）或历史存量偏低；")
    print("      持续 >1 → 寿命定得太短。")
    print("      中国有少量废钢进口（近年约 10 Mt/年），供给端略偏低属正常。")

    cap = df["反推电炉产能Mt"].tail(5)
    print(f"\n反推电炉产能（近5年）：{cap.min():.0f}–{cap.max():.0f} Mt，"
          f"公开估计约 180–200 Mt。")

    p = os.path.join(OUT, "scrap_balance.csv")
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"\n写出 -> {p}")


if __name__ == "__main__":
    main()
