# -*- coding: utf-8 -*-
"""
跨国验证：用同一套存量-流量模型去跑**已经达峰**的经济体。

这是整个方法里说服力最强的一环。逻辑很简单：
如果这套模型能在日本/美国/德国/韩国身上复现出它们**实际发生过**的达峰年份和
峰后下降速度，那么它对中国 2026–2047 的判断才站得住；如果复现不了，
中国的结论也就没有依据。

两项检验：

  A. 饱和水平标定 —— 各国人均在用钢存量是否真的收敛? 收敛到多少?
     这直接给出中国 s* 先验应该取多少, 而不是拍脑袋。
  B. 伪样本外预测 —— 用达峰前 N 年的数据拟合, 预测其后至今的产量,
     与实际对比。检验的是整套机制, 不只是曲线形状。

用法:
    python validate_crosscountry.py
数据:
    data/<CODE>_production_mt.csv / _net_exports_mt.csv / _population_mn.csv
    每个文件两列: year,value  (CODE 见 COUNTRIES)
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from crude_steel_model import (
    BASE_YEAR, DEFAULT_SECTORS, INITIAL_STOCK, build_kernel, calibrate_curve,
    roll_stock, HERE, OUT,
)

YIELD = 0.93

# --- 占位数据: 按公开量级填写的稀疏锚点, 必须替换 -----------------------------
# 每国给 (起始年, 产量锚点, 净出口锚点, 人口锚点, 实际达峰年)
COUNTRIES = {
    "JP": {
        "name": "日本", "start": 1950, "actual_peak": 1973,
        "prod": {1950: 4.8, 1955: 9.4, 1960: 22.1, 1965: 41.2, 1970: 93.3,
                 1973: 119.3, 1975: 102.3, 1980: 111.4, 1985: 105.3, 1990: 110.3,
                 1995: 101.6, 2000: 106.4, 2005: 112.5, 2007: 120.2, 2010: 109.6,
                 2015: 105.1, 2020: 83.2, 2024: 84.0},
        "netexp": {1950: 0.5, 1960: 3.0, 1970: 18.0, 1980: 30.0, 1990: 18.0,
                   2000: 25.0, 2010: 40.0, 2020: 30.0, 2024: 28.0},
        "indirect": {1950: 0.5, 1960: 2.0, 1970: 5.0, 1980: 15.0, 1990: 20.0, 2000: 25.0,
                     2010: 32.0, 2020: 28.0, 2024: 27.0},
        "pop": {1950: 83.2, 1960: 93.3, 1970: 103.7, 1980: 117.1, 1990: 123.5,
                2000: 126.9, 2010: 128.1, 2020: 126.1, 2024: 123.8},
    },
    "US": {
        "name": "美国", "start": 1950, "actual_peak": 1973,
        "prod": {1950: 87.8, 1955: 106.2, 1960: 91.9, 1965: 119.3, 1970: 131.5,
                 1973: 136.8, 1980: 101.5, 1985: 80.1, 1990: 89.7, 1995: 95.2,
                 2000: 101.8, 2005: 94.9, 2010: 80.5, 2015: 78.8, 2020: 72.7,
                 2024: 79.5},
        "netexp": {1950: 3.0, 1960: -2.0, 1970: -10.0, 1980: -13.0, 1990: -12.0,
                   2000: -30.0, 2010: -20.0, 2020: -15.0, 2024: -22.0},
        "indirect": {1950: 1.0, 1960: -1.0, 1970: -3.0, 1980: -8.0, 1990: -12.0, 2000: -25.0,
                     2010: -30.0, 2020: -35.0, 2024: -35.0},
        "pop": {1950: 152.3, 1960: 180.7, 1970: 205.1, 1980: 227.2, 1990: 249.6,
                2000: 282.2, 2010: 309.3, 2020: 331.5, 2024: 337.0},
    },
    "DE": {
        "name": "德国", "start": 1950, "actual_peak": 1974,
        "prod": {1950: 12.1, 1955: 21.3, 1960: 34.1, 1965: 36.8, 1970: 45.0,
                 1974: 53.2, 1980: 43.8, 1985: 40.5, 1990: 38.0, 1995: 42.1,
                 2000: 46.4, 2007: 48.6, 2010: 43.8, 2015: 42.7, 2020: 35.7,
                 2024: 37.2},
        "netexp": {1950: 2.0, 1960: 6.0, 1970: 9.0, 1980: 11.0, 1990: 8.0,
                   2000: 10.0, 2010: 9.0, 2020: 7.0, 2024: 6.0},
        "indirect": {1950: 1.0, 1960: 3.0, 1970: 5.0, 1980: 8.0, 1990: 10.0, 2000: 13.0,
                     2010: 16.0, 2020: 15.0, 2024: 14.0},
        "pop": {1950: 68.4, 1960: 72.7, 1970: 78.2, 1980: 78.3, 1990: 79.4,
                2000: 82.2, 2010: 81.8, 2020: 83.2, 2024: 84.5},
    },
    "KR": {
        "name": "韩国", "start": 1960, "actual_peak": 2021,
        "prod": {1960: 0.1, 1970: 0.5, 1975: 2.0, 1980: 8.6, 1985: 13.5,
                 1990: 23.1, 1995: 36.8, 2000: 43.1, 2005: 47.8, 2010: 58.9,
                 2015: 69.7, 2018: 72.5, 2021: 70.4, 2024: 63.5},
        "netexp": {1960: -0.5, 1970: -1.5, 1980: -3.0, 1990: -2.0, 2000: 2.0,
                   2010: 5.0, 2020: 12.0, 2024: 11.0},
        "indirect": {1960: -0.2, 1970: 0.0, 1980: 1.0, 1990: 3.0, 2000: 10.0, 2010: 20.0,
                     2020: 25.0, 2024: 24.0},
        "pop": {1960: 25.0, 1970: 32.2, 1980: 38.1, 1990: 42.9, 2000: 47.0,
                2010: 49.6, 2020: 51.8, 2024: 51.7},
    },
}
DATA_IS_PLACEHOLDER = True


def _series(sparse: dict, y0: int, y1: int) -> pd.Series:
    yrs = np.arange(y0, y1 + 1)
    kx = np.array(sorted(sparse))
    kv = np.array([sparse[k] for k in kx], float)
    return pd.Series(np.interp(yrs, kx, kv), index=yrs)


def load_country(code: str) -> pd.DataFrame:
    """优先读 data/<CODE>_*.csv, 否则回落占位锚点。"""
    cfg = COUNTRIES[code]
    y0 = cfg["start"]
    y1 = max(cfg["prod"])

    def _one(suffix: str, sparse: dict) -> pd.Series:
        """真实 CSV 覆盖的年份用真值, 更早的年份用占位锚点拼接。

        提供的四国数据只自 2006 年起, 而日/美/德实际达峰在 1973-74 年 ——
        达峰前的整段历史都落在占位区间内, 因此检验 B 对这三国**不构成有效
        验证**, 只有韩国(2021 达峰)勉强可用。见 main() 的适用性标注。
        """
        base = _series(sparse, y0, y1)
        p = os.path.join(HERE, "data", f"{code}_{suffix}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            real = pd.Series(d["value"].values, index=d["year"].astype(int).values)
            real = real[(real.index >= y0) & (real.index <= y1)]
            base.loc[real.index] = real.values
        return base

    df = pd.DataFrame({
        "production": _one("production_mt", cfg["prod"]),
        "net_exports": _one("net_exports_mt", cfg["netexp"]),
        "indirect_net_exports": _one("indirect_net_exports_mt", cfg["indirect"]),
        "population": _one("population_mn", cfg["pop"]),
    })
    df["net_exports_total"] = df["net_exports"] + df["indirect_net_exports"]
    df.index.name = "year"
    return df


def stock_path(df: pd.DataFrame) -> pd.DataFrame:
    """跑存量核算, 返回人均在用钢存量路径。"""
    cons = (df["production"] - df["net_exports_total"]).values
    additions = np.maximum(cons * YIELD, 0.0)
    kernel = build_kernel(DEFAULT_SECTORS, 1.0, max_age=100)
    stock, discards = roll_stock(additions, kernel, INITIAL_STOCK)
    return pd.DataFrame({
        "stock_mt": stock, "discards_mt": discards,
        "s_pc": stock / df["population"].values,
    }, index=df.index)


# --- 检验 A: 饱和水平 -------------------------------------------------------
def saturation_table() -> pd.DataFrame:
    rows = []
    for code, cfg in COUNTRIES.items():
        df = load_country(code)
        sp = stock_path(df)
        s = sp["s_pc"]
        last = float(s.iloc[-1])
        # 近 15 年年均增量, 用来判断是否已经走平
        g15 = float((s.iloc[-1] - s.iloc[-16]) / 15) if len(s) > 16 else np.nan
        # 峰值前后
        pk = cfg["actual_peak"]
        s_at_peak = float(s.loc[pk]) if pk in s.index else np.nan
        rows.append({
            "国家": cfg["name"], "代码": code,
            "实际达峰年": pk,
            "达峰时人均存量": round(s_at_peak, 2),
            f"{int(s.index[-1])}人均存量": round(last, 2),
            "近15年年均增量": round(g15, 3),
            "是否已走平": "是" if abs(g15) < 0.08 else "否",
        })
    return pd.DataFrame(rows)


# --- 检验 B: 伪样本外预测 ---------------------------------------------------
def hindcast(code: str, cut: int, s_star: float, end: int | None = None) -> pd.DataFrame:
    """
    用 <=cut 的数据标定曲线, 预测 cut+1..end 的产量, 与实际对比。
    净出口沿用 cut 年水平(保守), 人口用实际值。
    """
    cfg = COUNTRIES[code]
    df = load_country(code)
    end = end or int(df.index.max())
    years = np.arange(df.index.min(), end + 1)
    n_hist = cut - int(df.index.min()) + 1

    kernel = build_kernel(DEFAULT_SECTORS, 1.0, max_age=100)
    additions = np.zeros(len(years))
    cons_h = (df["production"] - df["net_exports_total"]).loc[:cut].values
    additions[:n_hist] = np.maximum(cons_h * YIELD, 0.0)

    pop = df["population"].reindex(years).interpolate().values
    x_hold = float(df["net_exports_total"].loc[cut])

    stock = np.zeros(len(years))
    prod = np.zeros(len(years))
    discards = np.zeros(len(years))
    prev = INITIAL_STOCK
    for t in range(n_hist):
        lo = max(0, t - len(kernel) + 1)
        discards[t] = float(np.dot(additions[lo:t + 1], kernel[t - np.arange(lo, t + 1)]))
        stock[t] = prev + additions[t] - discards[t]
        prod[t] = df["production"].iloc[t]
        prev = stock[t]

    cal = calibrate_curve(years[:n_hist], stock[:n_hist], pop[:n_hist],
                          float(pop[n_hist]), s_star)
    for t in range(n_hist, len(years)):
        lo = max(0, t - len(kernel) + 1)
        discards[t] = float(np.dot(additions[lo:t + 1], kernel[t - np.arange(lo, t + 1)]))
        if cal["saturated"]:
            tgt = cal["s_star"] * pop[t]
        else:
            tgt = cal["s_star"] / (1 + np.exp(-cal["k"] * (years[t] - cal["t0"]))) * pop[t]
        add = max(tgt - prev + discards[t], 0.0)
        prod[t] = add / YIELD + x_hold
        additions[t] = max((prod[t] - x_hold) * YIELD, 0.0)
        stock[t] = prev + additions[t] - discards[t]
        prev = stock[t]

    actual = df["production"].reindex(years).values
    return pd.DataFrame({"year": years, "actual": actual, "pred": prod.round(1)})


def main():
    if DATA_IS_PLACEHOLDER:
        print("[WARN] 跨国数据为占位锚点, 结论不可对外引用。\n")

    print("=" * 74)
    print("检验 A: 各国人均在用钢存量是否收敛, 收敛到什么水平")
    print("=" * 74)
    sat = saturation_table()
    print(sat.to_string(index=False))
    lv = sat[sat["是否已走平"] == "是"].iloc[:, 4]
    if len(lv):
        print(f"\n-> 已走平国家的人均存量: {lv.min():.1f} – {lv.max():.1f} 吨/人, "
              f"均值 {lv.mean():.1f}")
        print("   这就是中国 s* 先验应该参照的经验区间(中国基建占比更高可适度上调,"
              " 但需单独论证)。")

    print("\n" + "=" * 74)
    print("检验 B: 用达峰前的数据能否预测出峰后路径")
    print("=" * 74)
    rows = []
    for code, cfg in COUNTRIES.items():
        df = load_country(code)
        sp = stock_path(df)
        s_star_emp = float(sp["s_pc"].iloc[-1])      # 用该国自身末期水平作 s*
        cut = cfg["actual_peak"] - 10                 # 达峰前 10 年截断
        if cut <= int(df.index.min()) + 15:
            cut = int(df.index.min()) + 15
        hc = hindcast(code, cut, s_star_emp)
        post = hc[hc.year > cut].dropna()
        if post.empty:
            print(f"  跳过 {cfg['name']}: 截断年 {cut} 之后无可比数据")
            continue
        ape = (post.pred - post.actual).abs() / post.actual * 100
        pk_pred = int(post.loc[post.pred.idxmax(), "year"])
        rows.append({
            "国家": cfg["name"], "截断年": cut, "s*(经验)": round(s_star_emp, 1),
            "预测达峰年": pk_pred, "实际达峰年": cfg["actual_peak"],
            "达峰年误差": pk_pred - cfg["actual_peak"],
            "峰后MAPE%": round(float(ape.mean()), 1),
        })
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    print("\n[适用性] 提供的四国数据仅自 2006 年起, 日/美/德达峰在 1973-74 年,"
          "\n         其达峰前历史全部落在占位锚点上 —— 这三国的结果**不能**"
          "\n         作为验证证据。需要 worldsteel 年鉴的 1950 年起完整序列。")

    sat.to_csv(os.path.join(OUT, "crosscountry_saturation.csv"),
               index=False, encoding="utf-8-sig")
    res.to_csv(os.path.join(OUT, "crosscountry_hindcast.csv"),
               index=False, encoding="utf-8-sig")
    print(f"\n写出 -> {OUT}")
    print("\n读法: 达峰年误差在 ±3 年内、峰后 MAPE < 15% 才算模型可用于中国。"
          "\n      任何一国明显失败, 都要在方法页里如实说明适用边界。")


if __name__ == "__main__":
    main()
