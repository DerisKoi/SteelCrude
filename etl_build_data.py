# -*- coding: utf-8 -*-
"""
把原始指标 Excel 转成模型用的 data/*.csv（两列 year,value）。

已核对的单位（用 worldsteel 实际值反查，见文件末尾的自检输出）：

  粗钢产量(万吨).xlsx   实为**月度、千吨**。年合计/1000 = Mt。
                        校验：2006=425.1(实际421.0)、2020=1064.9(实际1064.8)、
                              2024=1002.0(实际1005.1)，偏差均在 ±2.3% 内。
  钢材净出口(万吨).xlsx 月度、万吨。年合计/100 = Mt（钢材口径）。
                        校验：2006=23.5(参考24.5)、2015=99.6(参考100.7)。
                        再乘 STEEL_TO_CRUDE 折粗钢当量。
  人口期末.xlsx          年度、万人。/100 = 百万人。
                        校验：2006=131,448万人=1.314亿 ✓

用法：
    python etl_build_data.py <原始xlsx目录>
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

# 钢材 -> 粗钢当量折算系数。成材率约 92-95%，取 1.08 的倒数关系。
# 若有正式的分品种折算表，应替换这个标量。
STEEL_TO_CRUDE = 1.08

BASE_YEAR = 1949
HIST_END = 2025
HORIZON_END = 2047


def read_series(path: str) -> pd.DataFrame:
    d = pd.read_excel(path, header=0)
    d = d.iloc[:, -2:]
    d.columns = ["ds", "v"]
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna()


def to_annual(path: str, how: str = "sum") -> pd.Series:
    d = read_series(path)
    g = d.groupby(d["ds"].dt.year)["v"]
    s = g.sum() if how == "sum" else g.mean()
    # 只保留完整年份（月度序列末年可能不足 12 个月）
    if len(d) > 60:
        cnt = d.groupby(d["ds"].dt.year)["v"].count()
        s = s[cnt >= 12]
    return s


# --- 2006 年以前的历史。原始数据只到 2006，但存量核算必须回溯到建国 ----------
# 这些是按公开量级填的**占位值**，需要用统计局年鉴的正式序列替换。
# 影响评估：1949-2005 累计产量约占 1949-2025 总累计的 17%，且是当前正在退役的
# 最老一批钢材，对报废量估计有实质影响，不能省略。
_PRE2006_PROD = {   # Mt
    1949: 0.16, 1952: 1.35, 1957: 5.35, 1960: 18.66, 1962: 6.67, 1965: 12.23,
    1970: 17.79, 1975: 23.90, 1978: 31.78, 1980: 37.12, 1985: 46.79,
    1990: 66.35, 1995: 95.36, 2000: 128.50, 2001: 151.63, 2002: 182.37,
    2003: 222.34, 2004: 272.80, 2005: 353.24,
}
_PRE2006_NETEXP = {  # Mt 粗钢当量，负数=净进口
    1949: -0.1, 1960: -2.0, 1970: -3.0, 1980: -5.0, 1990: -8.0,
    1995: -12.0, 2000: -15.0, 2003: -32.0, 2004: -20.0, 2005: -2.0,
}
_PRE2006_POP = {     # 百万人
    1949: 541.7, 1955: 614.6, 1960: 662.1, 1965: 725.4, 1970: 829.9,
    1975: 924.2, 1980: 987.1, 1985: 1058.5, 1990: 1143.3, 1995: 1211.2,
    2000: 1262.6, 2005: 1307.6,
}
# 联合国 WPP 中方案，2026-2047。需用正式版本替换。
_POP_PROJ = {
    2026: 1403.0, 2030: 1391.0, 2035: 1366.0, 2040: 1331.0,
    2045: 1287.0, 2047: 1268.0,
}
# !!! 尚未提供 !!! worldsteel《Indirect Trade in Steel》
# 这是目前最关键的缺口：它决定中国离饱和还有多远，也就决定达峰年份。
_INDIRECT = {        # Mt 粗钢当量净出口
    1949: 0.0, 1980: 0.0, 1990: 1.0, 1995: 3.0, 2000: 5.0, 2005: 25.0,
    2010: 60.0, 2015: 85.0, 2020: 105.0, 2022: 120.0, 2024: 130.0, 2025: 128.0,
}
INDIRECT_IS_PLACEHOLDER = True


def _fill(sparse: dict, y0: int, y1: int) -> pd.Series:
    yrs = np.arange(y0, y1 + 1)
    kx = np.array(sorted(sparse))
    kv = np.array([sparse[k] for k in kx], float)
    return pd.Series(np.interp(yrs, kx, kv), index=yrs)


def write_csv(name: str, s: pd.Series):
    out = pd.DataFrame({"year": s.index.astype(int), "value": s.values.round(4)})
    p = os.path.join(DATA, name)
    out.to_csv(p, index=False)
    print(f"  写出 {name:34s} {out.year.min()}-{out.year.max()}  n={len(out)}")


def build_china(src: str):
    print("\n[中国]")
    # 产量
    p_raw = to_annual(os.path.join(src, "粗钢产量(万吨).xlsx")) / 1000.0   # 千吨 -> Mt
    p_raw = p_raw[(p_raw.index >= 2006) & (p_raw.index <= HIST_END)]
    prod = pd.concat([_fill(_PRE2006_PROD, BASE_YEAR, 2005), p_raw]).sort_index()
    write_csv("production_mt.csv", prod)

    # 直接净出口：钢材万吨 -> Mt -> 粗钢当量
    n_raw = to_annual(os.path.join(src, "钢材净出口(万吨).xlsx")) / 100.0
    n_raw = n_raw[(n_raw.index >= 2006) & (n_raw.index <= HIST_END)] * STEEL_TO_CRUDE
    netx = pd.concat([_fill(_PRE2006_NETEXP, BASE_YEAR, 2005), n_raw]).sort_index()
    write_csv("net_exports_mt.csv", netx)

    # 间接净出口（占位）
    write_csv("indirect_net_exports_mt.csv", _fill(_INDIRECT, BASE_YEAR, HIST_END))

    # 人口：万人 -> 百万人，接上 WPP 预测
    pop_raw = read_series(os.path.join(src, "人口期末.xlsx"))
    pop_raw = pop_raw.groupby(pop_raw["ds"].dt.year)["v"].last() / 100.0
    pop_raw = pop_raw[(pop_raw.index >= 2006) & (pop_raw.index <= HIST_END)]
    pop = pd.concat([
        _fill(_PRE2006_POP, BASE_YEAR, 2005),
        pop_raw,
        _fill(_POP_PROJ, HIST_END + 1, HORIZON_END),
    ]).sort_index()
    write_csv("population_mn.csv", pop)
    return prod, netx, pop


COUNTRY_FILES = {
    "JP": ("日本 粗钢产量.xlsx", "日本 人口.xlsx"),
    "US": ("美国 粗钢产量.xlsx", "美国 人口.xlsx"),
    "DE": ("德国 粗钢.xlsx", "德国 人口.xlsx"),
    "KR": ("韩国 粗钢产量.xlsx", "韩国 人口.xlsx"),
}


def build_countries(src: str):
    """跨国产量。人口口径存疑（见 main 的自检），先只落产量。"""
    print("\n[跨国 产量]")
    for code, (pf, _) in COUNTRY_FILES.items():
        path = os.path.join(src, pf)
        if not os.path.exists(path):
            print(f"  跳过 {code}: 缺 {pf}")
            continue
        s = to_annual(path) / 1000.0     # 千吨 -> Mt
        s = s[s.index <= HIST_END]
        write_csv(f"{code}_production_mt.csv", s)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "."
    prod, netx, pop = build_china(src)
    build_countries(src)

    print("\n[自检] 中国关键年份")
    ref = {2006: 421.0, 2010: 638.7, 2015: 803.8, 2020: 1064.8, 2024: 1005.1}
    for y in (2006, 2010, 2015, 2020, 2024, 2025):
        r = ref.get(y)
        tag = f"  实际 {r:.1f}  偏差 {(prod[y]/r-1)*100:+.1f}%" if r else ""
        print(f"  {y}: 产量 {prod[y]:7.1f} Mt   净出口 {netx[y]:6.1f} Mt   "
              f"人口 {pop[y]:7.1f} 百万{tag}")

    if INDIRECT_IS_PLACEHOLDER:
        print("\n[!] 间接钢贸易仍为占位值 —— 这是当前最大的口径缺口，"
              "直接影响达峰年份判断。")
    print("[!] 1949-2005 产量/净出口/人口为占位值，原始数据仅自 2006 年起。")
    print(f"\n写出 -> {DATA}")


if __name__ == "__main__":
    main()
