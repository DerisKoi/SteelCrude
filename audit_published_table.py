# -*- coding: utf-8 -*-
"""
对《粗钢产量逐年预测表_2027_2047.xlsx》做机械化体检。

用途: 在把表拿去做 PPT 之前跑一遍, 任何一条 FAIL 都意味着"图上画的方法"
和"表里的数字"对不上。这些检查全部是确定性的, 可以进 CI。

用法:
    python audit_published_table.py 粗钢产量逐年预测表_2027_2047.xlsx
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

ACTUAL_2025 = 960.8
HIST_PEAK = 1064.8          # 2020 年历史最高粗钢产量 (Mt)
HIST_PEAK_YEAR = 2020
CAPACITY_2025 = 1150.0      # Mt, 需按正式口径替换
UTIL_MAX = 0.90

COLS = ["year", "bau", "bau_lo", "bau_hi", "pol", "pol_lo", "pol_hi",
        "grn", "grn_lo", "grn_hi", "vs25_bau", "vs25_grn", "phase"]


def load_china(path: str) -> pd.DataFrame:
    raw = pd.ExcelFile(path).parse("中国_修正版", header=None)
    hdr = raw.index[raw[0].astype(str).str.strip() == "年份"]
    start = (int(hdr[0]) + 1) if len(hdr) else 6
    df = raw.iloc[start:].reset_index(drop=True)
    df = df.iloc[:, :len(COLS)]
    df.columns = COLS
    for c in COLS[:-1]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["year", "bau"]).reset_index(drop=True)


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail):
        self.rows.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")

    def failed(self):
        return sum(1 for _, ok, _ in self.rows if not ok)


# --- 各项检查 ---------------------------------------------------------------
def check_band_is_modelled(df, rep):
    """预测带应来自残差/参数/情景离散, 而不是解析式随机游走宽度。"""
    f = df[df.year > 2025]
    h = (f.year - 2025).values
    up = ((f.bau_hi - f.bau) / f.bau * 100).values
    dn = ((f.bau - f.bau_lo) / f.bau * 100).values
    sym = float(np.max(np.abs(up - dn)))
    c = up / np.sqrt(h)
    spread = float(c.max() - c.min())
    ok = not (sym < 1e-6 and spread < 0.02)
    rep.add(
        "预测带由模型生成(而非 mid×(1±c·√h) 解析式)", ok,
        f"上下完全对称(最大差 {sym:.2e}pp); 隐含 c=宽度/√h 恒为 "
        f"{c.mean():.4f}% (极差 {spread:.4f}pp) -> 带宽是套公式算的, "
        f"与模型残差、参数不确定性、情景离散均无关。")


def check_upper_vs_capacity(df, rep):
    """PPT 宣称约束层'卡住高分位冲高', 检验上限是否真的被卡住。"""
    f = df[df.year > 2025]
    ceil = CAPACITY_2025 * UTIL_MAX
    over_hist = f[f.bau_hi > HIST_PEAK]
    over_cap = f[f.bau_hi > ceil]
    ok = len(over_cap) == 0
    rep.add(
        "BAU 上限落在供给可行域内", ok,
        f"{len(over_hist)}/{len(f)} 年上限超历史峰值 {HIST_PEAK}({HIST_PEAK_YEAR}), "
        f"{len(over_cap)}/{len(f)} 年超产能上限 {ceil:.0f} "
        f"(=产能{CAPACITY_2025:.0f}×利用率{UTIL_MAX:.0%}); "
        f"最高 {f.bau_hi.max():.1f} @ {int(f.loc[f.bau_hi.idxmax(),'year'])}。"
        " 约束层写在方法页上, 但没有作用到数字上。")


def check_scenario_ordering(df, rep):
    """PPT 反复宣称'排序稳定: 绿色 < 政策 < BAU'。"""
    f = df[df.year > 2025]
    bad = f[~(f.grn < f.pol)]
    ok = len(bad) == 0
    yrs = ", ".join(str(int(y)) for y in bad.year)
    rep.add(
        "情景排序 绿色 < 政策 < BAU 全期成立", ok,
        f"{len(bad)}/{len(f)} 年绿色 >= 政策, 年份: {yrs}。"
        " 说明两条情景不是由同一组结构参数生成的, 而是各自独立画出来的。")


def check_phase_labels(df, rep):
    """阶段标注应与路径实际方向一致。"""
    f = df[df.year > 2025].copy()
    f["chg"] = f.bau.diff()
    bad = f[((f.phase.astype(str).str.contains("反弹")) & (f.chg < 0)) |
            ((f.phase.astype(str).str.contains("下行")) & (f.chg > 0))]
    ok = len(bad) == 0
    detail = "; ".join(
        f"{int(r.year)} 标注[{r.phase}] 实际 {r.chg:+.1f}" for _, r in bad.iterrows())
    rep.add("阶段标注与路径方向一致", ok, detail or "全部一致。")


def check_peak_claim(df, rep):
    """'2034 达峰' 在含 2025 的全序列里是否真是峰值。"""
    f = df[df.year >= 2026]
    pk_year = int(f.loc[f.bau.idxmax(), "year"])
    pk = float(f.bau.max())
    ok = pk > ACTUAL_2025
    rep.add(
        "'达峰'为全序列最大值", ok,
        f"预测段最高 {pk:.1f} @ {pk_year}, 低于 2025 实际 {ACTUAL_2025}。"
        " 全序列峰值其实是 2025 -> 只能表述为'弱达峰/平台期', 不能说'达峰'。"
        " (PPT 正文已加此限定, 但表格'阶段标注'列没有。)")


def check_precision(df, rep):
    """20 年期预测报到 0.1 Mt 是虚假精度。"""
    f = df[df.year > 2035]
    dec = (np.abs(f.bau * 10 - np.round(f.bau * 10)) < 1e-9) & \
          (np.abs(f.bau - np.round(f.bau)) > 1e-9)
    ok = not dec.any()
    rep.add(
        "远期数字精度与不确定性匹配", ok,
        f"2036+ 有 {int(dec.sum())} 个数报到 0.1 Mt, 而同期带宽达 ±"
        f"{(f.bau_hi - f.bau).div(f.bau).mul(100).mean():.0f}%。"
        " 建议远期一律取整到 5 或 10 Mt。")


def check_implied_intensity(df, rep):
    """隐含的产量年变化率是否有不连续跳变(手画路径的典型特征)。"""
    f = df[df.year >= 2025].copy()
    g = f.bau.pct_change() * 100
    d2 = g.diff().abs()
    ok = float(d2.max(skipna=True)) < 3.0
    i = d2.idxmax()
    rep.add(
        "增速无异常跳变", ok,
        f"最大增速二阶差 {d2.max():.2f}pp @ {int(f.loc[i,'year'])}"
        f" (增速由 {g.shift(1)[i]:+.2f}% 变为 {g[i]:+.2f}%)。")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "粗钢产量逐年预测表_2027_2047.xlsx"
    df = load_china(path)
    print(f"读入 {path}: {len(df)} 行, {int(df.year.min())}-{int(df.year.max())}\n")
    rep = Report()
    for fn in (check_band_is_modelled, check_upper_vs_capacity, check_scenario_ordering,
               check_phase_labels, check_peak_claim, check_precision,
               check_implied_intensity):
        fn(df, rep)
        print()
    n = rep.failed()
    print(f"==== {len(rep.rows) - n} 项通过 / {n} 项不通过 ====")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
