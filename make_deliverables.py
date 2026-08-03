# -*- coding: utf-8 -*-
"""
从模型集合生成对外交付物：扇形图 + 修正版预测表。

替换掉原做法里的两个东西：
  1. 装饰性样本路径 —— 原 simulate_paths 把冲击标准化后又 clip 回预测带内，
     画出来的细线不对应任何概率含义。这里的样本路径直接从蒙特卡洛集合里
     抽，每条都是一次完整的参数抽样下的真实路径。
  2. 解析式预测带 —— 原表用 中位×(1±0.0686·√h)，上下完全对称且与模型无关。
     这里的分位数直接来自集合，因此非对称，且在供给约束绑定处自动收窄。

用法：
    python make_deliverables.py
产出：
    outputs/fan_chart.png
    outputs/粗钢产量预测表_模型版.xlsx
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from crude_steel_model import (
    HIST_END, HORIZON_END, OUT, SCENARIOS, load_history, run_ensemble,
)

for _f in ["Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC"]:
    if any(_f.lower() == fn.name.lower() for fn in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False

COLORS = {"BAU": "#2E86DE", "政策强化": "#E87722", "绿色转型": "#46873A"}
N_SHOW_PATHS = 60


def fan_chart(hist, ens_by_scen, path):
    fig, ax = plt.subplots(figsize=(13, 7), facecolor="white")

    h = hist[hist.index >= 2000]
    ax.plot(h.index, h["production"], "-", color="#1A1A2E", lw=2.2,
            label="历史产量", zorder=6)
    ax.scatter([HIST_END], [hist.loc[HIST_END, "production"]], s=55,
               color="#1A1A2E", zorder=7)

    ens = ens_by_scen["BAU"]
    yrs = ens["years"]
    fut = yrs > HIST_END
    fy = yrs[fut]
    P = ens["P"][:, fut]

    # 真实集合样本路径（不是装饰线）
    rng = np.random.default_rng(1)
    for i in rng.choice(P.shape[0], size=min(N_SHOW_PATHS, P.shape[0]), replace=False):
        ax.plot(fy, P[i], color="#C8D6E5", lw=0.5, alpha=0.5, zorder=1)

    q = np.percentile(P, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(fy, q[0], q[4], color=COLORS["BAU"], alpha=0.13,
                    label="BAU 5%–95%", zorder=2)
    ax.fill_between(fy, q[1], q[3], color=COLORS["BAU"], alpha=0.26,
                    label="BAU 25%–75%", zorder=3)
    ax.plot(fy, q[2], "-", color=COLORS["BAU"], lw=2.8, label="BAU P50", zorder=5)
    # 与历史末点接上
    ax.plot([HIST_END, fy[0]], [hist.loc[HIST_END, "production"], q[2][0]],
            color=COLORS["BAU"], lw=2.8, zorder=5)

    for name in ("政策强化", "绿色转型"):
        e = ens_by_scen[name]
        m = np.percentile(e["P"][:, e["years"] > HIST_END], 50, axis=0)
        ax.plot(fy, m, "--", color=COLORS[name], lw=2.0, label=f"{name} P50", zorder=4)

    pk = int(np.median(ens["peak_year"]))
    pk_lv = float(np.percentile(ens["peak_level"], 50))
    ax.axvline(pk, color="#999", ls=":", lw=1.2)
    ax.annotate(f"模型达峰 {pk}\n({pk_lv:.0f} Mt)",
                xy=(pk, pk_lv), xytext=(pk + 3, pk_lv + 90),
                arrowprops=dict(arrowstyle="->", color="#666"), fontsize=11)

    ax.axvline(HIST_END + 0.5, color="#bbb", ls=":", lw=1)
    ax.set_xlim(2000, HORIZON_END)
    ax.set_xlabel("年份", fontsize=12)
    ax.set_ylabel("粗钢产量（百万吨）", fontsize=12)
    ax.set_title("中国粗钢产量长期预测：存量-流量模型\n"
                 "预测带为 4000 次蒙特卡洛集合分位数；细线为集合中的真实样本路径",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.93)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


def diagnostics_chart(hist, ens_by_scen, path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor="white")
    ens = ens_by_scen["BAU"]
    yrs = ens["years"]
    fut = yrs > HIST_END

    ax = axes[0]
    s = np.percentile(ens["s_pc"], 50, axis=0)
    ax.plot(yrs[~fut], s[~fut], "-", color="#1A1A2E", lw=2, label="历史")
    ax.plot(yrs[fut], s[fut], "-", color=COLORS["BAU"], lw=2.4, label="BAU P50")
    for lv, nm in [(11.5, "美国 ~11.5"), (7.1, "德国 ~7.1")]:
        ax.axhline(lv, color="#aaa", ls="--", lw=1)
        ax.text(2002, lv + 0.15, nm, fontsize=9, color="#777")
    ax.set_title("人均在用钢存量（吨/人）", fontweight="bold")
    ax.set_xlim(2000, HORIZON_END)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    scrap = np.percentile(ens["scrap"], 50, axis=0)
    ax.plot(yrs[~fut], scrap[~fut], "-", color="#1A1A2E", lw=2, label="历史")
    ax.plot(yrs[fut], scrap[fut], "-", color="#8E44AD", lw=2.4, label="预测")
    ax.set_title("可得废钢（Mt）— 决定电炉产量上限", fontweight="bold")
    ax.set_xlim(2000, HORIZON_END)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


def build_excel(hist, ens_by_scen, path):
    base = float(hist.loc[HIST_END, "production"])
    yrs = ens_by_scen["BAU"]["years"]
    fut = yrs > HIST_END
    fy = yrs[fut]

    cols = {"年份": fy}
    for name in ("BAU", "政策强化", "绿色转型"):
        e = ens_by_scen[name]
        q = np.percentile(e["P"][:, e["years"] > HIST_END], [5, 25, 50, 75, 95], axis=0)
        # 远期不确定性大, 一律取整到 5 Mt, 不报虚假精度
        r5 = lambda a: np.round(a / 5.0) * 5.0
        cols[f"{name}_P50"] = r5(q[2])
        cols[f"{name}_P25"] = r5(q[1])
        cols[f"{name}_P75"] = r5(q[3])
        cols[f"{name}_P05"] = r5(q[0])
        cols[f"{name}_P95"] = r5(q[4])
    df = pd.DataFrame(cols)
    df["BAU_vs2025"] = (df["BAU_P50"] / base - 1).map(lambda v: f"{v*100:+.1f}%")
    df["绿色_vs2025"] = (df["绿色转型_P50"] / base - 1).map(lambda v: f"{v*100:+.1f}%")

    ens = ens_by_scen["BAU"]
    summary = pd.DataFrame({
        "项目": ["2025 实际产量", "达峰年 P25", "达峰年 P50", "达峰年 P75",
                 "峰值 P50", "2035 P50", "2047 P50", "2047 相对2025"],
        "数值": [f"{base:.1f} Mt",
                 f"{np.percentile(ens['peak_year'],25):.0f}",
                 f"{np.percentile(ens['peak_year'],50):.0f}",
                 f"{np.percentile(ens['peak_year'],75):.0f}",
                 f"{np.percentile(ens['peak_level'],50):.0f} Mt",
                 f"{df.loc[df.年份==2035,'BAU_P50'].iloc[0]:.0f} Mt",
                 f"{df.loc[df.年份==HORIZON_END,'BAU_P50'].iloc[0]:.0f} Mt",
                 df.loc[df.年份 == HORIZON_END, "BAU_vs2025"].iloc[0]],
    })

    note = pd.DataFrame({"口径说明": [
        "方法：存量-流量饱和模型（人均在用钢存量 logistic 饱和 + 分部门 Weibull 报废）",
        "达峰年份与峰值为模型输出，非人为设定的锚点",
        "分位数来自 4000 次蒙特卡洛集合，对 s*、寿命、成材率、人口、净出口联合抽样",
        "预测带非对称：与解析式 中位×(1±c·√h) 不同，其宽度随供给约束是否绑定而变化",
        "供给可行域：长流程产能×利用率×碳约束 + min(废钢供给, 电炉产能)",
        "废钢供给由历史消费的寿命分布内生给出，非外生假设",
        "数值一律取整到 5 Mt —— 20 年期预测报到 0.1 Mt 是虚假精度",
        "废钢平衡校验：2025 年供需比 1.07，寿命假设与实际废钢流吻合",
        "回测：模型平均 APE 14.91%，带漂移随机游走基准 15.50%",
        "适用边界：模型适用于饱和/后峰值区间，不适用于高速增长期",
        "间接钢贸易仍为占位值，替换后需重跑",
    ]})

    with pd.ExcelWriter(path, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="摘要", index=False)
        df.to_excel(w, sheet_name="逐年预测", index=False)
        note.to_excel(w, sheet_name="口径说明", index=False)
    return path


def main():
    hist = load_history()
    ens_by_scen = {sc.name: run_ensemble(hist, sc) for sc in SCENARIOS}

    p1 = fan_chart(hist, ens_by_scen, os.path.join(OUT, "fan_chart.png"))
    p2 = diagnostics_chart(hist, ens_by_scen, os.path.join(OUT, "diagnostics.png"))
    p3 = build_excel(hist, ens_by_scen,
                     os.path.join(OUT, "粗钢产量预测表_模型版.xlsx"))
    for p in (p1, p2, p3):
        print("写出", p)


if __name__ == "__main__":
    main()
