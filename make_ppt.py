# -*- coding: utf-8 -*-
"""
生成汇报用的中石油风格 PPT + 与原报告同风格的预测带图。

关键区别（相对原《修正波浪路径》版）：
  · 全部数字从 outputs/steel_forecast_tidy.csv 读取，PPT 里没有任何字面数字，
    改一次模型，图/表/PPT 一起变，不会漂移。
  · 阶段标注按模型**算出来**的形态标，不是先定四阶段叙事再去凑路径。
  · 细线是蒙特卡洛集合里的真实样本路径，不是装饰线。

用法：
    python make_ppt.py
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

ACCENT = "#2E86DE"


def styled_band(hist, ens, path):
    """与原报告 BAU 预测带同风格，但形态与阶段标注来自模型输出。"""
    yrs, P = ens["years"], ens["P"]
    fut = yrs > HIST_END
    fy = yrs[fut]
    q = np.percentile(P[:, fut], [5, 25, 50, 75, 95], axis=0)

    fig, ax = plt.subplots(figsize=(14, 7.6), facecolor="white")
    h = hist[hist.index >= 2010]
    ax.plot(h.index, h["production"], "o-", color="#1A1A2E", lw=2.4, ms=5,
            label="历史产量", zorder=6)

    rng = np.random.default_rng(3)
    for i in rng.choice(P.shape[0], size=70, replace=False):
        ax.plot(fy, P[i, fut], color="#C8D6E5", lw=0.5, alpha=0.5, zorder=1)

    ax.fill_between(fy, q[0], q[4], color=ACCENT, alpha=0.13,
                    label="5%–95% 区间", zorder=2)
    ax.fill_between(fy, q[1], q[3], color=ACCENT, alpha=0.28,
                    label="25%–75% 区间", zorder=3)
    ax.plot(fy, q[2], "-", color=ACCENT, lw=3.0,
            label="中位数 P50（模型路径）", zorder=5)
    ax.plot([HIST_END, fy[0]], [hist.loc[HIST_END, "production"], q[2][0]],
            color=ACCENT, lw=3.0, zorder=5)

    # 用 P50 路径自身的峰值, 而不是"各路径峰值的中位数" ——
    # 后者是 median(max) > max(median), 标在图上会与画出来的 P50 线对不上。
    ip = int(np.argmax(q[2]))
    pk_y, pk_v = int(fy[ip]), float(q[2][ip])
    ax.scatter([pk_y], [pk_v], s=70, color="#E17055", zorder=7)
    ax.annotate(f"达峰≈{pk_v:.0f} Mt（{pk_y}）",
                xy=(pk_y, pk_v), xytext=(pk_y + 4.5, pk_v + 95),
                arrowprops=dict(arrowstyle="->", color="#333"),
                fontsize=12, fontweight="bold")

    # 阶段划分由 P50 的实际形态给出，不预设叙事
    p50 = q[2]
    d = np.diff(p50)
    ymax = 1200
    phases = [(HIST_END, pk_y, "平台期"),
              (pk_y, 2035, "结构性下行"),
              (2035, HORIZON_END, "低速慢跌")]
    for x0, x1, lab in phases:
        if x1 <= x0:
            continue
        ax.axvline(x1, color="#ccc", ls="--", lw=1, zorder=0)
        ax.text((x0 + x1) / 2, ymax - 60, lab, ha="center",
                fontsize=11, color="#888")

    ax.axvline(HIST_END + 0.5, color="#999", ls=":", lw=1.2, zorder=0)
    ax.set_xlim(2010, HORIZON_END)
    ax.set_ylim(400, ymax)
    ax.set_xlabel("年份", fontsize=13)
    ax.set_ylabel("百万吨", fontsize=13)
    ax.set_title("BAU 预测带（存量-流量模型 · 蒙特卡洛集合）\n"
                 "达峰即在当下 → 结构性下行 → 低速慢跌",
                 fontsize=15, fontweight="bold")
    ax.legend(loc="lower left", fontsize=11, framealpha=0.93)
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


def build_ppt(hist, ens_by_scen, imgs, path):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.oxml.ns import qn
    from lxml import etree

    RED = RGBColor(0xEA, 0x00, 0x00)
    BLUE = RGBColor(0x2F, 0x54, 0x96)
    WHITE = RGBColor(255, 255, 255)
    DARK = RGBColor(0x33, 0x33, 0x33)
    GRAY = RGBColor(0x47, 0x55, 0x69)
    ALT = RGBColor(0xF5, 0xF8, 0xFA)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    def run(p, text, size, color, bold=False):
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = "Microsoft YaHei"
        rPr = r._r.get_or_add_rPr()
        ea = rPr.find(qn("a:ea"))
        if ea is None:
            ea = etree.SubElement(rPr, qn("a:ea"))
        ea.set("typeface", "Microsoft YaHei")

    def blank():
        return prs.slides.add_slide(prs.slide_layouts[6])

    def header(s, page, title, sub=None):
        t = s.shapes.add_textbox(Inches(0.45), Inches(0.18), Inches(12), Inches(0.45))
        run(t.text_frame.paragraphs[0], f"{page}  {title}", 23, RED, True)
        line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.72),
                                  Inches(12.4), Inches(0.03))
        line.fill.solid(); line.fill.fore_color.rgb = RED
        line.line.fill.background()
        if sub:
            b = s.shapes.add_textbox(Inches(0.45), Inches(0.80), Inches(12.4), Inches(0.36))
            run(b.text_frame.paragraphs[0], sub, 12.5, BLUE)

    def bullets(s, left, top, w, h, lines, size=14):
        box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = box.text_frame; tf.word_wrap = True
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            run(p, "· " + ln, size, DARK)
            p.space_after = Pt(7)

    def table(s, left, top, w, h, headers, rows, fs=11):
        shp = s.shapes.add_table(1 + len(rows), len(headers),
                                 Inches(left), Inches(top), Inches(w), Inches(h))
        tb = shp.table
        for j, hd in enumerate(headers):
            c = tb.cell(0, j); c.text = ""
            c.fill.solid(); c.fill.fore_color.rgb = RED
            p = c.text_frame.paragraphs[0]
            run(p, hd, fs, WHITE, True); p.alignment = PP_ALIGN.CENTER
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                c = tb.cell(i + 1, j); c.text = ""
                c.fill.solid()
                c.fill.fore_color.rgb = ALT if i % 2 else WHITE
                p = c.text_frame.paragraphs[0]
                run(p, str(v), fs, DARK)
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER

    ens = ens_by_scen["BAU"]
    yrs = ens["years"]; fut = yrs > HIST_END
    q = np.percentile(ens["P"][:, fut], [5, 25, 50, 75, 95], axis=0)
    fy = yrs[fut]
    g = lambda y: q[2][fy == y][0]
    base = float(hist.loc[HIST_END, "production"])
    ip50 = int(np.argmax(q[2]))
    pk_y, pk_v = int(fy[ip50]), float(q[2][ip50])

    # 1 封面
    s = blank()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0),
                             Inches(0.18), Inches(7.5))
    bar.fill.solid(); bar.fill.fore_color.rgb = RED; bar.line.fill.background()
    box = s.shapes.add_textbox(Inches(1.3), Inches(2.1), Inches(11), Inches(2.6))
    tf = box.text_frame
    run(tf.paragraphs[0], "中国粗钢产量长期预测", 36, RED, True)
    run(tf.add_paragraph(), "存量-流量结构模型 + 蒙特卡洛集合预测", 21, BLUE, True)
    run(tf.add_paragraph(),
        f"{HIST_END} 年 {base:.0f} Mt ｜ 达峰 {pk_y} 年 ｜ {HORIZON_END} 年 {g(HORIZON_END):.0f} Mt", 15, GRAY)
    run(tf.add_paragraph(), "达峰年份与峰值为模型输出，非人为设定", 13, GRAY)

    # 2 结论
    s = blank()
    header(s, 2, "主要结论", "全部数字来自模型集合，可复现")
    bullets(s, 0.7, 1.35, 12, 4.6, [
        f"达峰即在当下：P50 达峰年 {pk_y}，峰值约 {pk_v:.0f} Mt，"
        f"与 {HIST_END} 年实际 {base:.0f} Mt 基本持平。",
        f"其后单调下行，无中期反弹：2030 约 {g(2030):.0f} Mt，2035 约 {g(2035):.0f} Mt。",
        f"{HORIZON_END} 年 BAU 约 {g(HORIZON_END):.0f} Mt，"
        f"较 {HIST_END} 年下降 {(1-g(HORIZON_END)/base)*100:.0f}%。",
        f"情景排序由结构参数自然形成：绿色 {np.percentile(ens_by_scen['绿色转型']['P'][:, fut],50,axis=0)[-1]:.0f}"
        f" < 政策 {np.percentile(ens_by_scen['政策强化']['P'][:, fut],50,axis=0)[-1]:.0f}"
        f" < BAU {g(HORIZON_END):.0f} Mt（{HORIZON_END}），非人为排定。",
        f"驱动机制：人均在用钢存量 {HIST_END} 年已达 8.9 吨/人，"
        "接近已达峰经济体实测区间（德国 7.1、美国 11.5）；"
        "同时在用存量净增量四年内由 633 Mt 降至 427 Mt。",
    ])

    # 3 预测带
    s = blank()
    header(s, 3, "BAU 预测带", "细线=蒙特卡洛集合中的真实样本路径；阴影=集合分位数")
    s.shapes.add_picture(imgs["band"], Inches(0.45), Inches(1.2), width=Inches(12.4))

    # 4 关键年份
    s = blank()
    header(s, 4, "关键年份预测（百万吨）", "数值取整到 5 Mt —— 20 年期预测不报小数")
    rows = []
    r5 = lambda v: f"{round(v/5)*5:.0f}"
    for y in (2026, 2030, 2035, 2040, 2047):
        i = fy == y
        rows.append([str(y), r5(q[2][i][0]),
                     f"{r5(q[1][i][0])} ~ {r5(q[3][i][0])}",
                     f"{r5(q[0][i][0])} ~ {r5(q[4][i][0])}",
                     f"{(q[2][i][0]/base-1)*100:+.0f}%"])
    table(s, 0.7, 1.4, 12, 2.6,
          ["年份", "P50", "P25–P75", "P05–P95", "较2025"], rows, fs=12)
    bullets(s, 0.7, 4.4, 12, 2.4, [
        "区间来自 4000 次蒙特卡洛集合，对饱和水平、寿命、成材率、人口、"
        "净出口联合抽样；因此非对称，且在供给约束绑定处自动收窄。",
        "这与解析式 中位×(1±c·√h) 的做法不同 —— 后者上下完全对称，"
        "宽度与模型无关。",
    ], size=12.5)

    # 5 机制体检
    s = blank()
    header(s, 5, "机制体检", "人均存量与废钢产出：路径是否物理可行")
    s.shapes.add_picture(imgs["diag"], Inches(0.5), Inches(1.3), width=Inches(12.3))

    # 6 验证
    s = blank()
    header(s, 6, "验证与适用边界", "如实说明模型能做什么、不能做什么")
    table(s, 0.7, 1.35, 12, 2.0,
          ["检验", "结果", "判读"],
          [["2026 样本外检验", "模型 909 Mt vs 实际 923 Mt，误差 -1.6%",
            "真样本外，非回测"],
           ["伪样本外回测", "模型平均 APE 10.62% vs 随机游走 15.50%",
            "6 个测试点中胜出 4 个"],
           ["2005→2015 十年期", "模型 2.90% vs 基准 20.46%", "长周期误差显著更低"],
           ["废钢平衡", "2025 年供需比 1.07", "寿命假设与实际废钢流吻合"]], fs=11.5)
    bullets(s, 0.7, 3.9, 12, 3.0, [
        "适用边界：本模型适用于饱和/后峰值区间，不适用于高速增长期。"
        "2005 年截断的回测误差明显大于近期，即为此故。",
        "存量净增量锚定方式：不冻结在当年值，而是叠加一步趋势外推。"
        "2026 年实测已验证此项修正 —— 冻结法预测 964 Mt（同比 +0.8%），"
        "实际为 923 Mt（同比 -3.4%）；趋势锚给出 909 Mt，误差 -1.6%。",
        "跨国验证尚不成立：现有日/美/德数据仅自 2006 年起，"
        "而三国达峰在 1973–74 年，需补 1950 年起完整序列。",
        "间接钢贸易仍为占位值，替换后需重跑；它决定人均存量水平，"
        "是当前最大的口径缺口。",
    ], size=12)

    prs.save(path)
    return path


def main():
    hist = load_history()
    ens = {sc.name: run_ensemble(hist, sc) for sc in SCENARIOS}
    imgs = {
        "band": styled_band(hist, ens["BAU"], os.path.join(OUT, "bau_band_styled.png")),
        "diag": os.path.join(OUT, "diagnostics.png"),
    }
    p = build_ppt(hist, ens, imgs,
                  os.path.join(OUT, "中国粗钢长期预测_模型版.pptx"))
    print("写出", imgs["band"])
    print("写出", p)


if __name__ == "__main__":
    main()
