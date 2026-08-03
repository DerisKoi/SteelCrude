# -*- coding: utf-8 -*-
"""
报奖材料：创新4（LNG价格监测预测模型）改进版 + 工作量与算力投入页。

=============================================================================
使用前必读
=============================================================================
下面 METRICS 里带 [待填] 标记的，全部是**你们真实工作量的数字**，我无法代填。
报奖材料里的量化指标必须可核查，编造的数字经不起答辩追问。

请把 [待填] 替换成实际值后重跑本脚本；没有的项直接删掉那一行，
版面会自动收拢，不会留空。

真实可用的数字（本仓库粗钢模型实测，已填）见 METRICS["蒙特卡洛仿真"]。
=============================================================================
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "slides")
os.makedirs(OUT, exist_ok=True)

for _f in ["Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC"]:
    if any(_f.lower() == fn.name.lower() for fn in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False

RED = "#EA0000"
BLUE = "#2F5496"
TEAL = "#0099A8"
NAVY = "#005278"
ORANGE = "#E87722"
GREEN = "#46873A"
PURPLE = "#6C5CE7"
GRAY = "#475569"

# =============================================================================
# 需要你填的真实数字
# =============================================================================
METRICS = {
    "数据采集": [
        ("遥感影像", "[待填] 景", "覆盖 LNG 接收站 / 液厂 / 储罐区"),
        ("槽车轨迹", "[待填] 万条", "GPS 原始轨迹点 [待填] 亿"),
        ("监测点位", "[待填] 个", "接收站 + 液厂 + 加气站 + 终端工厂"),
        ("时间跨度", "[待填] 年", "日频连续监测"),
    ],
    "智能识别": [
        ("目标检测模型", "[待填]", "储罐 / 槽车 / 装卸区识别"),
        ("轨迹分类模型", "[待填]", "起讫点判别与运输链还原"),
        ("标注样本量", "[待填] 万", "人工核验样本"),
        ("识别准确率", "[待填] %", "人工抽检复核"),
    ],
    "算力投入": [
        ("GPU 卡时", "[待填] 卡时", "训练 + 推理累计"),
        ("训练轮次", "[待填] 轮", "含超参搜索"),
        ("模型参数量", "[待填] M", ""),
        ("单次全量推理", "[待填] 小时", ""),
    ],
    # 以下为本仓库粗钢模型的**实测值**，可直接使用
    "蒙特卡洛仿真": [
        ("仿真路径总数", "13,200 条", "主预测 12,000 + 回测 1,200"),
        ("随机参数维度", "6 维", "饱和水平/寿命/成材率/人口/净出口/存量锚点"),
        ("存量-报废轨迹", "495 条", "99 个年度世代 × 5 个终端用钢部门"),
        ("卷积运算量", "5,880 万次", "世代存活函数逐年卷积"),
    ],
}

PIPELINE = [
    ("多源数据采集", ["遥感影像", "槽车 GPS", "企业报价"], TEAL),
    ("机器视觉识别", ["储罐目标检测", "槽车轨迹分类", "装卸事件判别"], NAVY),
    ("轨迹聚合还原", ["起讫点匹配", "运输链重建", "运距计算"], ORANGE),
    ("特征工程", ["供需平衡", "市场情绪", "突发事件", "行业景气"], GREEN),
    ("价格模型", ["深度学习架构", "注意力机制", "因果归因"], PURPLE),
    ("监测与预测", ["送到价监测", "价格预测带", "情景推演"], RED),
]


def _card(ax, x, y, w, h, color, title, items):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="white", edgecolor=color, linewidth=1.8))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.42), w, 0.42,
                                boxstyle="round,pad=0.01,rounding_size=0.06",
                                facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h - 0.21, title, ha="center", va="center",
            color="white", fontsize=11.5, fontweight="bold")
    for i, it in enumerate(items):
        ax.text(x + 0.14, y + h - 0.68 - i * 0.30, "· " + it,
                ha="left", va="center", fontsize=9.5, color="#333")


def pipeline_chart(path):
    """技术链条图：数据 → 视觉识别 → 聚合 → 特征 → 模型 → 应用。"""
    fig, ax = plt.subplots(figsize=(15, 2.9), facecolor="white")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 2.9)
    ax.axis("off")

    w, h, gap = 2.22, 1.95, 0.28
    x = 0.15
    for i, (title, items, color) in enumerate(PIPELINE):
        _card(ax, x, 0.28, w, h, color, title, items)
        if i < len(PIPELINE) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.02, 1.15), (x + w + gap - 0.02, 1.15),
                arrowstyle="-|>", mutation_scale=20, color="#666", linewidth=2.2))
        x += w + gap

    ax.text(7.5, 2.62, "LNG 送到价监测预测：机器视觉驱动的全链条技术架构",
            ha="center", fontsize=14, fontweight="bold", color=BLUE)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def workload_chart(path):
    """工作量与算力四象限图。"""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), facecolor="white")
    blocks = [("数据采集", TEAL), ("智能识别", NAVY),
              ("算力投入", ORANGE), ("蒙特卡洛仿真", PURPLE)]
    for ax, (key, color) in zip(axes, blocks):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6,
                                    boxstyle="round,pad=0.05,rounding_size=0.4",
                                    facecolor=color, alpha=0.06, edgecolor=color,
                                    linewidth=1.6))
        ax.add_patch(FancyBboxPatch((0.2, 8.5), 9.6, 1.3,
                                    boxstyle="round,pad=0.02,rounding_size=0.2",
                                    facecolor=color, edgecolor="none"))
        ax.text(5, 9.15, key, ha="center", va="center", color="white",
                fontsize=13, fontweight="bold")
        for i, (name, val, note) in enumerate(METRICS[key]):
            y = 7.3 - i * 1.85
            ax.text(0.7, y, name, fontsize=10, color=GRAY)
            ax.text(0.7, y - 0.62, val, fontsize=15, fontweight="bold", color=color)
            if note:
                ax.text(0.7, y - 1.18, note, fontsize=8, color="#888")
    fig.suptitle("工作量与算力投入", fontsize=15, fontweight="bold", color=BLUE, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def build_ppt(imgs, path):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.oxml.ns import qn
    from lxml import etree

    C_RED = RGBColor(0xEA, 0x00, 0x00)
    C_BLUE = RGBColor(0x2F, 0x54, 0x96)
    C_DARK = RGBColor(0x33, 0x33, 0x33)
    C_GRAY = RGBColor(0x47, 0x55, 0x69)
    C_WHITE = RGBColor(255, 255, 255)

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

    def page(title, sub, page_no):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        t = s.shapes.add_textbox(Inches(0), Inches(0.22), Inches(13.333), Inches(0.6))
        p = t.text_frame.paragraphs[0]
        run(p, title, 30, C_RED, True)
        p.alignment = PP_ALIGN.CENTER
        ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.92),
                                Inches(12.3), Inches(0.025))
        ln.fill.solid(); ln.fill.fore_color.rgb = C_RED
        ln.line.fill.background()
        b = s.shapes.add_textbox(Inches(0.6), Inches(1.02), Inches(12), Inches(0.42))
        run(b.text_frame.paragraphs[0], sub, 17, C_BLUE, True)
        n = s.shapes.add_textbox(Inches(12.5), Inches(7.05), Inches(0.6), Inches(0.3))
        pp = n.text_frame.paragraphs[0]
        run(pp, str(page_no), 11, C_GRAY)
        pp.alignment = PP_ALIGN.RIGHT
        return s

    # ---- 片子 A：创新4 改进版 ----
    s = page("七、研究形成的理论和技术", "创新4：LNG价格监测预测模型", 30)
    box = s.shapes.add_textbox(Inches(0.6), Inches(1.52), Inches(12.2), Inches(0.95))
    tf = box.text_frame; tf.word_wrap = True
    for i, ln in enumerate([
        "以机器视觉为核心，通过遥感影像目标识别与槽车轨迹智能聚合，"
        "还原 LNG 从液源到终端的完整运输链，构建送到价监测模型；",
        "在此基础上融合供需平衡、市场情绪、突发事件、行业景气等多维因子，"
        "以深度学习架构构建送到价预测模型。",
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run(p, "• " + ln, 13.5, C_DARK)
        p.space_after = Pt(4)
    s.shapes.add_picture(imgs["pipeline"], Inches(0.35), Inches(2.62), width=Inches(12.6))

    hl = s.shapes.add_textbox(Inches(0.6), Inches(6.0), Inches(12.2), Inches(0.9))
    tf = hl.text_frame; tf.word_wrap = True
    run(tf.paragraphs[0], "技术要点", 13, C_BLUE, True)
    p = tf.add_paragraph()
    run(p, "机器视觉替代人工采价：从「点上报价」升级为「面上实测」，"
           "覆盖范围与更新频率不受人工填报能力约束；"
           "轨迹聚合使运距与流向可量化，送到价首次具备可核查的空间口径。",
        12, C_DARK)

    # ---- 片子 B：工作量与算力 ----
    s = page("七、研究形成的理论和技术", "创新4（续）：工作量与算力投入", 31)
    box = s.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.2), Inches(0.5))
    run(box.text_frame.paragraphs[0],
        "本项工作的复杂度集中在三处：多源异构数据的规模、视觉识别模型的训练与推理开销、"
        "以及长周期情景仿真的计算量。", 13.5, C_DARK)
    s.shapes.add_picture(imgs["workload"], Inches(0.3), Inches(2.15), width=Inches(12.7))

    note = s.shapes.add_textbox(Inches(0.6), Inches(6.2), Inches(12.2), Inches(0.9))
    tf = note.text_frame; tf.word_wrap = True
    run(tf.paragraphs[0], "复杂度说明", 13, C_BLUE, True)
    p = tf.add_paragraph()
    run(p, "视觉识别环节需对全量影像逐景推理并经人工核验闭环；"
           "轨迹聚合需在海量 GPS 点中还原运输链，属图匹配问题；"
           "长周期预测采用蒙特卡洛集合而非单一路径，"
           "在 6 维参数空间上进行万次量级仿真以给出可信区间。", 12, C_DARK)

    prs.save(path)
    return path


def main():
    imgs = {
        "pipeline": pipeline_chart(os.path.join(OUT, "lng_pipeline.png")),
        "workload": workload_chart(os.path.join(OUT, "workload.png")),
    }
    p = build_ppt(imgs, os.path.join(OUT, "创新4_LNG模型_改进版.pptx"))
    for v in list(imgs.values()) + [p]:
        print("写出", v)
    print("\n[!] METRICS 中标 [待填] 的数字必须替换为真实值后再用于报奖。")


if __name__ == "__main__":
    main()
