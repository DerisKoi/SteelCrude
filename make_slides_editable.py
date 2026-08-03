# -*- coding: utf-8 -*-
"""
报奖材料：创新4（LNG价格监测预测模型）三张片子 —— 原生形状可编辑版。

全部用 PPT 原生形状绘制，不嵌图片 —— 每个方框、每行文字、每条连线都能在
PowerPoint 里双击直接改，改色、挪位置、调字号都不受限。

=============================================================================
使用前必读
=============================================================================
METRICS 与第三张的大数字里带 [待填] 的，是你们真实工作量的数字，我不代填。
报奖材料的量化指标要经得起答辩追问，编造的数字风险全在送审方。
改完这个字典重跑即可；某项确实没有就整行删掉，版面自动收拢。

METRICS["蒙特卡洛仿真"] 是本仓库粗钢模型的实测值，已填，可直接用。

第三张的链路图是**结构示意**，不是真实轨迹渲染，片上已标注。
若要用真实轨迹出图，把轨迹数据给我，按真数据渲染并标注样本量。
=============================================================================
"""

from __future__ import annotations

import os
import random

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "slides")
os.makedirs(OUT, exist_ok=True)

RED = RGBColor(0xEA, 0x00, 0x00)
BLUE = RGBColor(0x2F, 0x54, 0x96)
TEAL = RGBColor(0x00, 0x99, 0xA8)
NAVY = RGBColor(0x00, 0x52, 0x78)
ORANGE = RGBColor(0xE8, 0x77, 0x22)
GREEN = RGBColor(0x46, 0x87, 0x3A)
PURPLE = RGBColor(0x6C, 0x5C, 0xE7)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(0x33, 0x33, 0x33)
GRAY = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x99, 0x99, 0x99)
LIGHT = RGBColor(0xDD, 0xDD, 0xDD)
PANEL = RGBColor(0xF5, 0xF8, 0xFA)
PANEL_EDGE = RGBColor(0xE0, 0xE6, 0xEB)

METRICS = {
    "数据采集": (TEAL, [
        ("遥感影像", "[待填]", "景", "覆盖接收站 / 液厂 / 储罐区"),
        ("槽车轨迹", "[待填]", "万条", "GPS 原始点 [待填] 亿"),
        ("监测点位", "[待填]", "个", "接收站+液厂+加气站+终端"),
        ("时间跨度", "[待填]", "年", "日频连续监测"),
    ]),
    "智能识别": (NAVY, [
        ("目标检测模型", "[待填]", "", "储罐 / 槽车 / 装卸区"),
        ("轨迹分类模型", "[待填]", "", "起讫点判别与链路还原"),
        ("标注样本量", "[待填]", "万", "人工核验样本"),
        ("识别准确率", "[待填]", "%", "人工抽检复核"),
    ]),
    "算力投入": (ORANGE, [
        ("GPU 卡时", "[待填]", "卡时", "训练 + 推理累计"),
        ("训练轮次", "[待填]", "轮", "含超参搜索"),
        ("模型参数量", "[待填]", "M", ""),
        ("单次全量推理", "[待填]", "小时", ""),
    ]),
    "蒙特卡洛仿真": (PURPLE, [
        ("仿真路径总数", "13,200", "条", "主预测 12,000 + 回测 1,200"),
        ("随机参数维度", "6", "维", "饱和/寿命/成材率/人口/出口/锚点"),
        ("存量-报废轨迹", "495", "条", "99 年度世代 × 5 用钢部门"),
        ("卷积运算量", "5,880", "万次", "世代存活函数逐年卷积"),
    ]),
}

PIPELINE = [
    ("多源数据采集", ["遥感影像", "槽车 GPS", "企业报价"], TEAL),
    ("机器视觉识别", ["储罐目标检测", "槽车轨迹分类", "装卸事件判别"], NAVY),
    ("轨迹聚合还原", ["起讫点匹配", "运输链重建", "运距计算"], ORANGE),
    ("特征工程", ["供需平衡", "市场情绪", "突发事件", "行业景气"], GREEN),
    ("价格模型", ["深度学习架构", "注意力机制", "因果归因"], PURPLE),
    ("监测与预测", ["送到价监测", "价格预测带", "情景推演"], RED),
]


def set_run(p, text, size, color, bold=False):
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
    return r


def textbox(s, x, y, w, h, lines, align=PP_ALIGN.LEFT):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, (t, sz, c, b) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        set_run(p, t, sz, c, b)
        p.alignment = align
        p.space_after = Pt(2)
    return box


def rect(s, x, y, w, h, fill, line_c=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line_c is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_c
        sh.line.width = Pt(1.5)
    if adj is not None:
        try:
            sh.adjustments[0] = adj
        except Exception:
            pass
    sh.text_frame.word_wrap = True
    return sh


def connector(s, x1, y1, x2, y2, color, width=0.75):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                               Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def centered(shape, text, size, color, bold=True):
    tf = shape.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    set_run(p, text, size, color, bold)
    p.alignment = PP_ALIGN.CENTER


def page(prs, title, sub, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    textbox(s, 0, 0.22, 13.333, 0.6, [(title, 30, RED, True)], PP_ALIGN.CENTER)
    rect(s, 0.5, 0.92, 12.3, 0.028, RED, shape=MSO_SHAPE.RECTANGLE)
    textbox(s, 0.6, 1.0, 12, 0.42, [(sub, 17, BLUE, True)])
    textbox(s, 12.4, 7.02, 0.7, 0.3, [(str(page_no), 11, GRAY, False)], PP_ALIGN.RIGHT)
    return s


def note_band(s, y, h, title, body):
    rect(s, 0.45, y, 12.44, h, PANEL, PANEL_EDGE)
    textbox(s, 0.65, y + 0.08, 12.0, h - 0.1,
            [(title, 13, BLUE, True), (body, 12, DARK, False)])


# ---------- 片 1 ----------
def slide_pipeline(prs):
    s = page(prs, "七、研究形成的理论和技术", "创新4：LNG价格监测预测模型", 30)
    textbox(s, 0.6, 1.5, 12.2, 0.9, [
        ("• 以机器视觉为核心，通过遥感影像目标识别与槽车轨迹智能聚合，"
         "还原 LNG 从液源到终端的完整运输链，构建送到价监测模型；", 13.5, DARK, False),
        ("• 在此基础上融合供需平衡、市场情绪、突发事件、行业景气等多维因子，"
         "以深度学习架构构建送到价预测模型。", 13.5, DARK, False),
    ])

    w, h, gap = 1.93, 3.05, 0.14
    for i, (title, items, color) in enumerate(PIPELINE):
        x = 0.45 + i * (w + gap)
        rect(s, x, 2.5, w, h, WHITE, color)
        centered(rect(s, x, 2.5, w, 0.46, color, shape=MSO_SHAPE.RECTANGLE),
                 title, 12, WHITE)
        textbox(s, x + 0.08, 3.06, w - 0.16, h - 0.62,
                [("· " + it, 10.5, DARK, False) for it in items])
        if i < len(PIPELINE) - 1:
            rect(s, x + w + 0.005, 3.85, gap - 0.01, 0.26, MUTED,
                 shape=MSO_SHAPE.RIGHT_ARROW)

    note_band(s, 5.85, 1.0, "技术要点",
              "机器视觉替代人工采价：从「点上报价」升级为「面上实测」，覆盖范围与更新"
              "频率不再受人工填报能力约束；轨迹聚合使运距与流向可量化，"
              "送到价首次具备可核查的空间口径。")


# ---------- 片 2 ----------
def slide_workload(prs):
    s = page(prs, "七、研究形成的理论和技术", "创新4（续）：工作量与算力投入", 31)
    textbox(s, 0.6, 1.48, 12.2, 0.4, [
        ("本项工作的复杂度集中在三处：多源异构数据的规模、视觉识别模型的训练与推理"
         "开销、以及长周期情景仿真的计算量。", 13.5, DARK, False)])

    w, gap = 3.03, 0.17
    for i, (key, (color, items)) in enumerate(METRICS.items()):
        x = 0.45 + i * (w + gap)
        rect(s, x, 2.0, w, 4.05, WHITE, color)
        centered(rect(s, x, 2.0, w, 0.5, color, shape=MSO_SHAPE.RECTANGLE),
                 key, 13.5, WHITE)
        for j, (name, val, unit, note) in enumerate(items):
            y = 2.62 + j * 0.86
            textbox(s, x + 0.14, y, w - 0.28, 0.24, [(name, 10, GRAY, False)])
            vb = s.shapes.add_textbox(Inches(x + 0.14), Inches(y + 0.2),
                                      Inches(w - 0.28), Inches(0.34))
            vb.text_frame.word_wrap = True
            p = vb.text_frame.paragraphs[0]
            set_run(p, val, 18, color, True)
            if unit:
                set_run(p, " " + unit, 11, color, False)
            if note:
                textbox(s, x + 0.14, y + 0.55, w - 0.28, 0.24,
                        [(note, 8.5, MUTED, False)])

    note_band(s, 6.2, 0.92, "复杂度说明",
              "视觉识别需对全量影像逐景推理并经人工核验闭环；轨迹聚合需在海量 GPS 点中"
              "还原运输链，属图匹配问题；长周期预测采用蒙特卡洛集合而非单一路径，"
              "在 6 维参数空间上进行万次量级仿真以给出可信区间。")


# ---------- 片 3 ----------
def slide_datascale(prs):
    s = page(prs, "七、研究形成的理论和技术", "创新4（续）：多源数据采集规模", 32)
    textbox(s, 0.6, 1.48, 12.2, 0.4, [
        ("覆盖「液源—中转—终端」全链条：由遥感影像识别液源与储罐，"
         "由槽车轨迹还原每一条运输链路，实现送到价的空间可核查。", 13.5, DARK, False)])

    rect(s, 0.45, 2.0, 7.9, 4.45, WHITE, LIGHT)
    textbox(s, 0.65, 2.08, 7.5, 0.3, [("运输链路结构示意", 13, BLUE, True)])
    textbox(s, 0.65, 2.38, 7.5, 0.26,
            [("示意图，非真实轨迹渲染；真实轨迹出图需用采集数据", 9, MUTED, False)])

    rnd = random.Random(7)
    src = [(1.05, 3.05 + i * 0.62) for i in range(5)]
    mid = [(3.95, 2.98 + i * 0.76) for i in range(4)]
    dst = [(7.05, 2.88 + i * 0.50) for i in range(7)]

    for sx, sy in src:
        for mx, my in mid:
            if rnd.random() < 0.75:
                connector(s, sx + 0.42, sy + 0.14, mx, my + 0.13,
                          RGBColor(0xB8, 0xCC, 0xDD))
    for mx, my in mid:
        for dx, dy in dst:
            if rnd.random() < 0.62:
                connector(s, mx + 0.62, my + 0.13, dx, dy + 0.11,
                          RGBColor(0xE2, 0xC8, 0xAE))

    for x, y in src:
        rect(s, x, y, 0.42, 0.28, TEAL, shape=MSO_SHAPE.OVAL)
    for x, y in mid:
        rect(s, x, y, 0.62, 0.26, ORANGE)
    for x, y in dst:
        rect(s, x, y, 0.5, 0.24, NAVY, shape=MSO_SHAPE.RECTANGLE)

    for x, name, sub, c in [(0.55, "液源", "接收站 / 液厂", TEAL),
                            (3.45, "中转 / 加气站", "槽车轨迹聚合", ORANGE),
                            (6.50, "终端用户", "工厂 / 电厂 / 城燃", NAVY)]:
        textbox(s, x, 6.0, 1.7, 0.28, [(name, 11, c, True)], PP_ALIGN.CENTER)
        textbox(s, x, 6.25, 1.7, 0.26, [(sub, 9, GRAY, False)], PP_ALIGN.CENTER)

    rect(s, 8.55, 2.0, 4.34, 4.45, WHITE, LIGHT)
    textbox(s, 8.75, 2.08, 4.0, 0.3, [("数据资产规模", 13, BLUE, True)])
    big = [("槽车轨迹", "[待填]", "万条", TEAL),
           ("GPS 轨迹点", "[待填]", "亿个", NAVY),
           ("遥感影像", "[待填]", "景", ORANGE),
           ("监测点位", "[待填]", "个", GREEN),
           ("日均新增", "[待填]", "条/日", PURPLE)]
    for i, (name, val, unit, color) in enumerate(big):
        y = 2.55 + i * 0.76
        rect(s, 8.75, y, 0.055, 0.55, color, shape=MSO_SHAPE.RECTANGLE)
        textbox(s, 8.92, y - 0.03, 3.9, 0.26, [(name, 10, GRAY, False)])
        vb = s.shapes.add_textbox(Inches(8.92), Inches(y + 0.16),
                                  Inches(3.9), Inches(0.36))
        p = vb.text_frame.paragraphs[0]
        set_run(p, val, 19, color, True)
        set_run(p, " " + unit, 11, color, False)

    note_band(s, 6.6, 0.55, "采集难点",
              "轨迹数据源异构、采样率不一、存在断点与漂移，需先清洗与地图匹配，"
              "再按时空邻近性聚类还原运输链。")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide_pipeline(prs)
    slide_workload(prs)
    slide_datascale(prs)
    p = os.path.join(OUT, "创新4_LNG模型_可编辑版.pptx")
    prs.save(p)
    print("写出", p)
    print("  全部原生形状，PowerPoint 中可直接改文字 / 颜色 / 位置")
    print("\n[!] 标 [待填] 的数字需替换为真实值")
    print("[!] 第三张链路图为结构示意；要真实轨迹渲染请提供轨迹数据")


if __name__ == "__main__":
    main()
