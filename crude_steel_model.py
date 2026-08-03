# -*- coding: utf-8 -*-
"""
中国粗钢产量长期预测：存量-流量（stock-flow）结构模型 + 蒙特卡洛集合预测

这是对现有 "Prophet 风格 + 叙事校准" 做法的替代参考实现。核心差别：

  1. 峰值年份、峰值水平、达峰后的下降速度都是模型的**输出**，不是输入的锚点。
  2. 预测带来自参数与驱动变量不确定性的蒙特卡洛集合（P50 = 集合中位数），
     不是 `band = (0.03 + 0.05*t) * y` 这种拍出来的百分比。
  3. 报废钢（scrap）供给由历史消费的寿命分布内生给出，因此电炉占比上限
     是被算出来的，不是外生假设的。
  4. 主观判断走 `JUDGMENT_OVERLAY` 单独通道，模型值与对外值同时保留，
     两者之差可审计。

模型骨架（Pauliuk et al. 2013 "Steel all over the world" 一类的存量饱和框架）：

    人均在用钢存量  s_t = s* / (1 + exp(-k (t - t0)))        # 饱和曲线
    在用存量        S_t = s_t * N_t                           # N = 人口
    报废量          D_t = Σ_v A_v * w(t - v)                  # w = 分部门 Weibull
    入库量          A_t = ΔS_t + D_t
    表观消费        C_t = A_t / η                             # η = 制造成材率
    粗钢产量        P_t = C_t + X_t                           # X = 净出口(粗钢当量)
    供给可行域      P_t = min(P_t, Capacity_t * u_max_t)

运行：
    python crude_steel_model.py
产出：
    outputs/steel_forecast_tidy.csv   <- 唯一事实源，PPT/Excel/图表都从这里读
    outputs/steel_diagnostics.csv     <- 人均存量、报废量、电炉上限等体检指标
    outputs/steel_backtest.csv        <- 回测结果
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# 存量核算起点。取 1949 而非 1980: 1949 年产量仅 0.16 Mt, 建国前累积在用钢存量
# 相对今天可忽略, 因此可令 s0 = 0, 直接消掉"基年存量"这个原本要拍脑袋的自由参数。
BASE_YEAR = 1949
INITIAL_STOCK = 0.0       # Mt
HIST_END = 2025
HORIZON_END = 2047
N_DRAWS = 4000
RNG_SEED = 20260731


# =============================================================================
# 0. 数据
# =============================================================================
# !!! 占位数据 !!! 下面的序列是按公开量级填的示意值，**必须**换成正式口径
# （粗钢产量：国家统计局 / worldsteel；净出口：海关钢材进出口折粗钢当量；
#   人口：国家统计局 + 联合国 WPP 中方案）。
# 换数据的方式：把同名 CSV 放进 data/ 目录，loader 会优先读它。
DATA_IS_PLACEHOLDER = True

_PROD_PLACEHOLDER = {
    # 1949-1978: 建国后至改革开放前, 量级很小, 对 2025 年存量影响 <2%
    1949: 0.16, 1952: 1.35, 1957: 5.35, 1960: 18.66, 1962: 6.67,
    1965: 12.23, 1970: 17.79, 1975: 23.90, 1978: 31.78,
    1980: 37.1, 1985: 46.8, 1990: 66.3, 1995: 95.4, 2000: 128.5,
    2001: 151.6, 2002: 182.4, 2003: 222.3, 2004: 272.8, 2005: 353.2,
    2006: 421.0, 2007: 489.7, 2008: 512.3, 2009: 577.1, 2010: 638.7,
    2011: 701.9, 2012: 731.0, 2013: 822.0, 2014: 822.7, 2015: 803.8,
    2016: 807.6, 2017: 870.9, 2018: 928.3, 2019: 995.4, 2020: 1064.8,
    2021: 1035.0, 2022: 1018.0, 2023: 1019.1, 2024: 1005.1, 2025: 960.8,
}

_NETEXP_PLACEHOLDER = {          # 粗钢当量净出口，Mt，负数=净进口
    1949: -0.1, 1960: -2.0, 1970: -3.0, 1978: -5.0,
    1980: -5.0, 1990: -8.0, 2000: -15.0, 2005: 5.0, 2006: 25.0,
    2007: 45.0, 2008: 35.0, 2009: -5.0, 2010: 25.0, 2011: 30.0,
    2012: 35.0, 2013: 45.0, 2014: 75.0, 2015: 100.0, 2016: 95.0,
    2017: 65.0, 2018: 55.0, 2019: 45.0, 2020: 15.0, 2021: 45.0,
    2022: 50.0, 2023: 75.0, 2024: 100.0, 2025: 95.0,
}

# 间接贸易：汽车/船舶/机械/家电/集装箱等成品中所含的钢，折粗钢当量净出口。
# 漏掉这一项会系统性**高估**出口制造业大国的在用钢存量 —— 跨国验证里韩国算出
# 24.2 吨/人、日本 16.7 吨/人（均高于任何合理饱和水平）就是这个原因造成的。
# 中国近年间接钢净出口约 100+ Mt/年，量级与直接出口相当，不能忽略。
_INDIRECT_PLACEHOLDER = {        # 粗钢当量间接净出口，Mt
    1949: 0.0, 1980: 0.0, 1990: 1.0, 1995: 3.0, 2000: 5.0, 2005: 25.0,
    2010: 60.0, 2015: 85.0, 2020: 105.0, 2022: 120.0, 2024: 130.0,
    2025: 128.0,
}

_POP_PLACEHOLDER = {             # 百万人
    1949: 541.7, 1955: 614.6, 1960: 662.1, 1965: 725.4,
    1970: 829.9, 1975: 924.2,
    1980: 987.0, 1990: 1143.0, 2000: 1262.6, 2010: 1340.9, 2015: 1374.6,
    2020: 1411.0, 2021: 1412.6, 2022: 1412.2, 2023: 1409.7, 2024: 1408.0,
    2025: 1405.0, 2030: 1391.0, 2035: 1366.0, 2040: 1331.0,
    2045: 1287.0, 2047: 1268.0, 2050: 1240.0,
}


def _interp_series(sparse: dict, y0: int, y1: int, name: str) -> pd.Series:
    yrs = np.arange(y0, y1 + 1)
    kx = np.array(sorted(sparse))
    kv = np.array([sparse[k] for k in kx], dtype=float)
    return pd.Series(np.interp(yrs, kx, kv), index=yrs, name=name)


def load_history() -> pd.DataFrame:
    """优先读 data/*.csv（列: year,value），缺失时回落到占位数据。"""
    def _load(fn: str, placeholder: dict, name: str, y1: int) -> pd.Series:
        path = os.path.join(HERE, "data", fn)
        if os.path.exists(path):
            df = pd.read_csv(path)
            s = pd.Series(df["value"].values, index=df["year"].astype(int).values, name=name)
            return s.reindex(range(BASE_YEAR, y1 + 1)).interpolate()
        return _interp_series(placeholder, BASE_YEAR, y1, name)

    prod = _load("production_mt.csv", _PROD_PLACEHOLDER, "production", HIST_END)
    netx = _load("net_exports_mt.csv", _NETEXP_PLACEHOLDER, "net_exports", HIST_END)
    ind = _load("indirect_net_exports_mt.csv", _INDIRECT_PLACEHOLDER,
                "indirect_net_exports", HIST_END)
    pop = _load("population_mn.csv", _POP_PLACEHOLDER, "population", HORIZON_END)

    df = pd.DataFrame({"production": prod, "net_exports": netx,
                       "indirect_net_exports": ind}).join(pop)
    # 存量核算看的是**留在国内**的钢: 直接净出口 + 间接净出口都要扣掉
    df["net_exports_total"] = df["net_exports"] + df["indirect_net_exports"]
    df.index.name = "year"
    if DATA_IS_PLACEHOLDER and not os.path.isdir(os.path.join(HERE, "data")):
        print("[WARN] 使用占位历史数据，结论不可对外引用。请把正式序列放到 "
              f"{os.path.join(HERE, 'data')}/ 下。")
    return df


# =============================================================================
# 1. 参数与情景
# =============================================================================
@dataclass(frozen=True)
class Sector:
    name: str
    share: float          # 入库量占比
    mean_life: float      # 平均寿命(年)
    shape: float          # Weibull 形状参数


DEFAULT_SECTORS = (
    Sector("建筑与基建", 0.55, 40.0, 2.5),
    Sector("机械设备", 0.19, 25.0, 2.0),
    Sector("汽车", 0.07, 15.0, 3.0),
    Sector("家电金属制品", 0.10, 12.0, 2.5),
    Sector("其他(造船/能源/容器)", 0.09, 20.0, 2.0),
)


@dataclass(frozen=True)
class Scenario:
    """情景之间只差**结构参数**，不差手画的路径形状。"""
    name: str
    # 人均在用钢存量饱和水平 (吨/人) 的先验
    s_star_mean: float
    s_star_sd: float
    # 净出口(直接+间接合计, 粗钢当量): 到 term_year 线性收敛到 term_level,
    # 其后按 decay 衰减。注意这是**合计**口径, 2025 年约 220 Mt。
    netexp_term_level: float
    netexp_term_sd: float
    netexp_term_year: int = 2035
    netexp_decay: float = 0.97
    # 供给约束
    capacity_2025: float = 1150.0      # Mt 粗钢产能
    capacity_cagr: float = -0.004      # 产能置换下的净变动
    util_max: float = 0.90
    # 碳约束: 长流程(BF-BOF)可用产能到 2047 年的收缩系数, 1.0 = 无额外约束。
    # 注意只约束长流程; 短流程(EAF)另由废钢供给与产能上限决定。
    bf_cap_2047: float = 1.0
    bf_share_2025: float = 0.90        # 2025 年长流程占比
    eaf_share_max: float = 0.60        # 短流程产能占比上限(电力/成本可行性)
    scrap_recovery: float = 0.85       # 报废钢回收率
    # 制造成材率
    yield_mean: float = 0.93
    yield_sd: float = 0.02
    sectors: tuple = DEFAULT_SECTORS


# s* 先验是整个模型**最重要**的一个假设, 长期路径对它极度敏感 —— 请在评审时
# 优先质疑这三个数, 而不是质疑曲线形状。跨国参照 (人均在用钢存量饱和水平):
#   日本 ~13 t/cap, 美国 ~12 t/cap, 德国 ~13 t/cap, 韩国 ~14 t/cap。
# 中国基建占比更高, 取值可略高于该区间, 但显著高于 15 需要单独论证。
SCENARIOS = [
    # BAU: 基建密集型经济体的偏高饱和水平, 出口温和回落
    Scenario("BAU", s_star_mean=13.5, s_star_sd=1.5,
             netexp_term_level=150.0, netexp_term_sd=45.0),
    # 政策强化: 产能置换更严 + 出口约束(反倾销/CBAM)更紧
    Scenario("政策强化", s_star_mean=12.5, s_star_sd=1.4,
             netexp_term_level=95.0, netexp_term_sd=40.0,
             capacity_cagr=-0.009, util_max=0.86),
    # 绿色转型: 材料效率(轻量化/长寿命设计)压低饱和存量 + 长流程碳约束
    Scenario("绿色转型", s_star_mean=11.5, s_star_sd=1.3,
             netexp_term_level=70.0, netexp_term_sd=35.0,
             capacity_cagr=-0.012, util_max=0.84, bf_cap_2047=0.55),
]


# =============================================================================
# 2. 存量核算
# =============================================================================
def _weibull_discard_kernel(mean_life: float, shape: float, max_age: int) -> np.ndarray:
    """离散化 Weibull 报废核: kernel[a] = 第 a 年报废的份额。"""
    lam = mean_life / math.gamma(1.0 + 1.0 / shape)
    ages = np.arange(0, max_age + 1, dtype=float)
    cdf = 1.0 - np.exp(-((ages / lam) ** shape))
    k = np.diff(np.concatenate([[0.0], cdf]))
    return k / max(k.sum(), 1e-12)


def build_kernel(sectors, life_mult: float, max_age: int) -> np.ndarray:
    """分部门核加权合成为单一报废核。"""
    k = np.zeros(max_age + 1)
    for sec in sectors:
        k += sec.share * _weibull_discard_kernel(sec.mean_life * life_mult, sec.shape, max_age)
    return k / max(k.sum(), 1e-12)


def roll_stock(additions: np.ndarray, kernel: np.ndarray, s0: float):
    """给定逐年入库量, 递推报废量与在用存量。"""
    n = len(additions)
    discards = np.zeros(n)
    stock = np.zeros(n)
    prev = s0
    for t in range(n):
        lo = max(0, t - len(kernel) + 1)
        ages = t - np.arange(lo, t + 1)
        discards[t] = float(np.dot(additions[lo:t + 1], kernel[ages]))
        stock[t] = prev + additions[t] - discards[t]
        prev = stock[t]
    return stock, discards


def historical_stock(hist: pd.DataFrame, sectors, yield_eff: float,
                     life_mult: float = 1.0, s0: float = INITIAL_STOCK):
    """由历史表观消费反推在用存量路径。"""
    cons = (hist["production"] - hist["net_exports_total"]).values
    additions = np.maximum(cons * yield_eff, 0.0)
    kernel = build_kernel(sectors, life_mult, max_age=100)
    stock, discards = roll_stock(additions, kernel, s0)
    return stock, discards, kernel


# =============================================================================
# 3. 饱和曲线标定
# =============================================================================
# 重要: 直接对 s(t) 做三参数 logistic 最小二乘拟合是**不可行**的 ——
# 中国人均在用钢存量仍处在曲线陡峭段, s* 在样本内不可识别 (网格搜索会一路
# 顶到上界)。而且我们真正要的是流量 ΔS, 对存量拟合的微小水平误差在求差分后
# 会被放大成巨大的流量误差 (早期版本回测 APE 达 75%, 差于随机游走基准)。
#
# 因此改为: s* 由**先验**给定 (跨国证据), 再用两个恒等式把 k 和 t0 定死:
#   1) 斜率锚定 k :  logistic 满足 ds/dt = k·s·(1 - s/s*)
#                    在末点 T 处令其等于近 window 年的实际平均增量:
#                    k = ds_obs / (s_T·(1 - s_T/s*))
#   2) 水平锚定 t0:  令 s(T) = s_obs(T)
#                    -> t0 = T + ln(s*/s_obs(T) - 1) / k
#
# 两个锚点缺一不可。早期版本只锚水平、k 取近 10 年各年增量的平均, 结果预测
# 首年产量比末年实际**跳升 75 Mt** —— 因为 2025 年产量实际在下滑, 而 10 年
# 平均增速远高于当期。只有把斜率也锚在末点, 起点才真正连续。

def calibrate_curve(years: np.ndarray, stock: np.ndarray, pop_hist: np.ndarray,
                    pop_next: float, s_star: float, window: int = 5,
                    dS_mult: float = 1.0) -> dict:
    """
    给定 s* 先验, 同时锚定末点的**水平与斜率**, 解出 k 与 t0。

    斜率锚定的对象必须是总在用存量增量 ΔS, 不能是人均存量增量 Δs_pc ——
    s_pc = S/pop, 其差分混入了人口变化, 用它锚定会让首年产量跳变更大
    (实测: 锚 Δs_pc 跳 +111 Mt, 锚 ΔS 才真正连续)。

    锚点取"当年 ΔS + 一步趋势外推", 而不是当年值本身。

    中国 ΔS 正在稳定下滑(2021-2025: 633→594→546→492→427, 年降 39/48/54/65),
    把它冻结在当年值会系统性高估首年产量。2026 年实测验证了这一点:
      冻结锚 427 -> 预测 2026 产量 964 Mt (同比 +0.8%)
      实际 2026 产量 923 Mt (同比 -3.4%), 反推 ΔS ≈ 380
      近 5 年斜率 -51.6/年 -> 趋势锚 375, 与实际 380 仅差 5 Mt
    取多年均值同样不行(向后看会高估): 近 3 年均值 488, 比当年高 62 Mt。

    ΔS_{T+1}(k) 关于 k 单调递增, 用二分求解即可。
    """
    T = float(years[-1])
    S_T = float(stock[-1])
    s_T = S_T / float(pop_hist[-1])
    if s_star <= s_T * 1.001:
        return {"s_star": s_star, "k": np.nan, "t0": np.nan, "saturated": True,
                "s_last": s_T, "year_last": T}

    w = max(2, min(window, len(stock) - 1))
    dS_hist = np.diff(stock[-w - 1:])                    # 近 w 年的 ΔS 序列
    slope = float(np.polyfit(np.arange(w), dS_hist, 1)[0])
    dS_target = (float(dS_hist[-1]) + slope) * dS_mult   # 当年值 + 一步趋势

    def dS_at(k: float) -> float:
        t0 = T + math.log(s_star / s_T - 1.0) / k
        s_next = s_star / (1.0 + math.exp(-k * (T + 1.0 - t0)))
        return s_next * pop_next - S_T

    lo, hi = 0.005, 0.40
    if dS_target <= dS_at(lo):
        k = lo
    elif dS_target >= dS_at(hi):
        k = hi
    else:
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if dS_at(mid) < dS_target:
                lo = mid
            else:
                hi = mid
        k = (lo + hi) / 2.0

    t0 = T + math.log(s_star / s_T - 1.0) / k
    return {"s_star": s_star, "k": k, "t0": t0, "saturated": False,
            "s_last": s_T, "year_last": T, "dS_target": dS_target}


def stock_target(year: float, cal: dict) -> float:
    """给定标定结果, 返回该年的人均在用钢存量目标 (吨/人)。"""
    if cal.get("saturated"):
        return cal["s_star"]
    return cal["s_star"] / (1.0 + math.exp(-cal["k"] * (year - cal["t0"])))


# =============================================================================
# 4. 单次情景模拟
# =============================================================================
def simulate_once(hist: pd.DataFrame, sc: Scenario, rng: np.random.Generator,
                  end_year: int = HORIZON_END, hist_end: int | None = None) -> dict:
    """
    抽一组参数, 跑出一条完整的 BASE_YEAR..end_year 产量路径。

    hist_end 之前用实际值, 之后由存量目标驱动。回测时把 hist_end 提前即可,
    模型不会偷看截断点之后的任何信息。
    """
    hist_end = int(hist.index.max()) if hist_end is None else hist_end
    # --- 参数抽样 ---
    s_star = float(np.clip(rng.normal(sc.s_star_mean, sc.s_star_sd), 8.0, 20.0))
    # 对**锚点 ΔS 的估计误差**抽样, 而不是直接抖动 k。
    # k 是由锚点解出来的, 直接抖 k 等于篡改首年斜率, 会让第一年的预测区间
    # 就张到 ±15% —— 而一年期的真实不确定性远小于此。改为对 ΔS 锚点加 5%
    # 的估计噪声后, 扇形从窄到宽自然张开, 长期宽度则由 s*/寿命/净出口决定。
    dS_jitter = float(rng.normal(1.0, 0.05))
    # 寿命抖动收紧到 ±6%: 废钢平衡校验(validate_scrap_balance.py)显示当前
    # 寿命假设下 2025 年废钢供需比为 1.07, 再宽的寿命区间会把这个平衡破坏掉,
    # 因此 ±12% 是与观测不相容的。寿命通过 s_T 与 ΔS 锚点双重杠杆放大到 k 上,
    # 收紧它能显著改善近端区间的可信度。
    life_mult = float(np.exp(rng.normal(0.0, 0.06)))
    yield_eff = float(np.clip(rng.normal(sc.yield_mean, sc.yield_sd), 0.85, 0.98))
    pop_mult = 1.0 + float(rng.normal(0.0, 0.02))       # 人口方案不确定性

    years = np.arange(BASE_YEAR, end_year + 1)
    n_hist = hist_end - BASE_YEAR + 1
    kernel = build_kernel(sc.sectors, life_mult, max_age=100)

    # --- 历史段: 入库量已知 ---
    cons_h = (hist["production"] - hist["net_exports_total"]).reindex(
        range(BASE_YEAR, hist_end + 1)).values
    additions = np.zeros(len(years))
    additions[:n_hist] = np.maximum(cons_h * yield_eff, 0.0)

    pop = hist["population"].reindex(years).interpolate().values.copy()
    pop[n_hist:] *= pop_mult

    # --- 净出口路径 ---
    x_last = float(hist["net_exports_total"].loc[hist_end])
    x_term = float(rng.normal(sc.netexp_term_level, sc.netexp_term_sd))
    netexp = np.zeros(len(years))
    netexp[:n_hist] = hist["net_exports_total"].reindex(range(BASE_YEAR, hist_end + 1)).values
    term_year = max(sc.netexp_term_year, hist_end + 1)
    for i, yr in enumerate(years):
        if yr <= hist_end:
            continue
        if yr <= term_year:
            w = (yr - hist_end) / max(term_year - hist_end, 1)
            netexp[i] = (1 - w) * x_last + w * x_term
        else:
            netexp[i] = netexp[i - 1] * sc.netexp_decay

    # --- 产能路径 ---
    cap = sc.capacity_2025 * (1 + sc.capacity_cagr) ** np.maximum(years - hist_end, 0)
    # 碳约束只收缩长流程可用产能, 随时间线性推进到 bf_cap_2047
    span = max(end_year - hist_end, 1)
    carbon_mult = np.where(
        years <= hist_end, 1.0,
        1.0 - (1.0 - sc.bf_cap_2047) * np.clip((years - hist_end) / span, 0, 1))
    ceil_bf = cap * sc.bf_share_2025 * sc.util_max * carbon_mult
    eaf_cap_ceiling = cap * sc.eaf_share_max * sc.util_max

    # --- 前推: 存量目标驱动 ---
    stock = np.zeros(len(years))
    discards = np.zeros(len(years))
    scrap = np.zeros(len(years))
    ceiling = np.zeros(len(years))
    prev = INITIAL_STOCK
    prod = np.zeros(len(years))

    def _step_flows(t: int) -> float:
        lo = max(0, t - len(kernel) + 1)
        ages = t - np.arange(lo, t + 1)
        discards[t] = float(np.dot(additions[lo:t + 1], kernel[ages]))
        # 可用废钢 = 国内报废回收 (进口废钢忽略, 需要时可加一项)
        scrap[t] = discards[t] * sc.scrap_recovery
        # 短流程上限同时受废钢供给与电炉产能约束 -> 废钢供给是内生的
        ceiling[t] = ceil_bf[t] + min(scrap[t], eaf_cap_ceiling[t])
        return discards[t]

    # --- 阶段一: 历史段, 入库量已知, 只做存量核算 ---
    for t in range(n_hist):
        _step_flows(t)
        stock[t] = prev + additions[t] - discards[t]
        prod[t] = hist["production"].iloc[t]
        prev = stock[t]

    # --- 标定饱和曲线: s* 来自先验, k/t0 由历史恒等式定死 ---
    cal = calibrate_curve(years[:n_hist], stock[:n_hist], pop[:n_hist],
                          float(pop[n_hist]), s_star, dS_mult=dS_jitter)

    # 注: 曾尝试把近端 ΔS 用观测趋势与 logistic 加权过渡(缓解"模型 ΔS 年降 16
    # 而实测 55"的张力), 但混合权重本身会在 2028-2030 造出一个虚假反弹, 并把
    # 达峰年推到 2029 —— 那个反弹不是机制而是插值假象, 故放弃。该张力改为在
    # REVIEW/README 中如实说明, 不用数值手段掩盖。
    # --- 阶段二: 前推, 存量目标驱动 ---
    for t in range(n_hist, len(years)):
        _step_flows(t)
        target = stock_target(float(years[t]), cal) * pop[t]   # 吨/人 × 百万人
        add = max(target - prev + discards[t], 0.0)
        p = add / yield_eff + netexp[t]
        p = min(max(p, 0.0), ceiling[t])
        # 供给被卡住时, 实际入库量随之下修, 保持存量恒等式一致
        add = max((p - netexp[t]) * yield_eff, 0.0)
        additions[t] = add
        stock[t] = prev + add - discards[t]
        prod[t] = p
        prev = stock[t]

    return {
        "years": years, "production": prod, "stock": stock, "discards": discards,
        "scrap": scrap, "ceiling": ceiling, "pop": pop, "s_pc": stock / pop,
        "netexp": netexp, "s_star": s_star, "k": cal.get("k"), "t0": cal.get("t0"),
    }


def run_ensemble(hist: pd.DataFrame, sc: Scenario, n: int = N_DRAWS,
                 seed: int = RNG_SEED, end_year: int = HORIZON_END,
                 hist_end: int | None = None) -> dict:
    hist_end = int(hist.index.max()) if hist_end is None else hist_end
    rng = np.random.default_rng(seed + (abs(hash(sc.name)) % 10_000))
    runs = [simulate_once(hist, sc, rng, end_year=end_year, hist_end=hist_end)
            for _ in range(n)]
    years = runs[0]["years"]
    fut = years > hist_end
    P = np.vstack([r["production"] for r in runs])
    out = {
        "years": years, "hist_end": hist_end,
        "P": P,
        "s_pc": np.vstack([r["s_pc"] for r in runs]),
        "scrap": np.vstack([r["scrap"] for r in runs]),
        "ceiling": np.vstack([r["ceiling"] for r in runs]),
    }
    if fut.any():
        out["peak_year"] = years[np.argmax(P[:, fut], axis=1) + int((~fut).sum())]
        out["peak_level"] = P[:, fut].max(axis=1)
    return out


# =============================================================================
# 5. 主观判断叠加（与模型分离、可审计）
# =============================================================================
# {年份: (乘数, 理由)}。留空表示对外数字 == 模型数字。
JUDGMENT_OVERLAY: dict[int, tuple[float, str]] = {
    # 2026: (0.99, "示例：地产新开工超预期下滑，短期下修 1%"),
}


def apply_overlay(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model_p50"] = df["p50"]
    df["overlay_pct"] = 0.0
    df["overlay_reason"] = ""
    for yr, (mult, reason) in JUDGMENT_OVERLAY.items():
        m = df["year"] == yr
        if not m.any():
            continue
        for c in ["p05", "p25", "p50", "p75", "p95"]:
            df.loc[m, c] = df.loc[m, c] * mult
        df.loc[m, "overlay_pct"] = (mult - 1) * 100
        df.loc[m, "overlay_reason"] = reason
    return df


# =============================================================================
# 5b. 物理一致性体检：给定一条产量路径，反推它隐含的人均存量
# =============================================================================
# 这是可以立刻拿去审计现有《粗钢产量逐年预测表_2027_2047.xlsx》的工具。
# 任何一条产量路径都隐含一条人均在用钢存量路径; 如果隐含值远超日本/美国
# (12-13 t/cap), 那条路径就不是"偏乐观", 而是物理上不自洽。

PUBLISHED_PATH = {   # 现有修正表 BAU 中位值 (Mt), 摘自 build_steel_ppt_cnpc_style.py
    2026: 920.4, 2027: 885.5, 2028: 876.6, 2030: 904.9,
    2034: 953.7, 2040: 892.4, 2045: 840.1, 2047: 825.9,
}


def implied_stock_check(hist: pd.DataFrame, path: dict[int, float],
                        netexp_assumption: float = 60.0,
                        sc: Scenario = None) -> pd.DataFrame:
    """把一条外生产量路径灌进存量恒等式, 看它隐含的人均存量是否可信。"""
    sc = sc or SCENARIOS[0]
    years = np.arange(BASE_YEAR, max(path) + 1)
    n_hist = HIST_END - BASE_YEAR + 1
    kernel = build_kernel(sc.sectors, 1.0, max_age=100)

    prod = np.zeros(len(years))
    prod[:n_hist] = hist["production"].reindex(range(BASE_YEAR, HIST_END + 1)).values
    known = np.array(sorted(path))
    prod[n_hist:] = np.interp(years[n_hist:], known, [path[y] for y in known])

    netexp = np.zeros(len(years))
    netexp[:n_hist] = hist["net_exports_total"].reindex(range(BASE_YEAR, HIST_END + 1)).values
    netexp[n_hist:] = netexp_assumption

    additions = np.maximum((prod - netexp) * sc.yield_mean, 0.0)
    stock, discards = roll_stock(additions, kernel, INITIAL_STOCK)
    pop = hist["population"].reindex(years).interpolate().values

    df = pd.DataFrame({"year": years, "production": prod.round(1),
                       "stock_mt": stock.round(0),
                       "stock_per_capita_t": (stock / pop).round(2),
                       "discards_mt": discards.round(0)})
    return df[df["year"] >= HIST_END].reset_index(drop=True)


# =============================================================================
# 6. 回测
# =============================================================================
def backtest(hist: pd.DataFrame, cut_years=(2005, 2010, 2015),
             horizons=(5, 10)) -> pd.DataFrame:
    """
    伪样本外回测: 截断到 cut 年, 只用 <=cut 的信息重新拟合饱和曲线并外推,
    与实际对比, 并给出"带漂移随机游走"基准。

    这是现有做法完全缺失的一环 —— 没有回测就无法说明长期路径的可信度。
    注意: 人口用的是事后实际值, 因此这里衡量的是**结构模型本身**的误差,
    不含人口预测误差; 报告时要讲清楚。
    """
    rows = []
    sc = SCENARIOS[0]
    for cut in cut_years:
        # 传完整 hist 但把 hist_end 设为 cut: simulate_once 只读取 <=hist_end 的
        # production/net_exports, 因此不存在信息泄漏 (人口用实际值, 见 docstring)。
        ens = run_ensemble(hist, sc, n=400, seed=7, end_year=HIST_END, hist_end=cut)
        yrs = ens["years"]
        p50 = np.median(ens["P"], axis=0)

        drift = float(np.mean(np.diff(hist.loc[:cut, "production"].values[-10:])))
        base = float(hist.loc[cut, "production"])

        for h in horizons:
            yr = cut + h
            if yr > HIST_END:
                continue
            actual = float(hist.loc[yr, "production"])
            pred = float(p50[yrs == yr][0])
            rw = base + drift * h
            rows.append({
                "cut_year": cut, "horizon": h, "target_year": yr,
                "actual": round(actual, 1),
                "model_p50": round(pred, 1), "rw_drift": round(rw, 1),
                "model_ape_pct": round(abs(pred - actual) / actual * 100, 2),
                "rw_ape_pct": round(abs(rw - actual) / actual * 100, 2),
            })
    return pd.DataFrame(rows)


# =============================================================================
# 7. 主流程
# =============================================================================
def main():
    hist = load_history()

    sc0 = SCENARIOS[0]
    stock, discards, _ = historical_stock(hist, sc0.sectors, sc0.yield_mean)
    s_pc_hist = stock / hist["population"].reindex(hist.index).values
    print(f"[chk] {HIST_END} 人均在用钢存量 ≈ {s_pc_hist[-1]:.2f} 吨/人 "
          f"(日本~13 / 美国~12 / 德国~13 作参照)")
    print(f"[chk] {HIST_END} 报废钢流量 ≈ {discards[-1]:.0f} Mt/年")

    tidy, diag = [], []
    for sc in SCENARIOS:
        ens = run_ensemble(hist, sc)
        yrs, P = ens["years"], ens["P"]
        fut = yrs > HIST_END
        q = np.percentile(P[:, fut], [5, 25, 50, 75, 95], axis=0)
        df = pd.DataFrame({
            "scenario": sc.name, "year": yrs[fut],
            "p05": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4],
        })
        # 精度诚实: 20 年期预测不报小数
        for c in ["p05", "p25", "p50", "p75", "p95"]:
            df[c] = df[c].round(0)
        tidy.append(apply_overlay(df))

        scrap = np.median(ens["scrap"][:, fut], axis=0)
        diag.append(pd.DataFrame({
            "scenario": sc.name, "year": yrs[fut],
            "stock_per_capita_t": np.median(ens["s_pc"][:, fut], axis=0).round(2),
            "scrap_available_mt": scrap.round(0),
            "max_eaf_share_pct": np.clip(scrap / np.maximum(q[2], 1) * 100, 0, 100).round(1),
            "supply_ceiling_mt": np.median(ens["ceiling"][:, fut], axis=0).round(0),
            "ceiling_binding": (q[2] >= np.median(ens["ceiling"][:, fut], axis=0) - 1),
        }))

        pk_y = np.percentile(ens["peak_year"], [25, 50, 75])
        pk_l = np.percentile(ens["peak_level"], [25, 50, 75])
        print(f"[{sc.name}] 达峰年 P25/P50/P75 = {pk_y[0]:.0f}/{pk_y[1]:.0f}/{pk_y[2]:.0f}"
              f"  峰值 = {pk_l[0]:.0f}/{pk_l[1]:.0f}/{pk_l[2]:.0f} Mt"
              f"  2047 P50 = {df.loc[df['year'] == HORIZON_END, 'p50'].iloc[0]:.0f} Mt")

    tidy_df = pd.concat(tidy, ignore_index=True)
    diag_df = pd.concat(diag, ignore_index=True)
    bt = backtest(hist)
    chk = implied_stock_check(hist, PUBLISHED_PATH)

    tidy_df.to_csv(os.path.join(OUT, "steel_forecast_tidy.csv"), index=False, encoding="utf-8-sig")
    diag_df.to_csv(os.path.join(OUT, "steel_diagnostics.csv"), index=False, encoding="utf-8-sig")
    bt.to_csv(os.path.join(OUT, "steel_backtest.csv"), index=False, encoding="utf-8-sig")
    chk.to_csv(os.path.join(OUT, "published_path_check.csv"), index=False, encoding="utf-8-sig")

    print("\n[backtest] 伪样本外, 与带漂移随机游走对比")
    print(bt.to_string(index=False))
    print(f"模型平均 APE = {bt['model_ape_pct'].mean():.2f}%  "
          f"随机游走基准 = {bt['rw_ape_pct'].mean():.2f}%")

    print("\n[一致性体检] 现有修正表 BAU 路径隐含的人均在用钢存量")
    for yr in (2030, 2035, 2040, 2047):
        r = chk.loc[chk["year"] == yr]
        if not r.empty:
            print(f"  {yr}: {r['stock_per_capita_t'].iloc[0]:.1f} 吨/人 "
                  f"(产量 {r['production'].iloc[0]:.0f} Mt)")
    print(f"\n写出 -> {OUT}")


if __name__ == "__main__":
    main()
