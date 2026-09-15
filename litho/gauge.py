"""CD gauge: 标定用测试图形 -> 空间像 -> 胶模型 -> CD, 以及 GA 标定

工业界标定一个 OPC 胶模型的流程:

  1. 画 test key (litho.testkey): 密集到孤立的线空、CD linearity、
     线端、接触孔 …… 目的是让 "光学像参数空间" 被尽量均匀覆盖;
  2. 上机曝光, 用 CD-SEM 在每个图形的固定位置量一个 CD, 得到几百个
     (图形, 量测值) 数据对, 即 gauge;
  3. 光学模型固定不变, 只调胶模型参数, 使全部 gauge 的 CD 预测值与
     量测值的 RMS 误差最小 -- 这一步就是 "模型标定".

本模块提供 2 与 3 的仿真环境:

  GaugePattern / build_default_gauges  测试图形的多边形与量测位置
  GaugeSet                             一次算好各图形的空间像并缓存,
                                       之后换任意胶参数只需毫秒级求值
  measure_cd                           沿切线找阈值交点, 亚像素求 CD
  calibrate_cm1                        用遗传算法 (litho.ga) 拟合 CM1

两个关键工程细节:

  * 掩模频谱走 Mask.maskfft_analytic (多边形边的闭式傅里叶变换),
    不经过位图栅格化. 否则 45 nm 的边被量化到 2.5 nm 网格上, 单边就
    有 ~1 nm 的量化误差, 而标定要拟合的正是 1 nm 量级的 CD 差异.
  * 一维图形 (贯穿窗口的竖直线阵列) 的空间像沿 y 严格不变, 二维卷积
    可精确降为一维卷积 (LG 核的 y 向边缘分布, 频谱即 H(fx, 0)),
    因此这些 gauge 只保留一条切线, 求值成本降两个数量级.
"""

import dataclasses
import time
from typing import List, Tuple

import numpy as np

from litho.ga import minimize_ga
from litho.image import ImageHopkins
from litho.mask import Mask
from litho.resist import CM1Model, SigmoidResist, SpectrumCache

__all__ = [
    "Gauge",
    "GaugePattern",
    "GaugeSet",
    "GaugeSite",
    "build_default_gauges",
    "calibrate_cm1",
    "calibrate_constant_threshold",
    "measure_cd",
]

# 标定用的重采样网格: 空间像带宽 2*NA/lambda (I^2 项 4*NA/lambda) 对应
# Nyquist 间隔 ~18 nm, 取 5 nm 已是充分过采样, 而 FFT 成本降 4 倍
CALIB_GRIDSIZE = 5.0
# 一维切线 / 二维贴片的窗口大小 (nm). 频域卷积是周期延拓, 量测点到窗口
# 边缘须留出 3*sigma 以上, 因此长程项的 sigma 上界受此约束
PROFILE_SPAN = 2560.0
PATCH_SPAN = 1280.0
# 图形没印出来 (断线/搭桥) 时记入的等效 CD 误差 (nm), 给 GA 一个逃离方向
FAIL_PENALTY = 40.0


# ======================= 测试图形 =======================
def _rects_to_polys(rects, span):
    """矩形列表 (x0, x1, y0, y1) -> 闭合多边形, 并裁剪到计算窗口内

    必须裁剪: 解析频谱是对多边形实际面积做积分, 不做周期折叠, 窗口外
    的图形会以混叠的形式重复计入 (位图栅格化则是直接被裁掉). 只要图形
    本身是周期铺满窗口的, 裁剪后经 FFT 的周期延拓即得到正确的无限阵列
    """
    half = span / 2.0
    polys = []
    for x0, x1, y0, y1 in rects:
        x0, x1 = max(x0, -half), min(x1, half)
        y0, y1 = max(y0, -half), min(y1, half)
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        polys.append(np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float
        ))
    return polys


@dataclasses.dataclass
class GaugeSite:
    """一个量测位置

    x, y   量测中心 (nm, 版图坐标)
    axis   CD 沿哪个轴量: "x" (量竖直线的宽) 或 "y" (量线端/头对头间隙)
    tone   "line" 量高于阈值的亮区宽度, "space" 量低于阈值的暗区宽度
    """

    name: str
    x: float = 0.0
    y: float = 0.0
    axis: str = "x"
    tone: str = "line"
    design_cd: float = 0.0
    pitch: float = 0.0
    category: str = ""
    weight: float = 1.0


@dataclasses.dataclass
class GaugePattern:
    """一个测试图形: 多边形 (透光区) + 若干量测位置

    reduce_1d=True 表示图形沿 y 方向平移不变 (贯穿窗口的竖直线),
    其空间像可用一条切线完整表示
    """

    name: str
    polys: List[np.ndarray]
    sites: List[GaugeSite]
    reduce_1d: bool = False


def _tiled_x(pitch, span):
    """铺满窗口的线中心坐标 (含跨窗口边界的那一根)"""
    n = int(np.ceil(span / pitch)) + 2
    return [(i - n // 2) * pitch for i in range(n + 1)]


def linespace_pattern(cd, pitch, span, measure_space=True):
    """线空阵列: 宽 cd 的透光竖直线, 周期 pitch, 贯穿窗口"""
    rects = [(x - cd / 2, x + cd / 2, -span / 2, span / 2)
             for x in _tiled_x(pitch, span)]
    sites = [GaugeSite("LS_P%d_CD%d_line" % (pitch, cd), 0.0, 0.0, "x", "line",
                       cd, pitch, "line/space")]
    if measure_space:
        sites.append(
            GaugeSite("LS_P%d_CD%d_space" % (pitch, cd), pitch / 2, 0.0,
                      "x", "space", pitch - cd, pitch, "line/space")
        )
    return GaugePattern("LS_P%d_CD%d" % (pitch, cd),
                        _rects_to_polys(rects, span), sites, reduce_1d=True)


def iso_space_pattern(cd, span):
    """孤立暗线 (反色调): 大片透光区中间留一条宽 cd 的不透光细缝"""
    rects = [(-span / 2, -cd / 2, -span / 2, span / 2),
             (cd / 2, span / 2, -span / 2, span / 2)]
    site = GaugeSite("ISO_SP%d" % cd, 0.0, 0.0, "x", "space", cd, 0.0,
                     "iso space")
    return GaugePattern("ISO_SP%d" % cd, _rects_to_polys(rects, span), [site],
                        reduce_1d=True)


def tip_to_tip_pattern(cd, pitch, gap, span):
    """头对头: 线空阵列在 y=0 处断开一个 gap, 量该间隙 (OPC 最难结构)"""
    rects = []
    for x in _tiled_x(pitch, span):
        rects.append((x - cd / 2, x + cd / 2, -span / 2, -gap / 2))
        rects.append((x - cd / 2, x + cd / 2, gap / 2, span / 2))
    site = GaugeSite("T2T_G%d" % gap, 0.0, 0.0, "y", "space", gap, pitch,
                     "tip-to-tip")
    return GaugePattern("T2T_G%d" % gap, _rects_to_polys(rects, span), [site])


def line_end_pattern(cd, pitch, length, span):
    """短线段阵列: 量印出来的线长, 反映线端收缩 (line-end shortening)"""
    rects = [(x - cd / 2, x + cd / 2, -length / 2, length / 2)
             for x in _tiled_x(pitch, span)]
    site = GaugeSite("END_L%d" % length, 0.0, 0.0, "y", "line", length, pitch,
                     "line end")
    return GaugePattern("END_L%d" % length, _rects_to_polys(rects, span),
                        [site])


def contact_pattern(size, pitch, span):
    """接触孔方阵: 量中心孔沿 x 的 CD"""
    rects = []
    for y in _tiled_x(pitch, span):
        for x in _tiled_x(pitch, span):
            rects.append((x - size / 2, x + size / 2,
                          y - size / 2, y + size / 2))
    site = GaugeSite("CT_S%d_P%d" % (size, pitch), 0.0, 0.0, "x", "line",
                     size, pitch, "contact")
    return GaugePattern("CT_S%d_P%d" % (size, pitch),
                        _rects_to_polys(rects, span), [site])


def build_default_gauges(span, cd=80.0):
    """默认 gauge 组: 一维 through-pitch / CD linearity / 孤立缝 + 二维线端与孔

    覆盖面参照 OPC 模型标定的常规做法: 密集到孤立扫一遍 (proximity),
    定占空比扫 CD (linearity), 再补线端与接触孔这类二维强非线性结构.

    尺寸下限受本仓光学模型限制: TCC 的频率网格只到 NA/lambda, 掩模频谱
    在此硬截断 (litho.tcc.TCC), 因此 pitch 小于 lambda/NA = 143 nm 的
    图形空间像调制近乎为零, 不可用作 gauge. 这里的最小 pitch 取 160 nm
    """
    patterns = []
    for pitch in (160, 180, 200, 240, 300, 400, 600, 1200):
        patterns.append(
            linespace_pattern(cd, pitch, span, measure_space=pitch <= 400)
        )
    for c in (60, 70, 90, 100, 120):
        patterns.append(linespace_pattern(c, 3 * c, span, measure_space=False))
    for c in (80, 120):
        patterns.append(iso_space_pattern(c, span))
    for gap in (100, 140, 200):
        patterns.append(tip_to_tip_pattern(cd, 240, gap, span))
    for length in (240, 400):
        patterns.append(line_end_pattern(cd, 240, length, span))
    for pitch in (240, 400):
        patterns.append(contact_pattern(100, pitch, span))
    return patterns


# ======================= CD 量测 =======================
def _refine_crossing(g, i):
    """(i, i+1) 之间零交点的亚像素位置, 返回 t in [0, 1]

    用 4 点 (i-1 .. i+2) 均匀网格的三次 Lagrange 插值 (Catmull-Rom 形式),
    从线性解出发做几步牛顿迭代. 相比线性插值把 CD 误差从 ~0.3 nm 降到
    0.01 nm 量级 -- 标定要拟合的就是这个量级
    """
    n = len(g)
    p0 = g[i - 1] if i - 1 >= 0 else g[i]
    p1, p2 = g[i], g[i + 1]
    p3 = g[i + 2] if i + 2 < n else g[i + 1]

    a3 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
    a2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    a1 = -0.5 * p0 + 0.5 * p2
    a0 = p1

    t = p1 / (p1 - p2)  # 线性初值 (p1, p2 必定异号)
    for _ in range(3):
        f = ((a3 * t + a2) * t + a1) * t + a0
        df = (3.0 * a3 * t + 2.0 * a2) * t + a1
        if abs(df) < 1e-12:
            break
        t_new = t - f / df
        if not (0.0 <= t_new <= 1.0):
            break
        t = t_new
    return t


def measure_cd(x, profile, threshold, center=0.0, tone="line"):
    """沿切线量 CD (nm)

    x        切线坐标 (nm, 等间距)
    profile  胶模型潜像 R 在切线上的值
    center   量测中心: 取包含该点的连通区域
    tone     "line" 量 R > threshold 的宽度, "space" 量 R < threshold 的宽度

    图形没印出来 (中心点在错误的一侧) 或找不到两侧边界时返回 nan,
    由上层记为标定失败并施加惩罚
    """
    g = np.asarray(profile, dtype=float) - threshold
    if tone == "space":
        g = -g
    elif tone != "line":
        raise ValueError("tone 只能是 line 或 space, 得到 %r" % (tone,))

    dx = x[1] - x[0]
    i0 = int(np.clip(round((center - x[0]) / dx), 0, len(g) - 1))
    if g[i0] <= 0:
        return np.nan  # 该量测点根本没显影出预期的色调

    left = None
    for i in range(i0 - 1, -1, -1):
        if g[i] <= 0:
            left = x[i] + _refine_crossing(g, i) * dx
            break
    right = None
    for i in range(i0, len(g) - 1):
        if g[i + 1] <= 0:
            right = x[i] + _refine_crossing(g, i) * dx
            break
    if left is None or right is None:
        return np.nan
    return right - left


# ======================= gauge 集合 =======================
@dataclasses.dataclass
class Gauge:
    """一条 gauge 记录: 量测位置 + 它在缓存里的取值方式"""

    site: GaugeSite
    pattern: str
    group: str          # "1d" 或 "2d"
    index: int          # 在该组缓存数组中的下标
    axis: str           # 切线方向
    x: np.ndarray       # 切线坐标 (nm, 以量测中心为 0)

    @property
    def name(self):
        return self.site.name


class _Group:
    """同一形状的一批像 (一维切线组 / 二维贴片组), 共用一个频域缓存"""

    def __init__(self, gridsize, ndim):
        self.gridsize = gridsize
        self.ndim = ndim
        self.images = []
        self.cache = None

    def add(self, image):
        self.images.append(image)
        return len(self.images) - 1

    def finalize(self):
        if not self.images:
            self.data = None
            return
        self.data = np.array(self.images)
        self.cache = SpectrumCache(self.data, self.gridsize, ndim=self.ndim)


class GaugeSet:
    """把测试图形算成空间像并缓存, 之后对任意胶模型快速预测 CD

    空间像只依赖光学 (source + pupil + TCC), 与胶参数无关, 因此整个
    标定过程只算一次; GA 的每次求值只做 "解析核频谱相乘 + 一次逆变换".

    tcc      已完成 svd 的 TCC (litho.tcc.TCC)
    fnum     光瞳/核网格半宽, 决定计算窗口 D = fnum * wavelength / na
    gridsize 空间像计算网格 (nm), 建议与主流程一致
    """

    def __init__(self, tcc, fnum, gridsize=2.5, calib_gridsize=CALIB_GRIDSIZE,
                 patterns=None, cd=80.0, verbose=True):
        self.tcc = tcc
        self.fnum = int(fnum)
        self.gridsize = float(gridsize)
        self.calib_gridsize = float(calib_gridsize)
        self.stride = int(round(self.calib_gridsize / self.gridsize))
        if abs(self.stride * self.gridsize - self.calib_gridsize) > 1e-9:
            raise ValueError("calib_gridsize 必须是 gridsize 的整数倍")

        wavelength = tcc.s.wavelength
        na = tcc.s.na
        # 采样匹配要求窗口宽度 D = fnum * lambda / na (见 image._check_sampling);
        # 取偶数像素, 使版图原点正好落在 ifftshift 约定的中心像素上
        self.gridnum = 2 * int(round(fnum * wavelength / na / gridsize / 2))
        self.span = self.gridnum * gridsize

        self.patterns = (build_default_gauges(self.span, cd)
                         if patterns is None else list(patterns))
        self.gauges: List[Gauge] = []
        self._group1 = _Group(self.calib_gridsize, 1)
        self._group2 = _Group(self.calib_gridsize, 2)
        self.ai_maps = {}
        self._build(verbose)

    # ---------------- 空间像 ----------------
    def _mask(self, polys):
        m = Mask()
        m.x_gridsize = m.y_gridsize = self.gridsize
        m.x_range = [-self.span / 2, self.span / 2]
        m.y_range = [-self.span / 2, self.span / 2]
        m.x_gridnum = m.y_gridnum = self.gridnum
        m.polylist = polys
        m.maskfft_analytic(self.fnum)
        return m

    def _aerial(self, polys):
        """归一化空间像: TCC 已按光源总能量归一, clear field 强度为 1"""
        image = ImageHopkins(self._mask(polys), self.tcc)
        image.calAI()
        return image.AI

    def _extract(self, ai, site, n_px, axis):
        """从空间像上取以量测点为中心的一维切线或二维贴片 (按 stride 重采样)"""
        c = self.gridnum // 2  # 版图原点所在像素
        ix = c + int(round(site.x / self.gridsize))
        iy = c + int(round(site.y / self.gridsize))
        half = n_px // 2
        # 切片越界会被 numpy 静默裁短, 各 gauge 拿到长短不一的切线, 错误
        # 要到很后面才以别的形式冒出来 -- 这里直接拦住并给出该用多大的 fnum
        reach = half * self.stride
        for name, i in (("x", ix), ("y", iy)):
            if i - reach < 0 or i + reach > self.gridnum:
                need = 2 * (abs(i - c) + reach) * self.gridsize
                raise ValueError(
                    "计算窗口 %.0f nm 装不下 gauge %s 的量测切线 (%s 方向需 "
                    "%.0f nm): fnum 至少取 %d (= 需要的窗口 * na / wavelength)"
                    % (self.span, site.name, name, need,
                       int(np.ceil(need * self.tcc.s.na
                                   / self.tcc.s.wavelength)))
                )
        sl_x = slice(ix - half * self.stride, ix + half * self.stride,
                     self.stride)
        sl_y = slice(iy - half * self.stride, iy + half * self.stride,
                     self.stride)
        x = (np.arange(n_px) - half) * self.calib_gridsize
        if axis is None:                       # 二维贴片
            return x, ai[sl_y, sl_x]
        if axis == "x":
            return x, ai[iy, sl_x]
        return x, ai[sl_y, ix]

    def _build(self, verbose):
        n_prof = int(round(PROFILE_SPAN / self.calib_gridsize))
        n_patch = int(round(PATCH_SPAN / self.calib_gridsize))
        t0 = time.time()
        for pattern in self.patterns:
            ai = self._aerial(pattern.polys)
            self.ai_maps[pattern.name] = ai[::4, ::4]  # 抽稀留作可视化
            for site in pattern.sites:
                if pattern.reduce_1d:
                    # 沿 y 不变 -> 一条切线即可, 二维卷积精确降为一维
                    x, prof = self._extract(ai, site, n_prof, site.axis)
                    idx = self._group1.add(prof)
                    self.gauges.append(
                        Gauge(site, pattern.name, "1d", idx, site.axis, x)
                    )
                else:
                    x, patch = self._extract(ai, site, n_patch, None)
                    idx = self._group2.add(patch)
                    self.gauges.append(
                        Gauge(site, pattern.name, "2d", idx, site.axis, x)
                    )
        self._group1.finalize()
        self._group2.finalize()
        if verbose:
            print("  gauge: %d 个图形 / %d 个量测点 (一维 %d, 二维 %d), "
                  "空间像 %.1fs"
                  % (len(self.patterns), len(self.gauges),
                     len(self._group1.images), len(self._group2.images),
                     time.time() - t0))

    # ---------------- 属性 ----------------
    def __len__(self):
        return len(self.gauges)

    @property
    def names(self):
        return [g.name for g in self.gauges]

    @property
    def design_cds(self):
        return np.array([g.site.design_cd for g in self.gauges])

    @property
    def pitches(self):
        return np.array([g.site.pitch for g in self.gauges])

    @property
    def categories(self):
        return [g.site.category for g in self.gauges]

    @property
    def weights(self):
        return np.array([g.site.weight for g in self.gauges])

    def aerial(self, gauge):
        """gauge 的空间像: 一维 gauge 给切线, 二维 gauge 给贴片"""
        group = self._group1 if gauge.group == "1d" else self._group2
        return group.data[gauge.index]

    @staticmethod
    def _cut(gauge, field):
        """二维场沿量测轴取中心切线; 一维场原样返回"""
        if field.ndim == 1:
            return field
        mid = field.shape[0] // 2
        return field[mid, :] if gauge.axis == "x" else field[:, mid]

    def aerial_cut(self, gauge):
        """gauge 量测切线上的空间像 (x, I)"""
        return gauge.x, self._cut(gauge, self.aerial(gauge))

    # ---------------- 预测 ----------------
    def signals(self, model):
        """按组算出胶模型的潜像 R, 返回 {"1d": arr, "2d": arr}"""
        out = {}
        for key, group in (("1d", self._group1), ("2d", self._group2)):
            out[key] = None if group.cache is None else model.evaluate(group.cache)
        return out

    def cutlines(self, model):
        """逐 gauge 的切线 (x, R), 供画图与量测"""
        sig = self.signals(model)
        return [(g.x, self._cut(g, sig[g.group][g.index])) for g in self.gauges]

    def predict(self, model):
        """各 gauge 的 CD 预测值 (nm), 没印出来的记 nan"""
        cds = np.empty(len(self.gauges))
        for i, (g, (x, r)) in enumerate(zip(self.gauges, self.cutlines(model))):
            cds[i] = measure_cd(x, r, model.threshold, 0.0, g.site.tone)
        return cds

    def residuals(self, model, targets):
        """预测 - 量测 (nm); 未印出的 gauge 记为 FAIL_PENALTY"""
        pred = self.predict(model)
        res = pred - np.asarray(targets, dtype=float)
        res[~np.isfinite(res)] = FAIL_PENALTY
        return res

    def rms(self, model, targets):
        """加权 RMS CD 误差 (nm), 标定的目标函数"""
        w = self.weights
        res = self.residuals(model, targets)
        return float(np.sqrt(np.sum(w * res ** 2) / np.sum(w)))


# ======================= 标定 =======================
def calibrate_constant_threshold(gauge_set, targets, lo=0.05, hi=0.95,
                                 num=361):
    """基线模型的标定: 常数阈值只有一个参数, 直接扫一遍取最优

    这就是原来 sigmoid 模型能做到的极限 (sigmoid 单调, 轮廓只由阈值
    决定), 用来量化 CM1 多出来的空间自由度到底值多少纳米

    返回 (SigmoidResist, RMS)
    """
    best = None
    for th in np.linspace(lo, hi, num):
        model = SigmoidResist(threshold=th)
        rms = gauge_set.rms(model, targets)
        if best is None or rms < best[1]:
            best = (model, rms)
    return best


def calibrate_cm1(gauge_set, targets, model=None, pop_size=48, generations=60,
                  seed=0, verbose=True, use_initial=True):
    """把 CM1 当黑盒, 用遗传算法拟合 gauge 的量测 CD

    目标函数只吐一个数 (加权 RMS CD 误差), 内部含轮廓求交与失败惩罚,
    对参数不可微 -- 所以用 GA 而不是梯度法.

    返回 (标定后的 CM1Model, GAResult)
    """
    model = CM1Model.default() if model is None else model
    lo, hi = model.bounds
    targets = np.asarray(targets, dtype=float)

    def objective(vector):
        return gauge_set.rms(model.copy_with(vector), targets)

    t0 = time.time()
    x0 = model.to_vector() if use_initial else None
    log = []

    def callback(gen, best_x, best_f):
        log.append(best_f)
        if verbose and (gen % 10 == 0 or gen == 1):
            print("    gen %3d: RMS = %.3f nm  (%.0fs)"
                  % (gen, best_f, time.time() - t0))

    result = minimize_ga(
        objective, (lo, hi), pop_size=pop_size, generations=generations,
        x0=x0, seed=seed, callback=callback,
    )
    best = model.copy_with(result.x)
    if verbose:
        print("  标定完成: RMS %.3f nm, %d 次求值, %.0fs"
              % (result.fun, result.nfev, time.time() - t0))
    return best, result


if __name__ == "__main__":
    from litho.lens import Lens
    from litho.source import Source
    from litho.tcc import TCC

    FNUM, NA = 32, 1.35
    s = Source(na=NA, sigma_in=0.6, sigma_out=0.8, source_type="annular")
    s.fnum = s.gnum = FNUM
    lens = Lens(na=NA)
    lens.fnum = lens.gnum = FNUM
    t = TCC(s, lens)
    t.calMutualIntensity()
    t.calSpatTCC()
    t.svd()

    gs = GaugeSet(t, FNUM)
    model = CM1Model.diffusion_only(sigma=15.0, threshold=0.28)
    cds = gs.predict(model)
    for name, design, cd in zip(gs.names, gs.design_cds, cds):
        print("  %-22s design %6.1f  ->  CD %s"
              % (name, design, "%.2f" % cd if np.isfinite(cd) else "未印出"))
