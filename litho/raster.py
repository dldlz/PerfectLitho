"""多边形 -> 像素栅格: 面积覆盖率 + 预存亚像素查找表

为什么不用 PIL 的 ImageDraw.polygon
------------------------------------
它做的是二值填充: 按像素中心是否落在多边形内决定 0 或 1. 于是边的位置
被量化到整像素, 单边误差 ±gridsize/2 -- 2.5 nm 网格上就是 ±1.25 nm,
而这个项目要拟合的 CD 差异本身就是 1 nm 量级. 更麻烦的是这个误差随边
的位置跳变而不是连续变化: OPC 把一条边挪 0.5 nm, 位图可能纹丝不动,
也可能整列像素一起翻转, 于是 "CD 对掩模的导数" 变成一串台阶.

本模块改为算面积覆盖率: 像素值 = 该像素被图形覆盖的面积比例. 这恰好是
理想二值掩模的透过率在像素上的平均, 等价于先用盒式核低通再按像素采样,
所以边的位置连续可分辨, 移边 0.5 nm 就得到 0.2 的灰度变化.

查找表
------
边的位置先量化到亚像素格 (每个像素细分 subdiv 份, 默认 1024, 在 2.5 nm
网格上是 0.0024 nm 的台阶, 比版图数据库单位还细), 之后所有几何量都是
整数. 覆盖率只取决于这些整数, 于是 "整数亚像素长度 -> 占像素的比例"
就是一张 subdiv+1 项的表, 建一次反复查: 内层循环里没有除法, 而且同一
版图两次栅格化的结果逐位相同 (浮点求交的累加顺序不再影响结果).

算法
----
Green 定理的离散形式, 与字体渲染器 (FreeType/stb_truetype) 的做法同源.
对每条边落在某个像素内的部分记两个量:

    cover = 这一段跨过的 y 长度 (带符号, 由绕向定方向)
    area  = 这一段与像素右边界之间围出的面积

逐行从左往右累加 cover, 就得到 "走到该像素左边界时已经在图形内部多深",
再加上本像素自己的 area 即为覆盖率:

    coverage[j, i] = sum_{i' < i} cover[j, i']  +  area[j, i]

水平边的 dy = 0, 对两者都无贡献 -- 所以 Manhattan 版图 (掩模几乎都是)
只需处理竖直边, 这条快速通路完全向量化; 斜边走通用通路逐边拆分.

怎么从结果里取边
----------------
边穿过的那个像素, 灰度本身就是边的亚像素位置:

    edge = 像素中心 + gridsize * (覆盖率 - 0.5)

而常用的 contour(data, [0.5]) 走的是相邻像素间的线性插值 -- 覆盖率随
位置的斜坡只有一个像素宽, 两侧已经截断到 0/1, 所以插值出来会有约
0.1 * gridsize 的残差 (2.5 nm 网格上 ~0.2 nm). 画图够用, 要精确量测
边或 CD 就用上式.

已知边界
--------
多边形按外轮廓处理 (与 Mask.openGDS 取 each_point_hull 一致), 不表达孔;
同层图形若相互重叠, 重叠处的覆盖率截断到 1, 仅在 "两条边穿过同一像素"
的亚像素尺度上与真实并集有差异.
"""

import numpy as np

__all__ = ["CoverageLUT", "rasterize"]

DEFAULT_SUBDIV = 1024


class CoverageLUT:
    """亚像素覆盖率查找表

    subdiv 为一个像素细分的份数. 表本身只有一项 frac[k] = k / subdiv,
    但覆盖率的每一个贡献都是它的两次查表相乘 (一次给边跨过的 y 长度,
    一次给边到像素右边界的距离), 所以栅格化过程里不再出现除法.

    subdiv 决定边位置的量化台阶 = gridsize / subdiv. 默认 1024 在 2.5 nm
    网格上是 2.4 pm, 远细于版图数据库单位 (典型 0.25 ~ 1 nm), 即量化
    误差完全被版图本身的坐标精度盖住.
    """

    def __init__(self, subdiv=DEFAULT_SUBDIV):
        subdiv = int(subdiv)
        if subdiv < 1:
            raise ValueError("subdiv 必须 >= 1, 得到 %d" % subdiv)
        self.subdiv = subdiv
        self.frac = np.arange(subdiv + 1, dtype=np.float64) / subdiv

    def quantize(self, value):
        """像素为单位的坐标 -> 亚像素整数"""
        return np.rint(np.asarray(value, dtype=float) * self.subdiv).astype(
            np.int64
        )

    def step(self, gridsize):
        """边位置的量化台阶 (与 gridsize 同单位)"""
        return float(gridsize) / self.subdiv

    def __repr__(self):
        return "CoverageLUT(subdiv=%d)" % self.subdiv


def _as_ccw(pts):
    """去掉重复的闭合点并统一成逆时针

    绕向决定 cover 的符号; 顺时针进来会把覆盖率整体取反, 所以按有向
    面积翻一次. 与 Mask.maskfft_analytic 的处理一致.
    """
    p = np.asarray(pts, dtype=float)
    # 判重复点要用绝对容差: 坐标是 nm 量级的大数, allclose 的默认相对
    # 容差在这里松到 ~1 nm, 会把首尾相差半纳米的真实顶点当成闭合点丢掉
    if len(p) > 1 and np.allclose(p[0], p[-1], rtol=0.0, atol=1e-9):
        p = p[:-1]
    if len(p) < 3:
        return None
    signed = 0.5 * np.sum(
        p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
    )
    return p[::-1] if signed < 0 else p


def _ragged_rows(j0, j1):
    """把每条边覆盖的行区间 [j0, j1] 展平成 (边下标, 行号) 两个数组"""
    counts = j1 - j0 + 1
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    owner = np.repeat(np.arange(len(counts)), counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rows = np.arange(total) - np.repeat(starts, counts) + np.repeat(j0, counts)
    return owner, rows


def _accumulate_vertical(cover, area, u, v_a, v_b, nx, ny, lut):
    """竖直边的快速通路: 全部边一次向量化

    竖直边不跨列, 只需按行切开; 每行的交叠长度是整数亚像素数, 直接查表
    """
    if len(u) == 0:
        return
    s = lut.subdiv
    col = u // s
    off = u - col * s
    # 边落在窗口右侧: 只影响它右边的像素, 整条丢掉;
    # 落在窗口左侧: 钳到第 0 列并把亚像素偏移置 0, 等价于把边贴到窗口
    # 左边界上 -- 第 0 列因此被完整计入, 正是应有的结果
    inside = col <= nx - 1
    off = np.where(col < 0, 0, off)
    col = np.clip(col, 0, nx - 1)

    v_lo = np.minimum(v_a, v_b)
    v_hi = np.maximum(v_a, v_b)
    sign = np.where(v_b > v_a, 1.0, -1.0)

    j0 = np.clip(v_lo // s, 0, ny - 1)
    j1 = np.clip((v_hi - 1) // s, 0, ny - 1)
    keep = inside & (v_hi > v_lo) & (v_hi > 0) & (v_lo < ny * s)
    if not keep.any():
        return
    col, off, v_lo, v_hi, sign, j0, j1 = (
        a[keep] for a in (col, off, v_lo, v_hi, sign, j0, j1)
    )

    owner, rows = _ragged_rows(j0, j1)
    lo = np.maximum(v_lo[owner], rows * s)
    hi = np.minimum(v_hi[owner], (rows + 1) * s)
    dv = lut.frac[hi - lo] * sign[owner]

    flat = rows * nx + col[owner]
    size = cover.size
    cover += np.bincount(flat, weights=-dv, minlength=size)
    area += np.bincount(flat, weights=-dv * lut.frac[s - off[owner]],
                        minlength=size)


def _accumulate_slanted(cover, area, ua, va, ub, vb, nx, ny):
    """斜边的通用通路: 在两族网格线处打断, 逐段落到所在像素

    掩模里斜边很少 (基本只出现在多边形字体和特殊图形上), 所以这里按边
    循环即可; 每条边内部仍是向量化的
    """
    def grid_lines(a, b, limit):
        # 窗口外的网格线不必切: 左边所有碎段都会被钳到第 0 列且偏移为 0,
        # 合并起来贡献相同; 右边整段丢弃. 但 0 和 limit 这两条必须留,
        # 否则跨窗口边界的一段会被整体判给窗口内某列
        if a == b:
            return np.empty(0)
        k0 = max(int(np.ceil(min(a, b))), 0)
        k1 = min(int(np.floor(max(a, b))), limit)
        if k1 < k0:
            return np.empty(0)
        return (np.arange(k0, k1 + 1) - a) / (b - a)

    t = np.unique(np.clip(np.concatenate([
        [0.0, 1.0], grid_lines(ua, ub, nx), grid_lines(va, vb, ny)
    ]), 0.0, 1.0))
    if len(t) < 2:
        return

    u = ua + t * (ub - ua)
    v = va + t * (vb - va)
    dv = v[1:] - v[:-1]
    umid = 0.5 * (u[1:] + u[:-1])
    vmid = 0.5 * (v[1:] + v[:-1])

    col = np.floor(umid).astype(np.int64)
    row = np.floor(vmid).astype(np.int64)
    xmid = np.where(col < 0, 0.0, umid - col)
    keep = (dv != 0.0) & (row >= 0) & (row < ny) & (col <= nx - 1)
    if not keep.any():
        return
    col = np.clip(col, 0, nx - 1)
    dv, col, row, xmid = dv[keep], col[keep], row[keep], xmid[keep]

    flat = row * nx + col
    size = cover.size
    cover += np.bincount(flat, weights=-dv, minlength=size)
    area += np.bincount(flat, weights=-dv * (1.0 - xmid), minlength=size)


def rasterize(polys, origin, gridsize, shape, lut=None):
    """多边形填充成覆盖率栅格

    polys    多边形列表, 每个是 (n, 2) 的 (x, y) 数组; 首尾闭合与否均可,
             绕向任意 (内部统一成逆时针)
    origin   (x0, y0): 像素 [0, 0] 左下角的坐标, 与 polys 同单位 (nm)
    gridsize 标量或 (dx, dy)
    shape    (ny, nx) 像素数; 第 0 行对应 y = y0, 与 imshow(origin="lower")
             的约定一致
    lut      CoverageLUT, 不给时用默认 subdiv

    返回 float64 数组, 值域 [0, 1], 元素为该像素被覆盖的面积比例
    """
    ny, nx = int(shape[0]), int(shape[1])
    if np.ndim(gridsize) == 0:
        dx = dy = float(gridsize)
    else:
        dx, dy = float(gridsize[0]), float(gridsize[1])
    x0, y0 = float(origin[0]), float(origin[1])
    lut = CoverageLUT() if lut is None else lut
    s = lut.subdiv

    cover = np.zeros(ny * nx, dtype=np.float64)
    area = np.zeros(ny * nx, dtype=np.float64)

    vert_u, vert_a, vert_b = [], [], []
    for pts in polys:
        p = _as_ccw(pts)
        if p is None:
            continue
        u = lut.quantize((p[:, 0] - x0) / dx)
        v = lut.quantize((p[:, 1] - y0) / dy)
        ua, va = u, v
        ub, vb = np.roll(u, -1), np.roll(v, -1)

        # 水平边 (dy = 0) 对 cover 与 area 都无贡献, 直接跳过
        moving = va != vb
        straight = moving & (ua == ub)
        vert_u.append(ua[straight])
        vert_a.append(va[straight])
        vert_b.append(vb[straight])

        for k in np.nonzero(moving & (ua != ub))[0]:
            _accumulate_slanted(cover, area, ua[k] / s, va[k] / s,
                                ub[k] / s, vb[k] / s, nx, ny)

    if vert_u:
        _accumulate_vertical(cover, area, np.concatenate(vert_u),
                             np.concatenate(vert_a), np.concatenate(vert_b),
                             nx, ny, lut)

    cover = cover.reshape(ny, nx)
    area = area.reshape(ny, nx)
    # 从左往右的排他前缀和 = 走到该像素左边界时已经进入图形的深度
    out = np.cumsum(cover, axis=1) - cover + area
    return np.clip(out, 0.0, 1.0, out=out)
