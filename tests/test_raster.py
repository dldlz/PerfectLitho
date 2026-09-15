"""覆盖率栅格化 (litho.raster) 与 Mask 集成的测试

核心断言只有两条, 其余都是它们的变体:
  1. 覆盖率的总和乘像素面积 == 图形落在窗口内的真实面积
  2. 边的位置连续可分辨 -- 移边 d nm, 面积线性变化, 没有像素台阶
"""

import numpy as np
import pytest

from litho.config import PATH
from litho.mask import Mask
from litho.raster import CoverageLUT, rasterize


def box(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def tri_area(p):
    d1, d2 = p[1] - p[0], p[2] - p[0]
    return 0.5 * abs(d1[0] * d2[1] - d1[1] * d2[0])


# ---------------- 基本正确性 ----------------

def test_pixel_aligned_shape_stays_binary():
    """边正好压在像素边界上时不该出现灰度"""
    r = rasterize([box(10, 20, 10, 20)], (0, 0), 1.0, (30, 30))
    assert set(np.unique(r)) == {0.0, 1.0}
    assert r.sum() == pytest.approx(100.0)
    assert r[10:20, 10:20].min() == 1.0


def test_partial_pixels_get_exact_area_fraction():
    r = rasterize([box(10.5, 20.5, 10.25, 20.75)], (0, 0), 1.0, (30, 30))
    # 角像素 = x 方向 0.5 * y 方向 0.75
    assert r[10, 10] == pytest.approx(0.375, abs=2e-3)
    assert r[10, 11] == pytest.approx(0.75, abs=2e-3)
    assert r[11, 10] == pytest.approx(0.5, abs=2e-3)
    assert r[10, 9] == 0.0
    assert r.sum() == pytest.approx(10.0 * 10.5, abs=1e-2)


def test_winding_direction_does_not_matter():
    p = np.array([[2.0, 3.0], [17.3, 4.1], [9.9, 19.6]])
    ccw = rasterize([p], (0, 0), 1.0, (30, 30))
    cw = rasterize([p[::-1]], (0, 0), 1.0, (30, 30))
    assert np.allclose(ccw, cw)


def test_slanted_edges_conserve_area():
    p = np.array([[2.0, 3.0], [17.3, 4.1], [9.9, 19.6]])
    r = rasterize([p], (0, 0), 1.0, (30, 30))
    assert r.sum() == pytest.approx(tri_area(p), rel=1e-4)


def test_anisotropic_grid_and_offset_origin():
    r = rasterize([box(3.0, 13.0, -2.0, 6.0)], (-5.0, -5.0), (2.0, 0.5),
                  (40, 20))
    assert r.sum() * 2.0 * 0.5 == pytest.approx(10.0 * 8.0, rel=1e-5)


def test_shapes_outside_window_are_clipped_not_wrapped():
    # 图形远超窗口: 窗口应被填满, 且不能有任何越界回绕
    r = rasterize([box(-500, 500, -500, 500)], (0, 0), 2.5, (16, 24))
    assert np.allclose(r, 1.0)

    # 完全在窗口之外
    r = rasterize([box(100, 200, 100, 200)], (0, 0), 1.0, (20, 20))
    assert r.max() == 0.0

    # 只有一角伸进窗口
    r = rasterize([box(-30, 4.5, -30, 3.25)], (0, 0), 1.0, (20, 20))
    assert r.sum() == pytest.approx(4.5 * 3.25, abs=1e-3)


def test_row_zero_is_the_low_y_side():
    """约定: data[0] 对应 y = origin[1], 与 imshow(origin="lower") 一致"""
    r = rasterize([box(0, 10, 0, 3)], (0, 0), 1.0, (10, 10))
    assert r[0].sum() == pytest.approx(10.0)
    assert r[9].sum() == 0.0


# ---------------- 查找表 ----------------

@pytest.mark.parametrize("subdiv", [16, 64, 256, 1024])
def test_area_error_scales_as_one_over_subdiv(subdiv):
    """误差全部来自顶点量化: 细分翻倍误差减半, 说明算法本身是精确的"""
    p = np.array([[2.0, 3.0], [17.3, 4.1], [9.9, 19.6]])
    err = abs(rasterize([p], (0, 0), 1.0, (30, 30),
                        lut=CoverageLUT(subdiv)).sum() - tri_area(p))
    assert err < 5.0 / subdiv


def test_lut_makes_result_bit_reproducible():
    p = [box(1.234, 9.876, 2.345, 8.765),
         np.array([[3.0, 3.0], [14.1, 5.2], [8.0, 15.9]])]
    a = rasterize(p, (0, 0), 1.0, (20, 20))
    b = rasterize(list(reversed(p)), (0, 0), 1.0, (20, 20))
    assert np.array_equal(a, b)


def test_quantization_step_is_far_below_layout_grid():
    assert CoverageLUT().step(2.5) < 0.01  # nm, 远细于版图 dbu


# ---------------- 亚像素灵敏度 (相对 PIL 的关键改进) ----------------

def test_edge_shift_gives_linear_response():
    """PIL 二值填充在这里是台阶; 覆盖率栅格必须线性

    唯一允许的偏差是查找表的量化台阶: 边被量化到 gridsize/subdiv,
    高 80 nm 的边因此最多带来 80 * step 的面积误差
    """
    def area(d):
        return rasterize([box(-40.0, 40.0 + d, -40.0, 40.0)],
                         (-100.0, -100.0), 2.5, (80, 80)).sum() * 6.25

    tol = 80.0 * CoverageLUT().step(2.5)
    base = area(0.0)
    for d in (0.25, 0.5, 1.0, 1.75, 2.5):
        assert area(d) - base == pytest.approx(80.0 * d, abs=tol)


def test_edge_pixel_encodes_the_edge_position_exactly():
    """边穿过的那个像素, 其灰度就是边的亚像素位置

        edge = 像素中心 + gridsize * (覆盖率 - 0.5)

    这是覆盖率栅格的核心性质: 位置精度由灰度分辨率决定而非 gridsize.
    注意等值线插值 (contour) 用的是相邻像素间的线性插值, 而真实的
    覆盖率-位置关系只在这一个像素内是斜坡, 两侧已被截断到 0/1,
    所以 contour 会有 ~0.1 * gridsize 的残差, 要精确取边就用上式
    """
    x = -60.0 + (np.arange(48) + 0.5) * 2.5
    for edge in (30.0, 31.1, 32.4, 33.7, 29.05):
        row = rasterize([box(-50.0, edge, -50.0, 50.0)], (-60.0, -60.0), 2.5,
                        (48, 48))[24]
        ramp = np.nonzero((row > 1e-9) & (row < 1 - 1e-9))[0]
        if len(ramp) == 0:          # 边正好压在像素边界上
            i = np.nonzero(row >= 0.5)[0][-1] + 1
            assert x[i] - 1.25 == pytest.approx(edge, abs=1e-9)
            continue
        i = ramp[-1]
        assert x[i] + 2.5 * (row[i] - 0.5) == pytest.approx(edge, abs=0.01)


def test_half_level_contour_error_is_small_fraction_of_a_pixel():
    """下游普遍用 contour(data, [0.5]) 取版图边, 这里给出它的误差上界"""
    x = -60.0 + (np.arange(48) + 0.5) * 2.5
    worst = 0.0
    for edge in np.linspace(29.0, 31.5, 41):
        row = rasterize([box(-50.0, edge, -50.0, 50.0)], (-60.0, -60.0), 2.5,
                        (48, 48))[24]
        i = np.nonzero(row >= 0.5)[0][-1] + 1
        f = (0.5 - row[i - 1]) / (row[i] - row[i - 1])
        worst = max(worst, abs(x[i - 1] + f * 2.5 - edge))
    # PIL 二值填充在同样条件下是 1.25 nm 量化台阶 + 1.25 nm 系统性外扩
    assert worst < 0.25


# ---------------- Mask 集成 ----------------

def test_mask_area_matches_analytic_dc_term():
    """maskfft_analytic 的直流项就是精确的多边形面积, 拿来当真值"""
    m = Mask()
    m.x_gridsize = m.y_gridsize = 2.5
    m.openGDS(PATH.gdsdir / "NOR2_X2.gds", 10, boundary=0.16)
    m.maskfft_analytic(4)
    exact = m.fdata[m.y_gridnum // 2, m.x_gridnum // 2].real
    assert m.data.sum() == pytest.approx(exact, rel=1e-9)


def test_mask_spectrum_matches_analytic_in_band():
    """位图 FFT 与解析频谱在带内应逐点接近 (差别只剩盒式核加权与混叠)"""
    m = Mask()
    m.x_gridsize = m.y_gridsize = 2.5
    m.openGDS(PATH.gdsdir / "NOR2_X2.gds", 10, boundary=0.16)
    nx, ny = m.x_gridnum, m.y_gridnum
    xc, yc = nx // 2, ny // 2
    f = 30

    m.maskfft()
    raster = m.fdata[yc - f: yc + f + 1, xc - f: xc + f + 1].copy()
    m.maskfft_analytic(f)
    ana = m.fdata[yc - f: yc + f + 1, xc - f: xc + f + 1]
    # PIL 二值填充在同样条件下是 7.8e-2 量级
    assert np.abs(raster - ana).max() / np.abs(ana).max() < 5e-3


def test_mask_is_grayscale_only_on_edges():
    m = Mask()
    m.x_gridsize = m.y_gridsize = 2.5
    m.openGDS(PATH.gdsdir / "NOR2_X2.gds", 10, boundary=0.16)
    assert m.data.dtype == np.float64
    assert m.data.min() == 0.0 and m.data.max() == 1.0
    gray = np.count_nonzero((m.data > 1e-9) & (m.data < 1 - 1e-9))
    # 灰度像素只应出现在边上, 数量约等于周长 / gridsize
    assert 0.3 < gray / (m.perimeter / 2.5) < 3.0


def test_mask_perimeter_is_euclidean_length():
    m = Mask(xmax=100, ymax=100, x_gridsize=2.0, y_gridsize=2.0, CD=1.0)
    m.polygons = [box(-30.0, 30.0, -10.0, 10.0)]
    m.poly2mask()
    assert m.perimeter == pytest.approx(2 * (60.0 + 20.0))
    assert m.data.sum() * 4.0 == pytest.approx(60.0 * 20.0, rel=1e-4)
