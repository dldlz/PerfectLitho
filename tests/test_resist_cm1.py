"""CM1 胶模型 / 遗传算法 / CD 量测的单元测试

分三层:

  1. 数学部件   LG 基函数的解析频谱、频域卷积、亚像素 CD 量测
  2. 优化器     GA 在已知极小点的测试函数上的收敛
  3. 端到端     小光学系统上跑一遍 "造数据 -> 标定", 验证链路自洽
"""

import numpy as np
import pytest
import scipy.signal as sg

from litho.blackbox import BlackBoxResist, Perturbation, generate_dataset
from litho.ga import minimize_ga
from litho.gauge import (GaugeSet, calibrate_cm1, calibrate_constant_threshold,
                         iso_space_pattern, linespace_pattern, measure_cd)
from litho.lens import Lens
from litho.resist import (CM1Model, CM1Term, SigmoidResist, SpectrumCache,
                          lg_kernel, lg_spectrum)
from litho.source import Source
from litho.tcc import TCC


# ============================ 1. 数学部件 ============================
@pytest.mark.parametrize("p", [0, 1, 2])
def test_lg_spectrum_is_fft_of_kernel(p):
    """解析频谱必须等于空域核的数值傅里叶变换 (自傅里叶性质的验证)

    CM1 的求值全在频域, 从不生成空域核; 若这条对不上, 所有卷积都是错的
    """
    sigma, dx, n = 12.0, 1.0, 512
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    kernel = lg_kernel(X ** 2 + Y ** 2, sigma, p)

    numeric = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(kernel))
    ).real * dx ** 2
    f = np.fft.fftshift(np.fft.fftfreq(n, dx))
    FX, FY = np.meshgrid(f, f)
    analytic = lg_spectrum(FX ** 2 + FY ** 2, sigma, p)

    assert np.abs(numeric - analytic).max() < 2e-4


def test_lg_spectrum_unit_dc_gain():
    """直流增益为 1: 卷积不改变常量本底, 否则阈值会随 sigma 漂移"""
    for sigma in (5.0, 20.0, 80.0):
        for p in (0, 1, 2, 3):
            assert lg_spectrum(0.0, sigma, p) == pytest.approx(1.0)


def test_spectrum_cache_matches_spatial_convolution():
    """频域求值 == 空域卷积 (取远离边界的内区, 避开周期延拓差异)"""
    dx, n, sigma = 2.5, 256, 15.0
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    image = np.exp(-(X ** 2 + Y ** 2) / (2 * 60.0 ** 2))

    cache = SpectrumCache(image, dx, ndim=2)
    got = cache.term(CM1Term("lg", k=1, p=1, sigma=sigma))

    # 核网格取奇数点, "same" 才是严格居中的 (偶数会错半个像素)
    xk = (np.arange(129) - 64) * dx
    XK, YK = np.meshgrid(xk, xk)
    kernel = lg_kernel(XK ** 2 + YK ** 2, sigma, 1) * dx ** 2
    want = sg.fftconvolve(image, kernel, "same")

    inner = slice(n // 4, 3 * n // 4)
    assert np.abs(got[inner, inner] - want[inner, inner]).max() < 1e-6


def test_spectrum_cache_reduces_1d_and_2d_consistently():
    """沿 y 不变的图形: 一维求值必须与二维求值的中心切线一致

    gauge 靠这条性质把线空阵列的二维卷积降为一维 (省两个数量级)
    """
    dx, n, sigma = 5.0, 128, 18.0
    x = (np.arange(n) - n // 2) * dx
    profile = 0.5 * (1 + np.cos(2 * np.pi * x / 200.0))
    patch = np.tile(profile, (n, 1))

    term = CM1Term("lg", k=2, p=1, sigma=sigma)
    got_1d = SpectrumCache(profile, dx, ndim=1).term(term)
    got_2d = SpectrumCache(patch, dx, ndim=2).term(term)

    assert np.abs(got_1d - got_2d[n // 2]).max() < 1e-9


def test_measure_cd_subpixel_accuracy():
    """亚像素量测: 5 nm 网格上的 CD 误差要远小于要拟合的 1 nm 量级"""
    pitch, threshold = 200.0, 0.4
    dx = 5.0
    x = np.arange(-400.0, 400.0 + dx, dx)
    profile = 0.5 * (1 + np.cos(2 * np.pi * x / pitch))

    # cos 曲线阈值交点的闭式解
    edge = pitch / (2 * np.pi) * np.arccos(2 * threshold - 1)
    got = measure_cd(x, profile, threshold, 0.0, "line")

    assert got == pytest.approx(2 * edge, abs=0.05)


def test_measure_cd_reports_unprinted_as_nan():
    """没印出来的图形返回 nan, 由标定层记为失败并惩罚"""
    x = np.arange(-100.0, 100.0, 5.0)
    flat = np.full_like(x, 0.1)
    assert np.isnan(measure_cd(x, flat, 0.5, 0.0, "line"))


def test_measure_cd_space_tone():
    """space 量的是暗区宽度, 与 line 互补 (同一周期内两者之和 = pitch)"""
    pitch, threshold = 200.0, 0.5
    dx = 2.5
    x = np.arange(-600.0, 600.0 + dx, dx)
    profile = 0.5 * (1 + np.cos(2 * np.pi * x / pitch))

    line = measure_cd(x, profile, threshold, 0.0, "line")
    space = measure_cd(x, profile, threshold, pitch / 2, "space")
    assert line + space == pytest.approx(pitch, abs=0.05)


# ============================ 2. 优化器 ============================
def test_ga_solves_shifted_sphere():
    """光滑单峰函数: GA 应收敛到全局极小 (基本正确性)"""
    target = np.array([1.5, -3.0, 7.25])

    def sphere(v):
        return float(np.sum((v - target) ** 2))

    result = minimize_ga(sphere, (np.full(3, -10.0), np.full(3, 10.0)),
                         pop_size=40, generations=80, seed=1)
    assert result.fun < 1e-3
    assert np.abs(result.x - target).max() < 0.05


def test_ga_escapes_local_minima():
    """Rastrigin: 布满局部极小, 检验退火变异 + BLX 的全局搜索能力"""
    def rastrigin(v):
        return float(10 * len(v)
                     + np.sum(v ** 2 - 10 * np.cos(2 * np.pi * v)))

    result = minimize_ga(rastrigin, (np.full(4, -5.12), np.full(4, 5.12)),
                         pop_size=60, generations=200, seed=0)
    assert result.fun < 1.0


def test_ga_best_is_monotonic_and_respects_bounds():
    """精英保留 => 每代最优单调不退化; 所有个体都必须在箱型约束内"""
    lo, hi = np.array([-1.0, 0.0]), np.array([1.0, 2.0])

    def far(v):
        return float(np.sum((v - np.array([5.0, 5.0])) ** 2))

    result = minimize_ga(far, (lo, hi), pop_size=20, generations=30, seed=2)
    assert np.all(np.diff(result.history) <= 1e-12)
    assert np.all(result.x >= lo) and np.all(result.x <= hi)
    # 极小点在界外, 解应贴在角上
    assert result.x == pytest.approx(hi, abs=1e-6)


def test_ga_batch_matches_serial():
    """批量求值只是把同一批个体一次算完, 结果必须与逐个求值一致"""
    def sphere(v):
        return float(np.sum(v ** 2))

    def sphere_batch(pop):
        return np.sum(np.asarray(pop) ** 2, axis=1)

    bounds = (np.full(3, -4.0), np.full(3, 4.0))
    a = minimize_ga(sphere, bounds, pop_size=24, generations=20, seed=7)
    b = minimize_ga(sphere_batch, bounds, pop_size=24, generations=20, seed=7,
                    batch=True)
    assert a.fun == pytest.approx(b.fun)
    assert a.x == pytest.approx(b.x)


# ======================== 3. 模型参数管理 ========================
def test_cm1_vector_roundtrip():
    model = CM1Model.default()
    vector = model.to_vector()
    assert len(vector) == len(model.param_names)

    shifted = vector + 0.1
    back = model.copy_with(shifted).to_vector()
    assert back == pytest.approx(shifted)


def test_cm1_first_coefficient_is_fixed():
    """(c, t) 整体缩放不改变轮廓, 第一项系数必须被固定掉这个退化方向"""
    model = CM1Model.default()
    assert model.terms[0].c == 1.0
    assert "c1[lg]" not in model.param_names


def test_cm1_sigma_link_shares_value():
    """链接的项共享 sigma, 且不占用独立标定量"""
    model = CM1Model.default()
    linked = [i for i, t in enumerate(model.terms) if t.sigma_link >= 0]
    assert linked, "默认形式应当存在共享 sigma 的项"

    model.from_vector(model.to_vector())
    for i in linked:
        assert model.terms[i].sigma == model.terms[model.terms[i].sigma_link].sigma
    for i in linked:
        assert "sigma%d[%s]" % (i + 1, model.terms[i].kind) not in model.param_names


def test_cm1_sigma_link_must_point_backwards():
    with pytest.raises(ValueError):
        CM1Model([CM1Term("lg", sigma=10.0, c=1.0),
                  CM1Term("lg", sigma=10.0, c=0.5, sigma_link=1)])


def test_cm1_json_roundtrip(tmp_path):
    model = CM1Model.default()
    model.from_vector(model.to_vector() * 1.05)
    path = model.save(str(tmp_path / "cm1.json"))

    loaded = CM1Model.load(path)
    assert loaded.threshold == pytest.approx(model.threshold)
    assert loaded.to_vector() == pytest.approx(model.to_vector())

    ai = np.random.default_rng(0).random((64, 64))
    assert loaded.signal(ai, 5.0) == pytest.approx(model.signal(ai, 5.0))


def test_cm1_scale_invariance_of_contour():
    """R 与 t 同乘一个正数, 轮廓不变 -- 潜像的绝对幅度没有物理意义"""
    dx = 5.0
    x = np.arange(-300.0, 300.0, dx)
    ai = 0.5 * (1 + np.cos(2 * np.pi * x / 180.0))

    model = CM1Model.default()
    scaled = CM1Model.default()
    for term in scaled.terms:
        term.c *= 3.0
    scaled.threshold = model.threshold * 3.0

    a = measure_cd(x, model.signal(ai, dx), model.threshold)
    b = measure_cd(x, scaled.signal(ai, dx), scaled.threshold)
    assert a == pytest.approx(b, abs=1e-6)


def test_sigmoid_contour_is_constant_threshold():
    """sigmoid 单调 => RI > 0.5 与 AI > t 是同一条轮廓"""
    ai = np.linspace(0, 1, 101)
    model = SigmoidResist(threshold=0.37)
    assert np.array_equal(model.response(ai) > 0.5, ai > model.threshold)


# ========================== 4. 黑盒真值模型 ==========================
def _cosine_profile(dx=5.0, pitch=200.0, span=1200.0):
    x = np.arange(-span / 2, span / 2 + dx, dx)
    return x, 0.05 + 0.55 * (1 + np.cos(2 * np.pi * x / pitch)) / 2


def test_blackbox_cd_grows_with_dose():
    """剂量越大, 亮线越宽 (正胶 line tone 的基本剂量响应)"""
    x, ai = _cosine_profile()
    cds = []
    for dose in (0.9, 1.0, 1.1):
        bb = BlackBoxResist(dose=dose)
        cds.append(measure_cd(x, bb.signal(ai, 5.0), bb.threshold))
    assert cds[0] < cds[1] < cds[2]


def test_blackbox_acid_diffusion_smooths_latent_image():
    """扩散长度越大, 潜像越平 (峰谷差越小)"""
    x, ai = _cosine_profile()
    ranges = [np.ptp(BlackBoxResist(sigma_acid=s).signal(ai, 5.0))
              for s in (4.0, 14.0, 40.0)]
    assert ranges[0] > ranges[1] > ranges[2]


def test_blackbox_is_not_expressible_as_constant_threshold_on_ai():
    """黑盒潜像不是空间像的单调函数, 否则这个标定练习就没有意义了"""
    x, ai = _cosine_profile(pitch=160.0)
    x2, ai2 = _cosine_profile(pitch=600.0)
    bb = BlackBoxResist()

    # 同一空间像强度在两种周期下对应不同的潜像值 -> 无法用逐点阈值统一
    r1 = np.interp(0.4, ai[x <= 0][::-1], bb.signal(ai, 5.0)[x <= 0][::-1])
    r2 = np.interp(0.4, ai2[x2 <= 0][::-1], bb.signal(ai2, 5.0)[x2 <= 0][::-1])
    assert abs(r1 - r2) > 1e-3


# ============================ 5. 端到端 ============================
@pytest.fixture(scope="module")
def small_gauge_set():
    """小光学系统 + 三个图形, 用于快速跑通整条标定链路

    fnum 取 22 是下限: 计算窗口 fnum*lambda/na 要装下最偏的那个量测点
    (pitch 400 的空宽量测点偏离原点 200 nm) 加上 2560 nm 的切线长度
    """
    na, fnum = 1.35, 22
    s = Source(na=na, sigma_in=0.6, sigma_out=0.8, source_type="annular")
    s.fnum = s.gnum = fnum
    s.update()
    s.ifft()
    lens = Lens(na=na)
    lens.fnum = lens.gnum = fnum
    lens.update()
    lens.calPupil()

    tcc = TCC(s, lens)
    tcc.calMutualIntensity()
    tcc.calSpatTCC()
    tcc.svd()

    span = 2 * int(round(fnum * s.wavelength / na / 2.5 / 2)) * 2.5
    patterns = [linespace_pattern(80.0, 200.0, span),
                linespace_pattern(80.0, 400.0, span),
                iso_space_pattern(100.0, span)]
    return GaugeSet(tcc, fnum, patterns=patterns, verbose=False)


def test_gauge_set_prints_expected_geometry(small_gauge_set):
    """线宽 + 相邻空宽必须回到周期

    量测点分别在 x=0 与 x=pitch/2, 两个 CD 共用中间那条边, 所以闭合误差
    直接暴露 "空间像与量测坐标错位" 与 "亚像素插值不准" 两类错误.
    只对密集周期严格要求: 大周期时窗口边界上被裁掉的那条线破坏了严格
    周期性, 闭合误差随窗口变大而收敛 (fnum 22 约 1.5 nm, fnum 32 约 0.9 nm)
    """
    gs = small_gauge_set
    by_name = dict(zip(gs.names, gs.predict(SigmoidResist(threshold=0.3))))

    for pitch, tol in ((200, 0.1), (400, 2.0)):
        line = by_name["LS_P%d_CD80_line" % pitch]
        space = by_name["LS_P%d_CD80_space" % pitch]
        assert np.isfinite(line) and np.isfinite(space)
        assert 0 < line < pitch and 0 < space < pitch
        assert line + space == pytest.approx(pitch, abs=tol)


def test_gauge_set_cd_increases_with_dose(small_gauge_set):
    """阈值降低 (等于加剂量) 使亮线变宽, 对所有 line gauge 成立"""
    gs = small_gauge_set
    low = gs.predict(SigmoidResist(threshold=0.35))
    high = gs.predict(SigmoidResist(threshold=0.25))
    lines = [i for i, g in enumerate(gs.gauges) if g.site.tone == "line"]
    assert lines
    for i in lines:
        assert high[i] > low[i]


def test_constant_threshold_scan_finds_grid_optimum(small_gauge_set):
    """基线标定是穷举扫描, 结果必须是网格上的真极小 (无随机性)"""
    gs = small_gauge_set
    targets, _ = generate_dataset(gs, BlackBoxResist(), verbose=False)
    model, rms = calibrate_constant_threshold(gs, targets, num=61)

    grid = [gs.rms(SigmoidResist(threshold=th), targets)
            for th in np.linspace(0.05, 0.95, 61)]
    assert rms == pytest.approx(min(grid))
    assert gs.rms(model, targets) == pytest.approx(rms)


def test_perturbation_is_reproducible_and_bounded(small_gauge_set):
    """同一 seed 必须给出同一批数据 (标定实验要可复现)"""
    gs = small_gauge_set
    pt = Perturbation(cd_noise=0.5, cd_bias=0.3, seed=11)
    a, truth_a = generate_dataset(gs, perturb=pt, verbose=False)
    b, truth_b = generate_dataset(gs, perturb=pt, verbose=False)

    assert a == pytest.approx(b)
    assert truth_a == pytest.approx(truth_b)
    # 无扰动时 measured 就是 truth
    clean, truth = generate_dataset(gs, verbose=False)
    assert clean == pytest.approx(truth)


def test_calibration_never_worse_than_starting_point(small_gauge_set):
    """精英保留保证标定结果不差于初值, 且返回值与报告的 RMS 自洽"""
    gs = small_gauge_set
    targets, _ = generate_dataset(gs, BlackBoxResist(), verbose=False)

    start = CM1Model.default()
    best, result = calibrate_cm1(gs, targets, pop_size=16, generations=8,
                                 seed=0, verbose=False)
    assert gs.rms(best, targets) == pytest.approx(result.fun)
    assert result.fun <= gs.rms(start, targets) + 1e-9


def test_calibration_recovers_a_cm1_truth(small_gauge_set):
    """真值就在 CM1 的表达能力之内时, 标定应把残差压到亚纳米

    这是对标定程序本身的检验 (与拟合黑盒的能力无关): 若这条不过,
    说明目标函数、参数向量化或 GA 有错, 而不是模型形式不够
    """
    gs = small_gauge_set
    truth = CM1Model.default(threshold=0.32)
    truth.terms[1].c = 0.35
    truth.terms[0].sigma = 20.0
    truth._sync_sigma()
    targets = gs.predict(truth)
    assert np.all(np.isfinite(targets))

    _, baseline = calibrate_constant_threshold(gs, targets, num=181)
    best, result = calibrate_cm1(gs, targets, pop_size=32, generations=60,
                                 seed=0, verbose=False)
    assert result.fun < 1.0
    assert result.fun < 0.3 * baseline
    assert best.threshold > 0
