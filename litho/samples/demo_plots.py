"""成像链路演示脚本

运行方式 (在项目根目录):

    python -m litho.samples.demo_plots

包含四个演示:
1. 不同离焦量下的 PSF 截面 (二维热图看不出的差异, 截面曲线一目了然)
2. 网格匹配条件下的 Hopkins 空间像 (掩模窗口宽度 D = fnum * wavelength / na)
3. SOCS 分解: 分别用前 1 / 3 / 7 阶核合成空间像, 展示奇异谱快速收敛
4. 工艺节点对比: 同一图形在 CD=40nm 与 CD=90nm 下的成像保真度 (k1 因子的影响)
"""

import numpy as np
import matplotlib.pyplot as plt

from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.tcc import TCC
from litho.image import ImageHopkins

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0

MASK_POLYGONS = [
    [[-1, 6], [-1, 2], [1, 2], [1, 1], [6, 1], [6, 0],
     [0, 0], [0, 1], [-2, 1], [-2, 6], [-1, 6]],
    [[6, -1], [6, -2], [1, -2], [1, -3], [4, -3], [4, -6],
     [3, -6], [3, -4], [0, -4], [0, -1], [6, -1]],
]


def demo_defocus_profiles():
    """PSF 截面随离焦量的变化"""
    profiles = {}
    peaks = {}
    for dz in [0, 200, 400, 800]:
        lens = Lens()
        lens.na = 0.85
        lens.defocus = dz
        lens.update()
        lens.calPupil()
        lens.calPSF()
        intensity = np.abs(lens.data) ** 2
        peaks[dz] = intensity.max()
        profiles[dz] = intensity[intensity.shape[0] // 2, :]

    lens0 = Lens()
    lens0.na = 0.85
    dx = 0.5 * lens0.wavelength / lens0.na  # 空间采样间隔 = lambda/(2NA)
    n = len(profiles[0])
    x = (np.arange(n) - n // 2) * dx

    fig, ax = plt.subplots(figsize=(8, 5))
    for dz, prof in profiles.items():
        ax.plot(x, prof / peaks[0], label="defocus %d nm" % dz)
    ax.set_xlim(-600, 600)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("normalized intensity")
    ax.set_title("PSF cross-section vs defocus (na=0.85)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()


def _build_mask(cd):
    """按给定 CD 构建网格匹配的掩模"""
    window = FNUM * WAVELENGTH / NA  # 匹配条件: 掩模窗口宽度

    m = Mask()
    m.x_range = [-window / 2, window / 2]
    m.y_range = [-window / 2, window / 2]
    m.x_gridsize = 1.0
    m.y_gridsize = 1.0
    m.CD = cd
    m.polygons = MASK_POLYGONS
    m.poly2mask()
    m.maskfft()
    return m


def _build_matched_setup():
    """构建网格匹配的 Mask / Source / Lens / TCC"""
    m = _build_mask(45)

    s = Source()
    s.fnum = s.gnum = FNUM
    s.na = NA
    s.type = "annular"
    s.sigma_in = 0.6
    s.sigma_out = 0.8

    lens = Lens()
    lens.na = NA
    lens.fnum = lens.gnum = FNUM

    t = TCC(s, lens)
    t.calMutualIntensity()
    t.calSpatTCC()
    t.svd()
    return m, t


def demo_hopkins_image(m, t):
    """掩模与 Hopkins 空间像"""
    img = ImageHopkins(m, t)
    img.calAI()

    c = m.x_gridnum // 2
    half = 400
    win = slice(c - half, c + half)
    ext = [-half, half, -half, half]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(m.data[win, win], cmap="gray", extent=ext)
    axes[0].set_title("Mask (center %dnm)" % (2 * half))
    im = axes[1].imshow(img.AI[win, win], cmap="jet", extent=ext)
    axes[1].set_title("Aerial Image (Hopkins)")
    fig.colorbar(im, ax=axes[1])
    fig.tight_layout()


def demo_socs_convergence(m, t):
    """前 1 / 3 / 7 阶核合成空间像的对比"""
    img = ImageHopkins(m, t)

    order = np.argsort(t.coefs)[::-1]  # svds 奇异值为升序, 需降序排列
    coefs = t.coefs[order]
    kernels = t.kernels[:, :, order]

    def cal_ai(nk):
        ai = np.zeros((m.y_gridnum, m.x_gridnum))
        for ii in range(nk):
            e = np.zeros((m.y_gridnum, m.x_gridnum), dtype=np.complex128)
            e[img.y1:img.y2, img.x1:img.x2] = (
                kernels[:, :, ii] * m.fdata[img.y1:img.y2, img.x1:img.x2]
            )
            field = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
            ai += coefs[ii] * np.abs(field) ** 2
        return ai

    ais = {nk: cal_ai(nk) for nk in [1, 3, 7]}
    ref = ais[7]
    for nk in [1, 3]:
        err = np.max(np.abs(ais[nk] - ref)) / ref.max()
        print("前 %d 阶核 vs 7 阶: 最大相对偏差 %.2f%%" % (nk, err * 100))

    c = m.x_gridnum // 2
    half = 400
    win = slice(c - half, c + half)
    ext = [-half, half, -half, half]
    vmax = ref[win, win].max()

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    axes[0].imshow(m.data[win, win], cmap="gray", extent=ext)
    axes[0].set_title("Mask")
    for k, nk in enumerate([1, 3, 7]):
        im = axes[k + 1].imshow(
            ais[nk][win, win], cmap="jet", extent=ext, vmin=0, vmax=vmax
        )
        axes[k + 1].set_title("Aerial image: %d kernel(s)" % nk)
        fig.colorbar(im, ax=axes[k + 1])
    fig.tight_layout()


def demo_k1_compare(t, cds=(40, 90)):
    """同一图形在不同工艺 CD 下的成像保真度对比

    k1 = CD * NA / wavelength 决定空间像与掩模的相似程度:
    k1 接近 0.25 (理论极限) 时图形严重失真, k1 越大成像越忠实
    """
    fig, axes = plt.subplots(len(cds), 3, figsize=(15, 4.75 * len(cds)))
    for row, cd in enumerate(cds):
        m = _build_mask(cd)
        img = ImageHopkins(m, t)
        img.calAI()

        k1 = cd * NA / WAVELENGTH
        c = m.x_gridnum // 2
        half = int(400 * cd / 45)  # 视野随图形尺寸缩放
        win = slice(c - half, c + half)
        ext = [-half, half, -half, half]

        axes[row, 0].imshow(m.data[win, win], cmap="gray", extent=ext)
        axes[row, 0].set_title("Mask CD=%dnm (k1=%.2f)" % (cd, k1))
        im = axes[row, 1].imshow(img.AI[win, win], cmap="jet", extent=ext)
        axes[row, 1].set_title("Aerial image")
        fig.colorbar(im, ax=axes[row, 1])

        resist = img.AI > 0.5 * img.AI[win, win].max()
        axes[row, 2].imshow(resist[win, win], cmap="gray", extent=ext)
        axes[row, 2].contour(
            np.flipud(m.data[win, win]), levels=[0.5], colors="r",
            linewidths=0.8, extent=ext,
        )
        axes[row, 2].set_title("Resist contour (red = mask)")
    fig.tight_layout()


if __name__ == "__main__":
    from litho.plot import show

    demo_defocus_profiles()
    m, t = _build_matched_setup()
    demo_hopkins_image(m, t)
    demo_socs_convergence(m, t)
    demo_k1_compare(t, cds=(40, 90))
    show()
