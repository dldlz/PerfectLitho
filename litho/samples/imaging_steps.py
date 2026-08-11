"""拆解空间像形成的完整过程

运行方式 (在项目根目录):

    python -m litho.samples.imaging_steps              # 保存图片+动图, 然后进入交互查看
    python -m litho.samples.imaging_steps --save-only  # 只保存, 不开窗口

交互查看器 (单窗口):
    <- / ->  或 p / n   前后切换步骤 (可随时退回上一步)
    滚轮 或 + / - 键    以光标(或视野中心)为中心缩放
    双击 或 0 键        复位视野 (工具栏 Home 按钮也可)
    悬停                状态栏显示格点行列号与像素值
    放大足够多时        每个格子中央直接标注数值

按物理链路逐步生成图片并保存到 output/imaging_steps/:

    step01  掩模图形 (版图)
    step02  掩模衍射频谱 (掩模 FFT, 对数显示) 与光瞳能收集的窗口
    step03  照明光源 (环形, 光瞳面强度分布)
    step04  投影物镜光瞳函数 (幅度与相位)
    step04b 不同离焦量下的光瞳相位 (离焦 = 同心环相位)
    step05  点扩散函数 PSF (光瞳的逆傅里叶变换)
    step06  光源互强度 (van Cittert-Zernike: 光源的逆傅里叶变换)
    step07  TCC 奇异值谱与 SOCS 本征核
    step08  各阶核的频域滤波与相干场强度
    step09  空间像逐阶累加过程
    step10  最终空间像 -> sigmoid resist model (litho.image.ImageHopkins.calRI) -> 胶像
    step11  不同离焦量下的空间像与胶像对比

最后将全过程合成为 imaging_steps.gif 动图。
"""

import os
import sys

import numpy as np

SAVE_ONLY = "--save-only" in sys.argv
if SAVE_ONLY:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from litho.config import PATH
from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.tcc import TCC
from litho.plot import make_figure_interactive

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0
GRIDSIZE = 2.5          # nm / pixel
GDS = "NOR2_X2.gds"
LAYER = 11
RESIST_THRESHOLD = 0.5  # sigmoid 阈值 (归一化 AI), 对应 image.py 的 resist_t
RESIST_A = 80           # sigmoid 陡峭度, 对应 image.py 的 resist_a
DEFOCUS_LIST = [0.0, 100.0, 200.0]  # nm, 离焦对比用

OUTDIR = os.path.join(str(PATH.repo), "output", "imaging_steps")
FRAME_SIZE = (8, 7.2)   # GIF 帧统一尺寸 (英寸), 底部留出讲解文字空间
FRAME_DPI = 100


def save_step(fig, name):
    path = os.path.join(OUTDIR, name)
    fig.savefig(path, dpi=FRAME_DPI)
    print("  saved", path)
    return path


def add_caption(fig, text):
    """在图底部加英文讲解文字"""
    fig.subplots_adjust(bottom=0.24, top=0.9)
    fig.text(0.5, 0.02, text, ha="center", va="bottom",
             fontsize=9.5, linespacing=1.5, color="0.15")


def resist_model(ai):
    """与 litho.image.ImageHopkins.calRI 相同的 sigmoid 光刻胶模型"""
    return 1.0 / (1.0 + np.exp(-RESIST_A * (ai - RESIST_THRESHOLD)))


def pattern_window(data, pad=40):
    rows = np.any(data, axis=1).nonzero()[0]
    cols = np.any(data, axis=0).nonzero()[0]
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, data.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, data.shape[1])
    win = (slice(r0, r1), slice(c0, c1))
    ext = [c0 * GRIDSIZE, c1 * GRIDSIZE, r0 * GRIDSIZE, r1 * GRIDSIZE]
    return win, ext


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)

    # ================= 计算部分 =================
    print("Step 1: 掩模图形 -- 版图上的设计图形, 二值透过率")
    D = FNUM * WAVELENGTH / NA
    m = Mask()
    m.x_gridsize = m.y_gridsize = GRIDSIZE
    m.openGDS(PATH.gdsdir / GDS, layername=LAYER, pixels_per_um=100,
              window=(D, D))
    m.maskfft()
    win, ext = pattern_window(m.data)

    print("Step 2: 衍射 -- 掩模把入射光散射成频谱, 细节对应高频")
    c = m.x_gridnum // 2
    x1, x2 = c - FNUM, c + FNUM + 1
    spec = np.log10(np.abs(m.fdata) + 1)
    zoom = 3 * FNUM
    sl_spec = slice(c - zoom, c + zoom)

    print("Step 3: 照明 -- 环形光源, 每个点是一个入射方向")
    s = Source()
    s.fnum = s.gnum = FNUM
    s.na = NA
    s.type = "annular"
    s.sigma_in = 0.6
    s.sigma_out = 0.8
    s.update()
    s.ifft()

    print("Step 4: 光瞳 -- NA 内的衍射级通过, 附加像差/离焦相位")
    lens = Lens()
    lens.na = NA
    lens.fnum = lens.gnum = FNUM
    lens.update()
    lens.calPupil()
    lens.calPSF()

    print("Step 4b: 离焦相位 -- defocus 在光瞳上叠加同心环相位")
    pupil_phases = []
    for dz in DEFOCUS_LIST:
        ld = Lens()
        ld.na = NA
        ld.fnum = ld.gnum = FNUM
        ld.defocus = dz
        ld.update()
        ld.calPupil()
        pupil_phases.append(np.angle(ld.fdata) * (np.abs(ld.fdata) > 0))

    print("Step 5: PSF -- 光瞳的逆傅里叶变换, 点物的衍射斑")
    psf = np.abs(lens.data) ** 2
    n_psf = psf.shape[0]
    dx_psf = 0.5 * WAVELENGTH / NA
    half_psf = int(800 / dx_psf)
    sl_psf = slice(n_psf // 2 - half_psf, n_psf // 2 + half_psf + 1)

    print("Step 6: 互强度 -- 光源的逆傅里叶变换 (van Cittert-Zernike)")
    J = s.spatMutualData.real
    nj = J.shape[0]
    dxj = 0.25 * WAVELENGTH / NA  # mdata 频率范围 ±2 -> 空间采样 λ/(4NA)
    halfj = int(500 / dxj)
    slj = slice(nj // 2 - halfj, nj // 2 + halfj + 1)

    print("Step 7: TCC -- 光源+光瞳合成部分相干算子, SVD 得本征核")
    t = TCC(s, lens)
    t.calMutualIntensity()
    t.calSpatTCC()
    t.svd()
    order = np.argsort(t.coefs)[::-1]
    coefs = t.coefs[order]
    kernels = t.kernels[:, :, order]

    print("Step 8: 滤波 -- 每阶核对裁剪后的掩模频谱加权 (频域相乘)")
    fields = []
    for ii in range(t.order):
        e = np.zeros((m.y_gridnum, m.x_gridnum), dtype=np.complex128)
        e[x1:x2, x1:x2] = kernels[:, :, ii] * m.fdata[x1:x2, x1:x2]
        f = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
        fields.append(f)

    print("Step 9: 叠加 -- 各阶强度按奇异值加权非相干求和")
    AI = np.zeros((m.y_gridnum, m.x_gridnum))
    partials = []
    for ii in range(t.order):
        AI += coefs[ii] * np.abs(fields[ii]) ** 2
        partials.append(AI.copy())
    AI_max = partials[-1].max()

    print("Step 10: 成像 -- 归一化空间像经 sigmoid resist model 得到胶像")
    ai = partials[-1] / AI_max
    RI = resist_model(ai)          # 与 image.py calRI() 相同
    resist = RI > 0.5              # 显影后的二值图形

    print("Step 11: 离焦 -- 不同 defocus 下重新计算 TCC 并成像")

    def aerial_at_defocus(dz):
        ld = Lens()
        ld.na = NA
        ld.fnum = ld.gnum = FNUM
        ld.defocus = dz
        td = TCC(s, ld)
        td.calMutualIntensity()
        td.calSpatTCC()
        td.svd()
        od = np.argsort(td.coefs)[::-1]
        cs = td.coefs[od]
        ks = td.kernels[:, :, od]
        ai_d = np.zeros((m.y_gridnum, m.x_gridnum))
        for k in range(td.order):
            e = np.zeros((m.y_gridnum, m.x_gridnum), dtype=np.complex128)
            e[x1:x2, x1:x2] = ks[:, :, k] * m.fdata[x1:x2, x1:x2]
            f = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
            ai_d += cs[k] * np.abs(f) ** 2
        return ai_d

    # defocus=0 直接复用主链路结果, 其余重新计算; 统一用对焦时的峰值归一化
    ai_defocus = [partials[-1]]
    for dz in DEFOCUS_LIST[1:]:
        print("  defocus = %.0f nm ..." % dz)
        ai_defocus.append(aerial_at_defocus(dz))
    ai_defocus = [a / AI_max for a in ai_defocus]

    # ================= 绘图函数 =================
    def draw_step01(fig):
        ax = fig.subplots()
        fig.suptitle("Step 1: Mask pattern (%s L%d)" % (GDS, LAYER),
                     fontsize=13)
        ax.imshow(m.data[win], cmap="gray", extent=ext, origin="lower")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        add_caption(fig, (
            "The mask carries the design layout as a binary transmission map:\n"
            "white = transparent, black = opaque (chrome).\n"
            "Feature sizes are comparable to the wavelength (193 nm),\n"
            "so diffraction, not geometry, will govern how this pattern prints."))

    def draw_step02(fig):
        ax = fig.subplots()
        fig.suptitle("Step 2: Mask diffraction spectrum (log)", fontsize=13)
        ax.imshow(spec[sl_spec, sl_spec], cmap="inferno",
                  extent=[-zoom, zoom, -zoom, zoom], origin="lower")
        rect = plt.Rectangle((-FNUM, -FNUM), 2 * FNUM, 2 * FNUM,
                             fill=False, color="cyan", lw=1.5)
        ax.add_patch(rect)
        ax.set_xlabel("frequency sample index")
        ax.set_title("cyan box = collectable by pupil (low-pass)", fontsize=10)
        add_caption(fig, (
            "Illuminated by light, the mask diffracts into a spectrum of plane waves\n"
            "(the 2D Fourier transform of the pattern). Fine features scatter to high\n"
            "spatial frequencies. Only the orders inside the cyan box fit within the lens\n"
            "aperture (NA); everything outside is lost forever -- the image is low-pass filtered."))

    def draw_step03(fig):
        ax = fig.subplots()
        fig.suptitle("Step 3: Illumination source (annular)", fontsize=13)
        im = ax.imshow(s.data, cmap="jet", extent=[-1, 1, -1, 1],
                       origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("fx (normalized)")
        ax.set_ylabel("fy (normalized)")
        add_caption(fig, (
            "The condenser illuminates the mask from many directions at once; this map\n"
            "shows the source intensity in the pupil plane (annular, sigma 0.6-0.8).\n"
            "Each source point is a mutually incoherent plane wave that shifts the mask\n"
            "spectrum across the pupil -- off-axis illumination lets higher orders through."))

    def draw_step04(fig):
        axes = fig.subplots(1, 2)
        fig.suptitle("Step 4: Projection lens pupil", fontsize=13)
        im = axes[0].imshow(np.abs(lens.fdata), cmap="jet",
                            extent=[-1, 1, -1, 1], origin="lower")
        axes[0].set_title("amplitude")
        fig.colorbar(im, ax=axes[0], shrink=0.7)
        im = axes[1].imshow(np.angle(lens.fdata) * (np.abs(lens.fdata) > 0),
                            cmap="jet", extent=[-1, 1, -1, 1], origin="lower")
        axes[1].set_title("phase")
        fig.colorbar(im, ax=axes[1], shrink=0.7)
        add_caption(fig, (
            "The projection lens acts entirely in the pupil plane: amplitude = 1 inside\n"
            "the NA circle and 0 outside (a hard low-pass filter), while the phase map\n"
            "carries aberrations and defocus (flat here = ideal, in-focus lens).\n"
            "Any diffraction order falling outside this circle does not reach the wafer."))

    def draw_step04b(fig):
        axes = fig.subplots(1, len(DEFOCUS_LIST))
        fig.suptitle("Step 4b: Pupil phase at different defocus", fontsize=13)
        im = None
        for ax, dz, phase in zip(axes, DEFOCUS_LIST, pupil_phases):
            im = ax.imshow(phase, cmap="jet", extent=[-1, 1, -1, 1],
                           origin="lower", vmin=-np.pi, vmax=np.pi)
            ax.set_title("defocus = %.0f nm" % dz, fontsize=10)
            ax.set_xlabel("fx (normalized to NA/wavelength)", fontsize=8)
        axes[0].set_ylabel("fy (normalized)", fontsize=8)
        add_caption(fig, (
            "Defocus adds a phase  phi(f) = 2*pi/lambda * dz * sqrt(1 - (NA*f)^2)  across\n"
            "the pupil: zero defocus gives a flat (all-green) phase, while moving the wafer\n"
            "out of focus produces concentric phase rings that grow with dz. High spatial\n"
            "frequencies (pupil edge) are disturbed first -- fine features blur before\n"
            "coarse ones as the wafer drifts out of focus."))
        # 布局定好后再放 colorbar (独立轴, 避免挤压面板), 刻度用 ±pi
        fig.subplots_adjust(right=0.86)
        cax = fig.add_axes([0.885, 0.42, 0.018, 0.28])
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        cb.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        cb.set_label("phase (rad)", fontsize=8, labelpad=2)

    def draw_step05(fig):
        ax = fig.subplots()
        fig.suptitle("Step 5: Point spread function |h|^2", fontsize=13)
        im = ax.imshow(psf[sl_psf, sl_psf], cmap="jet",
                       extent=[-half_psf * dx_psf, half_psf * dx_psf,
                               -half_psf * dx_psf, half_psf * dx_psf],
                       origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("x (nm)")
        add_caption(fig, (
            "The point spread function is the inverse Fourier transform of the pupil:\n"
            "the image of an infinitely small point object. Its central lobe width\n"
            "~ 0.5 * wavelength / NA (about 71 nm here) sets the resolution limit --\n"
            "the final image is essentially the layout blurred by this spot."))

    def draw_step06(fig):
        ax = fig.subplots()
        fig.suptitle("Step 6: Mutual intensity J(dx) of illumination",
                     fontsize=13)
        im = ax.imshow(J[slj, slj], cmap="RdBu_r",
                       extent=[-halfj * dxj, halfj * dxj,
                               -halfj * dxj, halfj * dxj],
                       origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("separation dx (nm)")
        add_caption(fig, (
            "By the van Cittert-Zernike theorem, the spatial coherence of the illumination\n"
            "J(dx) is the Fourier transform of the source map in Step 3. Two mask points\n"
            "separated by less than the coherence width interfere with each other;\n"
            "points farther apart add in intensity only. This function decides how\n"
            "'partially coherent' the imaging is."))

    def draw_step07(fig):
        fig.suptitle("Step 7: TCC singular values & SOCS kernels", fontsize=13)
        ax = fig.add_subplot(2, 4, 1)
        ax.semilogy(np.arange(1, len(coefs) + 1), coefs / coefs[0], "o-")
        ax.set_title("spectrum", fontsize=9)
        ax.grid(alpha=0.3)
        for ii in range(min(7, kernels.shape[2])):
            ax = fig.add_subplot(2, 4, ii + 2)
            ax.imshow(np.abs(kernels[:, :, ii]), cmap="jet", origin="lower")
            ax.set_title("kernel %d" % (ii + 1), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        add_caption(fig, (
            "The transmission cross coefficients (TCC) fuse source coherence (Step 6) and\n"
            "pupil (Step 4) into a single operator describing the whole optical system.\n"
            "Its singular value decomposition yields orthogonal 'coherent systems' (SOCS):\n"
            "the singular values drop quickly, so keeping only 7 kernels already\n"
            "reproduces the partially coherent image accurately."))

    def draw_step08(fig):
        axes = fig.subplots(2, 4)
        fig.suptitle("Step 8: Per-kernel filtered spectrum -> coherent field",
                     fontsize=13)
        axes[0, 0].imshow(np.abs(m.fdata[x1:x2, x1:x2]), cmap="inferno",
                          origin="lower")
        axes[0, 0].set_title("cropped spectrum", fontsize=9)
        for ii in range(7):
            ax = axes[(ii + 1) // 4, (ii + 1) % 4]
            ax.imshow(np.abs(fields[ii][win]) ** 2, cmap="jet",
                      extent=ext, origin="lower")
            ax.set_title("|E_%d|^2" % (ii + 1), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, 0].set_xticks([])
        axes[0, 0].set_yticks([])
        add_caption(fig, (
            "Each SOCS kernel multiplies the collected mask spectrum point-by-point\n"
            "(frequency-domain filtering), and an inverse FFT turns the result into one\n"
            "coherent field E_i at the wafer. |E_i|^2 is the image that kernel alone would\n"
            "form: kernel 1 captures most of the pattern, higher kernels add detail."))

    def draw_step09(fig):
        axes = fig.subplots(2, 4)
        fig.suptitle("Step 9: Aerial image accumulation (1..7 kernels)",
                     fontsize=13)
        for ii in range(7):
            ax = axes[ii // 4, ii % 4]
            ax.imshow(partials[ii][win] / AI_max, cmap="jet", vmin=0, vmax=1,
                      extent=ext, origin="lower")
            ax.set_title("sum of %d" % (ii + 1), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[1, 3].axis("off")
        add_caption(fig, (
            "Because the source points are mutually incoherent, the per-kernel images add\n"
            "in intensity, weighted by their singular values:  AI = sum_i sigma_i |E_i|^2.\n"
            "The first kernel dominates; each following kernel contributes a smaller\n"
            "correction until the aerial image converges."))

    def draw_step10(fig):
        axes = fig.subplots(2, 2)
        fig.suptitle("Step 10: Aerial image -> resist model -> printed pattern",
                     fontsize=13)
        im = axes[0, 0].imshow(ai[win], cmap="jet", extent=ext, origin="lower")
        axes[0, 0].set_title("aerial image AI (normalized)", fontsize=10)
        fig.colorbar(im, ax=axes[0, 0], shrink=0.8)

        xx = np.linspace(0, 1, 300)
        axes[0, 1].plot(xx, resist_model(xx), "b-")
        axes[0, 1].axvline(RESIST_THRESHOLD, color="r", ls="--", lw=0.8)
        axes[0, 1].set_title("resist model: RI = 1/(1+exp(-a(AI-t)))",
                             fontsize=10)
        axes[0, 1].set_xlabel("AI", fontsize=9)
        axes[0, 1].set_ylabel("RI", fontsize=9)
        axes[0, 1].text(RESIST_THRESHOLD + 0.03, 0.15,
                        "t = %.2f\na = %d" % (RESIST_THRESHOLD, RESIST_A),
                        fontsize=9, color="r")
        axes[0, 1].grid(alpha=0.3)

        im = axes[1, 0].imshow(RI[win], cmap="jet", vmin=0, vmax=1,
                               extent=ext, origin="lower")
        axes[1, 0].set_title("continuous resist image RI", fontsize=10)
        fig.colorbar(im, ax=axes[1, 0], shrink=0.8)

        axes[1, 1].imshow(resist[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[1, 1].contour(m.data[win], [0.5], colors="r", linewidths=0.8,
                           extent=ext)
        axes[1, 1].set_title("printed pattern (red = layout)", fontsize=10)
        add_caption(fig, (
            "The photoresist converts the smooth aerial image into a printed pattern via\n"
            "a sigmoid response (same model as litho.image.ImageHopkins.calRI):\n"
            "RI = 1/(1+exp(-a(AI-t))) with a = %d, t = %.2f. The steep slope makes it act\n"
            "almost like a hard threshold; developing then yields the binary pattern.\n"
            "Rounded corners and line-end pullback vs the layout are optical proximity effects."
            % (RESIST_A, RESIST_THRESHOLD)))

    def draw_step11(fig):
        axes = fig.subplots(2, len(DEFOCUS_LIST))
        fig.suptitle("Step 11: Impact of defocus on the aerial image",
                     fontsize=13)
        im = None
        for jj, (dz, a) in enumerate(zip(DEFOCUS_LIST, ai_defocus)):
            im = axes[0, jj].imshow(a[win], cmap="jet", vmin=0, vmax=1,
                                    extent=ext, origin="lower")
            axes[0, jj].set_title("AI, dz = %.0f nm" % dz, fontsize=10)
            axes[1, jj].imshow(resist_model(a[win]) > 0.5, cmap="gray",
                               extent=ext, origin="lower")
            axes[1, jj].contour(m.data[win], [0.5], colors="r",
                                linewidths=0.8, extent=ext)
            axes[1, jj].set_title("resist, dz = %.0f nm" % dz, fontsize=10)
            for ax in (axes[0, jj], axes[1, jj]):
                ax.set_xticks([])
                ax.set_yticks([])
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
        add_caption(fig, (
            "The full imaging chain is recomputed with the defocus phase of Step 4b in the\n"
            "pupil (all images normalized to the in-focus peak). Defocus lowers contrast\n"
            "and peak intensity, so lines thin out and eventually break in the resist.\n"
            "The usable focus budget (depth of focus) ~ wavelength / NA^2 = %.0f nm here,\n"
            "which is why 200 nm of defocus is already destructive."
            % (WAVELENGTH / NA ** 2)))

    def make_accum_page(ii):
        def draw(fig):
            ax = fig.subplots()
            fig.suptitle("Aerial image building up: %d / %d kernels"
                         % (ii + 1, t.order), fontsize=13)
            im = ax.imshow(partials[ii][win] / AI_max, cmap="jet",
                           vmin=0, vmax=1, extent=ext, origin="lower")
            fig.colorbar(im, ax=ax)
            ax.set_xlabel("x (nm)")
            add_caption(fig, (
                "Incoherent superposition:  AI = sum_i sigma_i |E_i|^2,  now with i = 1..%d.\n"
                "Each added coherent system sharpens the image slightly; the weights\n"
                "(singular values) shrink fast, so the picture barely changes after\n"
                "the first few kernels -- this is why SOCS truncation works." % (ii + 1)))
        return "frame_accum_%d.png" % (ii + 1), draw

    def make_defocus_page(dz, a):
        def draw(fig):
            ax = fig.subplots()
            fig.suptitle("Defocus impact: dz = %.0f nm" % dz, fontsize=13)
            im = ax.imshow(a[win], cmap="jet", vmin=0, vmax=1,
                           extent=ext, origin="lower")
            fig.colorbar(im, ax=ax)
            ax.set_xlabel("x (nm)")
            add_caption(fig, (
                "Moving the wafer %.0f nm away from best focus adds the concentric pupil\n"
                "phase of Step 4b. Contrast and peak intensity drop (all frames share the\n"
                "in-focus normalization), so the same resist threshold prints thinner,\n"
                "eventually broken, lines." % dz))
        return "frame_defocus_%.0f.png" % dz, draw

    PAGES = [
        ("step01_mask.png", draw_step01),
        ("step02_spectrum.png", draw_step02),
        ("step03_source.png", draw_step03),
        ("step04_pupil.png", draw_step04),
        ("step04b_pupil_defocus.png", draw_step04b),
        ("step05_psf.png", draw_step05),
        ("step06_mutual_intensity.png", draw_step06),
        ("step07_tcc_kernels.png", draw_step07),
        ("step08_coherent_fields.png", draw_step08),
        ("step09_accumulation.png", draw_step09),
    ]
    PAGES += [make_accum_page(ii) for ii in range(t.order)]
    PAGES.append(("step10_final.png", draw_step10))
    PAGES += [make_defocus_page(dz, a)
              for dz, a in zip(DEFOCUS_LIST, ai_defocus)]
    PAGES.append(("step11_defocus.png", draw_step11))

    # ================= 保存图片 =================
    print("保存各步骤图片 ...")
    paths = {}
    for name, draw in PAGES:
        fig = plt.figure(figsize=FRAME_SIZE)
        draw(fig)
        paths[name] = save_step(fig, name)
        plt.close(fig)

    # ================= GIF 动图 =================
    print("合成动图 ...")
    seq_names = (
        [name for name, _ in PAGES[:9]]                    # step1-4, 4b, 5-8
        + ["frame_accum_%d.png" % (ii + 1) for ii in range(t.order)]
        + ["step10_final.png"]
        + ["frame_defocus_%.0f.png" % dz for dz in DEFOCUS_LIST]
        + ["step11_defocus.png"]
    )
    images = [Image.open(paths[n]).convert("P", palette=Image.ADAPTIVE)
              for n in seq_names]
    gif_path = os.path.join(OUTDIR, "imaging_steps.gif")
    images[0].save(
        gif_path, save_all=True, append_images=images[1:],
        duration=1300, loop=0,
    )
    print("动图已保存:", gif_path)
    print("全部图片位于:", OUTDIR)

    # ================= 交互查看器 =================
    if not SAVE_ONLY:
        # 方向键留给翻页, 从 matplotlib 默认快捷键中移除
        plt.rcParams["keymap.back"] = [
            k for k in plt.rcParams["keymap.back"] if k != "left"]
        plt.rcParams["keymap.forward"] = [
            k for k in plt.rcParams["keymap.forward"] if k != "right"]

        state = {"idx": 0}
        fig = plt.figure(figsize=FRAME_SIZE)

        def render():
            fig.clf()
            name, draw = PAGES[state["idx"]]
            draw(fig)
            fig.text(0.99, 0.985,
                     "%d / %d   [<-/-> page, +/- zoom, 0 reset]"
                     % (state["idx"] + 1, len(PAGES)),
                     ha="right", va="top", fontsize=9, color="0.4")
            make_figure_interactive(fig)
            try:
                fig.canvas.manager.set_window_title(
                    "imaging steps  %d/%d  %s"
                    % (state["idx"] + 1, len(PAGES), name))
            except AttributeError:
                pass
            fig.canvas.draw_idle()

        def on_key(event):
            if event.key in ("right", "n", " "):
                state["idx"] = (state["idx"] + 1) % len(PAGES)
                render()
            elif event.key in ("left", "p", "backspace"):
                state["idx"] = (state["idx"] - 1) % len(PAGES)
                render()

        fig.canvas.mpl_connect("key_press_event", on_key)
        print(
            "\n[交互查看] <-/-> (或 p/n) 前后切换步骤; 滚轮或 +/- 键缩放; "
            "双击或 0 键复位 (工具栏 Home 也可); "
            "悬停查看像素值, 放大后格子内直接标数值"
        )
        render()
        plt.show()
