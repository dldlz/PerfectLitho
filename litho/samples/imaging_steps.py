"""拆解空间像形成的完整过程

运行方式 (在项目根目录):

    python -m litho.samples.imaging_steps              # 保存图片+动图, 然后进入交互查看
    python -m litho.samples.imaging_steps --save-only  # 只保存, 不开窗口
    python -m litho.samples.imaging_steps --retrain-cm1 [--cm1-pop 48 --cm1-gen 70]
                                                       # 重新标定 step10b 的胶模型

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
    step10  最终空间像 -> 常数阈值 sigmoid 胶像 (基线)
    step10b 黑盒晶圆数据 -> 遗传算法标定 CM1 -> 带空间效应的胶像
    step11  不同离焦量下的空间像与胶像对比
    step12  光源偏振 (TE/TM) 的向量成像对比: 偏振矢量示意 + 空间像差异
    step13  ILT 逆光刻: 梯度下降反演掩模, OPC 前后胶像对比
    step14  多版图画廊: 每类标准单元取 X1, 各自剂量优化后的 AI/胶像

step10 起阈值不再固定 0.5, 而是剂量优化 (扫阈值取图形误差最小,
对应工程上的 dose-to-size 标定). step10b 的 CM1 参数来自独立 test-key
数据的遗传算法标定; 默认读 output/resist_cm1/cm1_model.json 缓存,
用 --retrain-cm1 可强制重新生成黑盒晶圆数据并标定.

最后将全过程合成为 imaging_steps.gif 动图。
"""

import copy
import os
import sys

import numpy as np

SAVE_ONLY = "--save-only" in sys.argv
# --source annular|quasar|dipole|conventional, 默认 annular
SOURCE_TYPE = (sys.argv[sys.argv.index("--source") + 1]
               if "--source" in sys.argv else "annular")
if SAVE_ONLY:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from litho.blackbox import Perturbation, calibrate_from_wafer
from litho.config import PATH
from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.ilt import ILT
from litho.tcc import TCC, PolarizedTCC
from litho.plot import make_figure_interactive

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0
GRIDSIZE = 2.5          # nm / pixel
GDS = "NOR2_X2.gds"
LAYER = 11
RESIST_THRESHOLD = 0.5  # sigmoid 阈值 (归一化 AI), 对应 image.py 的 resist_t
RESIST_A = 80           # sigmoid 陡峭度, 对应 image.py 的 resist_a
RETRAIN_CM1 = "--retrain-cm1" in sys.argv
CM1_POP = (int(sys.argv[sys.argv.index("--cm1-pop") + 1])
           if "--cm1-pop" in sys.argv else 48)
CM1_GEN = (int(sys.argv[sys.argv.index("--cm1-gen") + 1])
           if "--cm1-gen" in sys.argv else 70)
DEFOCUS_LIST = [0.0, 100.0, 200.0]  # nm, 离焦对比用
ILT_ITER = 15           # ILT 梯度下降迭代次数
# 多版图画廊: 每类标准单元取 X1 (尺寸需能放进计算窗口 D)
GALLERY_CELLS = ["INV_X1", "NAND2_X1", "NOR2_X1",
                 "AND2_X1", "OAI22_X1", "XOR2_X1"]

OUTDIR = os.path.join(
    str(PATH.repo), "output",
    "imaging_steps" if SOURCE_TYPE == "annular"
    else "imaging_steps_" + SOURCE_TYPE)
FRAME_SIZE = (8, 7.2)   # GIF 帧统一尺寸 (英寸), 底部留出讲解文字空间
FRAME_DPI = 100
CM1_CACHE = os.path.join(str(PATH.repo), "output", "resist_cm1",
                         "cm1_model.json")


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

    print("Step 3: 照明 -- %s 光源, 每个点是一个入射方向" % SOURCE_TYPE)
    s = Source()
    s.fnum = s.gnum = FNUM
    s.na = NA
    s.type = SOURCE_TYPE
    s.sigma_in = 0.6
    s.sigma_out = 0.8
    if SOURCE_TYPE == "quasar":
        s.shiftAngle = np.pi / 4    # 四个极点位于对角线 (标准 quasar)
        s.openAngle = np.pi / 12    # 每极半张角 15 度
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

    def dose_optimize(ai_img, target_img, win_):
        """剂量优化 (工程上的 dose-to-size): 扫阈值取图形误差最小

        sigmoid 很陡, RI > 0.5 等价于 AI > t, 直接按硬阈值扫描
        """
        aw, tw = ai_img[win_], target_img[win_]
        best = None
        for th in np.linspace(0.05, 0.75, 141):
            err = np.count_nonzero((aw > th) != tw)
            if best is None or err < best[0]:
                best = (err, th)
        return best  # (误差像素数, 最优阈值)

    _err0 = np.count_nonzero((ai[win] > RESIST_THRESHOLD) != (m.data > 0.5)[win])
    ERR_OPT, TH_OPT = dose_optimize(ai, m.data > 0.5, win)
    print("  剂量优化: 阈值 %.2f -> %.3f, 图形误差 %d -> %d 像素"
          % (RESIST_THRESHOLD, TH_OPT, _err0, ERR_OPT))
    RESIST_THRESHOLD = TH_OPT      # 之后各步 (含 step11/13) 统一用最优剂量
    RI = resist_model(ai)          # 与 image.py calRI() 相同
    resist = RI > 0.5              # 显影后的二值图形

    print("Step 10b: 胶模型标定 -- 黑盒晶圆 CD + 遗传算法 -> CM1")
    if RETRAIN_CM1 and os.path.exists(CM1_CACHE):
        os.remove(CM1_CACHE)
    cm1_model = calibrate_from_wafer(
        t, FNUM, gridsize=GRIDSIZE, cache=CM1_CACHE,
        perturb=Perturbation(cd_noise=0.4, dose_sigma=0.005, seed=3),
        pop_size=CM1_POP, generations=CM1_GEN,
    )
    # 必须喂绝对空间像 (clear field = 1), 与标定时 gauge 的归一化一致.
    # 上面的 ai 除过本版图的峰值, 那只是为了给 sigmoid 扫 dose-to-size,
    # 换一个版图就换一个标度, 标定好的阈值无法搬过来
    cm1_signal = cm1_model.signal(partials[-1], GRIDSIZE)
    cm1_resist = cm1_signal > cm1_model.threshold
    cm1_range = np.ptp(cm1_signal[win])
    cm1_latent = ((cm1_signal - cm1_model.threshold)
                  / (cm1_range if cm1_range > 0 else 1.0))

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

    print("Step 12: 偏振 -- 高 NA 向量成像, TE/TM 空间像对比")

    def aerial_polarized(pol):
        tp = PolarizedTCC(s, lens, pol=pol)
        tp.calMutualIntensity()
        tp.calSpatTCC()
        tp.svd()
        op = np.argsort(np.abs(tp.coefs))[::-1]
        cs = tp.coefs[op]
        ks = tp.kernels[:, :, op]
        ai_p = np.zeros((m.y_gridnum, m.x_gridnum))
        for k in range(tp.order):
            e = np.zeros((m.y_gridnum, m.x_gridnum), dtype=np.complex128)
            e[x1:x2, x1:x2] = ks[:, :, k] * m.fdata[x1:x2, x1:x2]
            f = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
            ai_p += cs[k] * np.abs(f) ** 2
        return ai_p / AI_max  # 与标量主链路共用归一化, 便于直接对比

    ai_pol = {}
    for pol in ("TE", "TM"):
        print("  pol = %s ..." % pol)
        ai_pol[pol] = aerial_polarized(pol)

    print("Step 13: ILT -- 梯度下降反演掩模, 目标 = 设计版图")
    m_ilt = copy.deepcopy(m)          # ILT 会原位修改掩模, 用副本
    ilt = ILT(m_ilt, t)
    # 以原始掩模的峰值 AI 归一化, 使 sigmoid 阈值与 Step 10 一致
    ilt.image.calAI()
    ilt.image.coefs = t.coefs / ilt.image.AI.max()
    ilt.image.resist_a = RESIST_A
    ilt.image.resist_t = RESIST_THRESHOLD
    ilt.stepSize = 0.4
    ilt.run(ILT_ITER)
    # 最后一次更新后再前向一遍, 得到与最终掩模对应的像
    ilt.image.mask.maskfft()
    ilt.image.calAI()
    ilt.image.calRI()
    mask_opt = ilt.maskdata           # 连续 [0,1] 优化掩模
    resist_ilt = ilt.image.RI > 0.5   # OPC 后的胶像
    ilt_error = np.array(ilt.error)

    print("Step 14: 多版图画廊 -- 每类标准单元取 X1, 各算 AI/RI")
    gallery = []
    for cell_name in GALLERY_CELLS:
        print("  %s ..." % cell_name)
        mg = Mask()
        mg.x_gridsize = mg.y_gridsize = GRIDSIZE
        mg.openGDS(PATH.gdsdir / (cell_name + ".gds"), layername=LAYER,
                   pixels_per_um=100, window=(D, D))
        mg.maskfft()
        ai_g = np.zeros((mg.y_gridnum, mg.x_gridnum))
        for k in range(t.order):
            e = np.zeros((mg.y_gridnum, mg.x_gridnum), dtype=np.complex128)
            e[x1:x2, x1:x2] = kernels[:, :, k] * mg.fdata[x1:x2, x1:x2]
            f = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
            ai_g += coefs[k] * np.abs(f) ** 2
        ai_g /= ai_g.max()
        win_g, ext_g = pattern_window(mg.data)
        err_g, th_g = dose_optimize(ai_g, mg.data > 0.5, win_g)
        gallery.append((cell_name, mg.data, ai_g, ai_g > th_g,
                        th_g, err_g, win_g, ext_g))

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
        fig.suptitle("Step 3: Illumination source (%s)" % SOURCE_TYPE,
                     fontsize=13)
        im = ax.imshow(s.data, cmap="jet", extent=[-1, 1, -1, 1],
                       origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("fx (normalized)")
        ax.set_ylabel("fy (normalized)")
        add_caption(fig, (
            "The condenser illuminates the mask from many directions at once; this map\n"
            "shows the source intensity in the pupil plane (%s, sigma 0.6-0.8).\n"
            % SOURCE_TYPE +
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
        ax.set_xlabel("kernel index", fontsize=8)
        ax.set_ylabel(r"$\lambda_i/\lambda_1$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        for ii in range(min(7, kernels.shape[2])):
            ax = fig.add_subplot(2, 4, ii + 2)
            # kernel 定义在归一化频率网格上: f 单位 NA/lambda, 范围 [-1, 1]
            ax.imshow(np.abs(kernels[:, :, ii]), cmap="jet", origin="lower",
                      extent=[-1, 1, -1, 1])
            ax.set_title("kernel %d" % (ii + 1), fontsize=9)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.tick_params(labelsize=7)
            if ii + 2 > 4:                      # 下面一行
                ax.set_xlabel(r"$f_x\ /\ (NA/\lambda)$", fontsize=8)
            if (ii + 2) % 4 == 1:               # 最左一列
                ax.set_ylabel(r"$f_y\ /\ (NA/\lambda)$", fontsize=8)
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
            "RI = 1/(1+exp(-a(AI-t))) with a = %d, t = %.2f. The threshold is dose-optimized:\n"
            "swept to minimize pattern error vs the layout, mimicking the fab's dose-to-size\n"
            "calibration. Rounded corners and line-end pullback are optical proximity effects."
            % (RESIST_A, RESIST_THRESHOLD)))

    def draw_step10b(fig):
        axes = fig.subplots(2, 2)
        fig.suptitle("Step 10b: Black-box calibration -> CM1 resist model",
                     fontsize=13)

        axes[0, 0].imshow(resist[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[0, 0].contour(m.data[win], [0.5], colors="r",
                           linewidths=0.8, extent=ext)
        axes[0, 0].set_title("constant threshold (red = layout)",
                             fontsize=10)

        axes[0, 1].imshow(cm1_resist[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[0, 1].contour(m.data[win], [0.5], colors="r",
                           linewidths=0.8, extent=ext)
        axes[0, 1].contour(ai[win], [RESIST_THRESHOLD], colors="tab:cyan",
                           linewidths=0.8, linestyles="--", extent=ext)
        axes[0, 1].set_title("CM1 (cyan = constant-threshold edge)",
                             fontsize=10)

        lim = max(0.1, np.nanpercentile(np.abs(cm1_latent[win]), 85))
        im = axes[1, 0].imshow(
            cm1_latent[win], cmap="coolwarm", vmin=-lim, vmax=lim,
            extent=ext, origin="lower",
        )
        axes[1, 0].contour(cm1_latent[win], [0.0], colors="k",
                           linewidths=0.7, extent=ext)
        axes[1, 0].set_title("CM1 latent image (zero = printed edge)",
                             fontsize=10)
        fig.colorbar(im, ax=axes[1, 0], shrink=0.78)

        axes[1, 1].axis("off")
        term_rows = [
            "%-18s  s=%5.1f  c=%+.3f" % (term.label[:18],
                                          term.sigma, term.c)
            for term in cm1_model.terms
        ]
        axes[1, 1].text(
            0.0, 0.98,
            "test-key layouts\n"
            "       | optical model\n"
            "black-box wafer + perturbed CD measurements\n"
            "       | GA minimizes RMS CD residual\n"
            "CM1:  R = sum c_n M_n, contour R = t\n\n"
            + "\n".join(term_rows)
            + "\nthreshold = %.4f" % cm1_model.threshold,
            transform=axes[1, 1].transAxes, va="top", fontsize=7.7,
            family="monospace", linespacing=1.3,
        )
        for ax in axes[0]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[1, 0].set_xticks([])
        axes[1, 0].set_yticks([])

        add_caption(fig, (
            "The Step 10 threshold is pointwise: it carries no resist transport length, so\n"
            "every proximity effect must come from the optics. CM1 replaces it with a sum of\n"
            "Gauss-Laguerre diffusion, nonlinearity, curvature and long-range terms, and its\n"
            "sigmas/coefficients/threshold are fitted as a black box -- perturbed test-key CDs\n"
            "into a genetic algorithm (litho.samples.resist_cm1 does this and scores it). Note\n"
            "the doses differ: the threshold above was refit to THIS layout, while CM1 keeps\n"
            "the dose it was calibrated at, which is all a real flow ever gets to do."))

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
        add_caption(fig, (
            "The full imaging chain is recomputed with the defocus phase of Step 4b in the\n"
            "pupil (all images normalized to the in-focus peak). Defocus lowers contrast\n"
            "and peak intensity, so lines thin out and eventually break in the resist.\n"
            "The usable focus budget (depth of focus) ~ wavelength / NA^2 = %.0f nm here,\n"
            "which is why 200 nm of defocus is already destructive."
            % (WAVELENGTH / NA ** 2)))
        # colorbar 要等 add_caption 重排完 subplot 再放: 它自己不跟着动,
        # 提前建好会被扩回原位的右侧面板压在下面
        fig.subplots_adjust(right=0.87)
        box = axes[0, -1].get_position()
        cax = fig.add_axes([0.895, box.y0 + 0.12 * box.height,
                            0.018, 0.76 * box.height])
        fig.colorbar(im, cax=cax)

    def draw_step12(fig):
        axes = fig.subplots(2, 3)
        fig.suptitle("Step 12: Source polarization (vector imaging, TE/TM)",
                     fontsize=13)

        # 上排: TE/TM 偏振矢量示意 + TM 纵向分量损耗
        g = np.linspace(-0.85, 0.85, 11)
        GX, GY = np.meshgrid(g, g)
        inside = GX ** 2 + GY ** 2 <= 0.9 ** 2
        phi = np.arctan2(GY, GX)
        theta_c = np.linspace(0, 2 * np.pi, 200)
        for ax, ttl, (U, V) in (
            (axes[0, 0], "TE: E tangential", (-np.sin(phi), np.cos(phi))),
            (axes[0, 1], "TM: E radial", (np.cos(phi), np.sin(phi))),
        ):
            ax.fill(np.concatenate([0.8 * np.cos(theta_c),
                                    0.6 * np.cos(theta_c[::-1])]),
                    np.concatenate([0.8 * np.sin(theta_c),
                                    0.6 * np.sin(theta_c[::-1])]),
                    color="0.88", zorder=0)
            ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", lw=1.2)
            ax.quiver(GX[inside], GY[inside], U[inside], V[inside],
                      color="tab:blue", pivot="mid", scale=13, width=0.008)
            ax.set_title(ttl, fontsize=10)
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        RX, RY = np.meshgrid(np.linspace(-1, 1, 150),
                             np.linspace(-1, 1, 150))
        RR = np.sqrt(RX ** 2 + RY ** 2)
        sin2 = np.clip(RR * NA / 1.414, 0, 1) ** 2
        sin2[RR > 1] = np.nan
        im = axes[0, 2].imshow(sin2, cmap="magma", vmin=0, vmax=1,
                               extent=[-1, 1, -1, 1], origin="lower")
        axes[0, 2].set_title("TM z-fraction sin$^2$(t)", fontsize=10)
        axes[0, 2].set_xticks([])
        axes[0, 2].set_yticks([])
        fig.colorbar(im, ax=axes[0, 2], shrink=0.75)

        # 下排: scalar / TE / TM 空间像 (同一归一化)
        im = axes[1, 0].imshow(ai[win], cmap="jet", vmin=0, vmax=1,
                               extent=ext, origin="lower")
        axes[1, 0].set_title("AI scalar (peak %.2f)" % ai[win].max(),
                             fontsize=10)
        for ax, pol in ((axes[1, 1], "TE"), (axes[1, 2], "TM")):
            a = ai_pol[pol]
            im = ax.imshow(a[win], cmap="jet", vmin=0, vmax=1,
                           extent=ext, origin="lower")
            ax.set_title("AI %s (peak %.2f)" % (pol, a[win].max()),
                         fontsize=10)
        for ax in axes[1]:
            ax.set_xticks([])
            ax.set_yticks([])
        add_caption(fig, (
            "At NA = 1.35 light converges at up to ~58 deg inside the immersion fluid, so\n"
            "polarization matters: for each source point the field splits into TE (tangential,\n"
            "stays transverse, full interference contrast) and TM (radial, tilts with the ray;\n"
            "its z-component -- up to sin^2(t) of the energy at the pupil edge -- does not\n"
            "modulate). TE illumination therefore keeps the highest contrast, TM the lowest;\n"
            "the scalar model ignores this and is optimistic. Computed with PolarizedTCC."))
        # 布局定好后再放 colorbar (独立轴, 避免压在面板上)
        fig.subplots_adjust(right=0.88)
        cax = fig.add_axes([0.9, 0.3, 0.018, 0.22])
        fig.colorbar(im, cax=cax)

    def draw_step13(fig):
        axes = fig.subplots(2, 3)
        fig.suptitle("Step 13: Inverse lithography (ILT / OPC)", fontsize=13)

        axes[0, 0].imshow(m.data[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[0, 0].set_title("target layout", fontsize=10)

        im = axes[0, 1].imshow(mask_opt[win], cmap="gray", vmin=0, vmax=1,
                               extent=ext, origin="lower")
        axes[0, 1].set_title("ILT mask (continuous)", fontsize=10)

        axes[0, 2].imshow(mask_opt[win] > 0.5, cmap="gray", extent=ext,
                          origin="lower")
        axes[0, 2].set_title("ILT mask (binarized)", fontsize=10)

        axes[1, 0].imshow(resist[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[1, 0].contour(m.data[win], [0.5], colors="r", linewidths=0.8,
                           extent=ext)
        axes[1, 0].set_title("printed: original mask", fontsize=10)

        axes[1, 1].imshow(resist_ilt[win], cmap="gray", extent=ext,
                          origin="lower")
        axes[1, 1].contour(m.data[win], [0.5], colors="r", linewidths=0.8,
                           extent=ext)
        axes[1, 1].set_title("printed: ILT mask", fontsize=10)

        for ax in list(axes[0]) + [axes[1, 0], axes[1, 1]]:
            ax.set_xticks([])
            ax.set_yticks([])

        axes[1, 2].semilogy(np.arange(1, len(ilt_error) + 1), ilt_error,
                            "o-", ms=3)
        axes[1, 2].set_title("cost vs iteration", fontsize=10)
        axes[1, 2].set_xlabel("iteration", fontsize=9)
        axes[1, 2].tick_params(labelsize=8)
        axes[1, 2].grid(alpha=0.3)

        add_caption(fig, (
            "ILT inverts the imaging chain: parametrize the mask as m=(1+cos(theta))/2\n"
            "(keeps m in [0,1]), form the resist image through the same SOCS kernels and\n"
            "sigmoid model, and minimize ||RI - target||^2 by steepest descent with an\n"
            "analytic adjoint gradient (litho.ilt.ILT, %d iterations). The optimizer grows\n"
            "assist features and edge corrections; red contour = design intent."
            % ILT_ITER))

    def make_gallery_page(page_idx, items):
        def draw(fig):
            axes = fig.subplots(len(items), 3)
            fig.suptitle("Step 14: Gallery -- mask / AI / printed (page %d)"
                         % (page_idx + 1), fontsize=13)
            for r, (name, mdata, ai_g, ri_g, th_g, err_g,
                    win_g, ext_g) in enumerate(items):
                axes[r, 0].imshow(mdata[win_g], cmap="gray", extent=ext_g,
                                  origin="lower")
                axes[r, 0].set_ylabel(name, fontsize=10)
                axes[r, 1].imshow(ai_g[win_g], cmap="jet", vmin=0, vmax=1,
                                  extent=ext_g, origin="lower")
                axes[r, 2].imshow(ri_g[win_g], cmap="gray", extent=ext_g,
                                  origin="lower")
                axes[r, 2].contour(mdata[win_g], [0.5], colors="r",
                                   linewidths=0.6, extent=ext_g)
                axes[r, 2].set_title("t=%.2f, err=%d px" % (th_g, err_g),
                                     fontsize=8)
                for ax in axes[r]:
                    ax.set_xticks([])
                    ax.set_yticks([])
            axes[0, 0].set_title("mask", fontsize=10)
            axes[0, 1].set_title("aerial image", fontsize=10)
            add_caption(fig, (
                "The same optical system (source + pupil + TCC kernels) applied to one X1\n"
                "cell per logic family. Each layout gets its own dose-to-size threshold\n"
                "(swept to minimize pattern error, printed above each panel). Denser, more\n"
                "2D-rich layouts show larger proximity effects at the same illumination."))
        return "step14_gallery_%d.png" % (page_idx + 1), draw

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
    PAGES.append(("step10b_cm1.png", draw_step10b))
    PAGES += [make_defocus_page(dz, a)
              for dz, a in zip(DEFOCUS_LIST, ai_defocus)]
    PAGES.append(("step11_defocus.png", draw_step11))
    PAGES.append(("step12_polarization.png", draw_step12))
    PAGES.append(("step13_ilt.png", draw_step13))
    GALLERY_PAGES = [make_gallery_page(pi, gallery[pi * 3:(pi + 1) * 3])
                     for pi in range((len(gallery) + 2) // 3)]
    PAGES += GALLERY_PAGES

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
        + ["step10_final.png", "step10b_cm1.png"]
        + ["frame_defocus_%.0f.png" % dz for dz in DEFOCUS_LIST]
        + ["step11_defocus.png", "step12_polarization.png",
           "step13_ilt.png"]
        + [name for name, _ in GALLERY_PAGES]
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
