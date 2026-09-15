"""CM1 胶模型的黑盒标定全流程 (造数据 -> 遗传算法拟合 -> 评估)

运行方式 (项目根目录):

    python -m litho.samples.resist_cm1                    # 默认工艺, 出图
    python -m litho.samples.resist_cm1 --save-only        # 只存图不开窗口

数据生成工具 (改这些就等于换一套工艺 / 换一批实测数据):

    --threshold 0.46          黑盒显影阈值, 等价于改剂量 (dose-to-size)
    --sigma-acid 22           酸扩散长度 (nm), 胶的空间模糊
    --quencher 0.1            碱猝灭死区
    --flare 0.05              长程本底
    --edge-bias 3             显影收缩 (nm/边)
    --cd-noise 0.5            CD-SEM 量测噪声 (nm, 1 sigma)
    --dose-sigma 0.01         逐图形剂量涨落 (1%)
    --cd-bias 0.5             系统性量测偏差 (nm)
    --outlier-rate 0.05       离群点比例
    --seed 3                  换一批随机数

标定设置:

    --pop 60 --gen 120        GA 种群与代数 (越大越准, 线性变慢)
    --ga-seed 0               GA 随机种子
    --form default|diffusion  CM1 的模型形式 (7 项 / 单高斯)

流程与工业界的模型标定一一对应:

    1. 光学模型   source + pupil -> TCC -> SOCS 核 (与主教学流程同一套)
    2. test key   一维 through-pitch / CD linearity / 孤立缝 +
                  二维线端 / 头对头 / 接触孔 (litho.gauge)
    3. 造数据     黑盒真值胶模型曝一遍, 加量测噪声与剂量涨落
                  (litho.blackbox) -- 标定程序只看到 CD 数字
    4. 标定       遗传算法拟合 CM1 的 sigma / 系数 / 阈值 (litho.ga)
    5. 评估       与 "常数阈值" 基线对比, 看残差、分类别误差、外推行为

输出目录 output/resist_cm1/: 数据表 cd_data.csv, 模型 cm1_model.json,
以及各张图.
"""

import argparse
import os
import sys
import time

import numpy as np
from scipy.interpolate import RectBivariateSpline

SAVE_ONLY = "--save-only" in sys.argv
if SAVE_ONLY:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from litho.blackbox import (BlackBoxResist, add_cli_arguments, from_cli,
                            generate_dataset, write_csv)
from litho.config import PATH
from litho.gauge import GaugeSet, calibrate_cm1, calibrate_constant_threshold
from litho.lens import Lens
from litho.resist import CM1Model, lg_kernel, lg_spectrum
from litho.source import Source
from litho.tcc import TCC

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0
GRIDSIZE = 2.5
FIGSIZE = (11, 7)


def build_optics():
    """与主教学流程相同的光学系统: 环形照明 + NA 1.35 光瞳 + SOCS 核"""
    s = Source(na=NA, wavelength=WAVELENGTH, sigma_in=0.6, sigma_out=0.8,
               source_type="annular")
    s.fnum = s.gnum = FNUM
    lens = Lens(na=NA, wavelength=WAVELENGTH)
    lens.fnum = lens.gnum = FNUM
    tcc = TCC(s, lens)
    tcc.calMutualIntensity()
    tcc.calSpatTCC()
    tcc.svd()
    return s, lens, tcc


def parse_args():
    parser = argparse.ArgumentParser(
        description="CM1 胶模型的黑盒 (遗传算法) 标定演示",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--save-only", action="store_true",
                        help="只保存图片, 不打开窗口")
    parser.add_argument("--pop", type=int, default=60, help="GA 种群大小")
    parser.add_argument("--gen", type=int, default=120, help="GA 代数")
    parser.add_argument("--ga-seed", type=int, default=0, help="GA 随机种子")
    parser.add_argument("--form", default="default",
                        choices=("default", "diffusion"),
                        help="CM1 模型形式: 7 项 / 单高斯")
    parser.add_argument("--outdir", default=None, help="输出目录")
    add_cli_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    blackbox, perturb = from_cli(args)
    outdir = args.outdir or os.path.join(str(PATH.repo), "output", "resist_cm1")
    os.makedirs(outdir, exist_ok=True)

    print("Step 1: 光学模型 -- 环形照明 + NA %.2f, TCC/SOCS 核" % NA)
    _, _, tcc = build_optics()

    print("Step 2: test key -- 生成标定图形并算空间像")
    gs = GaugeSet(tcc, FNUM, gridsize=GRIDSIZE)

    print("Step 3: 造数据 -- 黑盒真值胶模型曝光 + 量测")
    print("  真值 (标定程序看不到):")
    print(blackbox.describe())
    print("  扰动:", perturb.describe())
    measured, truth = generate_dataset(gs, blackbox, perturb)
    csv = write_csv(os.path.join(outdir, "cd_data.csv"), gs, measured, truth)
    print("  数据表:", csv)

    print("Step 4: 基线 -- 常数阈值模型 (相当于原来的 sigmoid) 的最优拟合")
    base_model, base_rms = calibrate_constant_threshold(gs, measured)
    print("  常数阈值 %.4f -> RMS %.3f nm" % (base_model.threshold, base_rms))

    print("Step 5: 标定 -- 遗传算法拟合 CM1 (把胶模型当黑盒)")
    form = (CM1Model.default() if args.form == "default"
            else CM1Model.diffusion_only())
    model, ga = calibrate_cm1(gs, measured, model=form, pop_size=args.pop,
                              generations=args.gen, seed=args.ga_seed)
    model.save(os.path.join(outdir, "cm1_model.json"))
    print(model.table())

    pred_cm1 = gs.predict(model)
    pred_base = gs.predict(base_model)
    res_cm1 = gs.residuals(model, measured)
    res_base = gs.residuals(base_model, measured)
    print("\nStep 6: 评估")
    print("  %-28s %8s %8s" % ("", "常数阈值", "CM1"))
    print("  %-28s %8.3f %8.3f" % ("RMS CD 误差 (nm)", base_rms, ga.fun))
    print("  %-28s %8.3f %8.3f" % ("最大 |误差| (nm)",
                                   np.abs(res_base).max(),
                                   np.abs(res_cm1).max()))
    print("  %-28s %8.3f %8.3f"
          % ("对无扰动真值的 RMS (nm)",
             float(np.sqrt(np.mean(gs.residuals(base_model, truth) ** 2))),
             float(np.sqrt(np.mean(gs.residuals(model, truth) ** 2)))))
    print("\n  逐 gauge 残差 (nm):")
    print("  %-24s %-11s %9s %9s %9s"
          % ("gauge", "category", "measured", "CM1", "const-t"))
    for i, g in enumerate(gs.gauges):
        print("  %-24s %-11s %9.2f %+9.2f %+9.2f"
              % (g.name, g.site.category, measured[i], res_cm1[i],
                 res_base[i]))

    print("\n出图 ...")
    pages = [
        ("resist_cm1_kernels.png", lambda f: draw_kernels(f, model)),
        ("resist_cm1_data.png", lambda f: draw_data(f, gs, measured, truth)),
        ("resist_cm1_ga.png", lambda f: draw_ga(f, ga, model, base_rms)),
        ("resist_cm1_fit.png",
         lambda f: draw_fit(f, gs, measured, pred_cm1, pred_base, ga.fun,
                            base_rms)),
        ("resist_cm1_profiles.png",
         lambda f: draw_profiles(f, gs, blackbox, model, base_model, measured)),
        ("resist_cm1_contours.png",
         lambda f: draw_contours(f, gs, blackbox, model, base_model)),
    ]
    figs = []
    for name, draw in pages:
        fig = plt.figure(figsize=FIGSIZE)
        draw(fig)
        path = os.path.join(outdir, name)
        fig.savefig(path, dpi=110)
        print("  saved", path)
        figs.append(fig)
    print("全部输出位于:", outdir)
    if not SAVE_ONLY and not args.save_only:
        plt.show()
    else:
        for fig in figs:
            plt.close(fig)


# ======================= 画图 =======================
def draw_kernels(fig, model):
    """CM1 的 Gauss-Laguerre 基: 空域核、频谱、以及标定后的各项权重"""
    fig.suptitle("CM1 basis: Laguerre-Gauss kernels (self-Fourier, orthogonal)",
                 fontsize=13)
    gs_ = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.08, right=0.97, top=0.88, bottom=0.16)

    sigma = 20.0
    r = np.linspace(0, 90, 400)
    ax = fig.add_subplot(gs_[0, 0])
    for p in range(3):
        ax.plot(r, lg_kernel(r ** 2, sigma, p) * 1e4,
                label="p = %d" % p)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_title("kernel profile G(r), sigma = %.0f nm" % sigma, fontsize=10)
    ax.set_xlabel("r (nm)", fontsize=9)
    ax.set_ylabel(r"G $\times 10^4$ (nm$^{-2}$)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    f = np.linspace(0, 0.03, 400)
    ax = fig.add_subplot(gs_[0, 1])
    for p in range(3):
        ax.plot(f * 1e3, lg_spectrum(f ** 2, sigma, p), label="p = %d" % p)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_title("kernel spectrum H(f)", fontsize=10)
    ax.set_xlabel("f (1/um)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    x = np.linspace(-70, 70, 141)
    X, Y = np.meshgrid(x, x)
    ax = fig.add_subplot(gs_[0, 2])
    k = lg_kernel(X ** 2 + Y ** 2, sigma, 1)
    lim = np.abs(k).max()
    im = ax.imshow(k, cmap="RdBu_r", vmin=-lim, vmax=lim,
                   extent=[-70, 70, -70, 70], origin="lower")
    ax.set_title("G(x, y), p = 1", fontsize=10)
    ax.set_xlabel("x (nm)", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax = fig.add_subplot(gs_[1, :])
    labels = [t.label for t in model.terms]
    coefs = [t.c for t in model.terms]
    colors = ["tab:blue" if c >= 0 else "tab:red" for c in coefs]
    ax.bar(range(len(coefs)), coefs, color=colors)
    ax.set_xticks(range(len(coefs)))
    ax.set_xticklabels(labels, rotation=18, fontsize=8, ha="right")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_ylabel("calibrated coefficient", fontsize=9)
    ax.set_title("calibrated CM1 terms (threshold = %.3f)" % model.threshold,
                 fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    fig.text(0.5, 0.02, (
        "CM1 writes the latent image as R = sum_n c_n [ I^k conv G(sigma, p) ]^b and cuts the contour at a\n"
        "constant threshold. G is the Laguerre-Gauss family: orthogonal in p (so the fitted coefficients stay\n"
        "well conditioned) and its own 2D Fourier transform, so every convolution is one analytic multiply in\n"
        "frequency -- which is what makes tens of thousands of black-box model evaluations affordable."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


def draw_data(fig, gs, measured, truth):
    """标定数据总览: 代表性图形的空间像 + CD 数据"""
    fig.suptitle("Calibration data: test key aerial images + measured CD",
                 fontsize=13)
    gs_ = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3,
                           left=0.07, right=0.97, top=0.88, bottom=0.24)

    show = ["LS_P160_CD80", "LS_P400_CD80", "T2T_G100", "CT_S100_P240"]
    for j, key in enumerate(show):
        ax = fig.add_subplot(gs_[0, j])
        ai = gs.ai_maps.get(key)
        if ai is None:
            ax.axis("off")
            continue
        half = gs.span / 2
        n = ai.shape[0] // 6
        c = ai.shape[0] // 2
        sl = slice(c - n, c + n)
        ext = [-half * n / c, half * n / c] * 2
        ax.imshow(ai[sl, sl], cmap="jet", extent=ext, origin="lower")
        ax.set_title(key, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = fig.add_subplot(gs_[1, :2])
    mask = np.array([g.site.category == "line/space"
                     and g.site.tone == "line"
                     and g.site.design_cd == 80.0 for g in gs.gauges])
    pitch = gs.pitches[mask]
    order = np.argsort(pitch)
    ax.plot(pitch[order], measured[mask][order], "o-", label="measured (wafer)")
    ax.plot(pitch[order], truth[mask][order], "s--", ms=4,
            label="black-box truth (no noise)")
    ax.axhline(80.0, color="0.5", ls=":", label="design CD 80 nm")
    ax.set_xscale("log")
    ax.set_xlabel("pitch (nm)", fontsize=9)
    ax.set_ylabel("line CD (nm)", fontsize=9)
    ax.set_title("CD through pitch (proximity curve)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = fig.add_subplot(gs_[1, 2:])
    cats = []
    for g in gs.gauges:
        if g.site.category not in cats:
            cats.append(g.site.category)
    idx = np.arange(len(gs.gauges))
    for cat in cats:
        m = np.array([g.site.category == cat for g in gs.gauges])
        ax.bar(idx[m], (measured - gs.design_cds)[m], label=cat)
    ax.set_xlabel("gauge index", fontsize=9)
    ax.set_ylabel("measured CD - design (nm)", fontsize=9)
    ax.set_title("total bias per gauge (what the model must reproduce)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.text(0.5, 0.02, (
        "The black-box resist (a multi-stage reaction-diffusion chain: Dill exposure, acid diffusion, base\n"
        "quench dead-band, catalytic deprotection with a second diffusion, long-range flare) is exposed on the\n"
        "test key and 'measured' with noise. Only these CD numbers are handed to the calibrator -- exactly the\n"
        "information an OPC engineer gets from a CD-SEM run."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


def draw_ga(fig, ga, model, base_rms):
    """GA 收敛与最终参数"""
    fig.suptitle("Genetic-algorithm calibration (black-box optimization)",
                 fontsize=13)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.26,
                        wspace=0.42)

    g = np.arange(len(ga.history))
    axes[0].semilogy(g, ga.history, "-", lw=1.8, label="best of generation")
    axes[0].semilogy(g, ga.mean_history, "-", lw=1.0, alpha=0.7,
                     label="population mean")
    axes[0].axhline(base_rms, color="tab:red", ls="--", lw=1.0,
                    label="constant-threshold baseline")
    axes[0].set_xlabel("generation", fontsize=9)
    axes[0].set_ylabel("RMS CD error (nm)", fontsize=9)
    axes[0].set_title("convergence (%d evaluations)" % ga.nfev, fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, which="both")

    lo, hi = model.bounds
    x = model.to_vector()
    pos = np.arange(len(x))
    frac = (x - lo) / (hi - lo)
    axes[1].barh(pos, frac, color="tab:green", alpha=0.8)
    axes[1].set_yticks(pos)
    axes[1].set_yticklabels(
        ["%s = %.3g" % (n, v) for n, v in zip(model.param_names, x)],
        fontsize=8,
    )
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("position inside search bounds", fontsize=9)
    axes[1].set_title("calibrated parameters", fontsize=10)
    axes[1].invert_yaxis()
    axes[1].grid(alpha=0.3, axis="x")

    fig.text(0.5, 0.02, (
        "The objective is the weighted RMS CD error over all gauges. Getting it involves thresholding a latent\n"
        "image, intersecting contours and penalizing patterns that fail to print -- non-smooth and without a\n"
        "usable derivative, so the model is treated as a black box: propose parameters, read back one number.\n"
        "The GA uses tournament selection, BLX-alpha crossover, annealed Gaussian mutation and elitism.\n"
        "Parameters sitting at a bound (bar full or empty) mean the model form, not the optimizer, is the limit."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


def draw_fit(fig, gs, measured, pred_cm1, pred_base, rms_cm1, rms_base):
    """拟合质量: 散点、残差、through-pitch 对比"""
    fig.suptitle("Calibration quality: CM1 vs constant threshold", fontsize=13)
    gs_ = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28,
                           left=0.08, right=0.97, top=0.88, bottom=0.2)

    ax = fig.add_subplot(gs_[0, 0])
    lim = [0.9 * np.nanmin(measured), 1.05 * np.nanmax(measured)]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.plot(measured, pred_base, "s", ms=5, alpha=0.7,
            label="constant threshold (%.2f nm)" % rms_base)
    ax.plot(measured, pred_cm1, "o", ms=5, label="CM1 (%.2f nm)" % rms_cm1)
    ax.set_xlabel("measured CD (nm)", fontsize=9)
    ax.set_ylabel("predicted CD (nm)", fontsize=9)
    ax.set_title("predicted vs measured", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs_[0, 1])
    idx = np.arange(len(gs.gauges))
    ax.bar(idx - 0.2, pred_base - measured, 0.4, label="constant threshold")
    ax.bar(idx + 0.2, pred_cm1 - measured, 0.4, label="CM1")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("gauge index", fontsize=9)
    ax.set_ylabel("residual (nm)", fontsize=9)
    ax.set_title("per-gauge residual", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = fig.add_subplot(gs_[1, 0])
    mask = np.array([g.site.category == "line/space" and g.site.tone == "line"
                     and g.site.design_cd == 80.0 for g in gs.gauges])
    pitch = gs.pitches[mask]
    order = np.argsort(pitch)
    ax.plot(pitch[order], measured[mask][order], "ko-", ms=5, label="measured")
    ax.plot(pitch[order], pred_base[mask][order], "s--", ms=4,
            label="constant threshold")
    ax.plot(pitch[order], pred_cm1[mask][order], "^-", ms=5, label="CM1")
    ax.set_xscale("log")
    ax.set_xlabel("pitch (nm)", fontsize=9)
    ax.set_ylabel("line CD (nm)", fontsize=9)
    ax.set_title("CD through pitch, CD 80 nm lines", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = fig.add_subplot(gs_[1, 1])
    cats = []
    for g in gs.gauges:
        if g.site.category not in cats:
            cats.append(g.site.category)
    width = 0.35
    pos = np.arange(len(cats))
    for k, (pred, label) in enumerate(((pred_base, "constant threshold"),
                                       (pred_cm1, "CM1"))):
        vals = []
        for cat in cats:
            m = np.array([g.site.category == cat for g in gs.gauges])
            r = pred[m] - measured[m]
            r = np.where(np.isfinite(r), r, 40.0)
            vals.append(np.sqrt(np.mean(r ** 2)))
        ax.bar(pos + (k - 0.5) * width, vals, width, label=label)
    ax.set_xticks(pos)
    ax.set_xticklabels(cats, rotation=15, fontsize=8, ha="right")
    ax.set_ylabel("RMS residual (nm)", fontsize=9)
    ax.set_title("error by pattern class", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.text(0.5, 0.02, (
        "A single constant threshold on the aerial image has no spatial degrees of freedom: it can be centred on\n"
        "the data but cannot bend the proximity curve, so dense-to-isolated and 1D-to-2D errors stay. CM1 adds\n"
        "diffusion, nonlinearity and curvature terms and follows the curve; the remaining residual is the\n"
        "measurement noise plus the part of the true resist chemistry that this model form cannot express."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


def draw_profiles(fig, gs, blackbox, model, base_model, measured):
    """切线细节: 三个模型的潜像与它们各自的轮廓位置

    R 的绝对大小没有物理意义 (整体缩放 R 与阈值不改变轮廓), 所以每条
    曲线都按 (R - t) / 动态范围 归一化后再叠在一起: 这样 "过零点"
    就是各模型给出的边位置, 可以直接互相比较
    """
    fig.suptitle("Cutlines: where each model puts the resist edge", fontsize=13)
    picks = ["LS_P160_CD80_line", "LS_P400_CD80_line", "ISO_SP80", "T2T_G100"]
    names = gs.names
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.29,
                        hspace=0.4, wspace=0.2)

    cut_bb = gs.cutlines(blackbox)
    cut_cm1 = gs.cutlines(model)

    def normalize(v, threshold):
        v = np.asarray(v)
        scale = v.max() - v.min()
        return (v - threshold) / (scale if scale > 0 else 1.0)

    for ax, pick in zip(axes.ravel(), picks):
        if pick not in names:
            ax.axis("off")
            continue
        i = names.index(pick)
        g = gs.gauges[i]
        x, ai = gs.aerial_cut(g)
        ax.plot(x, normalize(ai, base_model.threshold), color="0.45", lw=1.2,
                label="aerial image (constant threshold)")
        ax.plot(cut_bb[i][0], normalize(cut_bb[i][1], blackbox.threshold),
                "-", color="tab:red", lw=1.8, label="black-box R (truth)")
        ax.plot(cut_cm1[i][0], normalize(cut_cm1[i][1], model.threshold),
                "--", color="tab:blue", lw=1.6, label="CM1 R (fitted)")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-0.6, 0.85)
        span = 2.0 * max(g.site.design_cd, 70)
        ax.set_xlim(-span, span)
        ax.set_title("%s   measured %.1f nm" % (pick, measured[i]), fontsize=9)
        ax.set_xlabel("position along cutline (nm)", fontsize=8)
        ax.set_ylabel("(R - threshold) / range", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.175), frameon=False)

    fig.text(0.5, 0.02, (
        "Zero crossings are the printed edges, so the horizontal distance between the red and the grey/blue\n"
        "crossings is the CD error of that model. The black-box latent image is not a scaled copy of the aerial\n"
        "image: acid diffusion low-passes it and the dead-band reshapes it, and by how much depends on the local\n"
        "pattern. That is why one constant threshold cannot sit correctly on dense and isolated features at the\n"
        "same time, while CM1 -- which mixes several diffusion lengths -- can bend its crossing to follow."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


def _resample(field, coords, box, step):
    """把 5 nm 网格上的潜像三次样条加密到 step 网格

    轮廓位置的精度直接决定这张图能不能反映 1 nm 级的差别: 若直接让
    matplotlib 在 5 nm 网格上做线性插值, 误差与要展示的差异同量级
    (而且 measure_cd 用的是三次插值, 两者会不自洽)
    """
    spline = RectBivariateSpline(coords, coords, field, kx=3, ky=3, s=0)
    xs = np.arange(box[0], box[1] + 0.5 * step, step)
    ys = np.arange(box[2], box[3] + 0.5 * step, step)
    return xs, ys, spline(ys, xs)


def draw_contours(fig, gs, blackbox, model, base_model):
    """二维图形上的轮廓对比 (下排放大到被量的那条边才看得出差别)"""
    fig.suptitle("2D patterns: predicted contour vs truth", fontsize=13)
    names = gs.names
    wanted = ["T2T_G100", "END_L240", "CT_S100_P240"]
    picks = [gs.gauges[names.index(w)] for w in wanted if w in names]
    axes = fig.subplots(2, len(picks))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.25,
                        hspace=0.32, wspace=0.25)

    sig_bb = gs.signals(blackbox)["2d"]
    sig_cm1 = gs.signals(model)["2d"]
    pred_bb = gs.predict(blackbox)
    pred_cm1 = gs.predict(model)
    pred_base = gs.predict(base_model)

    def overlay(ax, g, cx, cy, zoom, step, ticks=False):
        box = (cx - zoom, cx + zoom, cy - zoom, cy + zoom)
        layers = ((gs.aerial(g), base_model.threshold, "0.15", ":", 1.1),
                  (sig_bb[g.index], blackbox.threshold, "tab:red", "-", 1.6),
                  (sig_cm1[g.index], model.threshold, "tab:blue", "--", 1.3))
        for n, (field, thr, color, ls, lw) in enumerate(layers):
            xs, ys, fine = _resample(field, g.x, box, step)
            if n == 0:
                ax.imshow(fine, cmap="gray", origin="lower", alpha=0.45,
                          extent=[xs[0], xs[-1], ys[0], ys[-1]])
            ax.contour(xs, ys, fine, [thr], colors=color, linestyles=ls,
                       linewidths=lw)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        if ticks:
            ax.tick_params(labelsize=6)
        else:
            ax.set_xticks([])
            ax.set_yticks([])

    for j, g in enumerate(picks):
        i = names.index(g.name)
        overlay(axes[0, j], g, 0.0, 0.0, 340.0, 2.0)
        axes[0, j].set_title(g.name, fontsize=10)

        # 贴片以量测中心为原点, 被量的那条边在 +CD/2 处; 下排只框住这条边,
        # 否则几 nm 的差异在整个视场里根本看不见
        edge = pred_bb[i] / 2.0
        cx, cy = (edge, 0.0) if g.axis == "x" else (0.0, edge)
        overlay(axes[1, j], g, cx, cy, 12.0, 0.25, ticks=True)
        axes[1, j].set_title(
            "edge zoom:  truth %.1f nm,  CM1 %+.1f,  const-t %+.1f"
            % (pred_bb[i], pred_cm1[i] - pred_bb[i],
               pred_base[i] - pred_bb[i]),
            fontsize=8,
        )
    axes[0, 0].plot([], [], "-", color="tab:red", label="black-box truth")
    axes[0, 0].plot([], [], "--", color="tab:blue", label="CM1")
    axes[0, 0].plot([], [], ":", color="0.15", label="constant threshold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.175), frameon=False)

    fig.text(0.5, 0.02, (
        "Each gauge pins down a single CD, but the fitted model then predicts the entire contour -- which is what\n"
        "OPC actually consumes. Line ends and tip-to-tip gaps are where a pointwise threshold fails hardest:\n"
        "resist diffusion rounds and pulls back the ends by several nanometres, and only a model carrying spatial\n"
        "terms can follow it. The bottom row is a 24 nm box on the measured edge, because on the full 700 nm\n"
        "field above the three contours are indistinguishable."),
        ha="center", va="bottom", fontsize=9, linespacing=1.5, color="0.15")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("总耗时 %.0f s" % (time.time() - t0))
