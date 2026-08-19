"""光源 TE/TM 偏振对高 NA (193i) 成像衬度的影响

用 testkey 的密集线条 (CD=80nm, pitch=160nm) 对比四种情形:

  scalar       -- 标量成像 (忽略偏振效应, 低 NA 极限)
  TE           -- 切向偏振: 电场垂直于入射面, 干涉衬度不随角度损失
  TM           -- 径向偏振: 大角度两束光的干涉衬度按 cos(2t) 退化,
                  且产生 z 分量本底, 高 NA 下衬度最差
  unpolarized  -- 非偏振 (TE/TM 各半)

pitch 选择说明: 本框架 TCC 核网格覆盖归一化频率 [-1, 1], 要求密集
图形 pitch >= lambda/NA (~143nm @193i), 否则一级衍射被截掉无法成像.
pitch 160nm 的一级衍射在 0.89, 在网格内; 浸没介质 (n=1.414) 中会聚
半角仍高达 ~58 度, TE/TM 衬度差异显著 -- 这正是先进浸没式光刻机
采用偏振照明 (TE) 的原因.

运行方式 (在项目根目录, 需先生成 testkey):

    python -m litho.testkey
    python -m litho.samples.tetm_demo
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from litho.config import PATH
from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.tcc import TCC, PolarizedTCC
from litho.image import ImageHopkins

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0
GRIDSIZE = 2.5
CELL = "CD_80_V"          # 密集竖直线: CD 80nm, pitch 160nm (duty 1:1)


def make_mask():
    window = FNUM * WAVELENGTH / NA
    oas = os.path.join(str(PATH.repo), "output", "testkey", "opc_testkey.oas")
    m = Mask()
    m.x_gridsize = m.y_gridsize = GRIDSIZE
    m.openGDS(oas, layername=2, cell=CELL, window=(window, window))
    m.maskfft()
    return m


def image_with(mask, tcc_obj):
    tcc_obj.calMutualIntensity()
    tcc_obj.calSpatTCC()
    tcc_obj.svd()
    img = ImageHopkins(mask, tcc_obj)
    img.calAI()
    return img.AI


def line_contrast(ai, mask):
    """过掩模图形中心的水平截线及其干涉衬度 (max-min)/(max+min)"""
    rows = np.any(mask.data, axis=1).nonzero()[0]
    cols = np.any(mask.data, axis=0).nonzero()[0]
    yc = (rows[0] + rows[-1]) // 2
    profile = ai[yc, :]
    inner = profile[cols[0]:cols[-1] + 1]
    contrast = (inner.max() - inner.min()) / (inner.max() + inner.min())
    return profile, contrast, yc, (cols[0], cols[-1])


def plot_pol_schematic(sigma_in=0.6, sigma_out=0.8, na=NA, n_medium=1.414):
    """TE/TM 偏振矢量示意图

    左/中: 光瞳内 TE (切向) / TM (径向) 偏振矢量场, 灰色环为环形光源;
    右: TM 的 z 分量占比 sin(t) -- 大角度时 TM 能量转入纵向场,
        不参与干涉调制, 这就是 TM 衬度损失的来源
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    g = np.linspace(-0.9, 0.9, 13)
    GX, GY = np.meshgrid(g, g)
    inside = GX ** 2 + GY ** 2 <= 0.95 ** 2
    phi = np.arctan2(GY, GX)
    arrows = {
        "TE (azimuthal): E field tangential,\nno z-component, best contrast":
            (-np.sin(phi), np.cos(phi)),
        "TM (radial): E field radial, tilts\nwith ray angle, worst contrast":
            (np.cos(phi), np.sin(phi)),
    }
    theta_c = np.linspace(0, 2 * np.pi, 200)
    for ax, (title, (U, V)) in zip(axes[:2], arrows.items()):
        # 环形光源区域
        ax.fill(np.concatenate([sigma_out * np.cos(theta_c),
                                sigma_in * np.cos(theta_c[::-1])]),
                np.concatenate([sigma_out * np.sin(theta_c),
                                sigma_in * np.sin(theta_c[::-1])]),
                color="0.85", zorder=0)
        ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", lw=1.5)  # 光瞳边界
        ax.quiver(GX[inside], GY[inside], U[inside], V[inside],
                  color="tab:blue", pivot="mid", scale=14, width=0.006)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("fx (normalized)")
        ax.set_ylabel("fy (normalized)")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
        ax.text(0, -sigma_out - 0.09, "annular source", ha="center",
                fontsize=8, color="0.4")

    # TM 的 z 分量占比 sin(t) = rho*NA/n
    rho = np.linspace(0, 1, 200)
    RX, RY = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 200))
    RR = np.sqrt(RX ** 2 + RY ** 2)
    sin_t = np.clip(RR * na / n_medium, 0, 1)
    sin_t[RR > 1] = np.nan
    im = axes[2].imshow(sin_t ** 2, extent=[-1, 1, -1, 1], origin="lower",
                        cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("TM z-component fraction sin$^2$(t)\n"
                      "(lost from interference)", fontsize=10)
    axes[2].set_xlabel("fx (normalized)")
    axes[2].set_ylabel("fy (normalized)")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle("Source polarization schematic (NA=%.2f, immersion n=%.3f)"
                 % (na, n_medium))
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    plot_pol_schematic()
    m = make_mask()

    s = Source()
    s.fnum = s.gnum = FNUM
    s.na = NA
    s.type = "annular"
    s.sigma_in = 0.6
    s.sigma_out = 0.8

    lens = Lens()
    lens.na = NA
    lens.fnum = lens.gnum = FNUM

    cases = [
        ("scalar", TCC(s, lens)),
        ("TE", PolarizedTCC(s, lens, pol="TE")),
        ("TM", PolarizedTCC(s, lens, pol="TM")),
        ("unpolarized", PolarizedTCC(s, lens, pol="unpolarized")),
    ]

    results = {}
    for name, t in cases:
        print("computing %s ..." % name)
        results[name] = image_with(m, t)

    # -------- 绘图: 上排 2D 空间像, 下排中心截线对比 --------
    rows = np.any(m.data, axis=1).nonzero()[0]
    cols = np.any(m.data, axis=0).nonzero()[0]
    pad = 30
    win = (slice(max(rows[0] - pad, 0), rows[-1] + pad),
           slice(max(cols[0] - pad, 0), cols[-1] + pad))
    vmax = max(ai[win].max() for ai in results.values())

    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    x_nm = (np.arange(m.data.shape[1]) - m.data.shape[1] / 2) * GRIDSIZE
    for k, (name, _) in enumerate(cases):
        ai = results[name]
        profile, contrast, yc, (c0, c1) = line_contrast(ai, m)

        ax = axes[0, k]
        im = ax.imshow(ai[win], cmap="jet", origin="lower", vmax=vmax)
        ax.contour(m.data[win], [0.5], colors="w", linewidths=0.5)
        ax.set_title("%s  (contrast %.3f)" % (name, contrast))
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[1, k]
        ax.plot(x_nm, profile, "b-", lw=1)
        ax.set_xlim(x_nm[c0] - 100, x_nm[c1] + 100)
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("intensity")
        ax.set_ylim(0, vmax * 1.05)
        ax.grid(alpha=0.3)
        ax.set_title("center cutline")
        print("%-12s contrast = %.3f, peak = %.3f"
              % (name, contrast, profile.max()))

    fig.suptitle("Source polarization at NA=%.2f, dense lines CD80/P160 (%s)"
                 % (NA, CELL))
    fig.tight_layout()

    from litho.plot import show
    show()
