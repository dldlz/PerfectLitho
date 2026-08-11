"""指定 GDS 版图做光刻成像仿真

运行方式 (在项目根目录):

    python -m litho.samples.gds_imaging                    # 默认 NOR2_X2.gds 的 layer 11
    python -m litho.samples.gds_imaging AND2_X4.gds 10     # 指定版图文件和层号
    python -m litho.samples.gds_imaging INV_X4.gds 11

版图文件从 NanGateLibGDS 目录读取, 也可以给绝对路径。
输出三张图: 掩模图形 / 空间像 / 阈值化胶像与目标轮廓对比。
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from litho.config import PATH
from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.tcc import TCC
from litho.image import ImageHopkins

FNUM = 32
NA = 1.35
WAVELENGTH = 193.0
GRIDSIZE = 2.5           # nm / pixel
RESIST_THRESHOLD = 0.5   # 相对归一化空间像峰值


def simulate_gds(gdsfile, layer):
    """读取 GDS 指定层并计算 Hopkins 空间像与胶像

    返回 (mask, aerial_image, resist_image), 空间像已归一化 (峰值为 1)
    """
    window = FNUM * WAVELENGTH / NA  # 与固定采样网格匹配的窗口宽度

    m = Mask()
    m.x_gridsize = m.y_gridsize = GRIDSIZE
    # pixels_per_um=100 使坐标单位为真实 nm (NanGate dbu = 0.1nm)
    m.openGDS(gdsfile, layername=layer, pixels_per_um=100,
              window=(window, window))
    m.maskfft()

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

    img = ImageHopkins(m, t)
    img.calAI()
    ai = img.AI / img.AI.max()
    resist = ai > RESIST_THRESHOLD
    return m, ai, resist


def plot_result(m, ai, resist, title):
    data = m.data
    rows = np.any(data, axis=1).nonzero()[0]
    cols = np.any(data, axis=0).nonzero()[0]
    pad = 40  # 图形四周留白 (像素)
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, data.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, data.shape[1])
    win = (slice(r0, r1), slice(c0, c1))
    ext = [c0 * GRIDSIZE, c1 * GRIDSIZE, r0 * GRIDSIZE, r1 * GRIDSIZE]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))
    axes[0].imshow(data[win], cmap="gray", extent=ext, origin="lower")
    axes[0].set_title("Mask: %s" % title)
    axes[0].set_xlabel("x (nm)")
    im = axes[1].imshow(ai[win], cmap="jet", extent=ext, origin="lower")
    axes[1].set_title("Aerial image (normalized)")
    axes[1].set_xlabel("x (nm)")
    fig.colorbar(im, ax=axes[1])
    axes[2].imshow(resist[win], cmap="gray", extent=ext, origin="lower")
    axes[2].contour(data[win], [0.5], colors="r", linewidths=0.8, extent=ext)
    axes[2].set_title("Resist (threshold %.2f, red = layout)" % RESIST_THRESHOLD)
    axes[2].set_xlabel("x (nm)")
    fig.tight_layout()


if __name__ == "__main__":
    gdsname = sys.argv[1] if len(sys.argv) > 1 else "NOR2_X2.gds"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    gdsfile = gdsname if os.path.isabs(gdsname) else PATH.gdsdir / gdsname

    print("Simulating %s layer %d ..." % (gdsname, layer))
    m, ai, resist = simulate_gds(gdsfile, layer)
    plot_result(m, ai, resist, "%s L%d" % (gdsname, layer))

    from litho.plot import show
    show()
