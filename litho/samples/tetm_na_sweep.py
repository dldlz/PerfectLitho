"""扫描 NA, 看 TE/TM 偏振衬度差异随 NA 的变化

密集线条 CD=100nm / pitch=200nm (duty 1:1), 每个 NA 下掩模窗口按
fnum * wavelength / NA 重新匹配. pitch 200nm 保证一级衍射
(193/(200*NA)) 在整个扫描范围内都落在核网格 [-1, 1] 内.

物理预期: NA 越大, 浸没介质中会聚角越大, TM 的 cos(2t) 衬度退化
与 z 分量损耗越重, TE 与 TM 的差距被拉开; 标量模型忽略这些效应,
始终给出偏乐观的衬度.

运行方式 (在项目根目录):

    python -m litho.samples.tetm_na_sweep            # 环形光源 (默认)
    python -m litho.samples.tetm_na_sweep dipole     # X 向 dipole 光源

dipole (两极在 x 轴, 30 度张角) 对竖直线是方向匹配光源: 所有光源点
都产生大角度 x 向两束干涉, TE/TM 差距不再被方位平均稀释, 比环形
光源放大一个量级 -- 这就是实际光刻中 dipole + TE 偏振组合的由来.
"""

import math
import sys

import numpy as np
import matplotlib.pyplot as plt

from litho.mask import Mask
from litho.source import Source
from litho.lens import Lens
from litho.tcc import TCC, PolarizedTCC
from litho.image import ImageHopkins

FNUM = 32
WAVELENGTH = 193.0
N_IMMERSION = 1.414
PITCH, CD = 200, 100
NA_LIST = (1.0, 1.1, 1.2, 1.35)
POLS = ("scalar", "TE", "unpolarized", "TM")


def make_mask(na):
    """按 NA 匹配窗口的密集线掩模 (CD100/P200, 11 根线)"""
    window = FNUM * WAVELENGTH / na
    m = Mask()
    m.x_range = [-window / 2, window / 2]
    m.y_range = [-window / 2, window / 2]
    m.x_gridsize = m.y_gridsize = 4.0
    m.CD = 1
    m.polygons = []
    for i in range(-5, 6):
        x0 = i * PITCH - CD / 2
        m.polygons.append([[x0, -900], [x0 + CD, -900], [x0 + CD, 900],
                           [x0, 900], [x0, -900]])
    m.poly2mask()
    m.smooth()
    m.maskfft()
    return m


def contrast_of(ai, mask):
    rows = np.any(mask.data, axis=1).nonzero()[0]
    cols = np.any(mask.data, axis=0).nonzero()[0]
    yc = (rows[0] + rows[-1]) // 2
    inner = ai[yc, cols[0]:cols[-1] + 1]
    return (inner.max() - inner.min()) / (inner.max() + inner.min())


if __name__ == "__main__":
    source_type = sys.argv[1] if len(sys.argv) > 1 else "annular"
    if source_type not in ("annular", "dipole"):
        raise SystemExit("用法: python -m litho.samples.tetm_na_sweep "
                         "[annular|dipole]")

    curves = {p: [] for p in POLS}
    for na in NA_LIST:
        m = make_mask(na)
        s = Source()
        s.fnum = s.gnum = FNUM
        s.na = na
        s.type = source_type
        s.sigma_in = 0.6
        s.sigma_out = 0.8
        if source_type == "dipole":
            s.shiftAngle = 0.0           # 两极在 x 轴, 适配竖直线
            s.openAngle = math.pi / 6    # 30 度张角

        lens = Lens()
        lens.na = na
        lens.nLiquid = N_IMMERSION
        lens.fnum = lens.gnum = FNUM

        for p in POLS:
            t = TCC(s, lens) if p == "scalar" \
                else PolarizedTCC(s, lens, pol=p)
            t.calMutualIntensity()
            t.calSpatTCC()
            t.svd()
            img = ImageHopkins(m, t)
            img.calAI()
            c = contrast_of(img.AI, m)
            curves[p].append(c)
            print("NA %.2f  %-12s contrast = %.3f" % (na, p, c))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    styles = {"scalar": "k--o", "TE": "b-o", "unpolarized": "g-s",
              "TM": "r-^"}
    for p in POLS:
        ax.plot(NA_LIST, curves[p], styles[p], label=p)
    ax.set_xlabel("NA")
    ax.set_ylabel("image contrast")
    src_desc = ("annular 0.6-0.8" if source_type == "annular"
                else "X-dipole 0.6-0.8, 30 deg")
    ax.set_title("Polarization impact vs NA\n"
                 "(dense lines CD%d/P%d, %s, immersion n=%.3f)"
                 % (CD, PITCH, src_desc, N_IMMERSION))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    from litho.plot import show
    show()
