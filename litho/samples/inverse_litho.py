""" inverse litho

calculate needed mask to account for litho effects

运行方式 (在项目根目录): python -m litho.samples.inverse_litho
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from litho.config import PATH
from litho.ilt import RobustILT
from litho.lens import LensList
from litho.mask import Mask
from litho.source import Source
from litho.tcc import TCCList

if __name__ == "__main__":
    FNUM = 32  # 频域采样点数, 默认 128 会使 TCC 四维矩阵内存溢出
    NA = 1.35
    WAVELENGTH = 193.0
    # 网格匹配条件: 掩模窗口宽度 = fnum * wavelength / na
    D = FNUM * WAVELENGTH / NA

    m = Mask()
    m.x_gridsize = 2.5
    m.y_gridsize = 2.5
    # pixels_per_um=100 使坐标单位为真实 nm (NanGate dbu = 0.1nm)
    m.openGDS(
        PATH.gdsdir / "NOR2_X2.gds", layername=11, pixels_per_um=100,
        window=(D, D),
    )
    m.maskfft()

    s = Source()
    s.na = NA
    s.fnum = s.gnum = FNUM
    s.type = "annular"
    s.sigma_in = 0.7
    s.sigma_out = 0.9
    s.smooth_deta = 0.00
    s.shiftAngle = 0
    s.update()
    s.ifft()

    o = LensList()
    o.na = s.na
    o.fnum = o.gnum = FNUM
    o.focusList = [0]
    o.focusCoef = [1]
    o.calculate()

    tic = time.time()
    print("Calculating TCC and SVD kernels")
    t = TCCList(s, o)
    t.calculate()
    print("###taking %1.3f seconds" % (time.time() - tic))

    # 归一化: 使目标掩模的空间像峰值为 1, 匹配 resist sigmoid 模型的量纲
    kernels, coefs = t.kernelList[0], t.coefList[0]
    cx, cy = m.x_gridnum // 2, m.y_gridnum // 2
    x1, x2 = cx - FNUM, cx + FNUM + 1
    y1, y2 = cy - FNUM, cy + FNUM + 1
    AI0 = np.zeros((m.y_gridnum, m.x_gridnum))
    for ii in range(t.order):
        e = np.zeros((m.y_gridnum, m.x_gridnum), dtype=np.complex128)
        e[y1:y2, x1:x2] = kernels[:, :, ii] * m.fdata[y1:y2, x1:x2]
        f = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e)))
        AI0 += coefs[ii] * np.abs(f) ** 2
    t.coefList = [cc / AI0.max() for cc in t.coefList]

    print("Calculating ILT")
    iterations = 20
    i = RobustILT(m, t)
    i.image.resist_a = 100
    i.image.resist_tRef = 0.5
    i.stepSize = 0.4
    i.image.doseList = [0.9, 1, 1.1]
    i.image.doseCoef = [0.3, 1, 0.3]
    i.run(iterations)

    plt.figure()
    plt.imshow(i.maskdata, origin="lower")
    plt.title("Optimized mask (gray)")
    plt.colorbar()

    plt.figure()
    plt.imshow(i.maskdata > 0.9, origin="lower", cmap="gray")
    plt.title("Optimized mask (binary)")

    plt.figure()
    plt.imshow(i.image.RIList[0][1], origin="lower", cmap="gray")
    plt.contour(i.target, [0.5], colors="r", linewidths=0.8)
    plt.title("Resist image after ILT (red = target)")

    from litho.plot import show
    show()
