"""

"""

import math

import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt

def Edeta(deta, x):
    if deta != 0:
        g = 0.5 * (1 + erf(x / deta))
        return g
    else:
        g = np.zeros(x.shape)
        g[x >= 0] = 1
        return g


class Source:
    """
    Source.data is used for Abbe fomulation
    Source.mdata is used for Hopkins fomulation, Mutual Intensity, TCC calculation

    Source.pol 描述光源偏振态, 供向量成像 (tcc.PolarizedTCC) 使用:
      "TE"          -- 切向 (方位角方向) 偏振, 高 NA 干涉衬度最好
      "TM"          -- 径向偏振, 高 NA 下衬度损失最大
      "X" / "Y"     -- 线偏振
      "unpolarized" -- 非偏振 (TE/TM 各半)
    标量成像 (tcc.TCC) 忽略该属性
    """

    def __init__(
        self,
        na=1.35,
        wavelength=193.0,
        maskxpitch=2000.0,
        maskypitch=2000.0,
        sigma_out=0.8,
        sigma_in=0.6,
        smooth_deta=0.03,
        shiftAngle=math.pi / 4,
        openAngle=math.pi / 16,
        source_type="annular",
    ):
        self.na = na
        self.wavelength = wavelength
        self.maskxpitch = maskxpitch
        self.maskypitch = maskypitch

        self.sigma_out = sigma_out
        self.sigma_in = sigma_in
        self.smooth_deta = smooth_deta
        self.shiftAngle = shiftAngle
        self.openAngle = openAngle
        self.type = source_type
        self.pol = "unpolarized"
        self.fnum = 128
        self.gnum = 128

    def update(self):
        self.detaf = 1.0 / self.fnum
        self.detag = 1.0 / self.gnum

        fx = np.linspace(
            -1, 1, self.fnum * 2 + 1
        )
        fy = np.linspace(
            -1, 1, self.gnum * 2 + 1
        )
        FX, FY = np.meshgrid(fx, fy, indexing="xy")

        r = np.sqrt(FX ** 2 + FY ** 2)
        theta = np.arctan2(FY, FX)
        theta[r > 1] = 0
        r[r > 1] = 0
        s0 = np.sqrt(FX ** 2 + FY ** 2)
        s0[s0 <= 1] = 1
        s0[s0 > 1] = 0

        self.r = r
        self.s0 = s0
        self.theta = theta
        self.fx = FX
        self.fy = FY

        if self.type == "conventional":
            s = Edeta(self.smooth_deta, self.sigma_out - self.r) * self.s0
            self.data = s
        elif self.type == "annular":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * self.s0
            )
            self.data = s
        elif self.type == "quasar":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * (
                    Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(1.0 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(0.5 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(-0.5 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(-0.0 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                )
                * self.s0
            )
            self.data = s
        elif self.type == "dipole":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * (
                    Edeta(
                        self.smooth_deta,
                        self.openAngle - np.abs(self.shiftAngle - self.theta),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                )
                * self.s0
            )
            self.data = s
        else:
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * self.s0
            )
            self.data = s

    def ifft(self):
        # 互强度需覆盖差分坐标: 采样间隔与 update() 相同, 频率范围翻倍到 [-2, 2],
        # 得到 (4*fnum+1) 网格, 满足 TCC calMutualIntensity 滑窗尺寸 2N-1 的要求
        fx = np.linspace(
            -2, 2, self.fnum * 4 + 1
        )
        fy = np.linspace(
            -2, 2, self.gnum * 4 + 1
        )
        FX, FY = np.meshgrid(fx, fy, indexing="xy")

        r = np.sqrt(FX ** 2 + FY ** 2)
        theta = np.arctan2(FY, FX)
        theta[r > 1] = 0
        r[r > 1] = 0
        s0 = np.sqrt(FX ** 2 + FY ** 2)
        s0 = np.where(s0 > 1.0, 0.0, 1.0)

        self.r = r
        self.s0 = s0
        self.theta = theta
        self.fx = FX
        self.fy = FY

        if self.type == "conventional":
            s = Edeta(self.smooth_deta, self.sigma_out - self.r) * self.s0
            self.mdata = s
        elif self.type == "annular":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * self.s0
            )
            self.mdata = s
        elif self.type == "quasar":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * (
                    Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(1.0 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(0.5 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(-0.5 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(-0.0 * math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                )
                * self.s0
            )
            self.mdata = s
        elif self.type == "dipole":
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * (
                    Edeta(
                        self.smooth_deta,
                        self.openAngle - np.abs(self.shiftAngle - self.theta),
                    )
                    + Edeta(
                        self.smooth_deta,
                        self.openAngle
                        - np.abs(math.pi - np.abs(self.shiftAngle - self.theta)),
                    )
                )
                * self.s0
            )
            self.mdata = s
        else:
            s = (
                Edeta(self.smooth_deta, self.sigma_out - self.r)
                * Edeta(self.smooth_deta, self.r - self.sigma_in)
                * self.s0
            )
            self.mdata = s
        normlize = 1  # self.detaf * self.detag
        self.spatMutualData = (
            np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(self.mdata))) * normlize
        )


if __name__ == "__main__":
    s = Source()
    s.type = "annular"
    s.sigma_in = 0.6
    s.sigma_out = 0.8
    s.smooth_deta = 0
    s.update()
    s.ifft()
    fig, axes = plt.subplots(figsize=(12, 10))
    plt.imshow(s.data, cmap="jet", extent=[-1, 1, -1, 1])
    plt.colorbar()

    from litho.plot import show
    show()
