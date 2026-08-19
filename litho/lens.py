"""
Created on Mon Dec 29 2014
@author: WenLv (wenlv@hust.edu.cn)

NOTE: This is for Scalar Pupil Assumption, not Jones Pupil
      LensList is a Lens container, used for, e.g., robust mask synthesis
"""

import numpy as np
import matplotlib.pyplot as plt

from litho.zernike import zerniken


class Lens:
    """Model lens

    Args:
        na : 1.35
        nLiquid : 1.414
        wavelength (nm) : 193.0
        defocus (nm) : 0.0
        maskxpitch (nm): 1000
        maskypitch (nm): 1000

    """

    def __init__(
        self,
        na=1.35,
        nLiquid=1.414,
        wavelength=193.0,
        defocus=0.0,
        maskxpitch=1000,
        maskypitch=1000,
    ):
        self.na = na
        self.nLiquid = nLiquid
        self.wavelength = wavelength
        self.defocus = defocus
        self.maskxpitch = maskxpitch
        self.maskypitch = maskypitch
        self.Zn = [9]
        self.Cn = [0.0]
        self.fnum = 128
        self.gnum = 128

    def update(self):
        # 与 Source 一致: 固定采样点数, 归一化频率范围 [-1, 1]
        self.detaf = 1.0 / self.fnum
        self.detag = 1.0 / self.gnum

    def _pupil_on(self, FX, FY):
        """在任意归一化频率网格上求光瞳函数 (孔径 + 像差/离焦相位)"""
        R = np.sqrt(FX ** 2 + FY ** 2)
        TH = np.arctan2(FY, FX)
        H = np.where(R > 1.0, 0.0, 1.0)
        R = np.where(R > 1.0, 0.0, R)

        W = np.zeros(R.shape, dtype=complex)
        for ii in range(len(self.Zn)):
            W = W + zerniken(self.Zn[ii], R, TH) * self.Cn[ii]

        if self.na < 1:
            W = W + self.defocus / self.wavelength * (
                np.sqrt(1 - (self.na ** 2) * (R ** 2)) - 1
            )
        elif self.na >= 1:
            # W = W + self.defocus/self.wavelength*\
            #         (np.sqrt(self.nLiquid**2-(self.na**2)*(R**2))-self.nLiquid)
            W = W + (self.na ** 2) / (2 * self.wavelength) * self.defocus * (R ** 2)
        return H * np.exp(-1j * 2 * (np.pi) * W)

    def calPupil(self, shiftx=0, shifty=0):
        fx = np.linspace(-1, 1, 2 * self.fnum + 1)
        fy = np.linspace(-1, 1, 2 * self.gnum + 1)
        FX, FY = np.meshgrid(fx - shiftx, fy - shifty, indexing="xy")
        self.fdata = self._pupil_on(FX, FY)

    def calPupilExtended(self):
        """在 [-2, 2] 扩展网格 (4*fnum+1 点, 间隔不变) 上采样光瞳

        TCC 频域直接构造需要 P(f_source + f), 其中 |f_source| <= 1,
        |f| <= 1, 和的范围为 [-2, 2]; 源网格与核网格间隔相同 (1/fnum),
        因此在扩展网格上采样一次, 之后按整数偏移切片即可
        """
        fx = np.linspace(-2, 2, 4 * self.fnum + 1)
        fy = np.linspace(-2, 2, 4 * self.gnum + 1)
        FX, FY = np.meshgrid(fx, fy, indexing="xy")
        self.fdata_ext = self._pupil_on(FX, FY)
        return self.fdata_ext

    def calPSF(self):
        normlize = 1  # self.detaf * self.detag
        self.data = (
            np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(self.fdata))) * normlize
        )


class LensList(Lens):
    """
    List of lens
    """

    def __init__(self):
        Lens.__init__(self)
        self.focusList = [0.0]
        self.focusCoef = [1.0]
        self.fDataList = []
        self.sDataList = []

    def calculate(self):
        self.update()
        for ii in self.focusList:
            self.defocus = ii
            self.calPupil()
            self.fDataList.append(self.fdata)
            self.calPSF()
            self.sDataList.append(self.data)


if __name__ == "__main__":
    lens = Lens()
    lens.na = 0.85
    lens.defocus = 100.0
    lens.update()
    lens.calPupil()
    lens.calPSF()

    # 光瞳面为归一化频率坐标 [-1, 1]
    pupil_extent = [-1, 1, -1, 1]
    # PSF 空间网格总宽度 = 1 / 频率采样间隔 = fnum * wavelength / na
    psf_halfx = 0.5 * lens.fnum * lens.wavelength / lens.na
    psf_halfy = 0.5 * lens.gnum * lens.wavelength / lens.na
    psf_extent = [-psf_halfx, psf_halfx, -psf_halfy, psf_halfy]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(np.abs(lens.fdata), cmap="jet", extent=pupil_extent)
    axes[0].set_title("Pupil amplitude")
    axes[0].set_xlabel("fx (normalized)")
    axes[0].set_ylabel("fy (normalized)")
    fig.colorbar(im0, ax=axes[0])

    phase = np.angle(lens.fdata) * (np.abs(lens.fdata) > 0)
    im1 = axes[1].imshow(phase, cmap="jet", extent=pupil_extent)
    axes[1].set_title("Pupil phase (defocus %.0f nm)" % lens.defocus)
    axes[1].set_xlabel("fx (normalized)")
    axes[1].set_ylabel("fy (normalized)")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(np.abs(lens.data) ** 2, cmap="jet", extent=psf_extent)
    axes[2].set_title("PSF intensity")
    axes[2].set_xlabel("x (nm)")
    axes[2].set_ylabel("y (nm)")
    axes[2].set_xlim(-500, 500)
    axes[2].set_ylim(-500, 500)
    fig.colorbar(im2, ax=axes[2])

    fig.tight_layout()

    lens_list = LensList()
    lens_list.na = 0.85
    lens_list.focusList = [-50, 0, 50]
    lens_list.focusCoef = [0.5, 1, 0.5]
    lens_list.calculate()

    fig2, axes2 = plt.subplots(1, len(lens_list.focusList), figsize=(15, 4))
    for ii, focus in enumerate(lens_list.focusList):
        im = axes2[ii].imshow(
            np.abs(lens_list.sDataList[ii]) ** 2, cmap="jet", extent=psf_extent
        )
        axes2[ii].set_title("PSF @ defocus %.0f nm" % focus)
        axes2[ii].set_xlabel("x (nm)")
        axes2[ii].set_ylabel("y (nm)")
        axes2[ii].set_xlim(-500, 500)
        axes2[ii].set_ylim(-500, 500)
        fig2.colorbar(im, ax=axes2[ii])
    fig2.tight_layout()

    from litho.plot import show
    show()
