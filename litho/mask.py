import klayout.db as kdb
import matplotlib.pyplot as plt
import numpy as np
import pyfftw
import scipy.signal as sg
from PIL import Image, ImageDraw

from litho.config import PATH


class Mask:
    """

    Binary Mask

    Args:
        x/ymax: for the computing area
        x/y_gridsize: the simulated size of the area. Different value are supported. 2nm
        CD: used for method poly2mask, 45nm

    .. plot::
       :include-source:

        import matplotlib.pyplot as plt

        from litho.config import PATH
        from litho.mask import Mask

        m = Mask()
        m.x_range = [-300.0, 300.0]
        m.y_range = [-300.0, 300.0]
        m.x_gridsize = 10
        m.y_gridsize = 10
        m.openGDS(PATH.gdsdir / "AND2_X4.gds", 10)
        m.maskfft()
        m.smooth()

        plt.imshow(
            m.data,
            extent=(m.x_range[0], m.x_range[1], m.y_range[0], m.y_range[1]),
            cmap="hot",
            interpolation="none",
        )
        plt.figure()
        plt.imshow(
            m.sdata,
            extent=(m.x_range[0], m.x_range[1], m.y_range[0], m.y_range[1]),
            cmap="hot",
            interpolation="none",
        )
        plt.show()

    """

    def __init__(self, xmax=500, ymax=500, x_gridsize=1, y_gridsize=1, CD=45):
        self.x_range = [-xmax, xmax]  # nm
        self.y_range = [-ymax, ymax]
        self.x_gridsize = x_gridsize  # nm
        self.y_gridsize = y_gridsize
        self.CD = CD

    def poly2mask(self):
        """Get Pixel-based Mask Image from Polygon Data
        The Poylgon Data Form are sensitive
        Similar to poly2mask in Matlab
        """
        self.x_gridnum = int((self.x_range[1] - self.x_range[0]) / self.x_gridsize)
        self.y_gridnum = int((self.y_range[1] - self.y_range[0]) / self.y_gridsize)
        img = Image.new("L", (self.x_gridnum, self.y_gridnum), 0)

        self.perimeter = 0.0
        for ii in self.polygons:
            pp = np.array(ii) * self.CD  # polygon
            polygonlen = len(pp)
            self.perimeter += np.sum(np.abs(pp[0:-1] - pp[1:polygonlen]))
            pp[:, 0] = (pp[:, 0] - self.x_range[0]) / self.x_gridsize
            pp[:, 1] = (pp[:, 1] - self.y_range[0]) / self.y_gridsize
            vetex_list = list(pp)
            polygon = [tuple(y) for y in vetex_list]
            ImageDraw.Draw(img).polygon(polygon, outline=1, fill=1)

        self.data = np.array(img)
        self.data = np.float64(self.data)

        self.spat_part = pyfftw.empty_aligned(
            (self.y_gridnum, self.x_gridnum), dtype="complex128"
        )
        self.freq_part = pyfftw.empty_aligned(
            (self.y_gridnum, self.x_gridnum), dtype="complex128"
        )
        self.fft_mask = pyfftw.FFTW(self.spat_part, self.freq_part, axes=(0, 1))

    def openGDS(
        self, gdsdir, layername, boundary=0.16, pixels_per_um=10, with_fft=False,
        window=None,
    ):
        """用 KLayout API 读取 GDS 版图, 提取指定 layer 的多边形

        坐标换算沿用原实现: 数据库单位整数坐标 / 1000 * pixels_per_um

        window: 可选 (Dx, Dy), 以版图外接框中心为中心按固定宽度取计算窗口
                (用于与固定采样的 Source/Lens 网格匹配: D = fnum * wavelength / na);
                不给时按 boundary 比例外扩
        """
        layout = kdb.Layout()
        layout.read(str(gdsdir))
        top = layout.top_cell()

        b = []
        xmin = []
        xmax = []
        ymin = []
        ymax = []
        for idx in layout.layer_indexes():
            if layout.get_info(idx).layer != layername:
                continue
            it = top.begin_shapes_rec(idx)
            while not it.at_end():
                shape = it.shape()
                if shape.is_polygon() or shape.is_box() or shape.is_path():
                    poly = shape.polygon.transformed(it.trans())
                    pts = np.array(
                        [(p.x, p.y) for p in poly.each_point_hull()], dtype=float
                    )
                    if len(pts) > 1:
                        # 首点复制到末尾闭合多边形, 与 GDSII BOUNDARY 记录一致
                        pts = np.vstack([pts, pts[:1]])
                        aa = pts / 1000 * pixels_per_um
                        b.append(aa)
                        xmin.append(aa[:, 0].min())
                        xmax.append(aa[:, 0].max())
                        ymin.append(aa[:, 1].min())
                        ymax.append(aa[:, 1].max())
                it.next()
        self.polylist = b

        xmin = min(xmin)
        xmax = max(xmax)
        ymin = min(ymin)
        ymax = max(ymax)
        if window is None:
            self.xmin = xmin - boundary * (xmax - xmin)
            self.xmax = xmax + boundary * (xmax - xmin)
            self.ymin = ymin - boundary * (ymax - ymin)
            self.ymax = ymax + boundary * (ymax - ymin)
        else:
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            self.xmin, self.xmax = cx - window[0] / 2, cx + window[0] / 2
            self.ymin, self.ymax = cy - window[1] / 2, cy + window[1] / 2
        self.x_range = [self.xmin, self.xmax]
        self.y_range = [self.ymin, self.ymax]

        self.x_gridnum = int((self.xmax - self.xmin) / self.x_gridsize)
        self.y_gridnum = int((self.ymax - self.ymin) / self.y_gridsize)
        img = Image.new("L", (self.x_gridnum, self.y_gridnum), 0)

        self.perimeter = 0.0
        for ii in self.polylist:
            pp = np.array(ii)  # polygon
            polygonlen = len(pp)
            self.perimeter += np.sum(np.abs(pp[0:-1] - pp[1:polygonlen]))

            pp[:, 0] = (pp[:, 0] - self.xmin) / self.x_gridsize
            pp[:, 1] = (pp[:, 1] - self.ymin) / self.y_gridsize
            vetex_list = list(pp)
            polygon = [tuple(y) for y in vetex_list]
            ImageDraw.Draw(img).polygon(polygon, outline=1, fill=1)

            self.perimeter += np.sum(np.abs(pp[0:-1] - pp[1:polygonlen]))

        self.data = np.array(img)

        # Fourier transform pair, pyfftw syntax
        self.spat_part = pyfftw.empty_aligned(
            (self.y_gridnum, self.x_gridnum), dtype="complex128"
        )
        self.freq_part = pyfftw.empty_aligned(
            (self.y_gridnum, self.x_gridnum), dtype="complex128"
        )
        self.fft_mask = pyfftw.FFTW(self.spat_part, self.freq_part, axes=(0, 1))

    # use the fftw packages
    def maskfft(self):
        self.spat_part[:] = np.fft.ifftshift(self.data)
        self.fft_mask()
        self.fdata = np.fft.fftshift(self.freq_part)

    def maskfftold(self):
        self.fdata = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(self.data)))

    def smooth(self):
        xx = np.linspace(-1, 1, 21)
        X, Y = np.meshgrid(xx, xx)
        R = X ** 2 + Y ** 2
        G = np.exp(-10 * R)
        D = sg.convolve2d(0.9 * self.data + 0.05, G, "same") / np.sum(G)
        self.sdata = D


if __name__ == "__main__":
    """polygon 2 mask"""
    # mp = [ [[-1,6],[-1, 2],[1, 2],[1, 1],[6, 1],[6, 0],[0, 0],[0, 1],[-2, 1],[-2, 6],[-1, 6]], \
    #   [[6, -1],[6, -2],[1, -2],[1, -3],[4, -3],[4, -6],[3, -6],[3, -4],[0, -4],[0, -1],[6, -1]] ]
    # m = Mask()
    # m.x_range = [-300.0,300.0]
    # m.y_range = [-300.0,300.0]
    # m.x_gridsize = 1.5
    # m.y_gridsize = 1.5
    # m.CD = 45
    # m.polygons = mp
    # m.poly2mask()

    """from GDS"""
    m = Mask()
    m.x_range = [-300.0, 300.0]
    m.y_range = [-300.0, 300.0]
    m.x_gridsize = 10
    m.y_gridsize = 10
    m.openGDS(PATH.gdsdir / "AND2_X4.gds", 10)
    m.maskfft()
    m.smooth()

    plt.imshow(
        m.data,
        extent=(m.x_range[0], m.x_range[1], m.y_range[0], m.y_range[1]),
        cmap="hot",
        interpolation="none",
    )
    plt.figure()
    plt.imshow(
        m.sdata,
        extent=(m.x_range[0], m.x_range[1], m.y_range[0], m.y_range[1]),
        cmap="hot",
        interpolation="none",
    )

    from litho.plot import show
    show()
