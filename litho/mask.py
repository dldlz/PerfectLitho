import klayout.db as kdb
import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as sfft
import scipy.signal as sg

from litho.config import PATH
from litho.raster import DEFAULT_SUBDIV, CoverageLUT, rasterize


def _perimeter(pts):
    """多边形周长, 首尾是否闭合都能算"""
    p = np.asarray(pts, dtype=float)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    d = np.roll(p, -1, axis=0) - p
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


class Mask:
    """

    Binary Mask

    版图多边形栅格化为 self.data: 像素值 = 该像素被图形覆盖的面积比例
    (float64, 0~1), 即理想二值掩模透过率在像素上的平均. 落在图形内部/
    外部的像素仍是 1/0, 只有边穿过的像素取灰度 -- 因此 data > 0.5 的
    等值线就是多边形的边, 精度不受 gridsize 限制 (见 litho.raster)

    Args:
        x/ymax: for the computing area
        x/y_gridsize: the simulated size of the area. Different value are supported. 2nm
        CD: used for method poly2mask, 45nm
        raster_subdiv: 栅格化查找表的亚像素细分数, 决定边位置的量化台阶
            (gridsize / raster_subdiv), 默认 1024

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

    def __init__(self, xmax=500, ymax=500, x_gridsize=1, y_gridsize=1, CD=45,
                 raster_subdiv=DEFAULT_SUBDIV):
        self.x_range = [-xmax, xmax]  # nm
        self.y_range = [-ymax, ymax]
        self.x_gridsize = x_gridsize  # nm
        self.y_gridsize = y_gridsize
        self.CD = CD
        self.raster_lut = CoverageLUT(raster_subdiv)

    def _rasterize(self, polys):
        """多边形 -> 覆盖率位图, 写入 self.data 与 self.perimeter

        像素值是该像素被图形覆盖的面积比例 (见 litho.raster), 不是
        中心点内外的 0/1: 边落在像素中间时给出灰度, 边的位置因而连续
        可分辨到亚像素, 而不是被量化到 gridsize
        """
        self.perimeter = sum(_perimeter(p) for p in polys)
        # 本类的约定是像素中心落在网格点上 (maskfft / maskfft_analytic 都按
        # 索引 i <-> 坐标 x_range[0] + i*dx 取原点), 而 rasterize 的像素 i
        # 覆盖 [O + i*dx, O + (i+1)*dx] -- 原点往回挪半格才对齐, 否则整幅
        # 掩模相对光学部分平移 dx/2
        self.data = rasterize(
            polys,
            (self.x_range[0] - 0.5 * self.x_gridsize,
             self.y_range[0] - 0.5 * self.y_gridsize),
            (self.x_gridsize, self.y_gridsize),
            (self.y_gridnum, self.x_gridnum),
            lut=self.raster_lut,
        )

    def poly2mask(self):
        """Get Pixel-based Mask Image from Polygon Data
        The Poylgon Data Form are sensitive
        Similar to poly2mask in Matlab
        """
        self.x_gridnum = int((self.x_range[1] - self.x_range[0]) / self.x_gridsize)
        self.y_gridnum = int((self.y_range[1] - self.y_range[0]) / self.y_gridsize)
        self._rasterize([np.asarray(ii, dtype=float) * self.CD
                         for ii in self.polygons])

    def openGDS(
        self, gdsdir, layername, boundary=0.16, pixels_per_um=None,
        with_fft=False, window=None, cell=None,
    ):
        """用 KLayout API 读取版图 (GDS / OASIS), 提取指定 layer 的多边形

        文件格式由 KLayout 自动识别, .gds 与 .oas 均可直接读取

        坐标换算: 数据库单位整数坐标 / 1000 * pixels_per_um;
        pixels_per_um 不给时按版图 dbu 自动换算为 nm
        (dbu 0.1nm -> 100, dbu 1nm -> 1000)

        window: 可选 (Dx, Dy), 以版图外接框中心为中心按固定宽度取计算窗口
                (用于与固定采样的 Source/Lens 网格匹配: D = fnum * wavelength / na);
                不给时按 boundary 比例外扩

        cell: 可选 cell 名, 只提取该 cell (含子层次); 不给时取 top cell
        """
        layout = kdb.Layout()
        layout.read(str(gdsdir))
        if cell is None:
            top = layout.top_cell()
        else:
            top = layout.cell(cell)
            if top is None:
                raise ValueError("版图中找不到 cell '%s'" % cell)
        if pixels_per_um is None:
            pixels_per_um = layout.dbu * 1e6  # 使坐标单位为 nm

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
        self._rasterize(self.polylist)

    # 多线程 pocketfft (scipy.fft), 免去 pyfftw 的规划开销
    def maskfft(self):
        self.fdata = np.fft.fftshift(
            sfft.fft2(np.fft.ifftshift(self.data), workers=-1)
        )

    def maskfft_analytic(self, fnum, gnum=None):
        """解析式掩模频谱 (业内做法): 边的闭式傅里叶变换直接求带内频谱

        不经过 "栅格化位图 + FFT", 而是由散度定理把多边形指示函数的
        频谱化为沿边界的线积分, 每条直边有闭式解:

            F(f) = i / (2 pi |f|^2) * sum_e (fx*dy_e - fy*dx_e)
                   * exp(-i 2 pi f . m_e) * sinc(f . d_e)

        其中 d_e 为边矢量, m_e 为边中点. 顶点坐标在版图数据库网格上
        取值有限且大量复用, 业内引擎据此对每个地址网格坐标预先建
        exp(-i 2 pi f x) 表, 边贡献化为查表乘加; 这里几百条边直接
        向量化计算即可达到同等效果.

        相对栅格化 + FFT 的优势 (litho.raster 的覆盖率栅格已经把边位置
        量化的问题解决了, 剩下的差别在频域):
          - 覆盖率栅格等价于先用盒式核 (像素方块) 低通再采样, 带内频谱
            被 sinc(f*dx) 加权; 这里直接给出未加权的真实频谱
          - 高频折叠回带内的混叠为零, 而位图 FFT 的混叠随 gridsize 变大
          - 代价 O(E * Nf), 只算带内 (2*fnum+1)^2 个频点, 与位图面积无关

        结果写入与 maskfft 相同布局的 self.fdata 密集网格 (带外为 0),
        下游 ImageHopkins / TCC 无需任何改动.
        """
        if gnum is None:
            gnum = fnum
        polys = getattr(self, "polylist", None)
        if polys is None:
            polys = [np.array(p, dtype=float) * self.CD for p in self.polygons]

        nx, ny = self.x_gridnum, self.y_gridnum
        dx, dy = self.x_gridsize, self.y_gridsize
        xc, yc = nx // 2, ny // 2
        # 与 maskfft 的 ifftshift 约定一致: 空间原点在像素 (yc, xc)
        x_or = self.x_range[0] + xc * dx
        y_or = self.y_range[0] + yc * dy

        fx = (np.arange(-fnum, fnum + 1)) / (nx * dx)  # cycles / nm
        fy = (np.arange(-gnum, gnum + 1)) / (ny * dy)
        FX, FY = np.meshgrid(fx, fy, indexing="xy")
        F2 = FX ** 2 + FY ** 2
        F2[gnum, fnum] = 1.0  # 避开 f=0, 单独填面积

        spec = np.zeros_like(FX, dtype=np.complex128)
        area = 0.0
        for pts in polys:
            p = np.asarray(pts, dtype=float)
            if np.allclose(p[0], p[-1]):
                p = p[:-1]
            # 统一为逆时针 (外法线 = (dy, -dx))
            sa = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                              - np.roll(p[:, 0], -1) * p[:, 1])
            if sa < 0:
                p = p[::-1]
                sa = -sa
            area += sa
            a = p
            b = np.roll(p, -1, axis=0)
            d = b - a
            mid = 0.5 * (a + b) - (x_or, y_or)
            for k in range(len(a)):  # 边数几百, 每边一次 65x65 向量运算
                cross = FX * d[k, 1] - FY * d[k, 0]
                s = FX * d[k, 0] + FY * d[k, 1]
                spec += (cross * np.sinc(s)
                         * np.exp(-2j * np.pi * (FX * mid[k, 0]
                                                 + FY * mid[k, 1])))
        spec *= 1j / (2 * np.pi * F2)
        spec[gnum, fnum] = area

        # 连续频谱 -> 与位图 FFT 相同的幅度约定 (除以像素面积)
        self.fdata = np.zeros((ny, nx), dtype=np.complex128)
        self.fdata[yc - gnum: yc + gnum + 1,
                   xc - fnum: xc + fnum + 1] = spec / (dx * dy)

    def maskfftold(self):
        self.fdata = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(self.data)))

    def smooth(self):
        xx = np.linspace(-1, 1, 21)
        X, Y = np.meshgrid(xx, xx)
        R = X ** 2 + Y ** 2
        G = np.exp(-10 * R)
        D = sg.fftconvolve(0.9 * self.data + 0.05, G, "same") / np.sum(G)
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
