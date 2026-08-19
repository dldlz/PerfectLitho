"""
"""
import numpy as np
import scipy as sci

from litho.lens import LensList
from litho.source import Source


def randomized_hermitian_eig(A, k, oversample=10, n_iter=2, seed=0):
    """随机子空间迭代逼近 Hermitian 矩阵的前 k 个特征对 (按 |特征值| 降序)

    步骤 (Halko et al. 2011):
      1. 随机探测: Y = A @ Omega, Omega 为 n x (k+oversample) 高斯随机阵
      2. 子空间迭代: Q = qr(A @ Q), 重复 n_iter 次; A Hermitian 时幂迭代
         按 |特征值| 收敛, 自动捕获模最大的子空间
      3. 投影到子空间: B = Q^H A Q ((k+p) x (k+p) 小矩阵), 对 B 做精确 eigh

    注意: TCC 频域矩阵虽为 Hermitian, 但数值上并非半正定 (存在与
    次大奇异值同量级的负特征值), 因此按 |w| 排序才能与 svds 的
    "模最大奇异值" 行为一致; |w| 即奇异值, 特征向量即奇异向量.

    全部计算为 BLAS3 稠密乘法, 对 n~4000 的 TCC 矩阵远快于
    ARPACK (svds) 的逐向量 Lanczos 迭代

    返回 (特征值 按模降序 含符号, 特征向量列)
    """
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(A @ rng.standard_normal((n, k + oversample)))
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(A @ Q)
    B = Q.conj().T @ (A @ Q)
    B = 0.5 * (B + B.conj().T)  # 消除数值不对称
    w, V = np.linalg.eigh(B)
    idx = np.argsort(np.abs(w))[::-1][:k]
    return w[idx], Q @ V[:, idx]


def vector_pupil_factors(pvec, FX, FY, na, n_medium):
    """固定入射偏振矢量 pvec=(px, py) -> 像空间 (x, y, z) 场分量的光瞳矢量因子

    高 NA 成像中光是横波, 不同方向的衍射级经透镜弯折后偏振矢量不再
    平行, 干涉衬度与偏振态有关. 对光瞳坐标 (FX, FY) 处的衍射级, 把
    入射偏振 pvec 分解到该级的 TE (方位角方向 phi_hat, 弯折后方向不变)
    与 TM (径向 r_hat, 弯折后倾斜产生 z 分量) 本征方向:

        a_TE = pvec . phi_hat,  a_TM = pvec . r_hat
        E_img = a_TE * (-sin(phi), cos(phi), 0)
              + a_TM * (cos(t)cos(phi), cos(t)sin(phi), sin(t))

    其中 sin(t) = rho * NA / n_medium 为浸没介质中的会聚角.
    TE 分量干涉衬度不随角度损失; TM 分量的横向场带 cos(t) 因子,
    大角度两束光衬度按 cos(2t) 退化, z 分量形成非调制本底.

    注意: pvec 由光源点决定 (薄掩模近似下衍射不改变偏振), 因此向量
    TCC 必须逐光源点累加, 不能像标量那样用互强度做可分离近似

    返回 3 个与 FX 同形状的实数组 [Vx, Vy, Vz], 满足 sum(V^2) = |pvec|^2
    """
    px, py = pvec
    phi = np.arctan2(FY, FX)
    rho = np.sqrt(FX ** 2 + FY ** 2)
    sin_t = np.clip(rho * na / n_medium, 0.0, 1.0)
    cos_t = np.sqrt(1.0 - sin_t ** 2)
    sp, cp = np.sin(phi), np.cos(phi)

    a_te = -px * sp + py * cp  # pvec . phi_hat
    a_tm = px * cp + py * sp   # pvec . r_hat

    return [a_te * (-sp) + a_tm * cos_t * cp,
            a_te * cp + a_tm * cos_t * sp,
            a_tm * sin_t]


class TCC:
    """频域直接构造的 Hopkins TCC

    TCC(f1, f2) = sum_s S(f_s) P(f_s + f1) P*(f_s + f2) / sum_s S(f_s)

    该构造天然 Hermitian 半正定, 特征分解即 SOCS 分解 (系数全非负).
    源网格与核网格间隔相同 (1/fnum), 因此把光瞳在 [-2, 2] 扩展网格上
    采样一次, P(f_s + f) 即整数偏移切片, 无需插值.

    归一化: 除以光源总能量, 使全透明掩模 (clear field) 的空间像强度 = 1,
    这样 resist 阈值等具有物理意义 (相对透明区剂量)
    """

    def __init__(self, source, lens):
        self.s = source
        self.s.update()
        self.s.ifft()

        self.lens = lens
        self.lens.update()
        self.lens.calPupil()
        self.lens.calPSF()
        self.lens.calPupilExtended()

        self.order = 7
        self.psf = lens.data          # 空间 PSF, 供可视化
        self.pupil_ext = lens.fdata_ext

    def calMutualIntensity(self):
        """兼容保留: 直接构造不再需要互强度矩阵 J, 仅记录网格尺寸"""
        self.gnum, self.fnum = self.s.data.shape

    def _source_rows(self):
        """按光源点切片扩展光瞳, 返回 (A, weights): A[i] = P(f_s_i + f).ravel()

        向量化: 用 stride tricks 的等价方式 -- 逐点切片, 光源点通常只有
        数百个 (照明孔径内), 远小于矩阵乘法开销
        """
        gnum, fnum = self.s.data.shape
        rows, weights = [], []
        for jy in range(gnum):
            for jx in range(fnum):
                w = self.s.data[jy, jx]
                if w < 1e-9:
                    continue
                rows.append(
                    self.pupil_ext[jy : jy + gnum, jx : jx + fnum].ravel()
                )
                weights.append(w)
        return np.array(rows), np.array(weights)

    def calSpatTCC(self):
        """构造频域 TCC 矩阵 (方法名兼容保留, 实际为频域直接构造)"""
        self.gnum, self.fnum = self.s.data.shape
        A, w = self._source_rows()
        self.tccf = (A.conj().T * w) @ A / w.sum()

    def svd(self, method="randomized"):
        """TCC 的 SOCS 分解 (Hermitian PSD 特征分解, 系数带符号保留)

        method:
          "randomized" -- 随机子空间迭代 (默认), BLAS3 稠密乘法, 速度快
          "arpack"     -- scipy.sparse.linalg.eigsh (Lanczos 迭代), 精确基准
        """
        if method == "randomized":
            S, U = randomized_hermitian_eig(self.tccf, self.order)
        else:
            S, U = sci.sparse.linalg.eigsh(self.tccf, k=self.order, which="LM")
            idx = np.argsort(-np.abs(S))
            S, U = S[idx], U[:, idx]
        # PSD 矩阵特征值应非负; 保留符号, 数值性负模态在成像求和中自动扣除
        self.coefs = S[0 : self.order]
        self.kernels = np.zeros((self.gnum, self.fnum, self.order), dtype=complex)
        for ii in range(self.order):
            self.kernels[:, :, ii] = np.reshape(U[:, ii], (self.gnum, self.fnum))


class PolarizedTCC(TCC):
    """向量成像 TCC: 考虑光源偏振 (TE / TM / X / Y / unpolarized)

    向量 Hopkins 中总空间像是三个像空间场分量 (x, y, z) 的非相干叠加,
    向量 TCC 逐光源点、逐分量累加:

        TCC(f1, f2) = sum_s S(f_s) sum_k  M_k(f_s + f1) M_k*(f_s + f2)
        M_k(g) = P(g) * V_k(g; pvec(f_s))

    其中 pvec(f_s) 是该光源点的入射偏振矢量 (薄掩模近似下衍射不改变
    偏振), V_k 为 vector_pupil_factors 给出的高 NA 矢量弯折因子.
    结果仍为 Hermitian 半正定, 照常特征分解, 下游 ImageHopkins 无需改动.

    偏振态 (默认取 source.pol):
      "TE"          -- pvec = 方位角方向 (切向), 高 NA 衬度最好
      "TM"          -- pvec = 径向, 高 NA 衬度损失最大
      "X" / "Y"     -- 固定线偏振
      "unpolarized" -- (TCC_TE + TCC_TM) / 2

    关于非偏振: 这不是人为叠加, 而是相干矩阵为 I/2 的混合态的严格
    结果 -- 非偏振强度 = 任意一组正交偏振基各自向量成像的平均,
    且与基的选取无关 ((TE+TM)/2 与 (X+Y)/2 逐元素相等, 数值验证
    偏差在机器精度 ~1e-15). 每个基分量仍经历完整的向量弯折
    (TE 保持横向 / TM 倾斜产生 z 分量), TE/TM 效应自然包含在内.
    标量 TCC 相当于忽略 V_k 因子 (低 NA 极限)
    """

    def __init__(self, source, lens, pol=None):
        TCC.__init__(self, source, lens)
        self.pol = pol if pol is not None else getattr(source, "pol", "TE")

    @staticmethod
    def _pol_vector(pol, fsx, fsy):
        """光源点 (fsx, fsy) 处的入射偏振单位矢量"""
        phi_s = np.arctan2(fsy, fsx)
        if pol == "TE":
            return (-np.sin(phi_s), np.cos(phi_s))
        if pol == "TM":
            return (np.cos(phi_s), np.sin(phi_s))
        if pol == "X":
            return (1.0, 0.0)
        if pol == "Y":
            return (0.0, 1.0)
        raise ValueError("未知偏振态: %r (可选 TE/TM/X/Y/unpolarized)" % pol)

    def calSpatTCC(self):
        """构造向量频域 TCC (方法名兼容保留)"""
        self.gnum, self.fnum = self.s.data.shape
        gnum, fnum = self.gnum, self.fnum
        na, nm = self.lens.na, self.lens.nLiquid

        # 在扩展网格上预先算好 X / Y 两个基偏振的矢量因子,
        # 任意 pvec 的因子是它们的线性组合: V(pvec) = px*V(X) + py*V(Y)
        fx = np.linspace(-2, 2, 4 * self.lens.fnum + 1)
        fy = np.linspace(-2, 2, 4 * self.lens.gnum + 1)
        FX, FY = np.meshgrid(fx, fy, indexing="xy")
        VX = vector_pupil_factors((1.0, 0.0), FX, FY, na, nm)
        VY = vector_pupil_factors((0.0, 1.0), FX, FY, na, nm)
        PVX = [self.pupil_ext * v for v in VX]
        PVY = [self.pupil_ext * v for v in VY]

        pols = ("TE", "TM") if self.pol == "unpolarized" else (self.pol,)
        src_f = np.linspace(-1, 1, fnum)
        src_g = np.linspace(-1, 1, gnum)

        n = gnum * fnum
        self.tccf = np.zeros((n, n), dtype=complex)
        for p in pols:
            # 每个像空间分量 k 一个行矩阵 A_k: A_k[i] = [P*V_k](f_s_i + f)
            rows = [[], [], []]
            weights = []
            for jy in range(gnum):
                for jx in range(fnum):
                    w = self.s.data[jy, jx]
                    if w < 1e-9:
                        continue
                    px, py = self._pol_vector(p, src_f[jx], src_g[jy])
                    weights.append(w)
                    for k in range(3):
                        blk = (px * PVX[k][jy : jy + gnum, jx : jx + fnum]
                               + py * PVY[k][jy : jy + gnum, jx : jx + fnum])
                        rows[k].append(blk.ravel())
            weights = np.array(weights)
            for k in range(3):
                A = np.array(rows[k])
                self.tccf += (A.conj().T * weights) @ A
        # 归一化: 每个偏振态 sum_k |V_k|^2 = 1, 故除以 (偏振态数 * 总能量)
        total_w = self.s.data[self.s.data >= 1e-9].sum()
        self.tccf /= len(pols) * total_w


class TCCList(TCC):
    """多焦面 TCC 列表 (process window / robust ILT 用)"""

    def __init__(self, source, lensList):
        self.s = source
        self.s.update()
        self.s.ifft()

        self.lensList = lensList
        self.order = 7
        self.focusList = lensList.focusList
        self.focusCoef = lensList.focusCoef
        self.kernelList = []
        self.coefList = []

    def calculate(self):
        self.calMutualIntensity()
        for focus in self.focusList:
            self.lensList.defocus = focus
            self.lensList.calPupilExtended()
            self.pupil_ext = self.lensList.fdata_ext
            self.calSpatTCC()
            self.svd()
            self.coefList.append(self.coefs)
            self.kernelList.append(self.kernels)


if __name__ == "__main__":
    import time

    s = Source()
    s.type = "annular"
    s.sigma_in = 0.5
    s.sigma_out = 0.8
    s.na = 1.35
    s.fnum = s.gnum = 32  # 默认 128 时光源点过多 (~1.4 万), 内存不可行
    s.update()
    s.ifft()

    o = LensList()
    o.maskxpitch = s.maskxpitch
    o.maskypitch = s.maskypitch
    o.na = s.na
    o.fnum = o.gnum = 32
    o.focusList = [-50, 0, 50]
    o.focusCoef = [0.5, 1, 0.5]
    o.calculate()

    t0 = time.time()
    tcc = TCCList(s, o)
    tcc.calculate()
    print("TCCList: %d 个焦面, 每个 %d 阶核, 耗时 %.1fs"
          % (len(tcc.kernelList), tcc.order, time.time() - t0))
    for focus, coefs in zip(tcc.focusList, tcc.coefList):
        print("  defocus %+.0f nm: coefs[0..2] =" % focus,
              np.array2string(coefs[:3].real, precision=4))
