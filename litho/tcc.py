"""
"""
import numpy as np
import scipy as sci
import scipy.fft as sfft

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


class TCC:
    """ """

    def __init__(self, source, lens):
        self.s = source
        self.s.update()
        self.s.ifft()

        self.lens = lens
        self.lens.update()
        self.lens.calPupil()
        self.lens.calPSF()

        self.order = 7
        self.psf = lens.data

    def calMutualIntensity(self):
        self.gnum, self.fnum = self.s.data.shape
        J = np.zeros((self.gnum, self.fnum, self.gnum, self.fnum), dtype=complex)
        for ii in range(self.gnum):
            for jj in range(self.fnum):
                J[:, :, ii, jj] = self.s.spatMutualData.real[
                    (self.gnum - ii - 1) : (2 * self.gnum - ii - 1),
                    (self.fnum - jj - 1) : (2 * self.fnum - jj - 1),
                ]
        self.jsource = np.reshape(J, (self.gnum * self.fnum, self.gnum * self.fnum))

    def calSpatTCC(self):
        H = np.reshape(self.psf, (self.psf.size, 1))
        self.tcc2d = (
            self.jsource * np.dot(H, H.transpose()) / self.s.detaf / self.s.detag
        )

    def svd(self, method="randomized"):
        """TCC 的 SOCS 分解

        method:
          "randomized" -- 随机子空间迭代 (默认). TCC 矩阵 Hermitian 半正定,
                          特征分解与 SVD 等价, BLAS3 稠密乘法, 速度快
          "arpack"     -- scipy.sparse.linalg.svds (Lanczos 迭代), 精确基准
        """
        tcc4d = self.tcc2d.reshape((self.gnum, self.fnum, self.gnum, self.fnum))
        # 多线程 pocketfft (scipy.fft), 免去 pyfftw 对 4D 大数组的规划开销
        tcc4df = np.fft.fftshift(
            sfft.fftn(np.fft.ifftshift(tcc4d), workers=-1)
        )

        tcc2df = tcc4df.reshape((self.gnum * self.fnum, self.gnum * self.fnum))

        if method == "randomized":
            S, U = randomized_hermitian_eig(tcc2df, self.order)
            S = np.abs(S)  # 与 svds 一致: 奇异值 = |特征值|
        else:
            # U,S,V = np.linalg.svd(tcc2df)
            U, S, V = sci.sparse.linalg.svds(tcc2df, self.order)
        self.coefs = S[0 : self.order]
        self.kernels = np.zeros((self.gnum, self.fnum, self.order), dtype=complex)
        for ii in range(self.order):
            self.kernels[:, :, ii] = np.reshape(U[:, ii], (self.gnum, self.fnum))


class TCCList(TCC):
    def __init__(self, source, lensList):
        self.s = source
        self.PSFList = lensList.sDataList
        self.order = 7
        self.focusList = lensList.focusList
        self.focusCoef = lensList.focusCoef
        self.kernelList = []
        self.coefList = []

    def calculate(self):
        self.calMutualIntensity()
        for ii in self.PSFList:
            self.psf = ii
            self.calSpatTCC()
            self.svd()
            self.coefList.append(self.coefs)
            self.kernelList.append(self.kernels)


if __name__ == "__main__":
    s = Source()
    s.type = "annular"
    s.sigma_in = 0.5
    s.sigma_out = 0.8
    s.na = 1.35
    s.update()
    s.ifft()

    o = LensList()
    o.maskxpitch = s.maskxpitch
    o.maskypitch = s.maskypitch
    o.na = s.na
    o.focusList = [-50, 0, 50]
    o.focusCoef = [0.5, 1, 0.5]
    o.calculate()

    tcc = TCCList(s, o)
    tcc.calculate()
