"""光刻胶模型: 空间像 (AI) -> 显影后图形

工业界的 OPC 模型链是 "光学模型 + 胶模型" 两段. 光学部分由 TCC/SOCS
严格给出 (litho.tcc), 胶部分则用 "紧凑模型" (compact model) 拟合实测
数据 -- 它不解反应扩散方程, 而是把胶的空间效应参数化成若干个可标定
的算子, 换取全芯片可跑的速度.

本模块提供两级模型:

sigmoid (SigmoidResist)
    RI = 1 / (1 + exp(-a (I - t))), 与 litho.image.ImageHopkins.calRI 相同.
    只有阈值与陡峭度两个参数, 且是逐点 (pointwise) 的: 一个点的显影
    结果只看该点的光强. 这意味着它无法描述任何胶内的空间输运 ->
    密集/孤立图形的 CD 偏差 (proximity)、线端收缩、转角圆化的胶贡献
    全部缺失, 只能靠光学本身解释.

CM1 (CM1Model, Compact Model 1)
    Granik, Medvedev, Cobb, "Toward standard process models for OPC",
    SPIE 6520 (2007); Calibre 中的标准胶模型之一. 把 "潜像" 写成若干
    个由光学像变换而来的项的线性组合, 再取常数阈值切轮廓:

        R(x,y) = sum_n c_n M_n(x,y),      轮廓: R(x,y) = t

        M_n(x,y) = [ I^{k_n}(x,y)  conv  G_{sigma_n, p_n}(x,y) ] ^ {b_n}

    其中 G_{sigma,p} 是 Gauss-Laguerre (LG) 径向基函数, k/p/b 由建模者
    指定 (模型 "形式"), sigma/c/t 由标定确定 (模型 "系数"). 各项的物理
    意义: I conv G 是酸的扩散潜像, I^2 conv G 是酸-碱二级反应/非线性,
    Laplacian 项给曲率 (转角与线端), 梯度项给像斜率 (剂量敏感度),
    大 sigma 项给长程 loading/flare.

为什么用 Gauss-Laguerre 而不是一堆任意高斯:

  1. 同一 sigma 下 {G_p} 关于 p 正交, 各阶补充的是彼此独立的信息,
     标定时系数不会强相关 (多个宽度相近的高斯会让拟合病态);
  2. 它们是二维傅里叶变换的本征函数 (自傅里叶), 即

         F{ G_{sigma,p} }(f) = L_p(4 pi^2 sigma^2 f^2)
                               exp(-2 pi^2 sigma^2 f^2)

     解析频谱一行就能算, 卷积无需生成空域核, 标定时反复改 sigma
     的代价极低 -- 这正是 GA 这类要跑上万次前向的黑盒标定所需要的.

求值走频域: SpectrumCache 预存 fft(I^k) (光学像在标定中固定不变),
之后每换一组胶参数只需 "解析核频谱相乘 + 一次逆变换", 并支持把一批
gauge 的像叠成一个数组批量变换 (litho.gauge).
"""

import copy
import dataclasses
import json

import numpy as np
import scipy.fft as sfft
from scipy.special import eval_laguerre

__all__ = [
    "CM1Model",
    "CM1Term",
    "ResistModel",
    "SigmoidResist",
    "SpectrumCache",
    "lg_kernel",
    "lg_spectrum",
]

# 项的种类: 频域上作用在 "扩散后的像" 上的额外算子
TERM_KINDS = ("lg", "lap", "slope")


def lg_spectrum(f2, sigma, p):
    """Gauss-Laguerre 基函数的解析频谱 (自傅里叶性质)

    f2: 频率平方 fx^2 + fy^2, 单位 (cycles/nm)^2
    sigma: 高斯标准差 (nm); p: Laguerre 阶

    返回 L_p(4 pi^2 sigma^2 f2) * exp(-2 pi^2 sigma^2 f2), 实数,
    直流增益恒为 1 (卷积不改变常量本底)
    """
    a = 2.0 * np.pi ** 2 * sigma ** 2 * np.asarray(f2)
    return eval_laguerre(p, 2.0 * a) * np.exp(-a)


def lg_kernel(r2, sigma, p):
    """Gauss-Laguerre 基函数的空域形式 (仅用于可视化/校验)

    r2: 半径平方 (nm^2). 与 lg_spectrum 成傅里叶对, 积分为 1;
    (-1)^p 的符号使自傅里叶关系不带额外相位
    """
    r2 = np.asarray(r2, dtype=float)
    return (
        (-1.0) ** p
        / (2.0 * np.pi * sigma ** 2)
        * eval_laguerre(p, r2 / sigma ** 2)
        * np.exp(-0.5 * r2 / sigma ** 2)
    )


def _signed_power(u, b):
    """保号幂 sign(u)|u|^b

    p >= 1 的 LG 卷积结果可以为负, 直接取分数次幂会产生复数;
    b == 1 时 (默认) 原样返回, 不做任何多余运算
    """
    if b == 1.0:
        return u
    return np.sign(u) * np.abs(u) ** b


@dataclasses.dataclass
class CM1Term:
    """CM1 的一个项  M = [ I^k conv G_{sigma,p} ]^b, 权重 c

    kind:
      "lg"    -- 扩散潜像本身 (酸/碱扩散)
      "lap"   -- 对扩散像取 Laplacian, 频域乘 -4 pi^2 f^2 (曲率: 转角/线端)
      "slope" -- 扩散像梯度的模 |grad| (像斜率: 剂量/对比度敏感度)
    lap / slope 分别乘上 sigma^2 与 sigma 做无量纲化, 使各项系数同量级

    k, p, b, kind 属于 "模型形式", 由建模者指定; sigma 与 c 是标定量
    (fit_sigma / fit_c 控制是否交给优化器)
    """

    kind: str = "lg"
    k: int = 1
    p: int = 0
    sigma: float = 20.0
    b: float = 1.0
    c: float = 0.0
    # 与第 sigma_link 项共用同一个 sigma (-1 表示自己是一个独立的核).
    # LG 基只在同一 sigma 下才关于 p 正交, 所以同一个核的各阶必须共享
    # sigma; 否则拟合会退化 -- 用两个宽度不同的核去凑一个中间宽度,
    # 参数被推到边界而 sigma 失去 "扩散长度" 的物理含义
    sigma_link: int = -1
    fit_sigma: bool = True
    fit_c: bool = True
    # sigma 下界取标定网格量级 (比像素还窄的核等于恒等算子, 没有意义),
    # 上界受 gauge 窗口的 padding 限制 (见 litho.gauge 的 PATCH_SPAN)
    sigma_bounds: tuple = (5.0, 120.0)
    c_bounds: tuple = (-10.0, 10.0)

    def __post_init__(self):
        if self.kind not in TERM_KINDS:
            raise ValueError(
                "未知的项类型 %r, 可选 %s" % (self.kind, "/".join(TERM_KINDS))
            )
        if self.k < 1:
            raise ValueError("像的幂次 k 必须 >= 1, 得到 %r" % (self.k,))
        if self.sigma_link >= 0:
            self.fit_sigma = False    # sigma 由主项决定, 不是独立自由度

    @property
    def label(self):
        """紧凑的可读标签, 例如 I^2*G(p=1,s=25nm)"""
        base = "I" if self.k == 1 else "I^%d" % self.k
        core = "%s*G(p=%d,s=%.0f)" % (base, self.p, self.sigma)
        if self.kind == "lap":
            core = "lap[%s]" % core
        elif self.kind == "slope":
            core = "|grad %s|" % core
        if self.b != 1.0:
            core = "%s^%.2g" % (core, self.b)
        return core


class SpectrumCache:
    """缓存 fft(AI^k), 让 CM1 的反复求值只剩 "乘核 + 逆变换"

    images: 最后 ndim 个轴是空间轴, 前面的轴是 batch (一批 gauge 的
            像叠在一起, 一次变换全部算完, 省掉 python 循环开销)
    gridsize: 像素尺寸 (nm)
    ndim: 空间维数, 1 (一维切线) 或 2 (二维图像); 默认取 images.ndim

    注意: 频域卷积隐含空间周期延拓, 图像边缘 3*sigma 内的结果不可用.
    量测点应留出足够的 padding (litho.gauge 按此选取窗口大小)
    """

    def __init__(self, images, gridsize, ndim=None):
        self.images = np.ascontiguousarray(images, dtype=float)
        self.gridsize = float(gridsize)
        self.ndim = int(ndim if ndim is not None else self.images.ndim)
        if self.ndim not in (1, 2):
            raise ValueError("空间维数只支持 1 或 2, 得到 %r" % (self.ndim,))
        if self.images.ndim < self.ndim:
            raise ValueError("images 维数不足以容纳 %d 个空间轴" % self.ndim)

        self.axes = tuple(range(self.images.ndim - self.ndim, self.images.ndim))
        shape = self.images.shape
        f = [np.fft.fftfreq(shape[a], d=self.gridsize) for a in self.axes]
        if self.ndim == 1:
            self.fx = f[0]
            self.fy = None
            self.f2 = self.fx ** 2
        else:
            self.fy = f[0][:, None]
            self.fx = f[1][None, :]
            self.f2 = self.fy ** 2 + self.fx ** 2
        self._spec = {}

    def spectrum(self, k):
        """fft(images**k), 按需计算并缓存"""
        if k not in self._spec:
            data = self.images if k == 1 else self.images ** k
            self._spec[k] = sfft.fftn(data, axes=self.axes, workers=-1)
        return self._spec[k]

    def _inverse(self, spec):
        return sfft.ifftn(spec, axes=self.axes, workers=-1).real

    def blur(self, field, sigma, p=0):
        """任意场与 LG 核的卷积, 复用已建好的频率网格

        胶模型里的多级反应扩散 (litho.blackbox) 每一级都作用在上一级的
        非线性输出上, 无法预先缓存, 但仍可共享同一套频率网格
        """
        spec = sfft.fftn(field, axes=self.axes, workers=-1)
        return self._inverse(spec * lg_spectrum(self.f2, sigma, p))

    def term(self, term):
        """求一个 CM1 项 M_n 在全部像素上的值"""
        h = lg_spectrum(self.f2, term.sigma, term.p)
        spec = self.spectrum(term.k)
        if term.kind == "lg":
            return _signed_power(self._inverse(spec * h), term.b)
        # 导数项乘上 sigma 的相应幂次做无量纲化: 否则 Laplacian 项的量级
        # 是 1/sigma^2 (~1e-3 nm^-2), 它的系数要到 1e3 才起作用, 与其他
        # 项的系数差 3 个数量级, 优化器的搜索空间会严重病态
        if term.kind == "lap":
            lap = self._inverse(spec * h * (-4.0 * np.pi ** 2 * self.f2))
            return _signed_power(term.sigma ** 2 * lap, term.b)
        # slope: 梯度的模, 频域求导 (乘 2 pi i f) 后取模
        base = spec * h
        gx = self._inverse(base * (2j * np.pi * self.fx))
        if self.ndim == 1:
            return _signed_power(term.sigma * np.abs(gx), term.b)
        gy = self._inverse(base * (2j * np.pi * self.fy))
        return _signed_power(term.sigma * np.hypot(gx, gy), term.b)


class ResistModel:
    """胶模型的公共接口

    子类只需实现 evaluate(cache) -- 由 SpectrumCache 给出空间像及其
    频率网格, 返回同形状的潜像 R; 轮廓取 R > threshold. 这样 CM1、
    黑盒真值模型、以及 gauge 批量求值 (litho.gauge) 共用一条通路,
    换模型不需要改调用方
    """

    threshold = 0.5

    def evaluate(self, cache):
        raise NotImplementedError

    def signal(self, ai, gridsize):
        """潜像 R(x) / R(x, y); ai 可以是一维切线或二维图像"""
        ai = np.asarray(ai, dtype=float)
        return self.evaluate(SpectrumCache(ai, gridsize, ndim=ai.ndim))

    def contour(self, ai, gridsize):
        """显影后图形 (R > threshold)"""
        return self.signal(ai, gridsize) > self.threshold


class SigmoidResist(ResistModel):
    """逐点 sigmoid 胶模型 (基线, 与 image.ImageHopkins.calRI 一致)

    严格来说这就是 "常数阈值" 模型: sigmoid 是单调的, RI > 0.5 与
    AI > threshold 给出同一条轮廓, 陡峭度 a 只影响 RI 图看起来多软,
    不影响印出的图形. 所以 evaluate 直接把空间像当潜像返回, 阈值仍是
    threshold -- 这样它和 CM1 走同一条求值/量测通路, 可直接比较
    """

    def __init__(self, threshold=0.5, sharpness=80.0):
        self.threshold = float(threshold)
        self.sharpness = float(sharpness)

    def evaluate(self, cache):
        return cache.images

    def response(self, ai):
        """RI = 1 / (1 + exp(-a (AI - t)))"""
        return 1.0 / (
            1.0 + np.exp(-self.sharpness * (np.asarray(ai) - self.threshold))
        )

    def signal(self, ai, gridsize=None):
        """连续胶像 RI, 与 ImageHopkins.calRI 相同 (供可视化/ILT)"""
        return self.response(ai)

    def contour(self, ai, gridsize=None):
        return np.asarray(ai) > self.threshold

    def __repr__(self):
        return "SigmoidResist(threshold=%.4f, sharpness=%.1f)" % (
            self.threshold,
            self.sharpness,
        )


class CM1Model(ResistModel):
    """CM1 紧凑胶模型: R = sum_n c_n M_n, 轮廓取 R = threshold

    标定自由度 = 各项的 sigma 与 c, 加一个全局 threshold.
    注意 (c, t) 整体缩放不改变轮廓, 因此第一项的 c 固定为 1
    (fix_first_c=True) 以去掉这个退化方向, 否则 GA 会在一条无意义的
    尺度射线上乱走
    """

    def __init__(self, terms, threshold=0.3, fix_first_c=True,
                 threshold_bounds=(0.02, 3.0)):
        self.terms = list(terms)
        if not self.terms:
            raise ValueError("CM1 至少需要一个项")
        self.threshold = float(threshold)
        self.fix_first_c = bool(fix_first_c)
        self.threshold_bounds = tuple(threshold_bounds)
        if self.fix_first_c:
            self.terms[0].c = 1.0
            self.terms[0].fit_c = False
        for i, term in enumerate(self.terms):
            if term.sigma_link >= i:
                raise ValueError(
                    "第 %d 项的 sigma_link=%d 必须指向它前面的项"
                    % (i + 1, term.sigma_link)
                )
        self._sync_sigma()

    def _sync_sigma(self):
        """把主项的 sigma 复制给链接到它的项"""
        for term in self.terms:
            if term.sigma_link >= 0:
                term.sigma = self.terms[term.sigma_link].sigma

    # ---------------- 预置模型形式 ----------------
    @classmethod
    def default(cls, threshold=0.3):
        """教学/标定用的 7 项默认形式

        1-3  同一扩散长度下的 LG 前三阶: 主项 + 两个正交修正 (共享 sigma)
        4    I^2 的扩散像: 酸-碱二级反应带来的非线性 (对比度相关)
        5    曲率 (Laplacian): 转角圆化与线端收缩
        6    像斜率 (梯度模): 剂量敏感度随对比度变化 (与 5 共享 sigma)
        7    大 sigma 长程项: 曝光后烘烤的长程输运 / flare / loading

        独立标定量共 11 个: 4 个 sigma + 6 个系数 (第一项固定为 1) + 阈值
        """
        terms = [
            CM1Term("lg", k=1, p=0, sigma=18.0, c=1.0),
            CM1Term("lg", k=1, p=1, sigma=18.0, c=0.0, sigma_link=0),
            CM1Term("lg", k=1, p=2, sigma=18.0, c=0.0, sigma_link=0),
            CM1Term("lg", k=2, p=0, sigma=25.0, c=0.0),
            CM1Term("lap", k=1, p=0, sigma=22.0, c=0.0),
            CM1Term("slope", k=1, p=0, sigma=22.0, c=0.0, sigma_link=4),
            CM1Term("lg", k=1, p=0, sigma=70.0, c=0.0,
                    sigma_bounds=(45.0, 200.0)),
        ]
        return cls(terms, threshold=threshold)

    @classmethod
    def diffusion_only(cls, sigma=18.0, threshold=0.3):
        """最小形式: 单个高斯扩散 + 常数阈值 (经典 "diffused threshold")"""
        return cls([CM1Term("lg", k=1, p=0, sigma=sigma, c=1.0)],
                   threshold=threshold)

    # ---------------- 参数向量化 (给黑盒优化器用) ----------------
    def _slots(self):
        """可标定参数的位置表, 顺序即向量顺序"""
        slots = []
        for i, term in enumerate(self.terms):
            if term.fit_sigma:
                slots.append(("sigma", i, term.sigma_bounds))
        for i, term in enumerate(self.terms):
            if term.fit_c:
                slots.append(("c", i, term.c_bounds))
        slots.append(("threshold", -1, self.threshold_bounds))
        return slots

    @property
    def param_names(self):
        out = []
        for kind, i, _ in self._slots():
            out.append("threshold" if kind == "threshold"
                       else "%s%d[%s]" % (kind, i + 1, self.terms[i].kind))
        return out

    @property
    def bounds(self):
        """(lower, upper) 两个数组, 供 GA 采样与截断"""
        lo, hi = [], []
        for _, _, (a, b) in self._slots():
            lo.append(a)
            hi.append(b)
        return np.array(lo, dtype=float), np.array(hi, dtype=float)

    def to_vector(self):
        v = []
        for kind, i, _ in self._slots():
            v.append(self.threshold if kind == "threshold"
                     else getattr(self.terms[i], kind))
        return np.array(v, dtype=float)

    def from_vector(self, vector):
        """原位写入参数向量, 返回自身 (便于链式调用)"""
        vector = np.asarray(vector, dtype=float)
        slots = self._slots()
        if vector.size != len(slots):
            raise ValueError(
                "参数向量长度应为 %d, 得到 %d" % (len(slots), vector.size)
            )
        for value, (kind, i, _) in zip(vector, slots):
            if kind == "threshold":
                self.threshold = float(value)
            else:
                setattr(self.terms[i], kind, float(value))
        self._sync_sigma()
        return self

    def copy_with(self, vector):
        return copy.deepcopy(self).from_vector(vector)

    # ---------------- 求值 ----------------
    def evaluate(self, cache):
        """潜像 R = sum_n c_n M_n"""
        out = None
        for term in self.terms:
            if term.c == 0.0:
                continue
            m = term.c * cache.term(term)
            out = m if out is None else out + m
        if out is None:
            return np.zeros_like(cache.images)
        return out

    def term_maps(self, ai, gridsize):
        """逐项的 M_n, 供教学可视化"""
        ai = np.asarray(ai, dtype=float)
        cache = SpectrumCache(ai, gridsize, ndim=ai.ndim)
        return [cache.term(t) for t in self.terms]

    # ---------------- 序列化 ----------------
    def to_dict(self):
        return {
            "threshold": self.threshold,
            "fix_first_c": self.fix_first_c,
            "threshold_bounds": list(self.threshold_bounds),
            "terms": [dataclasses.asdict(t) for t in self.terms],
        }

    @classmethod
    def from_dict(cls, d):
        terms = []
        for td in d["terms"]:
            td = dict(td)
            td["sigma_bounds"] = tuple(td["sigma_bounds"])
            td["c_bounds"] = tuple(td["c_bounds"])
            terms.append(CM1Term(**td))
        return cls(
            terms,
            threshold=d["threshold"],
            fix_first_c=d.get("fix_first_c", True),
            threshold_bounds=tuple(d.get("threshold_bounds", (0.02, 3.0))),
        )

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls.from_dict(json.load(fh))

    def table(self):
        """标定结果的文本表格"""
        lines = ["  %-26s %8s %10s" % ("term", "sigma", "coef")]
        for t in self.terms:
            lines.append("  %-26s %8.2f %10.4g" % (t.label, t.sigma, t.c))
        lines.append("  %-26s %8s %10.4f" % ("threshold", "", self.threshold))
        return "\n".join(lines)

    def __repr__(self):
        return "CM1Model(%d terms, threshold=%.4f)" % (
            len(self.terms),
            self.threshold,
        )
