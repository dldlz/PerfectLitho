"""黑盒真值胶模型与标定数据生成工具

标定练习必须有 "真值" 才能判断标定得好不好. 现实中真值是晶圆:
把 test key 曝出来, 用 CD-SEM 量一遍, 拿到几百个 CD 数字 -- 工程师
看不到胶内部发生了什么, 只有这些数字. 本模块扮演这台 "晶圆 + 量测机":

  BlackBoxResist   一个比 CM1 更复杂的多级反应扩散模型, 作为真值
  Perturbation     量测/工艺扰动 (剂量漂移、量测噪声、系统性偏差)
  generate_dataset 把两者串起来, 输出一张只含 (图形, CD) 的数据表
  calibrate_from_wafer  再往下接 GA 标定, 一步拿到标好的 CM1 模型

对外只暴露 CD 数字, 内部参数不给标定程序看 -- 这才是 "黑盒".

真值模型的化学链路 (化学放大胶 CAR 的简化但结构完整的描述):

  1. 曝光        E = dose * AI
  2. 光酸生成    H = 1 - exp(-C * E)                Dill 型饱和
  3. 曝后烘扩散  A = H  conv  G(sigma_acid)         酸的热扩散
  4. 碱猝灭      Q = max(A - q0, 0)                 死区: 低剂量区被中和
  5. 脱保护+二次扩散
                 D = [1 - exp(-K * Q)]  conv  G(sigma_dep)
  6. 长程项      D += flare * (H conv G(sigma_flare))   flare / loading
  7. 显影        轮廓 = { D > threshold }
  8. 边缘偏移    显影/清洗收缩, 每条边内缩 edge_bias

为什么 CM1 拟合它是一个 "真" 问题, 而不是自己拟合自己:

  第 4 步的死区截断之后又跟了第 5 步的卷积 -- 这是 "非线性 -> 线性"
  的复合, 无法折叠进阈值, 也不能写成 sum_n c_n [I^k conv G] 的有限组合.
  CM1 只能在 gauge 覆盖的工艺窗口内逼近它, 残差不会降到 0, 正如真实
  标定总会剩下一个 RMS 底线. 若把死区 q0 与二次扩散 sigma_dep 关掉,
  真值会退化成 CM1 能精确表示的形式 (可用来验证标定程序本身).
"""

import argparse
import copy
import dataclasses
import os

import numpy as np

from litho.resist import CM1Model, ResistModel

__all__ = ["BlackBoxResist", "Perturbation", "add_cli_arguments",
           "calibrate_from_wafer", "generate_dataset", "write_csv"]


@dataclasses.dataclass
class BlackBoxResist(ResistModel):
    """真值胶模型 (标定程序看不到这些参数)

    threshold     显影阈值 (相对 clear field 剂量), 工程上等价于 "剂量"
    dose          曝光剂量倍率
    dill_c        Dill C: 光酸生成的饱和强度
    sigma_acid    曝后烘的酸扩散长度 (nm)
    quencher      碱猝灭浓度 q0, 形成低剂量死区
    amplify       脱保护催化增益 K
    sigma_dep     脱保护产物的二次扩散长度 (nm)
    flare         长程本底权重
    sigma_flare   长程本底扩散长度 (nm)
    edge_bias     显影/清洗使每条边内缩的量 (nm), 直接作用在 CD 上
    """

    # 默认阈值已做过 dose-to-size 标定: 密集线 (CD 80 / pitch 240) 印在
    # 靶值附近, 与真实工艺 "先定剂量再标模型" 的顺序一致
    threshold: float = 0.50
    dose: float = 1.0
    dill_c: float = 1.6
    sigma_acid: float = 14.0
    quencher: float = 0.06
    amplify: float = 2.5
    sigma_dep: float = 8.0
    flare: float = 0.02
    sigma_flare: float = 160.0
    edge_bias: float = 1.5

    def evaluate(self, cache):
        acid = 1.0 - np.exp(-self.dill_c * self.dose * cache.images)
        diffused = cache.blur(acid, self.sigma_acid)
        quenched = np.clip(diffused - self.quencher, 0.0, None)
        deprotected = cache.blur(1.0 - np.exp(-self.amplify * quenched),
                                 self.sigma_dep)
        if self.flare > 0.0:
            deprotected = deprotected + self.flare * cache.blur(
                acid, self.sigma_flare
            )
        return deprotected

    def describe(self):
        rows = [(f.name, getattr(self, f.name))
                for f in dataclasses.fields(self)]
        return "\n".join("  %-12s %8.4g" % r for r in rows)


@dataclasses.dataclass
class Perturbation:
    """量测与工艺扰动 -- 让数据从 "仿真值" 变成 "实测值"

    cd_noise     CD-SEM 随机量测噪声 (nm, 1 sigma)
    dose_sigma   逐图形的剂量随机涨落 (相对量, 1 sigma): 场内剂量不均匀
    cd_bias      全局系统性偏差 (nm): 量测机的标定偏置 / 刻蚀偏差
    outlier_rate 离群点比例 (量测失效), 幅度为 outlier_nm
    outlier_nm   离群点幅度 (nm)
    seed         随机种子
    """

    cd_noise: float = 0.0
    dose_sigma: float = 0.0
    cd_bias: float = 0.0
    outlier_rate: float = 0.0
    outlier_nm: float = 8.0
    seed: int = 0

    @property
    def active(self):
        return (self.cd_noise > 0 or self.dose_sigma > 0
                or self.cd_bias != 0 or self.outlier_rate > 0)

    def describe(self):
        return ("cd_noise=%.2f nm, dose_sigma=%.1f%%, cd_bias=%+.2f nm, "
                "outlier=%.0f%%@%.1f nm, seed=%d"
                % (self.cd_noise, 100 * self.dose_sigma, self.cd_bias,
                   100 * self.outlier_rate, self.outlier_nm, self.seed))


def generate_dataset(gauge_set, blackbox=None, perturb=None, verbose=True):
    """用黑盒模型 "曝光 + 量测" 一遍 gauge, 返回 (measured, truth)

    measured  加了扰动的 CD (nm), 即交给标定程序的数据
    truth     无扰动的黑盒 CD (nm), 只用于事后评估标定质量

    剂量涨落必须在成像链路里生效 (逐图形改 dose 重算轮廓), 而不是
    事后给 CD 加个数 -- 因为不同图形对剂量的敏感度 (dCD/ddose) 完全
    不同, 这正是标定里最难拟合的一类误差
    """
    blackbox = BlackBoxResist() if blackbox is None else blackbox
    perturb = Perturbation() if perturb is None else perturb
    rng = np.random.default_rng(perturb.seed)
    n = len(gauge_set)

    truth = gauge_set.predict(blackbox)

    if perturb.dose_sigma > 0:
        # 逐图形的剂量涨落: 分组重算, 每组一个剂量
        measured = np.empty(n)
        doses = 1.0 + rng.normal(0.0, perturb.dose_sigma, n)
        for i, dose in enumerate(doses):
            shaken = copy.copy(blackbox)
            shaken.dose = blackbox.dose * dose
            measured[i] = gauge_set.predict(shaken)[i]
    else:
        measured = truth.copy()

    tone_sign = np.array([-1.0 if g.site.tone == "line" else 1.0
                          for g in gauge_set.gauges])
    measured = measured + tone_sign * 2.0 * blackbox.edge_bias
    truth = truth + tone_sign * 2.0 * blackbox.edge_bias

    measured = measured + perturb.cd_bias
    if perturb.cd_noise > 0:
        measured = measured + rng.normal(0.0, perturb.cd_noise, n)
    if perturb.outlier_rate > 0:
        hit = rng.random(n) < perturb.outlier_rate
        measured = measured + hit * rng.choice([-1.0, 1.0], n) * perturb.outlier_nm

    if verbose:
        ok = np.isfinite(measured)
        print("  黑盒量测: %d/%d 个 gauge 有效, CD %.1f ~ %.1f nm, "
              "扰动 %.2f nm RMS"
              % (ok.sum(), n, np.nanmin(measured), np.nanmax(measured),
                 float(np.sqrt(np.nanmean((measured - truth) ** 2)))))
    return measured, truth


def calibrate_from_wafer(tcc, fnum, gridsize=2.5, cache=None, blackbox=None,
                         perturb=None, model=None, pop_size=48,
                         generations=70, ga_seed=0, verbose=True):
    """一次完整标定: 造 test key -> 黑盒曝光量测 -> 遗传算法拟合 CM1

    把 litho.samples.resist_cm1 的三步 (gauge / 造数据 / 标定) 打包成一个
    调用, 供其它流程直接取一个 "厂里标好的" 胶模型用.

    cache 给出 json 路径时, 文件存在就直接读回 -- 标定要跑一两分钟, 教学
    流程没必要每次重来 (工程上也是: 模型标定一次, 之后被无数次调用)

    返回标定后的 CM1Model
    """
    from litho.gauge import GaugeSet, calibrate_cm1

    if cache is not None and os.path.exists(cache):
        if verbose:
            print("  读回已标定的 CM1 模型: %s" % cache)
        return CM1Model.load(cache)

    gauge_set = GaugeSet(tcc, fnum, gridsize=gridsize, verbose=verbose)
    measured, _ = generate_dataset(gauge_set, blackbox, perturb,
                                   verbose=verbose)
    best, _ = calibrate_cm1(gauge_set, measured, model=model,
                            pop_size=pop_size, generations=generations,
                            seed=ga_seed, verbose=verbose)
    if cache is not None:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        best.save(cache)
        if verbose:
            print("  标定结果已缓存:", cache)
    return best


def write_csv(path, gauge_set, measured, truth=None):
    """输出标定数据表 (只含图形信息与量测 CD, 不含黑盒参数)"""
    with open(path, "w") as fh:
        fh.write("name,category,tone,design_cd_nm,pitch_nm,"
                 "measured_cd_nm,weight")
        fh.write(",truth_cd_nm\n" if truth is not None else "\n")
        for i, g in enumerate(gauge_set.gauges):
            fh.write("%s,%s,%s,%.2f,%.1f,%.3f,%.2f"
                     % (g.name, g.site.category, g.site.tone,
                        g.site.design_cd, g.site.pitch, measured[i],
                        g.site.weight))
            fh.write(",%.3f\n" % truth[i] if truth is not None else "\n")
    return path


def add_cli_arguments(parser):
    """把黑盒与扰动的参数挂到命令行上 (数据生成工具的界面)"""
    grp = parser.add_argument_group("黑盒真值胶模型 (改这些等于换一套工艺)")
    for field in dataclasses.fields(BlackBoxResist):
        grp.add_argument("--" + field.name.replace("_", "-"), type=float,
                         default=field.default, dest="bb_" + field.name,
                         help="默认 %g" % field.default)
    grp = parser.add_argument_group("量测/工艺扰动 (改这些等于换一批数据)")
    for field in dataclasses.fields(Perturbation):
        kind = int if field.name == "seed" else float
        grp.add_argument("--" + field.name.replace("_", "-"), type=kind,
                         default=field.default, dest="pt_" + field.name,
                         help="默认 %g" % field.default)
    return parser


def from_cli(args):
    """命令行参数 -> (BlackBoxResist, Perturbation)"""
    bb = BlackBoxResist(**{
        f.name: getattr(args, "bb_" + f.name)
        for f in dataclasses.fields(BlackBoxResist)
    })
    pt = Perturbation(**{
        f.name: getattr(args, "pt_" + f.name)
        for f in dataclasses.fields(Perturbation)
    })
    return bb, pt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="黑盒胶模型的剂量响应 (dose-to-size) 演示"
    )
    add_cli_arguments(parser)
    args = parser.parse_args()
    bb, pt = from_cli(args)
    print("黑盒真值模型:")
    print(bb.describe())
    print("扰动:", pt.describe())

    # 单周期正弦空间像上的剂量响应: 阈值即剂量, 直接决定印出的线宽
    from litho.gauge import measure_cd

    pitch, dx = 200.0, 1.0
    x = np.arange(-600.0, 600.0, dx)
    ai = 0.05 + 0.55 * (1 + np.cos(2 * np.pi * x / pitch)) / 2
    print("\n剂量响应 (pitch %.0f nm 正弦空间像):" % pitch)
    for th in (0.20, 0.25, 0.30, 0.35, 0.40):
        bb.threshold = th
        r = bb.signal(ai, dx)
        cd = measure_cd(x, r, th, 0.0, "line")
        print("  threshold %.2f -> R %.3f..%.3f, 线宽 %.1f nm"
              % (th, r.min(), r.max(), cd))
