"""实数编码遗传算法 (黑盒优化)

用于 CM1 胶模型标定 (litho.gauge.calibrate_cm1): 优化目标是 "把量测
CD 拟合好", 目标函数里含轮廓求交、亚像素插值、失败图形的惩罚, 对参数
既不连续可微也不凸 -- 梯度法没有可用的导数, 只能把模型当黑盒, 只通过
"给一组参数 -> 拿回一个误差" 来搜索. 这正是 GA 的适用场合.

算子选择 (连续参数标定的常规组合):

  选择   锦标赛 (tournament, size 3) -- 只比大小, 不需要适应度的绝对
         尺度, 对 "少数极差个体" 天然免疫 (轮盘赌会被离群值毁掉)
  交叉   BLX-alpha 混合交叉 -- 子代在父代区间外可外推 alpha 倍,
         使种群能突破初始包络, 适合连续变量
  变异   高斯变异, 步长按代数指数退火 -- 前期大步全局探索,
         后期小步局部精修
  精英   保留最好的若干个体不受破坏, 保证最优值单调不退化

参数尺度差异 (sigma ~ 10 nm, 系数 ~ 1e3) 通过把搜索空间归一化到
[0, 1]^n 处理: 所有算子都在归一化空间里工作, 只在求值时还原到物理量.
"""

import numpy as np

__all__ = ["GAResult", "minimize_ga"]


class GAResult:
    """GA 的结果与收敛历史"""

    def __init__(self, x, fun, history, mean_history, nfev, generations):
        self.x = x                        # 最优参数 (物理量)
        self.fun = fun                    # 最优目标值
        self.history = np.asarray(history)          # 每代最优
        self.mean_history = np.asarray(mean_history)  # 每代种群均值
        self.nfev = nfev                  # 目标函数求值次数
        self.generations = generations

    def __repr__(self):
        return "GAResult(fun=%.6g, nfev=%d, generations=%d)" % (
            self.fun,
            self.nfev,
            self.generations,
        )


def _evaluate(func, population, lo, span, batch):
    """把归一化种群还原成物理参数并求值"""
    physical = lo + population * span
    if batch:
        return np.asarray(func(physical), dtype=float)
    return np.array([func(ind) for ind in physical], dtype=float)


def minimize_ga(
    func,
    bounds,
    pop_size=48,
    generations=60,
    x0=None,
    elite=2,
    tournament=3,
    crossover_rate=0.9,
    blx_alpha=0.3,
    mutation_rate=0.3,
    mutation_scale=0.25,
    mutation_decay=0.01,
    seed=0,
    batch=False,
    callback=None,
):
    """最小化 func(x), x 在 bounds 给定的箱型约束内

    func: 可调用. batch=False 时接收一个参数向量返回标量;
          batch=True 时接收 (pop_size, n) 数组返回长度 pop_size 的数组
          (批量求值能把多个个体的卷积合并成一次 FFT, 快得多)
    bounds: (lower, upper), 两个长度 n 的序列
    x0: 可选的初始猜测, 放进第 0 代 (其余个体均匀随机)
    mutation_scale / mutation_decay: 第 g 代的变异步长为
          mutation_scale * exp(-mutation_decay * g) (归一化空间, 满量程 1)
    callback: 可选 callback(generation, best_x, best_f), 用于打印进度

    返回 GAResult
    """
    lo = np.asarray(bounds[0], dtype=float)
    hi = np.asarray(bounds[1], dtype=float)
    if lo.shape != hi.shape:
        raise ValueError("bounds 的上下界长度不一致")
    if np.any(hi <= lo):
        raise ValueError("bounds 存在上界不大于下界的维度")
    n = lo.size
    span = hi - lo
    rng = np.random.default_rng(seed)
    elite = int(np.clip(elite, 1, pop_size))

    # 第 0 代: 拉丁超立方分层采样, 每维覆盖均匀, 避免纯随机的空洞
    pop = (rng.permuted(
        np.tile(np.arange(pop_size)[:, None], (1, n)), axis=0
    ) + rng.random((pop_size, n))) / pop_size
    if x0 is not None:
        pop[0] = np.clip((np.asarray(x0, dtype=float) - lo) / span, 0.0, 1.0)

    fitness = _evaluate(func, pop, lo, span, batch)
    nfev = pop_size
    best_idx = int(np.argmin(fitness))
    best_x, best_f = pop[best_idx].copy(), float(fitness[best_idx])
    history, mean_history = [best_f], [float(np.mean(fitness))]

    for gen in range(generations):
        order = np.argsort(fitness)
        new_pop = pop[order[:elite]].copy()          # 精英直接进入下一代
        sigma_m = mutation_scale * np.exp(-mutation_decay * gen)

        while len(new_pop) < pop_size:
            # 锦标赛选择两个父代
            parents = []
            for _ in range(2):
                cand = rng.integers(0, pop_size, tournament)
                parents.append(pop[cand[np.argmin(fitness[cand])]])
            p1, p2 = parents

            if rng.random() < crossover_rate:
                # BLX-alpha: 在 [min - alpha*d, max + alpha*d] 内均匀取子代
                lo_p = np.minimum(p1, p2)
                hi_p = np.maximum(p1, p2)
                d = hi_p - lo_p
                child = rng.uniform(lo_p - blx_alpha * d, hi_p + blx_alpha * d)
            else:
                child = p1.copy()

            mask = rng.random(n) < mutation_rate
            if np.any(mask):
                child[mask] += rng.normal(0.0, sigma_m, int(mask.sum()))

            new_pop = np.vstack([new_pop, np.clip(child, 0.0, 1.0)])

        pop = new_pop[:pop_size]
        fitness = _evaluate(func, pop, lo, span, batch)
        nfev += pop_size

        idx = int(np.argmin(fitness))
        if fitness[idx] < best_f:
            best_x, best_f = pop[idx].copy(), float(fitness[idx])
        else:
            # 精英被交叉/变异漏掉时手工放回, 保证单调不退化
            worst = int(np.argmax(fitness))
            pop[worst], fitness[worst] = best_x, best_f
        history.append(best_f)
        mean_history.append(float(np.mean(fitness)))
        if callback is not None:
            callback(gen + 1, lo + best_x * span, best_f)

    return GAResult(lo + best_x * span, best_f, history, mean_history,
                    nfev, generations)


if __name__ == "__main__":
    # Rastrigin: 强多峰, 用来确认算子没写错
    def rastrigin(x):
        x = np.asarray(x)
        return 10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

    res = minimize_ga(
        rastrigin,
        (np.full(6, -5.12), np.full(6, 5.12)),
        pop_size=80,
        generations=200,
        seed=1,
    )
    print(res)
    print("x =", np.round(res.x, 3), " (全局最优在原点, f = 0)")
