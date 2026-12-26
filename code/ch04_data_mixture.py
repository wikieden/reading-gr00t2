"""第 4 章 · 数据配方：时长占比和采样占比不是一回事，误差条有多宽。

讲义：gr00t2/notes/lessons/04-data-mixture.md；运行：uv run python ch04_data_mixture.py
时长和采样比例取自白皮书 Tab. 11；成功率取自 Fig. 10。只算讲过的 Sharpa 和 YAM，Wuji、G1 留给练习。
"""

import numpy as np

HOURS = {"YAM": 15146, "ABC-130k": 3591, "Sharpa": 2890, "Wuji": 1256, "G1": 275, "DROID": 350}
SHARE = {"YAM": 0.512, "ABC-130k": 0.104, "Sharpa": 0.206, "Wuji": 0.140, "G1": 0.013, "DROID": 0.025}


def hour_share(name: str) -> float:
    """这个来源占遥操作总时长的比例。"""
    return HOURS[name] / sum(HOURS.values())


def upsample(name: str) -> float:
    """采样比例 ÷ 时长比例：大于 1 是上采样，小于 1 是下采样。"""
    return SHARE[name] / hour_share(name)


def sem(p: float, n: int) -> float:
    """成功率的标准误 √(p(1−p)/n)。"""
    return float(np.sqrt(p * (1 - p) / n))


def simulate_sem(p: float, n: int, runs: int, rng: np.random.Generator) -> float:
    """把同样的评测重复很多次，看成功率自己会晃多少。"""
    return float((rng.binomial(n, p, size=runs) / n).std())


def clustered_sem(p: float, spread: float, tasks: int, reps: int, runs: int, rng: np.random.Generator) -> float:
    """同一任务的几次试验共享难度（每个任务的成功率在 p 附近晃 spread），再看总成功率晃多少。"""
    task_p = np.clip(rng.normal(p, spread, size=(runs, tasks)), 0, 1)
    return float((rng.binomial(reps, task_p) / reps).mean(axis=1).std())


def main() -> None:
    print("\n第一步 时长占比 vs 采样占比（遥操作合计", sum(HOURS.values()), "小时）")
    for name in ("Sharpa", "YAM"):
        print(name, f" 时长 {hour_share(name):.1%}  采样 {SHARE[name]:.1%}  倍数 {upsample(name):.2f}")
    print("\n第三步 误差条：72 个任务 × 3 次 = 216 个 episode，成功率 41%")
    rng = np.random.default_rng(0)
    print("公式", round(sem(0.41, 216), 4), " 模拟 20000 次", round(simulate_sem(0.41, 216, 20000, rng), 4))
    print("\n第三步 为什么说'近似'：任务有难有易时，换一批任务会晃得更多")
    print("任务难度晃 0.3 时", round(clustered_sem(0.41, 0.3, 72, 3, 20000, rng), 4))


if __name__ == "__main__":
    main()
