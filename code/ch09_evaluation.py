"""第 9 章 · 评测：Bradley-Terry、Elo、按任务 bootstrap。

讲义：gr00t2/notes/lessons/09-evaluation.md；运行：uv run python ch09_evaluation.py
对局是按 Tab. 13 的分差模拟出来的（π0.5 → GR00T 1.7 +141 → GR00T 2 +95），不是白皮书的原始数据。
"""

import numpy as np

NAMES = ["π0.5", "GR00T 1.7", "GR00T 2"]
TRUE_ELO = np.array([0.0, 141.0, 236.0])


def win_prob(diff: float) -> float:
    """Elo 分差换成预期胜率。"""
    return float(1 / (1 + 10 ** (-diff / 400)))


def fit_bt(wins: np.ndarray, anchor: float = 1.0, iters: int = 300) -> np.ndarray:
    """MM 迭代拟合强度 p；wins[i, j] 是 i 胜 j 的加权场次，每人和强度 1 的锚点打一场虚拟平局。"""
    p = np.ones(len(wins))
    n = wins + wins.T
    for _ in range(iters):
        denom = (n / (p[:, None] + p[None, :])).sum(axis=1) + anchor / (p + 1)
        p = (wins.sum(axis=1) + anchor / 2) / denom
    return p


def to_elo(p: np.ndarray) -> np.ndarray:
    """强度换 Elo：几何平均对应 1500。"""
    return 1500 + 400 * (np.log10(p) - np.log10(p).mean())


def simulate_tasks(tasks: int, reps: int, spread: float, rng: np.random.Generator) -> np.ndarray:
    """每个任务一张胜负表：同一任务的几次试验共享这个任务对各模型的偏爱（spread，Elo 单位）。"""
    out = np.zeros((tasks, 3, 3))
    for t in range(tasks):
        elo = TRUE_ELO + rng.normal(0, spread, size=3)
        for i in range(3):
            for j in range(i + 1, 3):
                w = rng.binomial(reps, win_prob(elo[i] - elo[j]))
                out[t, i, j], out[t, j, i] = w / reps, 1 - w / reps  # 每个任务每对总权重归一为 1
    return out


def bootstrap_diff(tables: np.ndarray, i: int, j: int, rounds: int, rng: np.random.Generator) -> np.ndarray:
    """重采样"任务"（不是单次试验），每次重新拟合，返回 i 和 j 的 Elo 差。"""
    out = []
    for _ in range(rounds):
        pick = rng.integers(0, len(tables), size=len(tables))
        e = to_elo(fit_bt(tables[pick].sum(axis=0), iters=100))
        out.append(e[i] - e[j])
    return np.array(out)


def main() -> None:
    print("\n第二步 分差换胜率")
    for d in (100, 95, 236):
        print(f"+{d} → {win_prob(d):.1%}")
    print("\n第二步 用 MM 迭代从胜负表反推 Elo（38 个任务，每个 5 次）")
    rng = np.random.default_rng(1)
    tables = simulate_tasks(38, 5, 80, rng)
    elo = to_elo(fit_bt(tables.sum(axis=0)))
    for n, e, t in zip(NAMES, elo, TRUE_ELO - TRUE_ELO.mean() + 1500):
        print(f"{n:<9} 估计 {e:.0f}  真值 {t:.0f}")
    print("\n第二步 按任务做 bootstrap（300 次）：GR00T 2 − GR00T 1.7")
    d = bootstrap_diff(tables, 2, 1, 300, rng)
    print("95% 区间", np.percentile(d, [2.5, 97.5]).round(0), " P(A>B)", round(float((d > 0).mean()), 2))
    print("\n第二步 锚点有什么用：一方 10 比 0 全胜时的分差")
    sweep = np.array([[0, 10.0], [0, 0]])
    for w in (1.0, 0.1, 0.01):
        print(f"虚拟平局权重 {w:<5} → 分差 {np.ptp(to_elo(fit_bt(sweep, w, 20000))):.0f}")


if __name__ == "__main__":
    main()
