"""第 11 章 · 开放问题：可靠性越高，越难测出来。

讲义：gr00t2/notes/lessons/11-open-problems.md；运行：uv run python ch11_open_problems.py
样本量用双侧两比例 z 检验（α = 0.05，功效 80%），和白皮书 §5 的设定相同。
"""

from statistics import NormalDist

import numpy as np


def trials_needed(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """每个策略要跑多少次，才有 power 的把握分出 p1 和 p2。"""
    z_a, z_b = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    pbar = (p1 + p2) / 2
    root = z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(np.ceil((root / (p1 - p2)) ** 2))


def detect_rate(p1: float, p2: float, n: int, runs: int, rng: np.random.Generator) -> float:
    """真的去跑 runs 场 A/B，每边 n 次，看有多少场能判出显著差别。"""
    a, b = rng.binomial(n, p1, runs) / n, rng.binomial(n, p2, runs) / n
    pbar = (a + b) / 2
    se = np.sqrt(2 * pbar * (1 - pbar) / n)
    z = np.divide(np.abs(a - b), se, out=np.zeros(runs), where=se > 0)
    return float((z > NormalDist().inv_cdf(0.975)).mean())


def rule_of_three(n: int) -> float:
    """连续 n 次全成功时，失败率 95% 置信上限约为 3/n（精确值 1 − 0.05^(1/n)）。"""
    return float(1 - 0.05 ** (1 / n))


def main() -> None:
    print("\n第二步 分辨两个成功率，每个策略要跑多少次")
    for p1, p2 in [(0.80, 0.90), (0.95, 0.99), (0.99, 0.999)]:
        print(f"{p1:.1%} vs {p2:.1%} → {trials_needed(p1, p2)} 次；功效 90% 时 {trials_needed(p1, p2, power=0.9)} 次")
    print("\n第二步 用模拟验证：95% vs 99%")
    rng = np.random.default_rng(0)
    for n in (20, 285):
        print(f"每边 {n} 次 → {detect_rate(0.95, 0.99, n, 20000, rng):.0%} 的 A/B 能判出差别")
    print("\n第二步 20 次全成功能说明什么")
    print("失败率仍可能高达", f"{rule_of_three(20):.1%}")


if __name__ == "__main__":
    main()
