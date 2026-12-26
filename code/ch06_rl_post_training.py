"""第 6 章 · RL 后训练：CPS 加噪、带记忆的组相对优势、PPO 截断。

讲义：gr00t2/notes/lessons/06-rl-post-training.md；运行：uv run python ch06_rl_post_training.py
一维数字和回报是编的；公式对应白皮书附录 F 式 (10)、(11)、(15)。
"""

import numpy as np


def cps_step(
    a: float, v: float, sigma: float, sigma_next: float, eta: float, s_min: float = 0.0, s_max: float = np.inf
):
    """一次去噪转移的均值和标准差（系数保持加噪）。"""
    a_data = a - sigma * v
    eps = a + (1 - sigma) * v
    mean = (1 - sigma_next) * a_data + sigma_next * np.cos(eta * np.pi / 2) * eps
    std = float(np.clip(sigma_next * np.sin(eta * np.pi / 2), s_min, s_max))
    return a_data, eps, float(mean), std


def log_prob(x: float, mean: float, std: float) -> float:
    """显式高斯，所以每一步的对数概率能直接算。"""
    return float(-0.5 * ((x - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi))


def memory_advantage(returns: np.ndarray, m: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """基线 = 历史均值 m 当 h 个伪回报 + 组内其他几次的回报；优势 = 回报 − 基线。"""
    others = returns.sum() - returns
    base = (h * m + others) / (h + len(returns) - 1)
    return base, returns - base


def ppo_objective(ratio: np.ndarray, adv: np.ndarray, clip: float = 0.2) -> np.ndarray:
    """PPO 式截断：似然比走太远就不再给好处。"""
    return np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv)


def main() -> None:
    print("\n第一步 CPS：a=0.5, v=−3, σ 从 0.5 到 0.25")
    for eta in (0.0, 0.5):
        a_data, eps, mean, std = cps_step(0.5, -3.0, 0.5, 0.25, eta)
        print(f"η={eta}", " 干净估计", a_data, " 噪声估计", eps, " 均值", round(mean, 3), " 标准差", round(std, 3))
    print("\n第一步 总方差不变：把 ε 也当随机数，抽 20 万次")
    rng = np.random.default_rng(0)
    eps, xi = rng.normal(size=(2, 200_000))
    for eta in (0.0, 0.3, 0.5):
        noise = 0.25 * (np.cos(eta * np.pi / 2) * eps + np.sin(eta * np.pi / 2) * xi)
        print(f"η={eta}", " 噪声部分的标准差", round(noise.std(), 3))
    print("\n第二步 带记忆的基线：m=0.5, h=2，回报 [1,1,1,0]")
    b, adv = memory_advantage(np.array([1.0, 1, 1, 0]), 0.5, 2)
    print("基线", b, " 优势", adv.round(2))
    print("\n第二步 全部成功时：普通留一基线没有信号，带记忆的有")
    ones = np.ones(4)
    print("普通(h=0)", memory_advantage(ones, 0.5, 0)[1], " 带记忆(h=2)", memory_advantage(ones, 0.5, 2)[1])
    print("\n第二步 PPO 截断：优势 +0.4，似然比 1.0 / 1.2 / 1.5")
    print(ppo_objective(np.array([1.0, 1.2, 1.5]), np.array([0.4, 0.4, 0.4])).round(2))


if __name__ == "__main__":
    main()
