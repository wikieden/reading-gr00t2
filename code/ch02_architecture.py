"""第 2 章 · 架构：一张图变成多少 token，flow matching 怎么去噪，joint / cached 怎么排。

讲义：gr00t2/notes/lessons/02-architecture.md；运行：uv run python ch02_architecture.py
网格 14×20、7×10 是按压缩倍数推算的，和白皮书的 280 token、Turbo 小 4 倍吻合。
"""

import numpy as np


def tokens_per_frame(h: int, w: int, vae: int, patch: int = 2) -> tuple[int, int, int]:
    """一路相机一个 latent 帧：网格高、网格宽、token 数。"""
    gh, gw = h // (vae * patch), w // (vae * patch)
    return gh, gw, gh * gw


def latent_frames(t: int) -> int:
    """因果 VAE：第 1 帧单独编码，之后每 4 帧压成 1 个 latent 帧。"""
    return 1 + (t - 1) // 4


def add_noise(x0: np.ndarray, eps: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """flow matching：带噪样本 (1−σ)x0 + σε，以及目标速度 ε − x0。"""
    return (1 - sigma) * x0 + sigma * eps, eps - x0


def clean_estimate(x: np.ndarray, v: np.ndarray, sigma: float) -> np.ndarray:
    """模型眼中的干净数据：x − σv。"""
    return x - sigma * v


def euler_sample(x: np.ndarray, velocity, steps: int) -> np.ndarray:
    """从 σ=1 等步长走到 σ=0：每步 x ← x − Δ·v(x, σ)。"""
    grid = np.linspace(1.0, 0.0, steps + 1)
    for s, s_next in zip(grid[:-1], grid[1:]):
        x = x - (s - s_next) * velocity(x, s)
    return x


def pass_schedule(video_steps: int, action_steps: int) -> list[str]:
    """2v4a 这类记法展开成去噪事件：joint 更新视频和动作，cached 只更新动作。"""
    every = action_steps // video_steps
    return ["joint" if k % every == 0 else "cached" for k in range(action_steps)]


def main() -> None:
    print("\n第一步 一张 224×320 的图变成多少 token")
    print("GR00T 2（VAE 8×）", tokens_per_frame(224, 320, vae=8))
    print("Turbo  （VAE 16×）", tokens_per_frame(224, 320, vae=16))
    print("历史 5 帧 →", latent_frames(5), "个 latent 帧；93 帧 →", latent_frames(93), "个")
    print("\n第三步 带噪样本和目标速度：x0=2, ε=−1, σ=0.5")
    x0, eps = np.array([2.0]), np.array([-1.0])
    x, v = add_noise(x0, eps, 0.5)
    print("带噪样本", x, " 目标速度", v, " 估回干净值", clean_estimate(x, v, 0.5))
    print("\n第三步 速度准的时候，走几步都能到 x0（直线路径）")
    for n in (1, 2, 4):
        print(n, "步 →", euler_sample(eps.copy(), lambda x, s: eps - x0, n))
    print("\n第三步 2v4a 的去噪事件")
    print(pass_schedule(2, 4))


if __name__ == "__main__":
    main()
