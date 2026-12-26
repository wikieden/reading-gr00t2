"""第 1 章 · 什么是 WAM：同一批样本，VLA 和 WAM 各能学到什么。

讲义：gr00t2/notes/lessons/01-what-is-a-wam.md；运行：uv run python ch01_what_is_a_wam.py
玩具设定（编的）：一维桌面，杯子位置是一个数；人手动作 +1 推 1 格，机器人动作 +2 推 1 格。
"""

import numpy as np

CUP_NOW = 3.0
FUTURE = np.array([4.0, 5.0])  # 接下来两帧里杯子的位置


def loss_terms(n_future: int, n_action: int, model: str) -> int:
    """一条样本能算几项 loss：VLA 只算动作，WAM 算未来画面 + 动作。"""
    return n_action if model == "VLA" else n_future + n_action


def inverse_dynamics(now: float, future: np.ndarray, gain: float) -> np.ndarray:
    """逆动力学：相邻两帧的位移 × 这副身体的换算系数 gain = 动作。"""
    path = np.concatenate([[now], future])
    return gain * np.diff(path)


def fit_gain(displacement: np.ndarray, action: np.ndarray) -> float:
    """最小二乘拟合"位移 → 动作"的系数：每个本体的小头只要学这一个数。"""
    return float(displacement @ action / (displacement @ displacement))


def token_bill(cams: int, latent_frames: int, tok_per_frame: int, action_steps: int) -> tuple[int, float]:
    """视频 token 数，以及视频占全部 token 的比例。"""
    video = cams * latent_frames * tok_per_frame
    return video, video / (video + action_steps)


def main() -> None:
    print("\n第一步 每条样本能算几项 loss")
    for name, n_o, n_a in [("机器人遥操作", 2, 2), ("人类视频", 2, 0)]:
        print(name, " VLA", loss_terms(n_o, n_a, "VLA"), "项   WAM", loss_terms(n_o, n_a, "WAM"), "项")
    print("\n第二步 未来画面相同，动作按身体换算")
    print("人手  ", inverse_dynamics(CUP_NOW, FUTURE, gain=1.0))
    print("机器人", inverse_dynamics(CUP_NOW, FUTURE, gain=2.0))
    print("\n第二步 机器人的小头要多少数据：8 条带噪样本就能把系数 2 学出来")
    rng = np.random.default_rng(0)
    disp = rng.uniform(-2, 2, size=8)
    act = 2.0 * disp + rng.normal(0, 0.1, size=8)
    print("拟合出的系数", round(fit_gain(disp, act), 2))
    print("\n第三步 代价：3 路相机 × (历史 2 + 未来 2) 个 latent 帧 × 280 token，动作 48 步")
    video, share = token_bill(3, 2 + 2, 280, 48)
    print("视频 token", video, "；视频占比", f"{share:.1%}")


if __name__ == "__main__":
    main()
