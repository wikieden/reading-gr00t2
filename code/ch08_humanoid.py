"""第 8 章 · 人形全身：Turbo 的动作块怎么排给 SONIC，SONIC 的输入输出维度怎么拼。

讲义：gr00t2/notes/lessons/08-humanoid.md；运行：uv run python ch08_humanoid.py
频率、维度取自白皮书 Fig. 9、附录 H.1 和 SONIC 官方配置（讲义第四步逐项列过）。
"""

import numpy as np

CHUNK_S, REPLAN_S, S0_HZ, PD_HZ = 1.6, 1.0, 50, 1000
JOINTS, HIST = 29, 10


def tokens_in_chunk(chunk_s: float, hz: int) -> int:
    """一个动作块里有几个 token = 时长 × S0 频率。"""
    return round(chunk_s * hz)


def token_source(t: float, latency: float) -> tuple[int, int]:
    """t 秒时 S0 在执行第几个动作块的第几个 token（块 k 在 k·1.0 s 请求，latency 秒后可用）。"""
    block = max(0, int(np.floor((t - latency) / REPLAN_S + 1e-9)))
    return block, int(np.floor((t - block * REPLAN_S) * S0_HZ + 1e-9))


def fsq(z: np.ndarray, levels: int = 32) -> np.ndarray:
    """FSQ：先压到 (−1, 1)，再把每一维四舍五入到 levels 档里的一档。"""
    half = (levels - 1) / 2
    return (np.round(np.tanh(z) * half - 0.5) + 0.5) / half


def proprio(frames: dict[str, np.ndarray]) -> np.ndarray:
    """按项拼接：一项的 10 帧先摊平，再接下一项（不是逐帧交错）。"""
    return np.concatenate([v.reshape(-1) for v in frames.values()])


def main() -> None:
    print("\n第一步 三层频率")
    print("一个动作块", tokens_in_chunk(CHUNK_S, S0_HZ), "个 token；相邻块重叠", round(CHUNK_S - REPLAN_S, 1), "s")
    print("S0 每个 token 对应 PD", PD_HZ // S0_HZ, "步")
    print("\n第一步 时间轴：推理延迟 124 ms，S0 此刻在用哪个块的第几个 token")
    for t in (0.5, 1.0, 1.1, 1.14, 2.0):
        print(f"t={t:<4} s → 块 {token_source(t, 0.124)[0]} 的第 {token_source(t, 0.124)[1]} 个")
    print("\n第四步 参考动作的维度")
    print(
        "机器人参考",
        10 * JOINTS + 10 * JOINTS + 10 * 6,
        " VR",
        10 * 12 + 10 * 12 + 9 + 12 + 6,
        " 人体",
        10 * 24 * 3 + 60 + 60,
    )
    print("\n第四步 FSQ：每一维只剩 32 档")
    z = fsq(np.random.default_rng(0).normal(size=(2, 32)))
    grid = np.unique(fsq(np.linspace(-6, 6, 20001)))
    print("token 形状", z.shape, " 档数", len(grid), " 相邻两档差", round(float(np.diff(grid)[0]), 4))
    print("\n第四步 Actor 输入 = token 64 + 本体历史 930")
    dims = {"gravity_dir": 3, "base_ang_vel": 3, "joint_pos": JOINTS, "joint_vel": JOINTS, "actions": JOINTS}
    s = proprio({k: np.zeros((HIST, d)) for k, d in dims.items()})
    print("本体历史", s.size, " Actor 输入", np.concatenate([z.reshape(-1), s]).size)
    print("Critic", 580 + 3 + 6 + 42 + 84 + 30 + 30 + 290 + 290 + 290)


if __name__ == "__main__":
    main()
