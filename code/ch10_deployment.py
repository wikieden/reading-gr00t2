"""第 10 章 · 部署：延迟瀑布、量化误差、动作块怎么接、按阶段变速。

讲义：gr00t2/notes/lessons/10-deployment.md；运行：uv run python ch10_deployment.py
延迟取自白皮书 Fig. 19 和 Tab. 27；块交接的轨迹和阶段时长是编的。Jetson Thor 每一步省多少留给练习。
"""

import numpy as np

STAGES = ["基线", "运行时优化", "TensorRT", "CUDA graph", "FP8", "1v2a"]
RTX5090 = np.array([224.73, 183.66, 95.05, 90.01, 54.79, 38.40])
THOR = np.array([720.41, 614.53, 256.12, 254.00, 182.22, 123.97])


def speedup(ms: np.ndarray) -> float:
    """总加速比 = 第一行 ÷ 最后一行。"""
    return float(ms[0] / ms[-1])


def async_switch(old: np.ndarray, new: np.ndarray, delay: int) -> np.ndarray:
    """异步执行：推理的 delay 步里继续走旧块，新块一到就直接切过去。"""
    return np.concatenate([old[:delay], new[delay:]])


def prefix_switch(old: np.ndarray, new: np.ndarray, delay: int, blend: int) -> np.ndarray:
    """以已承诺的前缀为条件：新块从旧块的末端出发，再用 blend 步转到新计划（示意）。"""
    out = async_switch(old, new, delay)
    gap = old[delay - 1] - new[delay - 1]
    fade = np.clip(1 - np.arange(1, len(new) - delay + 1) / blend, 0, 1)
    out[delay:] = new[delay:] + gap * fade
    return out


def max_jump(x: np.ndarray) -> float:
    """相邻两步最大的跳变。"""
    return float(np.abs(np.diff(x)).max())


def retime(durations: dict[str, float], speed: dict[str, float]) -> float:
    """按阶段变速后的总用时。"""
    return sum(t / speed.get(k, 1.0) for k, t in durations.items())


def main() -> None:
    print("\n第一步 RTX 5090 上每一步省了多少（ms）")
    for name, ms, cut in zip(STAGES[1:], RTX5090[1:], -np.diff(RTX5090)):
        print(f"{name:<10} 剩 {ms:6.2f}  省 {cut:5.2f}")
    print("总加速 RTX 5090", round(speedup(RTX5090), 2), " Jetson Thor", round(speedup(THOR), 2))
    print("\n第二步 块交接：旧计划往 0 走，新计划往 1 走，延迟 8 步")
    t = np.arange(48) / 48
    old, new = 0.2 * (1 - t), 0.2 + 0.8 * t
    print("异步直接切，最大跳变", round(max_jump(async_switch(old, new, 8)), 3))
    print("从前缀出发，最大跳变", round(max_jump(prefix_switch(old, new, 8, blend=16)), 3))
    print("\n第三步 按阶段变速（编的）：伸手和搬运快 1.5 倍，抓取和拧保持原速")
    dur = {"伸手": 20.0, "抓取": 15.0, "搬运": 25.0, "拧": 20.0}
    fast = retime(dur, {"伸手": 1.5, "搬运": 1.5})
    print("原来", sum(dur.values()), "s → 现在", fast, "s，缩短", f"{1 - fast / sum(dur.values()):.1%}")


if __name__ == "__main__":
    main()
