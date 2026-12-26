"""第 3 章 · 三阶段预训练与少样本适配：掩码 loss、ZeRO-2 的显存账、rank-32 LoRA、按 loss 采样。

讲义：gr00t2/notes/lessons/03-pretraining-recipe.md；运行：uv run python ch03_pretraining_recipe.py
batch 的 loss 和窗口 loss 是编的；显存按常见混合精度 Adam 的字节数估算，白皮书没给。
"""

import numpy as np

VIDEO = np.array([0.30, 0.40, 0.35, 0.25])
ACTION = np.array([0.20, 0.50, 0.60, np.nan])  # 第 4 条没有有效动作标签
MASK = np.array([1, 1, 1, 0])


def masked_loss(
    video: np.ndarray, action: np.ndarray, mask: np.ndarray, lam_v: float = 1.0, lam_a: float = 1.0
) -> float:
    """总 loss = λv·视频项 + λa·(有标签的)动作项。"""
    action = np.where(mask == 1, action, 0.0)  # 先换掉 nan 再相加；nan × 0 仍是 nan
    return float(lam_v * video.sum() + lam_a * action.sum())


def zero2_memory(params_b: float, n_gpu: int) -> dict[str, float]:
    """每卡显存（GB）：权重整份留着，梯度和优化器状态切成 n_gpu 份。"""
    return {"权重": 2 * params_b, "梯度": 2 * params_b / n_gpu, "优化器状态": 12 * params_b / n_gpu}


def lora_params(d: int, k: int, r: int) -> tuple[int, int, float]:
    """原权重参数量、LoRA 新增参数量、占比。"""
    full, lora = d * k, d * r + r * k
    return full, lora, lora / full


def lora_merge(w: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """训完把 BA 合进 W，推理时不多一次乘法。"""
    return w + b @ a


def window_probs(losses: np.ndarray) -> np.ndarray:
    """按冻结模型在每个窗口上的 loss 成比例采样。"""
    return losses / losses.sum()


def main() -> None:
    print("\n第一步 掩码 loss：4 条样本，第 4 条只算视频")
    print(
        "视频项",
        round(VIDEO.sum(), 2),
        " 动作项",
        round(np.nansum(ACTION), 2),
        " 总 loss",
        round(masked_loss(VIDEO, ACTION, MASK), 2),
    )
    print("\n第二步 ZeRO-2 每卡显存（2B 参数，GB）")
    for n in (1, 1024):
        m = zero2_memory(2, n)
        print(f"N={n:<5}", {k: round(v, 3) for k, v in m.items()}, " 合计", round(sum(m.values()), 2))
    print("\n第三步 rank-32 LoRA 的参数量（2048×2048）")
    full, lora, share = lora_params(2048, 2048, 32)
    print("原权重", full, " LoRA", lora, " 占比", f"{share:.1%}")
    print("\n第三步 合并前后输出一样")
    rng = np.random.default_rng(0)
    w, b, a, x = rng.normal(size=(6, 5)), rng.normal(size=(6, 2)), rng.normal(size=(2, 5)), rng.normal(size=5)
    print(
        "最大误差",
        f"{np.abs(lora_merge(w, b, a) @ x - (w @ x + b @ (a @ x))).max():.0e}",
        " BA 的秩",
        np.linalg.matrix_rank(b @ a),
    )
    print("\n第三步 按 loss 采样：伸手 / 抓取 / 搬运 / 插入")
    p = window_probs(np.array([0.1, 0.4, 0.1, 0.4]))
    print("概率", p, " 抽 1000 次", np.bincount(rng.choice(4, size=1000, p=p), minlength=4))


if __name__ == "__main__":
    main()
