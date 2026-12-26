"""第 5 章 · X-Adapt：指尖对指尖的重定向、消融表、柔顺动作。

讲义：gr00t2/notes/lessons/05-x-adapt.md；运行：uv run python ch05_x_adapt.py
两连杆手指的尺寸和力是编的；消融数字取自白皮书 Tab. 17。q' = q + τ/k' 是讲义里的示意写法，白皮书正文没给公式。
"""

import numpy as np

ABLATION = {  # 翻斗车、NIST 板、传送带的成功率（%）
    "默认": (60, 50, 86),
    "腕视图随机变形": (0, 0, 60),
    "腕视图不处理": (0, 0, 46),
    "UMI 数据减半": (30, 0, 84),
    "UMI 数据 1/4": (10, 0, 70),
    "不含 UMI 预训练": (20, 0, 34),
}


def fk(q: np.ndarray, links: tuple[float, float]) -> np.ndarray:
    """两连杆手指的指尖位置。"""
    a, b = q[0], q[0] + q[1]
    return np.array([links[0] * np.cos(a) + links[1] * np.cos(b), links[0] * np.sin(a) + links[1] * np.sin(b)])


def ik(tip: np.ndarray, links: tuple[float, float]) -> np.ndarray:
    """闭式 IK：给指尖位置，直接解出两个关节角（取弯曲为正的那组解）。"""
    l1, l2 = links
    c2 = (tip @ tip - l1**2 - l2**2) / (2 * l1 * l2)
    q2 = np.arccos(np.clip(c2, -1, 1))
    return np.array([np.arctan2(tip[1], tip[0]) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)), q2])


def jacobian(q: np.ndarray, links: tuple[float, float]) -> np.ndarray:
    """指尖位置对关节角的雅可比。"""
    s1, c1, s12, c12 = np.sin(q[0]), np.cos(q[0]), np.sin(q.sum()), np.cos(q.sum())
    l1, l2 = links
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def target_offset(tau: float, k: float) -> float:
    """刚度 k 的弹簧想压出力矩 τ，位置目标要多偏 τ/k。"""
    return tau / k


def torque_error(pos_err: float, k: float) -> float:
    """位置估错 pos_err 时，力矩跟着差 k·pos_err。"""
    return k * pos_err


def main() -> None:
    print("\n第二步 重定向：人手指和机器人手指长度不同，照抄关节角会怎样")
    human, robot = (0.05, 0.03), (0.06, 0.045)
    q_h = np.array([0.6, 0.9])
    tip = fk(q_h, human)
    print("人指尖(mm)", (tip * 1000).round(1))
    print("照抄关节角，机器人指尖(mm)", (fk(q_h, robot) * 1000).round(1))
    q_r = ik(tip, robot)
    print("指尖对指尖，机器人关节角", q_r.round(2), "→ 指尖(mm)", (fk(q_r, robot) * 1000).round(1))
    print("\n第二步 消融：和默认相比掉了多少（翻斗车 / NIST / 传送带）")
    for name, row in ABLATION.items():
        print(f"{name:<10}", row, " 差", tuple(int(x) for x in np.subtract(row, ABLATION["默认"])))
    print("\n第三步 指尖力经 J 转置变成关节力矩")
    print("指尖力 [0, 2] N → 关节力矩(N·m)", (jacobian(q_h, human).T @ np.array([0.0, 2.0])).round(3))
    print("\n第三步 软关节施力：τ = 0.2 N·m，k' = 4 N·m/rad")
    off = target_offset(0.2, 4)
    print("目标偏移", off, "rad =", round(np.degrees(off), 1), "度")
    for k in (4, 10):
        print("刚度", k, "：位置差 0.02 rad 时力矩差", round(torque_error(0.02, k), 2), "N·m")


if __name__ == "__main__":
    main()
