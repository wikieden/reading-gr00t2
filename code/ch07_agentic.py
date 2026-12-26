"""第 7 章 · Agentic：agent 循环、把点画在图上、三种机制各补什么。

讲义：gr00t2/notes/lessons/07-agentic.md；运行：uv run python ch07_agentic.py
成功率取自白皮书 Fig. 7、Fig. 8、Tab. 19；掉件概率和恢复概率是编的，只演示"多一次恢复机会"有多值钱。
"""

import numpy as np

MAGENTA, CYAN = (255, 0, 255), (0, 255, 255)  # 洋红 = 左手，青色 = 右手
LONG_HORIZON = {"玩具飞机": (69, 84, 98), "玩具拖拉机": (51, 71, 97), "Hot Wheels": (23, 78, 97)}


def draw_markers(img: np.ndarray, grasp: tuple[int, int], release: tuple[int, int], hand: str) -> np.ndarray:
    """在相机帧上画抓取点（实心圆）和释放点（加号）；点是 (列, 行)。"""
    out = img.copy()
    color = MAGENTA if hand == "left" else CYAN
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    out[(xx - grasp[0]) ** 2 + (yy - grasp[1]) ** 2 <= 9] = color
    u, v = release
    out[v, u - 3 : u + 4] = color
    out[v - 3 : v + 4, u] = color
    return out


def run_episode(drop_at: int | None, steps: int = 4) -> list[str]:
    """默认 GR00T 2 干活；校验发现掉件就停下、用 CaP 捡回、再交还。"""
    log = []
    for k in range(steps):
        log.append("wam_act")
        if k == drop_at:
            log += ["verify: 掉件", "stop_wam", "drop_any_object(CaP)", "verify: 已恢复", "wam_act"]
    return log + ["verify: 完成"]


def success_with_recovery(p_step: float, steps: int, p_recover: float) -> float:
    """每步成功 p_step，失败后还有一次恢复机会：整条任务的成功率。"""
    return (p_step + (1 - p_step) * p_recover) ** steps


def main() -> None:
    print("\n第一步 agent 循环：第 2 步掉了零件")
    print(" → ".join(run_episode(drop_at=1)))
    print("\n第一步 三层叠加（SFT / +DAgger / +Agent，每法 100 次）")
    for name, row in LONG_HORIZON.items():
        print(f"{name:<8}", row, " 每加一层多成功", tuple(int(x) for x in np.diff(row)), "次")
    print("\n第二步 把抓取点和释放点画进相机帧")
    img = draw_markers(np.zeros((224, 320, 3), dtype=np.uint8), grasp=(80, 120), release=(240, 60), hand="left")
    ys, xs = np.nonzero(img.any(axis=-1))
    print("改动的像素", len(ys), "个，占整张图", f"{len(ys) / (224 * 320):.2%}", " 颜色", img[120, 80])
    print("\n第三步 为什么要能恢复：每步 95%，10 步的任务（编的）")
    for r in (0.0, 0.5, 0.9):
        print(f"恢复概率 {r:.1f} → 整条成功率 {success_with_recovery(0.95, 10, r):.1%}")


if __name__ == "__main__":
    main()
