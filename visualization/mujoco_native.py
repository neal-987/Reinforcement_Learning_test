"""官方 MuJoCo 查看器适配层，不创建 Tkinter 或其他自定义前端。

算法：DQN.py；训练调度：training.py；状态映射：mujoco_scene.py。
本文件只连接训练状态与 mujoco.viewer.launch_passive 官方窗口。
"""

import argparse
from dataclasses import replace
import math
import time

from .mujoco_runtime import load_mujoco
from .mujoco_scene import CartPoleMuJoCoScene
from .training import Snapshot, TERMINAL_PHASES, TrainingSession, load_config


class TrainingKeys:
    def __init__(self, session):
        self.session = session
        self.phase = "loading"
        self.closing = False

    def __call__(self, keycode):
        # 官方查看器支持 key_callback；只把空格同时传给训练调度。
        if keycode != 32 or self.closing or self.phase in TERMINAL_PHASES:
            return
        if self.session.is_paused:
            self.session.resume()
        else:
            self.session.pause()


def _native_status(viewer, mujoco, frame, session, config):
    """使用官方查看器的文字叠加 API 展示状态，不创建额外界面。"""
    phase = frame.phase
    status = {
        "loading": "Loading model...", "running": "Training",
        "completed": "Completed", "stopped": "Stopped", "error": "Error (see console)",
    }.get(phase, phase)
    if session.is_paused and phase not in TERMINAL_PHASES:
        status = "Paused"
    viewer.set_texts((
        mujoco.mjtFont.mjFONT_NORMAL,
        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
        "GYM CARTPOLE / DQN\nStatus\nEpisode\nReturn\nUpdates\nSpace",
        f"\n{status}\n{frame.episode}/{config.num_episodes}\n"
        f"{frame.episode_return:.0f}\n{frame.updates}\nPause / resume",
    ))


def run_native(config, speed=1, start_paused=False, keep_open=True, viewer_factory=None):
    """同步 Gym 的真实状态到官方窗口；关闭窗口时停止后台训练。"""
    mujoco = load_mujoco()
    if viewer_factory is None:
        import mujoco.viewer
        viewer_factory = mujoco.viewer.launch_passive
    scene = CartPoleMuJoCoScene()
    session = TrainingSession(config, speed=speed)
    if start_paused:
        session.pause()
    keys = TrainingKeys(session)
    frame = Snapshot()
    printed_episodes = -1
    try:
        with viewer_factory(scene.model, scene.data, key_callback=keys) as viewer:
            with viewer.lock():
                viewport = viewer.viewport
                aspect = viewport.width / max(1, viewport.height) if viewport else 16 / 9
                viewer.cam.lookat[:] = (0, 0, 0.6)
                viewer.cam.azimuth = 100
                viewer.cam.elevation = -18
                viewer.cam.distance = max(5, 3.6 / (math.tan(math.radians(14)) * max(0.5, aspect)))
                scene.set_state((0, 0, 0, 0))
            session.start()
            print("MuJoCo 官方窗口已打开。空格：暂停/继续训练；关闭窗口：结束运行。", flush=True)
            print("环境与奖励仍由 Gym CartPole 产生；MuJoCo 只显示状态。", flush=True)
            while viewer.is_running():
                new_frame = session.poll()
                if new_frame is not None:
                    frame = new_frame
                    keys.phase = frame.phase
                # 每帧重新写入 Gym 状态，避免窗口中的物体扰动或重置影响训练。
                with viewer.lock():
                    scene.set_state(frame.state or (0, 0, 0, 0), frame.steps * 0.02)
                _native_status(viewer, mujoco, frame, session, config)
                viewer.sync(state_only=True)

                count = len(frame.returns)
                if count != printed_episodes and (count % 10 == 0 or frame.phase in TERMINAL_PHASES):
                    printed_episodes = count
                    if count:
                        recent = frame.returns[-10:]
                        print(f"回合 {count}/{config.num_episodes}，最近10回合均值 "
                              f"{sum(recent) / len(recent):.1f}，网络更新 {frame.updates} 次", flush=True)
                if frame.phase == "error":
                    raise RuntimeError(frame.message)
                if frame.phase in TERMINAL_PHASES and not keep_open:
                    break
                time.sleep(1 / 60)
    finally:
        keys.closing = True
        session.stop()
        while session.is_alive:
            time.sleep(0.02)
        scene.close()
    return frame


def main():
    parser = argparse.ArgumentParser(description="使用 MuJoCo 官方原生窗口观看原 DQN 的 Gym CartPole 训练。")
    parser.add_argument("--episodes", type=int, help="仅覆盖本次训练回合数")
    parser.add_argument("--speed", choices=("real-time", "4x", "unlimited"), default="real-time")
    parser.add_argument("--start-paused", action="store_true", help="先打开官方窗口，按空格开始训练")
    parser.add_argument("--close-on-complete", action="store_true", help="训练结束后自动关闭窗口")
    args = parser.parse_args()
    config = load_config()
    if config.env_name not in {"CartPole-v0", "CartPole-v1"}:
        parser.error("当前显示模型仅对应 Gym CartPole。")
    if args.episodes is not None:
        if args.episodes < 1:
            parser.error("--episodes 必须大于 0")
        config = replace(config, num_episodes=args.episodes)
    run_native(
        config, speed={"real-time": 1, "4x": 4, "unlimited": 0}[args.speed],
        start_paused=args.start_paused, keep_open=not args.close_on_complete,
    )
