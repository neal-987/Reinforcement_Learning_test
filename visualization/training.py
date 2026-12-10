"""训练适配层：调用用户的 DQN.py，并把真实环境状态交给界面。

这里负责运行调度、暂停、调速和状态传递；网络、动作选择、经验池及
参数更新均直接使用 DQN.py 中的实现。此模块不包含任何 DQN 更新公式。
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path
import queue
import random
import threading
import time
import traceback


ALGORITHM_FILE = Path(__file__).resolve().parents[1] / "DQN.py"
TERMINAL_PHASES = {"completed", "stopped", "error"}


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 2e-3
    num_episodes: int = 500
    hidden_dim: int = 128
    gamma: float = 0.98
    epsilon: float = 0.01
    target_update: int = 10
    buffer_size: int = 10000
    minimal_size: int = 500
    batch_size: int = 64
    env_name: str = "CartPole-v0"
    seed: int = 0
    device: str = "auto"


def load_config(path: Path = ALGORITHM_FILE) -> TrainingConfig:
    """只读取 __main__ 中的超参数字面量，不运行用户的训练脚本。"""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    main_block = next(
        (node for node in tree.body
         if isinstance(node, ast.If)
         and ast.unparse(node.test) == "__name__ == '__main__'"),
        None,
    )
    if main_block is None:
        raise ValueError("DQN.py 中未找到 if __name__ == '__main__' 训练入口。")
    names = {name: name for name in TrainingConfig.__dataclass_fields__}
    names["lr"] = "learning_rate"
    values = {}
    for node in main_block.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                values[names[target.id]] = value
    # device 在原文件中是自动选择表达式，在运行时做同样的选择。
    values.pop("device", None)
    return replace(TrainingConfig(), **values)


@dataclass(frozen=True)
class Snapshot:
    phase: str = "loading"
    episode: int = 0
    episode_return: float = 0
    returns: tuple[float, ...] = ()
    state: tuple[float, ...] | None = None
    action: int | None = None
    steps: int = 0
    updates: int = 0
    buffer_size: int = 0
    elapsed: float = 0
    device: str = "准备中"
    max_return: int = 200
    episode_finished: bool = False
    message: str = "正在加载环境和模型…"


class TrainingSession:
    """训练运行在工作线程；界面只接收不可变快照，不操作模型。"""

    def __init__(self, config: TrainingConfig, speed: float = 4):
        if config.num_episodes < 1:
            raise ValueError("训练回合数必须大于 0。")
        if not 0 < config.batch_size <= config.buffer_size:
            raise ValueError("batch_size 必须在 1 到 buffer_size 之间。")
        if config.minimal_size < config.batch_size - 1:
            raise ValueError("minimal_size 太小，经验池可能不够采样。")
        self.config = config
        self._speed = max(0, speed)  # 0 表示不限速。
        self._speed_lock = threading.Lock()
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._frames: queue.Queue[Snapshot] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return not self._running.is_set()

    def start(self):
        self._thread.start()

    def pause(self):
        self._running.clear()

    def resume(self):
        self._running.set()

    def stop(self):
        self._stop.set()
        self._running.set()

    def set_speed(self, speed: float):
        with self._speed_lock:
            self._speed = max(0, speed)

    def poll(self) -> Snapshot | None:
        try:
            return self._frames.get_nowait()
        except queue.Empty:
            return None

    def _publish(self, frame: Snapshot):
        # 丢弃过期动画帧，绝不丢弃环境步、经验或训练更新。
        # 每个快照都携带完整回报历史，因此曲线也不会丢点。
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        self._frames.put_nowait(frame)

    def _ready(self) -> bool:
        while not self._stop.is_set():
            if self._running.wait(0.05):
                return not self._stop.is_set()
        return False

    def _run(self):
        env = None
        started = time.monotonic()
        frame = Snapshot()
        self._publish(frame)
        try:
            # 延迟加载，避免首次初始化 PyTorch/CUDA 时卡住界面。
            import DQN as algorithm

            cfg = self.config
            env = algorithm.gym.make(cfg.env_name)
            random.seed(cfg.seed)
            algorithm.np.random.seed(cfg.seed)
            algorithm.torch.manual_seed(cfg.seed)
            if hasattr(env, "seed"):
                env.seed(cfg.seed)
                seed_on_reset = False
            else:
                seed_on_reset = True
            device_name = cfg.device
            if device_name == "auto":
                device_name = "cuda" if algorithm.torch.cuda.is_available() else "cpu"
            device = algorithm.torch.device(device_name)

            # 直接使用用户算法；不在可视化目录中复制 DQN、Qnet 或经验池。
            agent = algorithm.DQN(
                env.observation_space.shape[0], cfg.hidden_dim, env.action_space.n,
                cfg.learning_rate, cfg.gamma, cfg.epsilon, cfg.target_update, device,
            )
            replay_buffer = algorithm.ReplayBuffer(cfg.buffer_size)
            returns = []
            max_return = env.spec.max_episode_steps or 200
            fps = env.metadata.get("render_fps", 50)
            frame = replace(frame, device=str(device), max_return=max_return)
            last_publish = 0.0

            for episode in range(1, cfg.num_episodes + 1):
                if not self._ready():
                    break
                reset_result = env.reset(seed=cfg.seed) if seed_on_reset else env.reset()
                seed_on_reset = False
                state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                episode_return = 0.0
                done = False
                frame = replace(
                    frame, phase="running", episode=episode, episode_return=0,
                    state=tuple(float(x) for x in state), action=None,
                    episode_finished=False, message="正在训练",
                )
                self._publish(frame)

                while not done and self._ready():
                    step_started = time.monotonic()
                    action = agent.take_action(state)
                    result = env.step(action)
                    if len(result) == 5:
                        next_state, reward, terminated, truncated, _ = result
                        done = terminated or truncated
                    else:
                        next_state, reward, done, _ = result
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward

                    # 与 DQN.py 的训练调用一致：采样后交给用户的 update()。
                    if replay_buffer.size() > cfg.minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(cfg.batch_size)
                        agent.update({
                            "state": b_s, "actions": b_a, "next_state": b_ns,
                            "rewards": b_r, "dones": b_d,
                        })

                    if done:
                        returns.append(episode_return)
                    frame = replace(
                        frame, episode_return=episode_return, returns=tuple(returns),
                        state=tuple(float(x) for x in state), action=int(action),
                        steps=frame.steps + 1, updates=agent.count,
                        buffer_size=replay_buffer.size(),
                        elapsed=time.monotonic() - started, episode_finished=bool(done),
                    )
                    now = time.monotonic()
                    if done or now - last_publish >= 1 / 30:
                        self._publish(frame)
                        last_publish = now
                    with self._speed_lock:
                        speed = self._speed
                    if speed:
                        self._stop.wait(max(0, 1 / (fps * speed) - (time.monotonic() - step_started)))

                if self._stop.is_set():
                    break
                if speed:
                    self._stop.wait(0.3 / max(1, speed))

            stopped = self._stop.is_set()
            frame = replace(
                frame, phase="stopped" if stopped else "completed",
                elapsed=time.monotonic() - started,
                message="训练已停止，已完成回合的曲线保留" if stopped else "训练完成",
            )
        except Exception as error:
            traceback.print_exc()
            frame = replace(frame, phase="error", message=f"{type(error).__name__}: {error}")
        finally:
            try:
                if env is not None:
                    env.close()
            except Exception as error:
                traceback.print_exc()
                frame = replace(frame, phase="error", message=f"关闭环境失败：{error}")
            self._publish(frame)
