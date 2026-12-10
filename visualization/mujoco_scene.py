"""MuJoCo 显示层：镜像 Gym 状态，渲染 3D；绝不推进 MuJoCo 物理。

Gym: [x, x_dot, theta, theta_dot]
MuJoCo: qpos=[x, theta], qvel=[x_dot, theta_dot]
此模块既不调用 agent，也不调用环境 step() 或 mujoco.mj_step()。
"""

import math
from pathlib import Path
import threading

from .mujoco_runtime import load_mujoco


class CartPoleMuJoCoScene:
    def __init__(self):
        self.mujoco = load_mujoco()
        import numpy as np
        self.np = np
        model_path = Path(__file__).with_name("assets") / "cartpole_display.xml"
        self.model = self.mujoco.MjModel.from_xml_path(str(model_path))
        self.data = self.mujoco.MjData(self.model)
        self.camera = self.mujoco.MjvCamera()
        self.mujoco.mjv_defaultCamera(self.camera)
        self._renderer = None
        self._size = None
        self._thread_id = threading.get_ident()
        self._closed = False
        self.reset_camera()

    def reset_camera(self):
        self.camera.lookat[:] = (0, 0, 0.6)
        self.camera.azimuth = 100
        self.camera.elevation = -18
        self.zoom_factor = 1.0

    def rotate(self, dx, dy):
        self.camera.azimuth -= dx * 0.4
        self.camera.elevation = min(-5, max(-80, self.camera.elevation - dy * 0.3))

    def zoom(self, wheel_steps):
        self.zoom_factor = min(2.5, max(0.45, self.zoom_factor * (0.9 ** wheel_steps)))

    def set_state(self, observation, simulation_time=0):
        state = self.np.asarray(observation, dtype=float)
        if state.shape != (4,) or not self.np.isfinite(state).all():
            raise ValueError("MuJoCo 显示层需要 4 维、有限数值的 CartPole 观测。")
        self.data.qpos[:] = (state[0], state[2])
        self.data.qvel[:] = (state[1], state[3])
        self.data.time = float(simulation_time)
        # 只根据已有状态计算几何姿态；没有时间步进或动力学积分。
        self.mujoco.mj_forward(self.model, self.data)

    def render(self, observation, width, height, action=None, simulation_time=0):
        if self._closed:
            raise RuntimeError("MuJoCo 显示场景已关闭。")
        if threading.get_ident() != self._thread_id:
            raise RuntimeError("MuJoCo OpenGL 渲染必须在创建场景的界面线程执行。")
        self.set_state(observation, simulation_time)
        width, height = max(1, int(width)), max(1, int(height))
        ratio = min(1, 1280 / width, 720 / height)
        render_width, render_height = max(1, int(width * ratio)), max(1, int(height * ratio))
        size = (render_width, render_height)
        if self._size != size:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = self.mujoco.Renderer(self.model, width=render_width, height=render_height)
            self._size = size
        aspect = render_width / render_height
        self.camera.distance = max(3.8, 3.6 / (math.tan(math.radians(14)) * aspect)) * self.zoom_factor
        self._renderer.update_scene(self.data, camera=self.camera)
        if action is not None:
            self._add_force_arrow(int(action))
        return self._renderer.render()

    def _add_force_arrow(self, action):
        scene = self._renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        direction = -1 if action == 0 else 1
        geom = scene.geoms[scene.ngeom]
        x = float(self.data.qpos[0])
        self.mujoco.mjv_initGeom(
            geom, type=self.mujoco.mjtGeom.mjGEOM_ARROW,
            size=self.np.zeros(3), pos=self.np.zeros(3),
            mat=self.np.eye(3).ravel(), rgba=self.np.array([0.02, 0.55, 0.6, 1]),
        )
        self.mujoco.mjv_connector(
            geom, self.mujoco.mjtGeom.mjGEOM_ARROW, 0.025,
            self.np.array([x + direction * 0.28, -0.26, 0.28]),
            self.np.array([x + direction * 0.85, -0.26, 0.28]),
        )
        scene.ngeom += 1

    def close(self):
        if self._closed:
            return
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._closed = True
