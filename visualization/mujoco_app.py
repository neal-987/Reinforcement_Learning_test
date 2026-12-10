"""独立 MuJoCo 入口：复用训练调度和指标界面，只替换小车显示层。"""

import argparse
from dataclasses import replace
import tkinter as tk
from tkinter import messagebox

from .app import DQNViewer, FONT, MUTED, TEAL
from .mujoco_runtime import initialize_graphics
from .mujoco_scene import CartPoleMuJoCoScene
from .training import load_config


class MuJoCoDQNViewer(DQNViewer):
    def __init__(self, root, config, speed=4):
        self._ui_scale = max(1, root.winfo_fpixels("1i") / 96)
        self.mujoco_scene = CartPoleMuJoCoScene()
        self._image = None
        self._drag_point = None
        self._render_error = None
        self._renderer_closed = False
        super().__init__(root, config, speed)
        root.geometry(f"{round(1180 * self._ui_scale)}x{round(870 * self._ui_scale)}")
        root.minsize(round(1060 * self._ui_scale), round(800 * self._ui_scale))
        self.message.configure(wraplength=round(1100 * self._ui_scale))
        root.title("DQN · MuJoCo 3D 训练可视化")
        for widget in self.scene.master.winfo_children():
            if isinstance(widget, tk.Label):
                if widget.cget("text") == "真实环境 · 实时动画":
                    widget.configure(text="MuJoCo · 3D 训练画面")
                else:
                    widget.configure(text="物理与训练：原 Gym CartPole    |    3D 显示：MuJoCo")
        for widget in root.winfo_children():
            if isinstance(widget, tk.Label) and str(widget.cget("text")).startswith("算法："):
                widget.configure(text="算法：DQN.py   |   训练：visualization/training.py   |   MuJoCo 仅显示真实状态，不接管物理仿真")
        self.scene.bind("<ButtonPress-1>", self._start_drag)
        self.scene.bind("<B1-Motion>", self._drag)
        self.scene.bind("<MouseWheel>", self._zoom)
        self.scene.bind("<Double-Button-1>", self._reset_camera)

    def _start_drag(self, event):
        self._drag_point = (event.x, event.y)

    def _drag(self, event):
        if self._drag_point is None:
            return
        x, y = self._drag_point
        self.mujoco_scene.rotate(event.x - x, event.y - y)
        self._drag_point = (event.x, event.y)
        self.draw_cart()

    def _zoom(self, event):
        self.mujoco_scene.zoom(event.delta / 120)
        self.draw_cart()

    def _reset_camera(self, event=None):
        self.mujoco_scene.reset_camera()
        self.draw_cart()

    def draw_cart(self):
        if self._renderer_closed:
            return
        c = self.scene
        width, height = c.winfo_width(), c.winfo_height()
        if width <= 1 or height <= 1:
            return
        c.delete("all")
        if self._render_error:
            c.create_text(width / 2, height / 2, text=self._render_error,
                          fill="#b34b40", width=max(200, width - 40), font=(FONT, 10))
            return
        try:
            from PIL import Image, ImageTk
            frame = self.snapshot
            pixels = self.mujoco_scene.render(
                frame.state or (0, 0, 0, 0), width, height,
                action=frame.action, simulation_time=frame.steps * 0.02,
            )
            image = Image.fromarray(pixels)
            if image.size != (width, height):
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            self._image = ImageTk.PhotoImage(image, master=c)
            c.create_image(0, 0, image=self._image, anchor="nw")
            scale = self._ui_scale
            c.create_rectangle(6 * scale, 7 * scale, 225 * scale, 32 * scale, fill="#f4f9fb", outline="")
            caption = f"MuJoCo 3D  ·  回合 {frame.episode}/{self.config.num_episodes}" if frame.episode else "MuJoCo 3D  ·  等待开始"
            c.create_text(14 * scale, 19 * scale, text=caption, fill=TEAL, anchor="w", font=(FONT, 9, "bold"))
            c.create_rectangle(width - 255 * scale, 7 * scale, width - 5 * scale, 32 * scale, fill="#f4f9fb", outline="")
            c.create_text(width - 14 * scale, 19 * scale, text="拖动旋转 · 滚轮缩放 · 双击复位",
                          fill=MUTED, anchor="e", font=(FONT, 8))
        except Exception as error:
            self._render_error = f"MuJoCo 3D 显示失败：{error}"
            if self.session and self.session.is_alive:
                self.session.pause()
                self.pause_button.configure(text="继续")
            self.draw_cart()
            self.root.after_idle(lambda: messagebox.showerror(
                "MuJoCo 显示错误", self._render_error, parent=self.root))

    def close(self):
        self.mujoco_scene.close()
        self._renderer_closed = True
        super().close()


def main():
    parser = argparse.ArgumentParser(description="Gym CartPole 训练 + MuJoCo 3D 显示；不修改 DQN 算法或物理环境。")
    parser.add_argument("--episodes", type=int, help="仅覆盖本次训练回合数")
    parser.add_argument("--speed", choices=("real-time", "4x", "unlimited"), default="4x")
    parser.add_argument("--auto-start", action="store_true")
    args = parser.parse_args()
    config = load_config()
    if config.env_name not in {"CartPole-v0", "CartPole-v1"}:
        parser.error("这个 3D 显示模型仅对应 CartPole；不会自动替换你的训练环境。")
    if args.episodes is not None:
        if args.episodes < 1:
            parser.error("--episodes 必须大于 0")
        config = replace(config, num_episodes=args.episodes)
    graphics = None
    startup_error = None
    try:
        graphics = initialize_graphics()
    except Exception as error:
        startup_error = str(error)
    root = tk.Tk()
    root.withdraw()
    if startup_error:
        messagebox.showerror("MuJoCo 初始化失败", startup_error, parent=root)
        root.destroy()
        return
    try:
        viewer = MuJoCoDQNViewer(root, config, {"real-time": 1, "4x": 4, "unlimited": 0}[args.speed])
    except Exception as error:
        messagebox.showerror("MuJoCo 初始化失败", str(error), parent=root)
        root.destroy()
        graphics.terminate()
        return
    root.deiconify()
    if args.auto_start:
        root.after(150, viewer.start)
    try:
        root.mainloop()
    finally:
        viewer.mujoco_scene.close()
        graphics.terminate()
