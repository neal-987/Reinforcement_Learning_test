"""纯界面层：绘制小车、曲线和控制按钮，不实现 DQN 算法。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .training import Snapshot, TERMINAL_PHASES, TrainingSession, load_config


BG = "#edf2f6"
CARD = "#ffffff"
INK = "#183247"
MUTED = "#738494"
TEAL = "#087f8c"
BORDER = "#dce5ec"
SPEEDS = {"1× 实时": 1, "4× 加速": 4, "不限速": 0}
FONT = "Microsoft YaHei UI"


def trailing_means(values, window=9):
    """仅供界面显示的最近 N 回合均值，不参与训练。"""
    return [sum(values[max(0, i - window + 1):i + 1]) / min(i + 1, window)
            for i in range(len(values))]


class DQNViewer:
    def __init__(self, root: tk.Tk, config, speed=4):
        self.root = root
        self.config = config
        self.session = None
        self.snapshot = Snapshot(phase="idle", message="点击开始训练，观察小车学习保持平衡")
        self.closing = False
        self._last_curve_size = -1
        root.title("DQN 训练可视化 · 独立界面")
        root.geometry("1180x870")
        root.minsize(1060, 800)
        root.configure(bg=BG)
        root.option_add("*Font", (FONT, 10))
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=3)
        root.grid_rowconfigure(3, weight=2)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=5)

        header = tk.Frame(root, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 14))
        tk.Label(header, text="REINFORCEMENT LEARNING  /  LIVE", fg=TEAL, bg=BG,
                 font=(FONT, 9, "bold")).pack(anchor="w")
        line = tk.Frame(header, bg=BG)
        line.pack(fill="x", pady=(4, 0))
        tk.Label(line, text="DQN · 小车平衡训练", fg=INK, bg=BG,
                 font=(FONT, 23, "bold")).pack(side="left")
        self.status_badge = tk.Label(line, text="●  就绪", fg=TEAL, bg="#dcefed",
                                     padx=16, pady=6, font=(FONT, 10, "bold"))
        self.status_badge.pack(side="right")

        metrics = tk.Frame(root, bg=BG)
        metrics.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 14))
        self.metric_values = []
        for index, (title, subtitle) in enumerate((
            ("训练进度", "完成全部回合后结束"),
            ("本回合回报", "每保持平衡一步，回报 +1"),
            ("最近 10 回合均值", "数值越高，保持平衡的时间越长"),
        )):
            metrics.grid_columnconfigure(index, weight=1, uniform="metric")
            card = self._card(metrics)
            card.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 7, 0 if index == 2 else 7))
            tk.Label(card, text=title, fg=MUTED, bg=CARD).pack(anchor="w", padx=18, pady=(12, 3))
            value = tk.Label(card, text="—", fg=INK, bg=CARD, font=(FONT, 23, "bold"))
            value.pack(anchor="w", padx=18)
            tk.Label(card, text=subtitle, fg=MUTED, bg=CARD, font=(FONT, 9)).pack(anchor="w", padx=18, pady=(2, 12))
            self.metric_values.append(value)

        body = tk.Frame(root, bg=BG)
        body.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 14))
        body.grid_columnconfigure(0, weight=4)
        body.grid_columnconfigure(1, weight=1, minsize=250)
        body.grid_rowconfigure(0, weight=1)
        scene_card = self._card(body)
        scene_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        tk.Label(scene_card, text="真实环境 · 实时动画", fg=INK, bg=CARD,
                 font=(FONT, 12, "bold")).pack(anchor="w", padx=18, pady=(12, 0))
        tk.Label(scene_card, text="动作和位置来自正在训练的 Gym 环境", fg=MUTED,
                 bg=CARD, font=(FONT, 9)).pack(anchor="w", padx=18, pady=(3, 0))
        self.scene = tk.Canvas(scene_card, bg=CARD, highlightthickness=0, height=245)
        self.scene.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.scene.bind("<Configure>", lambda event: self.draw_cart())

        details = self._card(body)
        details.grid(row=0, column=1, sticky="nsew")
        tk.Label(details, text="训练状态", fg=INK, bg=CARD,
                 font=(FONT, 12, "bold")).pack(anchor="w", padx=18, pady=(12, 10))
        self.detail_values = {}
        for key, label in (("position", "小车位置"), ("angle", "杆的角度"),
                           ("action", "当前动作"), ("buffer", "经验池"),
                           ("updates", "网络更新"), ("steps", "环境步数"),
                           ("device", "计算设备"), ("elapsed", "运行时间")):
            row = tk.Frame(details, bg=CARD)
            row.pack(fill="x", padx=18, pady=2)
            tk.Label(row, text=label, fg=MUTED, bg=CARD, font=(FONT, 9)).pack(side="left")
            value = tk.Label(row, text="—", fg=INK, bg=CARD, font=(FONT, 9, "bold"))
            value.pack(side="right")
            self.detail_values[key] = value

        chart_card = self._card(root)
        chart_card.grid(row=3, column=0, sticky="nsew", padx=24, pady=(0, 14))
        chart_header = tk.Frame(chart_card, bg=CARD)
        chart_header.pack(fill="x", padx=18, pady=(12, 0))
        tk.Label(chart_header, text="学习曲线", fg=INK, bg=CARD,
                 font=(FONT, 12, "bold")).pack(side="left")
        tk.Label(chart_header, text="浅蓝：每回合回报     深青：最近 9 回合均值",
                 fg=MUTED, bg=CARD, font=(FONT, 9)).pack(side="right")
        self.chart = tk.Canvas(chart_card, bg=CARD, highlightthickness=0, height=170)
        self.chart.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.chart.bind("<Configure>", lambda event: self.draw_chart())

        controls = self._card(root)
        controls.grid(row=4, column=0, sticky="ew", padx=24)
        row = tk.Frame(controls, bg=CARD)
        row.pack(fill="x", padx=16, pady=12)
        self.start_button = self._button(row, "开始训练", self.start, primary=True)
        self.pause_button = self._button(row, "暂停", self.toggle_pause)
        self.stop_button = self._button(row, "停止", self.stop)
        self.pause_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        tk.Label(row, text="回合数", fg=MUTED, bg=CARD).pack(side="left", padx=(12, 5))
        self.episodes = tk.StringVar(value=str(config.num_episodes))
        self.episode_input = ttk.Spinbox(row, from_=1, to=10000, textvariable=self.episodes, width=6)
        self.episode_input.pack(side="left")
        tk.Label(row, text="速度", fg=MUTED, bg=CARD).pack(side="left", padx=(14, 5))
        self.speed = tk.StringVar(value=next((key for key, value in SPEEDS.items() if value == speed), "4× 加速"))
        self.speed_input = ttk.Combobox(row, values=list(SPEEDS), textvariable=self.speed, state="readonly", width=11)
        self.speed_input.pack(side="left")
        self.speed_input.bind("<<ComboboxSelected>>", self.change_speed)
        self.save_button = self._button(row, "保存曲线", self.save_chart, right=True)
        self.save_button.configure(state="disabled")

        self.message = tk.Label(root, text=self.snapshot.message, fg=MUTED, bg=BG,
                                anchor="w", wraplength=1100, font=(FONT, 9))
        self.message.grid(row=5, column=0, sticky="ew", padx=26, pady=(8, 3))
        tk.Label(root, text="算法：DQN.py   |   可视化：visualization/   |   动画仅展示训练状态，不改变网络和更新公式",
                 fg=MUTED, bg=BG, font=(FONT, 8)).grid(row=6, column=0, sticky="w", padx=26, pady=(0, 10))
        self.metric_values[0].configure(text=f"0 / {config.num_episodes}")
        self.draw_cart()
        self.draw_chart()
        self.root.after(33, self.poll)

    @staticmethod
    def _card(parent):
        return tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)

    @staticmethod
    def _button(parent, text, command, primary=False, right=False):
        button = tk.Button(parent, text=text, command=command, relief="flat", borderwidth=0,
                           bg=TEAL if primary else "#eaf0f4", fg="white" if primary else INK,
                           activebackground="#086c77" if primary else "#dce5ec",
                           activeforeground="white" if primary else INK,
                           padx=16, pady=7, cursor="hand2", font=(FONT, 10, "bold"))
        button.pack(side="right" if right else "left", padx=(0, 8))
        return button

    def start(self):
        if self.session and self.session.is_alive:
            return
        try:
            count = int(self.episodes.get())
            if count < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("回合数无效", "请输入大于 0 的整数。", parent=self.root)
            return
        self.config = replace(self.config, num_episodes=count)
        self.snapshot = Snapshot()
        self._last_curve_size = -1
        self.session = TrainingSession(self.config, SPEEDS[self.speed.get()])
        self.start_button.configure(state="disabled")
        self.episode_input.configure(state="disabled")
        self.pause_button.configure(state="normal", text="暂停")
        self.stop_button.configure(state="normal")
        self.save_button.configure(state="disabled")
        self.message.configure(text="正在初始化环境和模型；首次加载 PyTorch/CUDA 可能需要一些时间…")
        self.status_badge.configure(text="●  准备中", fg=TEAL, bg="#dcefed")
        self.refresh()
        self.session.start()

    def toggle_pause(self):
        if not self.session or not self.session.is_alive:
            return
        if self.session.is_paused:
            self.session.resume()
            self.pause_button.configure(text="暂停")
        else:
            self.session.pause()
            self.pause_button.configure(text="继续")
        self.refresh()

    def stop(self):
        if self.session:
            self.session.stop()
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            self.message.configure(text="正在停止训练，保留已完成回合的曲线…")

    def change_speed(self, event=None):
        if self.session:
            self.session.set_speed(SPEEDS[self.speed.get()])

    def poll(self):
        if self.session:
            frame = self.session.poll()
            if frame is not None:
                self.snapshot = frame
                if frame.phase in TERMINAL_PHASES:
                    self.start_button.configure(state="normal", text="重新训练")
                    self.episode_input.configure(state="normal")
                    self.pause_button.configure(state="disabled", text="暂停")
                    self.stop_button.configure(state="disabled")
                self.refresh()
        if self.closing:
            if not self.session or not self.session.is_alive:
                self.root.destroy()
                return
        self.root.after(33, self.poll)

    def refresh(self):
        frame = self.snapshot
        self.metric_values[0].configure(text=f"{len(frame.returns)} / {self.config.num_episodes}")
        self.metric_values[1].configure(text=f"{frame.episode_return:.0f}")
        recent = frame.returns[-10:]
        self.metric_values[2].configure(text=f"{sum(recent) / len(recent):.1f}" if recent else "—")
        state = frame.state
        details = {
            "position": f"{state[0]:+.2f} m" if state else "—",
            "angle": f"{math.degrees(state[2]):+.1f}°" if state else "—",
            "action": ("← 向左" if frame.action == 0 else "向右 →") if frame.action is not None else "—",
            "buffer": f"{frame.buffer_size:,} / {self.config.buffer_size:,}",
            "updates": f"{frame.updates:,} 次", "steps": f"{frame.steps:,}",
            "device": frame.device.upper(),
            "elapsed": f"{int(frame.elapsed) // 60:02d}:{int(frame.elapsed) % 60:02d}",
        }
        for key, value in details.items():
            self.detail_values[key].configure(text=value)
        phase = frame.phase
        paused = self.session and self.session.is_paused and phase not in TERMINAL_PHASES
        badge = "已暂停" if paused else {
            "idle": "就绪", "loading": "准备中", "running": "训练中",
            "completed": "训练完成", "stopped": "已停止", "error": "发生错误",
        }[phase]
        self.status_badge.configure(text=f"●  {badge}", fg="#b34b40" if phase == "error" else TEAL)
        text = frame.message
        if phase == "running":
            stage = "收集经验" if frame.buffer_size <= self.config.minimal_size else "更新网络"
            text = f"第 {frame.episode} 回合 · {stage} · 经验池超过 {self.config.minimal_size} 步后开始学习。不限速模式只跳过动画帧，不跳过训练。"
        if paused:
            text = "训练已暂停，环境和模型均已暂停；点击「继续」恢复。"
        self.message.configure(text=text)
        self.save_button.configure(state="normal" if frame.returns else "disabled")
        self.draw_cart()
        if len(frame.returns) != self._last_curve_size:
            self.draw_chart()
            self._last_curve_size = len(frame.returns)

    def draw_cart(self):
        c = self.scene
        c.delete("all")
        width, height = max(c.winfo_width(), 400), max(c.winfo_height(), 140)
        scale = width / 6.4
        ground = height * 0.77
        center = width / 2
        state = self.snapshot.state or (0, 0, 0, 0)
        x, theta = center + state[0] * scale, state[2]
        c.create_rectangle(0, ground + 2, width, height, fill="#f5f8fa", outline="")
        for position in (-2.4, 0, 2.4):
            px = center + position * scale
            c.create_line(px, 35, px, ground + 8, fill=BORDER, dash=(3, 5))
            c.create_text(px, ground + 22, text=f"{position:+.1f} m" if position else "中心", fill=MUTED, font=(FONT, 8))
        c.create_line(25, ground, width - 25, ground, fill="#9babb7", width=2)
        cart_width = max(44, 0.42 * scale)
        top, bottom = ground - 34, ground - 12
        c.create_oval(x - 48, ground + 1, x + 48, ground + 7, fill="#e0e8ed", outline="")
        for wheel_x in (x - cart_width * 0.3, x + cart_width * 0.3):
            c.create_oval(wheel_x - 8, ground - 16, wheel_x + 8, ground, fill=INK, outline="")
            c.create_oval(wheel_x - 3, ground - 11, wheel_x + 3, ground - 5, fill="#a6c1cd", outline="")
        c.create_rectangle(x - cart_width / 2, top, x + cart_width / 2, bottom, fill=TEAL, outline="#056874", width=2)
        length = min(scale, height * 0.56)
        tip_x, tip_y = x + math.sin(theta) * length, top - math.cos(theta) * length
        pole_color = "#d46e50" if abs(math.degrees(theta)) > 9 else "#e4ab58"
        c.create_line(x, top, tip_x, tip_y, fill=pole_color, width=8, capstyle=tk.ROUND)
        c.create_oval(tip_x - 7, tip_y - 7, tip_x + 7, tip_y + 7, fill=pole_color, outline="")
        c.create_oval(x - 6, top - 6, x + 6, top + 6, fill=INK, outline="white", width=2)
        if self.snapshot.action is not None:
            direction = -1 if self.snapshot.action == 0 else 1
            c.create_line(x + direction * (cart_width / 2 + 10), top + 10,
                          x + direction * (cart_width / 2 + 55), top + 10,
                          fill=TEAL, width=3, arrow=tk.LAST)
        caption = f"回合 {self.snapshot.episode}  /  {self.config.num_episodes}" if self.snapshot.episode else "等待开始"
        c.create_text(14, 20, text=caption, fill=TEAL, anchor="w", font=(FONT, 10, "bold"))
        c.create_text(width - 14, 20, text=f"{self.config.env_name}  ·  上限 {self.snapshot.max_return} 步",
                      fill=MUTED, anchor="e", font=(FONT, 8))
        c.create_text(center, height - 12, text="目标：通过左右推力，让杆保持直立", fill=MUTED, font=(FONT, 9))

    def draw_chart(self):
        c = self.chart
        c.delete("all")
        width, height = max(c.winfo_width(), 500), max(c.winfo_height(), 140)
        left, right, top, bottom = 48, width - 22, 20, height - 32
        values = self.snapshot.returns
        ymax = max(self.snapshot.max_return, max(values, default=0))
        xmax = max(20, len(values))
        for index in range(5):
            value = ymax * index / 4
            y = bottom - (bottom - top) * index / 4
            c.create_line(left, y, right, y, fill="#e7eef3")
            c.create_text(left - 10, y, text=f"{value:.0f}", anchor="e", fill=MUTED, font=(FONT, 8))
            x = left + (right - left) * index / 4
            c.create_text(x, bottom + 16, text=f"{xmax * index / 4:.0f}", fill=MUTED, font=(FONT, 8))
        c.create_text(left, 8, text="回报", anchor="w", fill=MUTED, font=(FONT, 8))
        c.create_text(right, height - 6, text="回合", anchor="e", fill=MUTED, font=(FONT, 8))
        if not values:
            c.create_text((left + right) / 2, (top + bottom) / 2,
                          text="每完成一回合，学习曲线就会更新", fill=MUTED, font=(FONT, 10))
            return
        for series, color, line_width in ((values, "#a6c8df", 1.5), (trailing_means(values), TEAL, 2.5)):
            points = []
            for index, value in enumerate(series, 1):
                points.extend((left + (right - left) * index / xmax, bottom - (bottom - top) * value / ymax))
            if len(points) > 2:
                c.create_line(*points, fill=color, width=line_width)
            else:
                x, y = points
                c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")

    def save_chart(self):
        values = self.snapshot.returns
        if not values:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="保存学习曲线", defaultextension=".png",
            initialfile="dqn_training_returns.png", filetypes=[("PNG 图片", "*.png")],
        )
        if not path:
            return
        try:
            # 仅导出静态图片，不使用 PyCharm 或 Tk 的 Matplotlib 图形后端。
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            figure = Figure(figsize=(10, 4.5), tight_layout=True)
            FigureCanvasAgg(figure)
            ax = figure.subplots()
            episodes = range(1, len(values) + 1)
            ax.plot(episodes, values, color="#a6c8df", label="Episode return")
            ax.plot(episodes, trailing_means(values), color=TEAL, label="Trailing mean (9 episodes)")
            ax.set(xlabel="Episode", ylabel="Return", title=f"DQN on {self.config.env_name}")
            ax.grid(alpha=0.2)
            ax.legend()
            figure.savefig(path, dpi=160)
            self.message.configure(text=f"学习曲线已保存：{path}")
        except Exception as error:
            messagebox.showerror("保存失败", str(error), parent=self.root)

    def close(self):
        self.closing = True
        if self.session and self.session.is_alive:
            self.session.stop()
            self.start_button.configure(state="disabled")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            self.message.configure(text="正在停止训练并关闭环境…")
        else:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="独立运行 DQN 小车训练可视化，不修改 DQN.py。")
    parser.add_argument("--episodes", type=int, help="仅覆盖本次窗口的训练回合数")
    parser.add_argument("--speed", choices=("real-time", "4x", "unlimited"), default="4x")
    parser.add_argument("--auto-start", action="store_true", help="打开窗口后自动开始训练")
    args = parser.parse_args()
    config = load_config()
    if args.episodes is not None:
        if args.episodes < 1:
            parser.error("--episodes 必须大于 0")
        config = replace(config, num_episodes=args.episodes)
    root = tk.Tk()
    viewer = DQNViewer(root, config, {"real-time": 1, "4x": 4, "unlimited": 0}[args.speed])
    if args.auto_start:
        root.after(150, viewer.start)
    root.mainloop()
