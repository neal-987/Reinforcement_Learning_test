# MuJoCo 官方窗口观看 DQN 训练

## 运行

在 PyCharm 中右键项目根目录的 **DQN_mujoco_visualization.py**，选择“运行”。
使用原项目的 **Python 3.11 (Reinforcement_Learning_test)** 解释器。
入口现在直接打开官方 `mujoco.viewer.launch_passive` 原生窗口。

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' .\DQN_mujoco_visualization.py
```

默认按实时节奏训练并显示。需要加快训练时可使用参数：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' .\DQN_mujoco_visualization.py --speed 4x
```

`--speed unlimited` 不主动等待，只跳过过期显示帧，不会跳过训练步。
`--episodes 30` 只覆盖本次运行的回合数，不会修改原文件。

## 操作

- **空格**：暂停或继续环境推进与网络训练。
- **相机、渲染、物体选择和菜单**：使用 MuJoCo 官方窗口自带的鼠标操作和面板。
- **训练状态**：使用官方查看器的文字叠加功能显示；每 10 回合也会在 PyCharm 控制台打印进度。
- **关闭官方窗口**：停止后台训练并退出程序。
- 训练完成后默认保留窗口，便于检查最终状态；`--close-on-complete` 可以自动关闭。
- `--start-paused` 会先打开窗口，按空格开始训练。

原生查看器的物理速度滑块不是 Gym 训练调度器；本脚本的训练速度由 `--speed` 决定。
原生窗口内的物体扰动或重置只影响显示，下一帧会重新同步真实 Gym 状态，不会改变训练。
开始脚本会新建模型；此入口不自动保存模型权重。

## 严格分开代码职责

| 文件 | 职责 |
| --- | --- |
| `DQN.py` | 用户的网络、动作选择、经验池和更新公式；本次没有修改 |
| `visualization/training.py` | 已有训练适配层；继续调用用户算法 |
| `DQN_mujoco_visualization.py` | 官方窗口启动入口 |
| `visualization/mujoco_native.py` | 官方查看器与训练状态的连接、空格键回调、退出清理 |
| `visualization/mujoco_scene.py` | Gym 状态到 MuJoCo 姿态的映射 |
| `visualization/assets/cartpole_display.xml` | 3D 显示模型 |

当前入口不导入 `visualization/app.py` 或 `visualization/mujoco_app.py`，也不创建自定义控制窗口。

## 物理与显示

沿用你已经选择的方案：**Gym CartPole 负责物理和训练，MuJoCo 只负责显示。**
Gym 观测 `[x, x_dot, theta, theta_dot]` 映射为
MuJoCo 的 `qpos=[x, theta]`、`qvel=[x_dot, theta_dot]`。
代码不调用 MuJoCo `mj_step`，不会替换环境的奖励、终止条件或动力学。

## 独立依赖

依赖已安装在项目的 `.mujoco_deps/`，并加入 Git 忽略规则。
换电脑后可在项目根目录运行：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -m pip install --target .mujoco_deps --no-deps -r visualization/requirements-mujoco.txt
```

参考：[MuJoCo 官方 Passive viewer 文档](https://mujoco.readthedocs.io/en/latest/python.html#passive-viewer)。
