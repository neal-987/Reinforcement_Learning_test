"""加载项目内的 MuJoCo 显示依赖，不修改共享的 Conda 环境。"""

import importlib
import os
from pathlib import Path
import sys


def load_mujoco():
    dependency_directory = Path(__file__).resolve().parents[1] / ".mujoco_deps"
    if dependency_directory.is_dir() and str(dependency_directory) not in sys.path:
        sys.path.insert(0, str(dependency_directory))
    os.environ.setdefault("MUJOCO_GL", "glfw")
    try:
        return importlib.import_module("mujoco")
    except ImportError as error:
        raise RuntimeError(
            "MuJoCo 显示依赖未就绪。请在项目目录使用当前 Python 运行：\n"
            "python -m pip install --target .mujoco_deps --no-deps "
            "-r visualization/requirements-mujoco.txt"
        ) from error


def initialize_graphics():
    """先初始化 GLFW，避免它在 Tk 建窗后改变 Windows 的 DPI 模式。"""
    load_mujoco()
    glfw = importlib.import_module("glfw")
    if not glfw.init():
        raise RuntimeError("GLFW 无法初始化。请检查本机 OpenGL 显卡驱动及桌面会话。")
    return glfw
