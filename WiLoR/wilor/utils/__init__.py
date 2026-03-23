import torch
from typing import Any

# 其他原有 import 保持不动，比如：
# from .image_utils import *
# from .something import something

# === 渲染相关：用 try/except 包起来，防止在 Windows / 无 EGL 环境崩溃 ===
try:
    from .renderer import Renderer
    from .skeleton_renderer import SkeletonRenderer
    from .mesh_renderer import MeshRenderer
except Exception as e:
    print("[WiLoR] Warning: renderer backend failed to load:", e)
    Renderer = None
    SkeletonRenderer = None
    MeshRenderer = None

from .pose_utils import eval_pose, Evaluator

def recursive_to(x: Any, target: torch.device):
    """
    Recursively transfer a batch of data to the target device
    Args:
        x (Any): Batch of data.
        target (torch.device): Target device.
    Returns:
        Batch of data where all tensors are transfered to the target device.
    """
    if isinstance(x, dict):
        return {k: recursive_to(v, target) for k, v in x.items()}
    elif isinstance(x, torch.Tensor):
        return x.to(target)
    elif isinstance(x, list):
        return [recursive_to(i, target) for i in x]
    else:
        return x
