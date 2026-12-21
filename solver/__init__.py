"""孔弹性相场求解器包。dolfinx 只在 core.solve 实现后于函数内部导入。"""

from .config import load_config

__all__ = ["load_config"]
