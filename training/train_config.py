"""兼容 re-export shim：训练编排默认值已合并到 `model/config.py`（全仓单一事实源）。

本文件不再定义默认值，仅保留向后兼容的导入路径，避免外部 `from training.train_config
import DEFAULTS` 失效。新代码请直接：

    from model.config import TrainDefaults, DEFAULTS

`TrainDefaults` / `DEFAULTS` 的字段与数值说明见 `model/config.py`。
"""

from model.config import DEFAULTS, TrainDefaults

__all__ = ["TrainDefaults", "DEFAULTS"]
