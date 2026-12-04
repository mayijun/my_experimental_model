"""健康诊断证据：把“数值是多少”和“该数值能否支持健康结论”分开。

训练日志只把有效数值写成标量；无效证据保留 ``status/reason/n``，供健康检查
给出 INVALID，而不是用 0、缺失键或 clamp 后的伪数值冒充 PASS。
"""

from dataclasses import dataclass
from typing import Optional


PASS = "PASS"
FAIL = "FAIL"
INVALID = "INVALID"
SKIP = "SKIP"


@dataclass(frozen=True)
class Evidence:
    value: Optional[float]
    status: str
    reason: str = ""
    n: Optional[int] = None

    @classmethod
    def valid(cls, value, n=None):
        return cls(float(value), PASS, n=n)

    @classmethod
    def invalid(cls, reason, n=None, value=None):
        return cls(None if value is None else float(value), INVALID, reason, n)

    @classmethod
    def unavailable(cls, reason, n=None):
        return cls(None, INVALID, reason, n)

    @property
    def valid_number(self):
        return self.value is not None and self.status != INVALID
