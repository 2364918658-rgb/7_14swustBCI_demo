# -*- coding: utf-8 -*-
"""brainstim 子包入口。

paradigm / framework 依赖 psychopy、PyQt 等图形库，为让纯数值模块
（如 sampled_sinusoid）在无屏幕、无 psychopy 的环境下也可导入，
这里采用惰性导入（PEP 562）：只有真正访问 SSVEP、Experiment 等
符号时才会加载重量级依赖。
"""

_LAZY_ATTRS = {
    "SSVEP": ".paradigm",
    "P300": ".paradigm",
    "AVEP": ".paradigm",
    "MI": ".paradigm",
    "Experiment": ".framework",
}

__all__ = list(_LAZY_ATTRS)


def __getattr__(name):
    # 惰性加载 paradigm / framework 中的符号
    if name in _LAZY_ATTRS:
        from importlib import import_module

        module = import_module(_LAZY_ATTRS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
