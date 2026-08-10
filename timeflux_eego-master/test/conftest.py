# -*- coding: utf-8 -*-
"""pytest 全局前置：保证 eego.glue 先于 PyQt5 加载。

背景：在 Windows 实机环境，先加载 Qt5 DLL 再加载 eego.glue（C 扩展）
会触发 access violation（0x8001010d）直接闪退，且无法被 try/except
捕获。conftest.py 在任何测试模块 import 之前执行，在这里提前加载
eego_record 即可保证顺序。非实机平台没有该扩展，静默跳过。
"""
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

try:
    import eego_record  # noqa: F401
except Exception:
    eego_record = None
