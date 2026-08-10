# -*- coding: utf-8 -*-
"""Tello 无人机指令消费者。

通过 WiFi UDP 192.168.10.1:8889 与 Tello 原生 SDK 通信。本模块被 SSVEP
范式作为"指令消费者"挂入：每个 trial 的识别结果符号 A~H 映射为一条一次性
控制指令，识别即触发，失败静默降级不炸范式。

指令映射（与 Grill 决策表一致）：
    A = takeoff       起飞
    B = land          降落
    C = forward 50    前进 50 cm
    D = back 50       后退 50 cm
    E = left 50       左移 50 cm
    F = right 50      右移 50 cm
    G = up 30         上升 30 cm
    H = down 30       下降 30 cm
"""

import logging
import socket

logger = logging.getLogger(__name__)

TELLO_IP = "192.168.10.1"
TELLO_PORT = 8889
TELLO_ADDRESS = (TELLO_IP, TELLO_PORT)

# SSVEP 第 4 章范式目标符号，与 ssvep_ch4_paradigm.TARGET_SYMBOLS 保持一致。
# 本模块不反向 import 范式脚本，避免循环依赖。
PARADIGM_SYMBOLS = list("ABCDEFGH")

TELLO_COMMAND_MAP = {
    "A": "takeoff",
    "B": "land",
    "C": "forward 50",
    "D": "back 50",
    "E": "left 50",
    "F": "right 50",
    "G": "up 30",
    "H": "down 30",
}


class TelloCommander:
    """Tello SDK 控制端，提供范式 consumer 接口。

    Tello SDK 要求任何控制指令之前先发送一次 ``command`` 进入 SDK 模式；
    本类在 ``__init__`` 末尾自动尝试一次握手，并把成功结果缓存到
    ``_sdk_mode_active``。后续 ``send_symbol`` 只在缓存未生效时才重试握手，
    避免每个 trial 多发一条 'command'。
    """

    def __init__(self, address=TELLO_ADDRESS, timeout=10.0):
        self.address = address
        self.timeout = float(timeout)
        self._socket = None
        self._sdk_mode_active = False
        self.enter_sdk_mode()

    def _ensure_socket(self):
        if self._socket is None:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.settimeout(self.timeout)
        return self._socket

    def _send_command(self, command):
        """发送单条 SDK 指令并等待 'ok'/'error' 响应；失败不抛异常。"""
        sock = self._ensure_socket()
        try:
            sock.sendto(command.encode("utf-8"), self.address)
            response, _ = sock.recvfrom(256)
            text = response.decode("utf-8", errors="replace").strip().lower()
            if text == "ok":
                return True
            logger.warning("Tello 返回非 ok: %s", text)
            return False
        except Exception as exc:
            logger.warning("Tello 指令 %r 发送失败: %s", command, exc)
            return False

    def enter_sdk_mode(self):
        """发送 'command' 进入 SDK 模式；失败返回 False。"""
        ok = self._send_command("command")
        self._sdk_mode_active = ok
        return ok

    def send_symbol(self, symbol):
        """将 A~H 符号映射为 Tello 指令并发送；未知符号返回 False。"""
        command = TELLO_COMMAND_MAP.get(str(symbol).upper())
        if command is None:
            logger.warning("Tello 未知指令符号: %r", symbol)
            return False
        if not self._sdk_mode_active:
            # 首次握手失败时再试一次；仍失败则该 trial 指令不发送
            self.enter_sdk_mode()
            if not self._sdk_mode_active:
                return False
        return self._send_command(command)

    def on_trial_result(self, result):
        """范式 consumer 接口：result 为 dict，取 predicted（缺则 target）符号发送。"""
        symbol = None
        if isinstance(result, dict):
            symbol = result.get("predicted")
            if symbol in (None, "") and result.get("target") is not None:
                symbol = result.get("target")
            if isinstance(symbol, int) and 1 <= symbol <= len(PARADIGM_SYMBOLS):
                symbol = PARADIGM_SYMBOLS[symbol - 1]
        if symbol is None:
            return False
        return self.send_symbol(symbol)

    def close(self):
        if self._socket is not None:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
