# -*- coding: utf-8 -*-
"""Tello 指令消费者测试。

使用本地 UDP 回显服务器模拟 Tello，断言进入 SDK 模式及 A~H 指令映射。
"""
import os
import socket
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from tello_commander import TELLO_COMMAND_MAP, TelloCommander  # noqa: E402


class FakeTelloServer:
    """本地 UDP 服务器，模拟 Tello 对 'command' 及控制指令回复 'ok'。"""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.address = self.sock.getsockname()
        self.received = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        while not self._stop.is_set():
            try:
                self.sock.settimeout(0.1)
                data, addr = self.sock.recvfrom(256)
            except socket.timeout:
                continue
            command = data.decode("utf-8", errors="replace")
            self.received.append(command)
            self.sock.sendto(b"ok", addr)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.sock.close()


@pytest.fixture
def fake_tello():
    server = FakeTelloServer()
    server.start()
    yield server
    server.stop()


def test_command_map():
    assert TELLO_COMMAND_MAP["A"] == "takeoff"
    assert TELLO_COMMAND_MAP["B"] == "land"
    assert TELLO_COMMAND_MAP["C"] == "forward 50"
    assert TELLO_COMMAND_MAP["H"] == "down 30"


def test_enter_sdk_mode_and_send_symbol(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    assert commander.enter_sdk_mode() is True
    assert commander.send_symbol("C") is True
    commander.close()

    assert fake_tello.received[:2] == ["command", "forward 50"]


def test_on_trial_result_sends_predicted_symbol(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    commander.on_trial_result(
        {"trial": 1, "target": 2, "predicted": "G", "correct": True}
    )
    commander.close()

    assert "command" in fake_tello.received
    assert "up 30" in fake_tello.received


def test_on_trial_result_integer_label_mapping(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    commander.on_trial_result({"trial": 1, "target": 1, "predicted": 3, "correct": True})
    commander.close()

    # predicted=3 对应符号 C
    assert "forward 50" in fake_tello.received


def test_unknown_symbol_returns_false(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    assert commander.send_symbol("Z") is False
    commander.close()


def test_send_failure_is_silent(fake_tello):
    # 绑定到一个不存在的端口，发送失败应静默返回 False 且不抛异常
    commander = TelloCommander(address=("127.0.0.1", 1), timeout=0.1)
    assert commander.send_symbol("A") is False
    commander.close()
