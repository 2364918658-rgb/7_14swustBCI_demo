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


class HeadlessPhysicalScreen:
    """端到端离屏测试使用的确定性物理 DPI；不代表真实显示器。"""

    def physicalDotsPerInchX(self):
        return 100.0

    def physicalDotsPerInchY(self):
        return 100.0

    def devicePixelRatio(self):
        return 1.0

    def name(self):
        return "headless-test-screen"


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
    assert TELLO_COMMAND_MAP["F"] == "right 50"


def test_enter_sdk_mode_and_send_symbol(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    assert commander._sdk_mode_active is True
    assert commander.send_symbol("C") is True
    commander.close()

    # __init__ 已自动握手一次，再发控制指令
    assert fake_tello.received[:2] == ["command", "forward 50"]


def test_sdk_handshake_is_one_shot(fake_tello):
    """多次 send_symbol 不应重复发 'command'。"""
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    for symbol in "ABCDEF":
        commander.send_symbol(symbol)
    commander.close()

    command_count = fake_tello.received.count("command")
    assert command_count == 1
    assert len(fake_tello.received) == 1 + 6  # 1 握手 + 6 控制指令


def test_on_trial_result_sends_predicted_symbol(fake_tello):
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    commander.on_trial_result(
        {"trial": 1, "target": 2, "predicted": "F", "correct": True}
    )
    commander.close()

    assert "command" in fake_tello.received
    assert "right 50" in fake_tello.received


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
    # 绑定到一个不存在的端口，初始化时握手失败应被吞掉，发送时也静默
    commander = TelloCommander(address=("127.0.0.1", 1), timeout=0.1)
    assert commander._sdk_mode_active is False
    assert commander.send_symbol("A") is False
    commander.close()


def test_target_fallback_when_predicted_missing(fake_tello):
    """predicted 缺失时回退到 target 字段（在线上无识别结果场景）。"""
    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    commander.on_trial_result(
        {"trial": 1, "target": "D", "predicted": None, "correct": False}
    )
    commander.close()
    assert "back 50" in fake_tello.received


def test_end_to_end_paradigm_to_tello_udp(fake_tello):
    """Ch4ParadigmWindow → TelloCommander → fake UDP 端到端联调。

    走一个 trial 的 cue → stimulus → feedback，验证 _finish_trial 调
    command_consumer.on_trial_result 时确实把 trial_result 的 predicted
    符号映射为 UDP 字节发送到 fake_tello。
    """
    from PyQt5.QtWidgets import QApplication

    from ssvep_ch4_paradigm import Ch4ParadigmWindow

    app = QApplication.instance() or QApplication([])

    commander = TelloCommander(address=fake_tello.address, timeout=2.0)
    window = Ch4ParadigmWindow(
        sampling_rate=1000,
        refresh_rate=60.0,
        simulate=True,
        stimulus_seconds=2.0,
        cue_seconds=0.5,
        feedback_seconds=0.3,
        trial_order="sequential",
        command_consumer=commander,
    )
    window.apply_physical_target_layout(HeadlessPhysicalScreen())
    window.start()
    window.frame_timer.stop()
    window.data_timer.stop()
    # 跳过 cue，进入刺激段
    for _ in range(window.cue_frames):
        window._on_frame()
    assert window.phase == "stimulus"

    class _R:
        label = 3
        frequency = 8.4
        confidence = 0.9
        valid = True

    window._last_result = _R()
    # 走完刺激段进入 feedback → _finish_trial 触发 consumer
    for _ in range(window.stimulus_frames):
        window._on_frame()
    assert window.phase == "feedback"

    window.stop()
    commander.close()

    # 握手 + 一次 forward 50
    assert fake_tello.received[:2] == ["command", "forward 50"]
    # 后续不再有 command 重发
    assert fake_tello.received.count("command") == 1
