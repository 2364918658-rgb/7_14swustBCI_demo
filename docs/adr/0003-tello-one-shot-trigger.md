# ADR-0003：Tello 无人机一次性触发与范式 sink 接口

## Status

Accepted

## Context

2026-08-10 张杨松指导提出：在线 SSVEP 识别结果 A~H 应映射为 Tello 无人机指令（A=起飞、B=降落、C=前50 … H=降30），每 trial 识别成功即发一条指令。需要：

1. 控制端自写，不引入额外 SDK；
2. 范式只依赖一个轻量"指令消费者"接口，默认空操作，不耦合 Tello；
3. 发送失败不得炸掉正在运行的范式或 EEG 记录。

## Decision

1. 新增 `timeflux_eego-master/tello_commander.py`：
   - 通过原生 socket UDP `192.168.10.1:8889` 与 Tello SDK 通信；
   - 先发送 `command` 进入 SDK 模式，再按映射表发送单条指令；
   - 提供 `on_trial_result(result)` 作为范式 consumer 接口，失败静默返回 `False`。
2. `Ch4ParadigmWindow` 新增 `command_consumer` 构造参数，默认 `None`；`_finish_trial` 中在 `on_trial_result` 回调之后调用 `command_consumer.on_trial_result(...)`，异常捕获并记录 warning。
3. 指令映射固定为 Grill 决策表：A=takeoff、B=land、C=forward 50、D=back 50、E=left 50、F=right 50、G=up 30、H=down 30。

## Consequences

- 范式与 Tello 之间通过 `command_consumer` 解耦；离线测试、模拟联调可传入假 consumer。
- 发送失败不会中断 EEG 采集或范式状态机。
- 实飞前需确认：Tello 已连 WiFi、电量充足、空间无障碍。
- 当前 viewer 宿主模式启动范式时未默认挂载 TelloCommander；实机实验需要时可在 `_launch_ssvep_paradigm` 中显式传入。
