# 第4章范式以宿主模式集成进 viewer，旧内置范式留代码不留入口

viewer 的「SSVEP 范式」按钮原来启动 viewer 自带的 IntegratedSSVEPParadigmWindow（另一套刺激时序与分析），与工单 04 交付的 `ssvep_ch4_paradigm.py`（第4章采样正弦编码闭环）并存，用户实机时点错入口、看到两套频率集不同的预测，造成混淆。决定：按钮改为以宿主模式启动第4章范式——范式窗口通过数据分接吃 viewer 的采集流（eego SDK 单客户端，不能再开设备），范式自带分析器，viewer 实时分析在范式窗口存活期间暂停、关窗自动恢复；范式事件沿用 paradigm_label 编码（刺激期 201~208，其余 0）写入 viewer 记录，供工单 06 离线分析。旧范式窗口代码保留在仓库中但从界面不可达（它的标签记录能力已并入第4章范式），待工单 05/06 验收后再删。

## Considered Options

- 两范式并存、各开一个按钮——已证明会让用户点错，否掉。
- 范式窗口自己开 EegoSource——eego SDK 单客户端，与 viewer 采集冲突，物理上不可行。
- 删除旧范式代码——验收前留作对照，缓删。

## Consequences

- `Ch4ParadigmWindow` 新增 `external_source` / `external_simulated` 参数（宿主模式）；独立运行模式（`python ssvep_ch4_paradigm.py`）行为不变。
- viewer 模拟源采集 + 第4章范式 = 识别率随机水平（模拟噪声与 cue 目标无同步），该路径仅用于验证链路，范式顶栏会挂提示。
