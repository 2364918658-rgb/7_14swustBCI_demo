# 05 — EEGO 实机在线闭环

**What to build:** 把工单 04 的闭环接到 EEGO 实机采集（9 导：PZ、PO5、PO3、POZ、PO4、PO6、O1、OZ、O2），用户本人完成至少一个在线 block（8 目标），验证真人在线性能。

**Blocked by:** 04 — 采样正弦刺激界面 + 模拟源闭环

**Status:** ready-for-agent

- [ ] 实机数据通过现有 EegoSource 进入同一套流程，无需改闭环代码
- [ ] 完成至少一个在线 block 并记录每 trial 的识别结果
- [ ] 2 s 窗在线正确率 ≥ 80%
- [ ] 若未达标：先切 3 s 窗复测（论文内手段）；仍不达标则记录数据留待排查，不擅自拉大频率间隔
