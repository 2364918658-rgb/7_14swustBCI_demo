# 03 — 在线分析器扩展：标准 CCA 路径

**What to build:** 在现有 OnlineSSVEPAnalyzer 上增加标准 CCA（SCCA）识别路径，与现有 FBSCCA 路径可切换。参考信号由基频与二次谐波的正余弦组成（对齐论文 4.3 节）。用含已知频率的合成脑电数据验证两条路径都能正确识别。

**Blocked by:** None — can start immediately

**Status:** ready-for-agent

- [ ] 分析器支持标准 CCA 路径，参考信号含基频+二次谐波正余弦
- [ ] CCA 与 FBSCCA 路径可通过参数切换，默认 CCA
- [ ] 合成数据（已知频率+噪声）上两条路径都能输出正确频率
- [ ] 0.2 Hz 间隔的相邻频率在 2 s 窗合成数据上可被区分
- [ ] 现有 FBSCCA 行为不被破坏
