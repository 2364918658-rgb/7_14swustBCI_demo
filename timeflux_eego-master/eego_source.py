# -*- coding: utf-8 -*-
"""EEGO 放大器数据源（供各 SSVEP 范式脚本共用的 importable 模块）。

旧范式 ssvep_paradigm_online(1).py 文件名含括号无法 import，
新代码统一从这里取 EegoSource，避免第三份复制。
"""

SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]


class EegoSource:
    """EEGO 放大器数据源（沿用 eego_record.EegoDriver，接口与旧流程一致）。"""

    def __init__(self, sampling_rate, reference_range):
        from eego_record import EegoDriver

        self.channels = SSVEP_CHANNELS
        self.driver = EegoDriver(
            sampling_rate=sampling_rate,
            reference_channels=SSVEP_CHANNELS,
            reference_range=reference_range,
            bipolar_channels=[],
            buffer_size=max(sampling_rate * 10, 4096),
        )

    def read(self):
        eeg_data, _ = self.driver.get_data()
        if eeg_data is None or eeg_data.shape[0] == 0:
            return None
        return eeg_data[:, : len(self.channels)] * 1e6
