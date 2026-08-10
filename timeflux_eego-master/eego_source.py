# -*- coding: utf-8 -*-
"""EEGO 放大器数据源（供各 SSVEP 范式脚本共用的 importable 模块）。

旧范式 ssvep_paradigm_online(1).py 文件名含括号无法 import，
新代码统一从这里取 EegoSource，避免第三份复制。

通道映射：eego.glue 的 pybind 层在 Windows 真机上不传出真实电极名，
只暴露 ref_0..ref_N 占位名（见 CONTEXT.md「占位通道名」）。
因此 get_default_config(names=...) 的名字过滤不可靠，统一开全 64 导
掩码，再按 CHANNELS_64 的物理通道顺序做位置切片。
"""

SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# ANT eego64 标准物理通道顺序（与 eego_online_viewer 共用，勿另起副本）。
CHANNELS_64 = [
    "FP1", "FPZ", "FP2",
    "AF3", "AF4",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "O1", "OZ", "O2",
    "CB1", "CB2", "M1", "M2",
]


def resolve_channel_indices(reference_names, requested):
    """把请求的通道名解析为设备数据列索引。

    reference_names 为真实电极名时走严格名校验；为 ref_N 占位名时
    按 CHANNELS_64 物理顺序做位置映射。其余情况抛 ValueError。
    """
    normalized_indices = {}
    for index, name in enumerate(reference_names):
        key = name.strip().upper()
        if key in normalized_indices:
            raise ValueError(f"设备返回了重复的参考通道名: {name}")
        normalized_indices[key] = index

    wanted = [name.strip().upper() for name in requested]
    if all(name in normalized_indices for name in wanted):
        return [normalized_indices[name] for name in wanted]

    if not all(name.strip().lower().startswith("ref_") for name in reference_names):
        missing = [name for name in requested if name.strip().upper() not in normalized_indices]
        visible_names = ", ".join(reference_names) or "未提供可识别的通道名"
        raise ValueError(
            "无法验证 EEG 通道映射。"
            f"缺少: {', '.join(missing)}。设备返回: {visible_names}"
        )
    if len(reference_names) > len(CHANNELS_64):
        raise ValueError(
            f"设备参考通道数 ({len(reference_names)}) 超过内置 eego64 "
            "布局，无法做位置映射"
        )
    layout = [name.upper() for name in CHANNELS_64[: len(reference_names)]]
    missing = [name for name in wanted if name not in layout]
    if missing:
        raise ValueError(
            f"内置 eego64 布局中不存在通道: {', '.join(missing)}"
        )
    positional = [layout.index(name) for name in wanted]
    print(
        "设备仅返回占位通道名 (ref_N)，按 eego64 标准布局做位置映射: "
        + ", ".join(f"{ch}->ref_{idx}" for ch, idx in zip(wanted, positional))
    )
    return positional


class EegoSource:
    """EEGO 放大器数据源（沿用 eego_record.EegoDriver，接口与旧流程一致）。"""

    def __init__(self, sampling_rate, reference_range):
        from eego_record import EegoDriver

        self.channels = SSVEP_CHANNELS
        self.driver = EegoDriver(
            sampling_rate=sampling_rate,
            # 名字过滤在 ref_N 占位名设备上不可靠，开全掩码再位置切片
            reference_channels=None,
            reference_range=reference_range,
            bipolar_channels=[],
            buffer_size=max(sampling_rate * 10, 4096),
        )
        self.channel_indices = resolve_channel_indices(
            self.driver.reference_channel_names, self.channels
        )

    def read(self):
        eeg_data, _ = self.driver.get_data()
        if eeg_data is None or eeg_data.shape[0] == 0:
            return None
        if eeg_data.shape[1] <= max(self.channel_indices):
            raise RuntimeError("设备数据列数少于已验证的 EEG 通道映射")
        return eeg_data[:, self.channel_indices] * 1e6
