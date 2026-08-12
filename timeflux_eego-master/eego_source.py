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

# ANT Neuro waveguard original CA-208 的 eego Ref 1-64 物理输入顺序。
# 来源：ANT Neuro《eego amplifier EE-22x》CA-208 通道对照表。
# CPz 和 AFz 分别是帽子的参考与地，不占用 Ref 1-64 数据通道。
# 此表与 eego_online_viewer 共用，勿另起副本。
CHANNELS_64 = [
    "FP1", "FPZ", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6", "M1", "T7", "C3", "CZ",
    "C4", "T8", "M2", "CP5", "CP1", "CP2", "CP6", "P7",
    "P3", "PZ", "P4", "P8", "POZ", "O1", "O2", "EOG",
    "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6",
    "FC3", "FCZ", "FC4", "C5", "C1", "C2", "C6", "CP3",
    "CP4", "P5", "P1", "P2", "P6", "PO5", "PO3", "PO4",
    "PO6", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "OZ",
]


def build_reference_mask_names(selected_channels):
    """Build the 64-slot SDK mask-name list in CA-208 Ref order."""
    selected = {str(name).strip().upper() for name in selected_channels}
    layout = {name.upper() for name in CHANNELS_64}
    unknown = sorted(selected - layout)
    if unknown:
        raise ValueError(f"CA-208 布局中不存在通道: {', '.join(unknown)}")
    return [name if name.upper() in selected else None for name in CHANNELS_64]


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
