# -*- coding: utf-8 -*-
"""工单 ch4-02：Wang2016 离线复现——SCCA / FBSCCA 正确率-窗长曲线。

在 Wang2016（清华 Benchmark，40 目标、8~15.8 Hz、35 受试者、64 导）上，
用后顶枕区 9 导联，分别用标准 CCA（SCCA，主线）与滤波器组 CCA（FBSCCA，对照）
做 SSVEP 频率识别，输出 1~5 s 识别窗长下的正确率对比表格，并保存
正确率-窗长曲线图（对应论文图 4.12 的离线分析）。

用法示例（在 worktree 根目录下）：
    PYTHONPATH=. python demos/wang2016_scca_fbscca_offline.py --subjects 1
    PYTHONPATH=. python demos/wang2016_scca_fbscca_offline.py --subjects 35
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # 无界面环境下也能保存图片
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import sosfiltfilt

from metabci.brainda.datasets import Wang2016
from metabci.brainda.paradigms import SSVEP
from metabci.brainda.algorithms.decomposition import (
    SCCA,
    FBSCCA,
    generate_filterbank,
    generate_cca_references,
)

# 后顶枕区 9 导联（Wang2016 实际导联名，与数据集 _CHANNELS 一致）
OCCIPITAL_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# 刺激到视觉响应之间约有 140 ms 延迟（论文常用取值）
VISUAL_DELAY = 0.14

SRATE = 250  # Wang2016 数据已降采样到 250 Hz
N_BANDS = 3  # 滤波器组子带数
N_HARMONICS = 5  # CCA 参考信号的谐波数

# matplotlib 中文字体（macOS 优先 PingFang SC），并避免负号显示为方块
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Arial Unicode MS",
    "SimHei",
]
plt.rcParams["axes.unicode_minus"] = False


def build_models(srate=SRATE, n_bands=N_BANDS):
    """构建 SCCA 与 FBSCCA 两个识别模型。

    FBSCCA 使用与 demos/ssvep_demo.py 一致的滤波器组：
    第 i 个子带通带 [8i, 90] Hz，阻带 [8i-2, 95] Hz，
    子带权重 w_i = i^(-1.25) + 0.25。
    """
    wp = [[8 * i, 90] for i in range(1, n_bands + 1)]
    ws = [[8 * i - 2, 95] for i in range(1, n_bands + 1)]
    filterbank = generate_filterbank(wp, ws, srate, order=4, rp=1)
    filterweights = np.arange(1, len(filterbank) + 1) ** (-1.25) + 0.25
    models = {
        "SCCA": SCCA(n_components=1, n_jobs=1),
        "FBSCCA": FBSCCA(
            filterbank, n_components=1, filterweights=filterweights, n_jobs=1
        ),
    }
    return models


def evaluate_single_window(X, y, Yf, models):
    """在单一窗长下评估各模型正确率。

    参数
    ----
    X : ndarray, shape (n_trials, n_channels, n_samples)
        已截取到目标窗长、并做过 8~90 Hz 带通的试次数据。
    y : ndarray, shape (n_trials,)
        真实标签（目标序号 0~39）。
    Yf : ndarray, shape (n_classes, 2*n_harmonics, n_samples)
        与 X 等长的正余弦参考信号。
    models : dict[str, estimator]
        待评估的模型字典。

    返回
    ----
    dict[str, float]
        各模型在该窗长下的总体正确率（0~1）。
    """
    accs = {}
    for name, model in models.items():
        # SCCA/FBSCCA 均为免训练方法，fit 仅用于登记参考信号 Yf
        pred = model.fit(X, y, Yf=Yf).predict(X)
        accs[name] = float(np.mean(pred == y))
    return accs


def evaluate_durations(X, y, freqs, durations, srate=SRATE, models=None):
    """对多个识别窗长逐一评估，返回 {模型名: [各窗长正确率]}。"""
    if models is None:
        models = build_models(srate=srate)
    results = {name: [] for name in models}
    for duration in durations:
        n_samples = int(round(srate * duration))
        X_win = X[..., :n_samples]
        # 参考信号必须与数据窗等长
        Yf = generate_cca_references(
            freqs, srate, duration, phases=None, n_harmonics=N_HARMONICS
        )
        accs = evaluate_single_window(X_win, y, Yf, models)
        for name, acc in accs.items():
            results[name].append(acc)
    return results


def load_wang2016_trials(subjects, max_duration, srate=SRATE, delay=VISUAL_DELAY):
    """加载 Wang2016 指定受试者的试次数据（后顶枕 9 导联 + 8~90 Hz 带通）。

    按最大窗长一次性取数，各窗长评估时再从头截取，避免重复 IO。
    """
    dataset = Wang2016()
    events = sorted(list(dataset.events.keys()))
    freqs = [dataset.get_freq(event) for event in events]
    start_pnt = dataset.events[events[0]][1][0]

    paradigm = SSVEP(
        srate=srate,
        channels=OCCIPITAL_CHANNELS,
        intervals=[(start_pnt + delay, start_pnt + delay + max_duration)],
        events=events,
    )

    def data_hook(X, y, meta, caches):
        # 与 ssvep_demo.py 一致：先做 8~90 Hz 带通去除基线与高频噪声
        filterbank = generate_filterbank([[8, 90]], [[6, 95]], srate, order=4, rp=1)
        X = sosfiltfilt(filterbank[0], X, axis=-1)
        return X, y, meta, caches

    paradigm.register_data_hook(data_hook)

    X, y, meta = paradigm.get_data(
        dataset, subjects=list(subjects), return_concat=True, n_jobs=1, verbose=False
    )
    # 去均值，SCCA 内部虽也会去均值，这里保持一致的数据预处理口径
    X = X - np.mean(X, axis=-1, keepdims=True)
    return X, y, meta, freqs


def plot_accuracy_curve(durations, results, subjects, save_path):
    """绘制并保存 SCCA / FBSCCA 正确率-窗长对比曲线。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"SCCA": "o", "FBSCCA": "s"}
    for name, accs in results.items():
        ax.plot(
            durations,
            np.array(accs) * 100,
            marker=markers.get(name, "o"),
            linewidth=2,
            label=name,
        )
    ax.set_xlabel("识别窗长 (s)")
    ax.set_ylabel("正确率 (%)")
    ax.set_title(
        "Wang2016 离线复现：SCCA / FBSCCA 正确率-窗长曲线（受试者数={}）".format(
            len(subjects)
        )
    )
    ax.set_xticks(list(durations))
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def print_result_table(durations, results, subjects):
    """打印正确率对比表格（各窗长 × 各模型），并做 2 s 窗验收检查。"""
    header = "{:<10s}".format("窗长(s)") + "".join(
        "{:>12s}".format(name) for name in results
    )
    print("\n受试者: {}".format(list(subjects)))
    print(header)
    print("-" * len(header))
    for i, d in enumerate(durations):
        row = "{:<10.1f}".format(d) + "".join(
            "{:>11.1f}%".format(accs[i] * 100) for accs in results.values()
        )
        print(row)

    # 验收标准：2 s 窗 SCCA 正确率 >= 70%（S1 为高表现受试者）
    if 2.0 in list(durations) and "SCCA" in results:
        idx = list(durations).index(2.0)
        acc_2s = results["SCCA"][idx]
        verdict = "达标" if acc_2s >= 0.70 else "未达标，需分析原因"
        print("\n2 s 窗 SCCA 正确率: {:.1f}% （验收线 70%，{}）".format(acc_2s * 100, verdict))

    # 趋势检查：正确率应随窗长上升
    for name, accs in results.items():
        trend = "上升" if accs[-1] >= accs[0] else "未上升"
        print("{} 正确率随窗长整体趋势: {}（{:.1f}% -> {:.1f}%）".format(
            name, trend, accs[0] * 100, accs[-1] * 100))


def main():
    parser = argparse.ArgumentParser(
        description="Wang2016 离线复现：SCCA/FBSCCA 正确率-窗长曲线（工单 ch4-02）"
    )
    parser.add_argument(
        "--subjects",
        type=int,
        default=1,
        help="使用前 N 个受试者（1~35），默认 1；全量为 35",
    )
    parser.add_argument("--win-start", type=float, default=1.0, help="起始窗长(s)")
    parser.add_argument("--win-stop", type=float, default=5.0, help="结束窗长(s)")
    parser.add_argument("--win-step", type=float, default=0.5, help="窗长步长(s)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"),
        help="图表与结果保存目录，默认 demos/output/",
    )
    args = parser.parse_args()

    subjects = list(range(1, args.subjects + 1))
    durations = np.arange(args.win_start, args.win_stop + 1e-9, args.win_step)

    print("加载 Wang2016 受试者 {} 的数据...".format(subjects))
    X, y, meta, freqs = load_wang2016_trials(subjects, max_duration=args.win_stop)
    print("共 {} 个试次，单试次长度 {:.2f} s".format(X.shape[0], X.shape[-1] / SRATE))

    results = evaluate_durations(X, y, freqs, durations)

    print_result_table(durations, results, subjects)

    fig_path = os.path.join(args.output_dir, "wang2016_scca_fbscca_acc_curve.png")
    plot_accuracy_curve(durations, results, subjects, fig_path)

    # 同步保存 CSV，便于后续核对与复现
    csv_path = os.path.join(args.output_dir, "wang2016_scca_fbscca_acc.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("窗长(s)," + ",".join(results.keys()) + "\n")
        for i, d in enumerate(durations):
            f.write(
                "{:.1f},".format(d)
                + ",".join("{:.4f}".format(accs[i]) for accs in results.values())
                + "\n"
            )
    print("\n曲线图已保存: {}".format(fig_path))
    print("结果表已保存: {}".format(csv_path))


if __name__ == "__main__":
    main()
