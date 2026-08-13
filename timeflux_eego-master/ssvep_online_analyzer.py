import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
try:
    from scipy.signal import filtfilt, iirnotch
except ImportError:
    filtfilt = iirnotch = None


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# 单一来源：所有支持的后端名字、默认后端、校验函数。
# 2026-08-13 决策：用户可在启动页选 fbscca / scca / harmonic_power。
# 默认 scca：保持仓库历史默认值（参见 e2495a1 / c3a5eb3 / e5658bd
# commit 都是 "scca"），用户启动后可在 SelectionPage 切到 fbscca
# （对谐波更鲁棒）或 harmonic_power（无 MetaBCI 时的回退方案）。
SUPPORTED_BACKENDS = ("fbscca", "scca", "harmonic_power")
DEFAULT_BACKEND = "scca"


def validate_backend(name):
    """校验后端名字；合法返回原字符串，不合法抛 ValueError。

    是 SUPPORTED_BACKENDS 的统一入口：eego_online_viewer.ViewerPage.start
    和 ssvep_ch4_paradigm.Ch4ParadigmWindow.__init__ 都 import 这个函数。
    """
    if name not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"未知 backend: {name!r}；可选 {' / '.join(SUPPORTED_BACKENDS)}"
        )
    return name
    sys.path.insert(0, str(REPO_ROOT))

MNE_HOME = REPO_ROOT / ".mne_home"
MNE_HOME.mkdir(exist_ok=True)
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(MNE_HOME))

MPL_CONFIG_DIR = REPO_ROOT / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))


@dataclass
class SSVEPResult:
    label: int
    frequency: float
    confidence: float
    features: np.ndarray
    valid: bool
    reason: str = ""


class OnlineSSVEPAnalyzer:
    """
    Continuous online SSVEP analyzer using MetaBCI's CCA-family algorithms.

    支持两种识别后端（构造参数 backend 切换）：
    - "scca"（默认）：标准 CCA，复现论文 4.3 节算法。参考信号由刺激频率的
      基频+二次谐波正余弦组成（generate_cca_references, n_harmonics=2），
      与多导联脑电做典型相关，取最大相关系数对应的频率。
    - "fbscca"：滤波器组 SCCA（既有行为，参考信号谐波数由 n_harmonics 控制）。

    MetaBCI's marker-driven online examples classify event-aligned windows.
    This class applies the same no-training CCA idea to the latest sliding
    window, which is suitable for a simple real-time viewer before stimulus
    markers are integrated.
    """

    def __init__(
        self,
        sampling_rate: int,
        frequencies=None,
        window_seconds: float = 1.0,#每次识别使用最近1秒脑电数据
        update_seconds: float = 0.2,#每隔0.2秒更新一次识别结果
        target_srate: int = 256,#重采样
        n_harmonics: int = 5,
        backend: str = DEFAULT_BACKEND,#识别后端：默认 fbscca（对谐波更鲁棒）；可选 scca / harmonic_power
        allow_fallback: bool = False,
    ):
        self.sampling_rate = int(sampling_rate)
        self.target_srate = int(min(target_srate, sampling_rate))
        self.frequencies = np.asarray(
            frequencies if frequencies is not None else np.arange(8.0, 16.0, 0.4),
            dtype=np.float64,
        )
        self.window_seconds = float(window_seconds)
        self.update_samples = max(1, int(update_seconds * self.sampling_rate))
        self.window_samples = max(8, int(self.window_seconds * self.sampling_rate))
        self.target_samples = max(8, int(self.window_seconds * self.target_srate))
        self.n_harmonics = int(n_harmonics)
        backend = validate_backend(str(backend).lower())
        self.requested_backend = backend
        self.allow_fallback = bool(allow_fallback)
        self.buffer: Optional[np.ndarray] = None
        self.samples_since_prediction = 0
        self.backend = ""
        self.backend_error = ""

        self.estimator = self._build_estimator()

    def update(self, data_uv) -> Optional[SSVEPResult]:
        data = np.asarray(data_uv, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0:
            return None

        data = data[np.all(np.isfinite(data), axis=1)]
        if data.size == 0:
            return None

        if self.buffer is None:
            self.buffer = data[-self.window_samples:]
        else:
            self.buffer = np.vstack((self.buffer, data))[-self.window_samples:]

        self.samples_since_prediction += data.shape[0]
        if self.buffer.shape[0] < self.window_samples:
            return SSVEPResult(0, 0.0, 0.0, np.array([]), False, "collecting window")
        if self.samples_since_prediction < self.update_samples:
            return None

        self.samples_since_prediction = 0
        return self._predict(self.buffer)

    def reset(self):
        """Discard pre-stimulus samples before starting a new trial."""
        self.buffer = None
        self.samples_since_prediction = 0

    def _build_estimator(self):
        if self.requested_backend == "harmonic_power":
            self.backend = "numpy_harmonic_power"
            return None

        try:
            from metabci.brainda.algorithms.decomposition.cca import FBSCCA, SCCA
            from metabci.brainda.algorithms.decomposition.base import (
                generate_cca_references,
                generate_filterbank,
            )
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    "MetaBCI CCA backend is required but could not be imported. "
                    f"Original import error: {exc}. "
                    f"Python executable: {sys.executable}. "
                    "Install/configure MetaBCI and its dependencies, or pass "
                    "allow_fallback=True to use the local harmonic-power fallback."
                ) from exc
            self.backend = "numpy_harmonic_power"
            self.backend_error = str(exc)
            return None

        if self.requested_backend == "scca":
            # 标准 CCA（论文 4.3 节）：参考信号为基频+二次谐波的正余弦
            references = generate_cca_references(
                self.frequencies,
                srate=self.target_srate,
                T=self.window_seconds,
                n_harmonics=2,
            )
            estimator = SCCA(n_components=1, n_jobs=1)
            fit_placeholder = np.zeros((1, 1, self.target_samples), dtype=np.float64)
            estimator.fit(X=fit_placeholder, Yf=references)
            self.backend = "metabci_scca"
            return estimator

        # FBSCCA 路径（既有行为，保持不变）
        high = min(88.0, self.target_srate / 2.0 - 5.0)
        passbands = []
        stopbands = []
        for low in [6.0, 14.0, 22.0, 30.0, 38.0]:
            if low + 4.0 >= high:
                continue
            passbands.append([low, high])
            stopbands.append([max(1.0, low - 2.0), min(high + 2.0, self.target_srate / 2.0 - 1.0)])

        if not passbands:
            raise ValueError("Sampling rate is too low for SSVEP filter-bank analysis")

        filterweights = np.arange(1, len(passbands) + 1, dtype=np.float64) ** (-1.25) + 0.25
        filterbank = generate_filterbank(passbands, stopbands, self.target_srate)
        references = generate_cca_references(
            self.frequencies,
            srate=self.target_srate,
            T=self.window_seconds,
            n_harmonics=self.n_harmonics,
        )
        estimator = FBSCCA(
            filterbank=filterbank,
            n_components=1,
            filterweights=filterweights,
            n_jobs=1,
        )
        fit_placeholder = np.zeros((1, 1, self.target_samples), dtype=np.float64)
        estimator.fit(X=fit_placeholder, Yf=references)
        self.backend = "metabci_fbscca"
        return estimator

    def _predict(self, window_uv: np.ndarray) -> SSVEPResult:
        x = self._remove_powerline(window_uv).T
        x = x - np.mean(x, axis=-1, keepdims=True)
        x = x / max(float(np.std(x)), 1e-8)

        if self.sampling_rate != self.target_srate:
            x = self._resample(x)

        if x.shape[-1] > self.target_samples:
            x = x[..., -self.target_samples:]
        elif x.shape[-1] < self.target_samples:
            pad = self.target_samples - x.shape[-1]
            x = np.pad(x, ((0, 0), (pad, 0)), mode="edge")

        if self.backend == "numpy_harmonic_power":
            return self._predict_harmonic_power(x)

        # metabci_scca 与 metabci_fbscca 的 transform 都返回每个频率的相关系数特征
        trial = x[np.newaxis, :, :]
        features = np.asarray(self.estimator.transform(trial))[0]
        return self._result_from_features(features)

    def _remove_powerline(self, data: np.ndarray) -> np.ndarray:
        if filtfilt is None or self.sampling_rate <= 104:
            return data
        filtered = np.asarray(data, dtype=np.float64)
        nyquist = self.sampling_rate / 2.0
        for frequency in (50.0, 100.0):
            if frequency >= nyquist - 1.0:
                continue
            b, a = iirnotch(frequency, 30.0, fs=self.sampling_rate)
            filtered = filtfilt(b, a, filtered, axis=0)
        return filtered

    def _resample(self, x: np.ndarray) -> np.ndarray:
        old_n = x.shape[-1]
        new_n = max(8, int(round(old_n * self.target_srate / self.sampling_rate)))
        old_t = np.linspace(0.0, 1.0, old_n, endpoint=False)
        new_t = np.linspace(0.0, 1.0, new_n, endpoint=False)
        return np.vstack([np.interp(new_t, old_t, channel) for channel in x])

    def _predict_harmonic_power(self, x: np.ndarray) -> SSVEPResult:
        window = np.hanning(x.shape[-1])
        spectrum = np.fft.rfft(x * window, axis=-1)
        freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / self.target_srate)
        power = np.mean(np.abs(spectrum) ** 2, axis=0)

        features = []
        for freq in self.frequencies:
            score = 0.0
            for harmonic in range(1, self.n_harmonics + 1):
                target = freq * harmonic
                if target >= freqs[-1]:
                    continue
                index = int(np.argmin(np.abs(freqs - target)))
                weight = 1.0 / harmonic
                score += weight * float(power[index])
            features.append(score)

        features = np.asarray(features, dtype=np.float64)
        if np.max(features) > 0:
            features = features / np.max(features)
        result = self._result_from_features(features)
        if self.backend_error:
            result.reason = f"fallback backend: {self.backend_error}"
        return result

    def _result_from_features(self, features: np.ndarray) -> SSVEPResult:
        best_index = int(np.argmax(features))
        sorted_features = np.sort(features)
        best = float(sorted_features[-1])
        second = float(sorted_features[-2]) if sorted_features.size > 1 else 0.0
        confidence = float(np.clip(best - second, 0.0, 1.0))

        return SSVEPResult(
            label=best_index + 1,
            frequency=float(self.frequencies[best_index]),
            confidence=confidence,
            features=features,
            valid=True,
        )


class MultiAlgorithmSSVEPAnalyzer:
    """并行运行多个 SSVEP 识别后端，用于在线算法对比。

    每个后端拥有独立的缓冲区和 OnlineSSVEPAnalyzer 实例；update() 把同一段
    EEG 数据同时喂给所有启用的后端，返回 ``{backend: SSVEPResult}``。
    """

    DEFAULT_BACKENDS = ("scca", "fbscca", "harmonic_power")

    def __init__(
        self,
        sampling_rate: int,
        frequencies=None,
        window_seconds: float = 1.0,
        update_seconds: float = 0.2,
        target_srate: int = 256,
        n_harmonics: int = 5,
        backends=None,
    ):
        if backends is None:
            backends = list(self.DEFAULT_BACKENDS)
        self.backends = list(backends)
        self.analyzers = {}
        self.window_seconds = float(window_seconds)
        for backend in self.backends:
            self.analyzers[backend] = OnlineSSVEPAnalyzer(
                sampling_rate=sampling_rate,
                frequencies=frequencies,
                window_seconds=window_seconds,
                update_seconds=update_seconds,
                target_srate=target_srate,
                n_harmonics=n_harmonics,
                backend=backend,
                allow_fallback=False,
            )

    def update(self, data_uv):
        results = {}
        for backend, analyzer in self.analyzers.items():
            result = analyzer.update(data_uv)
            if result is not None:
                results[backend] = result
        return results

    def reset(self):
        for analyzer in self.analyzers.values():
            analyzer.reset()
