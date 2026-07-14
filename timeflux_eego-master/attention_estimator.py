from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class AttentionResult:
    score: float
    confidence: float
    features: Dict[str, float]
    valid: bool
    reason: str = ""


class SingleChannelAttentionEstimator:
    """
    Estimate a coarse attention score from one frontal EEG channel.

    This is a pragmatic online feature estimator, not a clinically validated
    attention model. It uses beta power relative to theta and alpha power, then
    normalizes the ratio against a slowly learned personal baseline.
    """

    def __init__(
        self,
        sampling_rate: int,
        window_seconds: float = 3.0,
        min_seconds: float = 1.5,
        artifact_peak_to_peak_uv: float = 250.0,
    ):
        self.sampling_rate = int(sampling_rate)
        self.window_samples = max(8, int(window_seconds * sampling_rate))
        self.min_samples = max(8, int(min_seconds * sampling_rate))
        self.artifact_peak_to_peak_uv = artifact_peak_to_peak_uv
        self.samples = np.empty(0, dtype=np.float64)
        self.baseline_mean: Optional[float] = None
        self.baseline_var: float = 1.0
        self.last_score: Optional[float] = None

    def update(self, samples_uv) -> AttentionResult:
        new_samples = np.asarray(samples_uv, dtype=np.float64).reshape(-1)
        if new_samples.size == 0:
            return self._empty("waiting for samples")

        new_samples = new_samples[np.isfinite(new_samples)]
        if new_samples.size == 0:
            return self._empty("samples are not finite")

        self.samples = np.concatenate((self.samples, new_samples))[-self.window_samples:]
        if self.samples.size < self.min_samples:
            return self._empty("collecting baseline")

        signal = self.samples - np.median(self.samples)
        peak_to_peak = float(np.ptp(signal))
        if peak_to_peak > self.artifact_peak_to_peak_uv:
            score = self.last_score if self.last_score is not None else 0.0
            return AttentionResult(
                score=score,
                confidence=0.2,
                features={"peak_to_peak_uv": peak_to_peak},
                valid=False,
                reason="artifact or poor contact",
            )

        powers = self._band_powers(signal)
        theta = powers["theta"]
        alpha = powers["alpha"]
        beta = powers["beta"]
        total = powers["total"]

        ratio = beta / max(theta + alpha, 1e-12)
        log_ratio = float(np.log(ratio + 1e-12))
        self._update_baseline(log_ratio)

        std = max(float(np.sqrt(self.baseline_var)), 0.15)
        z_score = (log_ratio - float(self.baseline_mean)) / std
        score = 100.0 / (1.0 + np.exp(-1.2 * z_score))
        score = float(np.clip(score, 0.0, 100.0))

        self.last_score = score
        confidence = self._confidence(total, peak_to_peak)
        features = {
            "theta_power": theta,
            "alpha_power": alpha,
            "beta_power": beta,
            "total_power": total,
            "attention_ratio": ratio,
            "log_ratio": log_ratio,
            "baseline": float(self.baseline_mean),
            "peak_to_peak_uv": peak_to_peak,
        }
        return AttentionResult(score=score, confidence=confidence, features=features, valid=True)

    def _empty(self, reason: str) -> AttentionResult:
        score = self.last_score if self.last_score is not None else 0.0
        return AttentionResult(score=score, confidence=0.0, features={}, valid=False, reason=reason)

    def _band_powers(self, signal: np.ndarray) -> Dict[str, float]:
        if signal.size < 8:
            return {"theta": 0.0, "alpha": 0.0, "beta": 0.0, "total": 0.0}

        window = np.hanning(signal.size)
        spectrum = np.fft.rfft(signal * window)
        freqs = np.fft.rfftfreq(signal.size, d=1.0 / self.sampling_rate)
        power = (np.abs(spectrum) ** 2) / max(np.sum(window ** 2), 1e-12)

        def band_power(low: float, high: float) -> float:
            mask = (freqs >= low) & (freqs < high)
            if not np.any(mask):
                return 0.0
            band_power_values = power[mask]
            band_freqs = freqs[mask]
            if hasattr(np, "trapezoid"):
                return float(np.trapezoid(band_power_values, band_freqs))
            return float(np.sum(np.diff(band_freqs) * (band_power_values[:-1] + band_power_values[1:]) / 2.0))

        return {
            "theta": band_power(4.0, 8.0),
            "alpha": band_power(8.0, 13.0),
            "beta": band_power(13.0, 30.0),
            "total": band_power(1.0, 45.0),
        }

    def _update_baseline(self, value: float):
        if self.baseline_mean is None:
            self.baseline_mean = value
            self.baseline_var = 1.0
            return

        alpha = 0.02
        delta = value - self.baseline_mean
        self.baseline_mean += alpha * delta
        self.baseline_var = (1.0 - alpha) * (self.baseline_var + alpha * delta * delta)

    def _confidence(self, total_power: float, peak_to_peak: float) -> float:
        if total_power <= 1e-9:
            return 0.1
        artifact_penalty = np.clip(peak_to_peak / self.artifact_peak_to_peak_uv, 0.0, 1.0)
        return float(np.clip(1.0 - 0.7 * artifact_penalty, 0.1, 1.0))
