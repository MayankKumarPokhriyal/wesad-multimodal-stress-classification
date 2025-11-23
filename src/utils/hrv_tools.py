"""Heart-rate variability helper utilities."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.signal import find_peaks


def detect_peaks(
	signal: np.ndarray,
	sampling_rate: int,
	min_distance_seconds: float = 0.35,
	prominence_factor: float = 0.5,
) -> np.ndarray:
	"""Detect peaks in an ECG or BVP signal using prominence-based thresholding."""

	if signal.ndim != 1:
		raise ValueError("Signal must be one-dimensional for peak detection")

	centered = signal - np.mean(signal)
	distance = max(int(min_distance_seconds * sampling_rate), 1)
	prominence = prominence_factor * np.std(centered)
	peaks, _ = find_peaks(centered, distance=distance, prominence=prominence)
	return peaks


def compute_rr_intervals(peaks: np.ndarray, sampling_rate: int) -> np.ndarray:
	"""Compute RR intervals (seconds) from detected peak indices."""

	if len(peaks) < 2:
		return np.array([], dtype=np.float32)
	rr_samples = np.diff(peaks)
	rr_intervals = rr_samples / float(sampling_rate)
	return rr_intervals.astype(np.float32)


def compute_time_domain_hrv(
	signal: np.ndarray,
	sampling_rate: int,
) -> Dict[str, float]:
	"""Compute basic time-domain HRV metrics for ECG/BVP windows."""

	peaks = detect_peaks(signal, sampling_rate)
	rr_intervals = compute_rr_intervals(peaks, sampling_rate)
	if rr_intervals.size == 0:
		return {
			"mean_rr": float("nan"),
			"rmssd": float("nan"),
			"sdnn": float("nan"),
			"pnn50": float("nan"),
		}

	diff_rr = np.diff(rr_intervals)
	rmssd = np.sqrt(np.mean(diff_rr**2)) if diff_rr.size else float("nan")
	pnn50 = np.mean(np.abs(diff_rr) > 0.05) if diff_rr.size else float("nan")

	return {
		"mean_rr": float(np.mean(rr_intervals)),
		"rmssd": float(rmssd),
		"sdnn": float(np.std(rr_intervals, ddof=1)),
		"pnn50": float(pnn50),
	}
