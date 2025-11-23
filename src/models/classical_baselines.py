"""Classical machine-learning baselines for WESAD stress classification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.utils import metrics as metrics_utils
from src.utils import hrv_tools


def load_processed_windows(processed_dir: str | Path, split: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
	"""Load windowed data stored as NPZ archives."""

	archive_path = Path(processed_dir) / f"{split}_data.npz"
	if not archive_path.exists():
		raise FileNotFoundError(f"Processed split not found: {archive_path}")
	archive = np.load(archive_path, allow_pickle=True)
	windows = archive["X"].astype(np.float32)
	labels = archive["y"].astype(np.int64)
	channel_names = archive["channel_names"].astype(str)
	sampling_rate = int(archive.get("sampling_rate", np.asarray([0]))[0]) or 64
	return windows, labels, channel_names, sampling_rate


def _channel_statistics(values: np.ndarray) -> Dict[str, float]:
	"""Compute descriptive statistics used as baseline features."""

	return {
		"mean": float(np.mean(values)),
		"std": float(np.std(values)),
		"min": float(np.min(values)),
		"max": float(np.max(values)),
		"median": float(np.median(values)),
		"iqr": float(np.subtract(*np.percentile(values, [75, 25]))),
		"energy": float(np.mean(values**2)),
		"skew": float(stats.skew(values)),
		"kurtosis": float(stats.kurtosis(values)),
	}


def extract_features(
	windows: np.ndarray,
	channel_names: Iterable[str],
	sampling_rate: int,
) -> pd.DataFrame:
	"""Extract statistical and optional HRV features from windows."""

	feature_rows = []
	channel_names = list(channel_names)

	for window in windows:
		feature_dict: Dict[str, float] = {}
		for channel_idx, channel_name in enumerate(channel_names):
			series = window[:, channel_idx]
			stats_dict = _channel_statistics(series)
			for key, value in stats_dict.items():
				feature_dict[f"{channel_name}_{key}"] = value

			if any(keyword in channel_name.lower() for keyword in ("ecg", "bvp")):
				hrv_metrics = hrv_tools.compute_time_domain_hrv(series, sampling_rate)
				for key, value in hrv_metrics.items():
					feature_dict[f"{channel_name}_{key}"] = value

		feature_rows.append(feature_dict)

	return pd.DataFrame(feature_rows)


def evaluate_predictions(
	y_true: np.ndarray,
	y_pred: np.ndarray,
	y_proba: np.ndarray | None = None,
) -> Dict[str, float]:
	"""Compute evaluation metrics for predictions."""

	return metrics_utils.compute_classification_metrics(y_true, y_pred, y_proba=y_proba)


def train_logistic_regression(
	X: np.ndarray, y: np.ndarray
) -> Tuple[Pipeline, Dict[str, float]]:
	"""Train a logistic regression baseline."""

	pipeline = Pipeline(
		steps=[
			("scaler", StandardScaler()),
			(
				"model",
				LogisticRegression(
					multi_class="multinomial", solver="lbfgs", max_iter=500
				),
			),
		]
	)
	pipeline.fit(X, y)
	predictions = pipeline.predict(X)
	probabilities = pipeline.predict_proba(X)
	metrics = evaluate_predictions(y, predictions, probabilities)
	return pipeline, metrics


def train_random_forest(
	X: np.ndarray, y: np.ndarray
) -> Tuple[RandomForestClassifier, Dict[str, float]]:
	"""Train a random forest classifier."""

	model = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, class_weight="balanced")
	model.fit(X, y)
	predictions = model.predict(X)
	probabilities = None
	if hasattr(model, "predict_proba"):
		probabilities = model.predict_proba(X)
	metrics = evaluate_predictions(y, predictions, probabilities)
	return model, metrics


def train_svm(X: np.ndarray, y: np.ndarray) -> Tuple[Pipeline, Dict[str, float]]:
	"""Train a support vector machine classifier."""

	pipeline = Pipeline(
		steps=[
			("scaler", StandardScaler()),
			("model", SVC(kernel="rbf", probability=True, class_weight="balanced")),
		]
	)
	pipeline.fit(X, y)
	predictions = pipeline.predict(X)
	probabilities = pipeline.predict_proba(X)
	metrics = evaluate_predictions(y, predictions, probabilities)
	return pipeline, metrics


def run_baseline_example(processed_dir: str | Path, split: str = "train") -> None:
	"""Example usage to train and evaluate classical baselines."""

	windows, labels, channel_names, sampling_rate = load_processed_windows(processed_dir, split)
	feature_frame = extract_features(windows, channel_names, sampling_rate)
	X = feature_frame.to_numpy(dtype=np.float32)
	y = labels

	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=0.2, stratify=y, random_state=42
	)

	baselines = {
		"logistic_regression": train_logistic_regression,
		"random_forest": train_random_forest,
		"svm": train_svm,
	}

	for name, trainer in baselines.items():
		model, metrics = trainer(X_train, y_train)
		preds = model.predict(X_val)
		proba = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
		val_metrics = evaluate_predictions(y_val, preds, proba)
		print(f"\nBaseline: {name}")
		print("Train metrics:")
		for key, value in metrics.items():
			print(f"  {key}: {value:.4f}")
		print("Validation metrics:")
		for key, value in val_metrics.items():
			print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
	run_baseline_example(Path("data/processed"))
