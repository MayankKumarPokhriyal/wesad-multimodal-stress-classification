"""Metric utilities for stress classification experiments."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn import metrics
from sklearn.preprocessing import label_binarize


def accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
	"""Compute classification accuracy."""

	return metrics.accuracy_score(y_true, y_pred)


def precision_recall_f1(
	y_true: Iterable[int], y_pred: Iterable[int], average: str = "macro"
) -> Dict[str, float]:
	"""Return precision, recall, and F1 metrics."""

	precision, recall, f1, _ = metrics.precision_recall_fscore_support(
		y_true, y_pred, average=average, zero_division=0
	)
	return {"precision": precision, "recall": recall, "f1": f1}


def confusion_matrix(
	y_true: Iterable[int], y_pred: Iterable[int], labels: Optional[List[int]] = None
) -> np.ndarray:
	"""Compute a confusion matrix."""

	return metrics.confusion_matrix(y_true, y_pred, labels=labels)


def roc_auc_per_class(
	y_true: np.ndarray, y_proba: np.ndarray, labels: Optional[List[int]] = None
) -> Dict[int, float]:
	"""Compute ROC-AUC for each class given probability predictions."""

	if labels is None:
		labels = sorted(np.unique(y_true))
	y_true_one_hot = label_binarize(y_true, classes=labels)
	auc_scores: Dict[int, float] = {}
	for idx, label in enumerate(labels):
		try:
			auc_scores[label] = metrics.roc_auc_score(y_true_one_hot[:, idx], y_proba[:, idx])
		except ValueError:
			auc_scores[label] = float("nan")
	return auc_scores


def compute_classification_metrics(
	y_true: np.ndarray,
	y_pred: np.ndarray,
	y_proba: Optional[np.ndarray] = None,
	labels: Optional[List[int]] = None,
) -> Dict[str, float]:
	"""Aggregate common metrics into a single dictionary."""

	metrics_dict: Dict[str, float] = {
		"accuracy": accuracy(y_true, y_pred),
	}
	prf = precision_recall_f1(y_true, y_pred, average="macro")
	metrics_dict.update(prf)

	if y_proba is not None:
		auc_scores = roc_auc_per_class(y_true, y_proba, labels)
		for label, score in auc_scores.items():
			metrics_dict[f"roc_auc_class_{label}"] = score

	return metrics_dict


def format_metrics(metrics_dict: Dict[str, float]) -> str:
	"""Generate a human-readable string summarising metrics."""

	parts = [f"{key}: {value:.4f}" for key, value in sorted(metrics_dict.items())]
	return ", ".join(parts)
