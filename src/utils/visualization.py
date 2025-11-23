"""Plotting helpers for WESAD experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE


def _prepare_directory(output_path: Path) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(
	matrix: np.ndarray,
	class_names: Sequence[str],
	output_path: str | Path,
	normalize: bool = True,
) -> Path:
	"""Plot and save a confusion matrix."""

	matrix = np.asarray(matrix, dtype=float)
	if normalize:
		matrix = matrix / matrix.sum(axis=1, keepdims=True)
		matrix = np.nan_to_num(matrix)

	output_path = Path(output_path)
	_prepare_directory(output_path)

	plt.figure(figsize=(6, 5))
	sns.heatmap(
		matrix,
		annot=True,
		fmt=".2f",
		xticklabels=class_names,
		yticklabels=class_names,
		cmap="Blues",
	)
	plt.ylabel("True label")
	plt.xlabel("Predicted label")
	plt.tight_layout()
	plt.savefig(output_path, dpi=300)
	plt.close()
	return output_path


def plot_training_curves(
	history: Dict[str, Iterable[float]],
	output_path: str | Path,
) -> Path:
	"""Plot training and validation loss/accuracy across epochs."""

	output_path = Path(output_path)
	_prepare_directory(output_path)

	epochs = range(1, len(next(iter(history.values()))) + 1)
	plt.figure(figsize=(8, 5))

	if "train_loss" in history:
		plt.plot(epochs, history["train_loss"], label="Train Loss")
	if "val_loss" in history:
		plt.plot(epochs, history["val_loss"], label="Val Loss")
	if "train_accuracy" in history:
		plt.plot(epochs, history["train_accuracy"], label="Train Acc")
	if "val_accuracy" in history:
		plt.plot(epochs, history["val_accuracy"], label="Val Acc")

	plt.xlabel("Epoch")
	plt.legend()
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.savefig(output_path, dpi=300)
	plt.close()
	return output_path


def plot_embedding(
	features: np.ndarray,
	labels: np.ndarray,
	output_path: str | Path,
	method: str = "tsne",
	random_state: int = 42,
) -> Path:
	"""Visualise embeddings using t-SNE or UMAP."""

	output_path = Path(output_path)
	_prepare_directory(output_path)

	if method.lower() == "tsne":
		reducer = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=random_state)
	elif method.lower() == "umap":
		try:
			import umap  # type: ignore
		except ImportError as exc:  # pragma: no cover
			raise ImportError("Install umap-learn to use UMAP visualisations.") from exc
		reducer = umap.UMAP(n_components=2, random_state=random_state)
	else:
		raise ValueError("method must be either 'tsne' or 'umap'")

	embedding = reducer.fit_transform(features)

	plt.figure(figsize=(7, 6))
	scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="viridis", alpha=0.7)
	plt.colorbar(scatter, label="Label")
	plt.title(f"{method.upper()} projection")
	plt.tight_layout()
	plt.savefig(output_path, dpi=300)
	plt.close()
	return output_path
