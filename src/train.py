"""Training script for the multimodal WESAD stress classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.dataset import WesadDataset
from src.models.cnn_biGRU_transformer import MultimodalStressNet
from src.utils import metrics as metrics_utils
from src.utils import visualization


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train the WESAD multimodal model")
	parser.add_argument("--config", type=Path, required=True, help="Path to YAML config")
	return parser.parse_args()


def load_config(path: Path) -> Dict:
	with path.open("r", encoding="utf-8") as handle:
		return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def prepare_device(device_str: str) -> torch.device:
	device = torch.device(device_str if torch.cuda.is_available() else "cpu")
	return device


def build_dataloader(
	config: Dict,
	split: str,
	batch_size: int,
	num_workers: int,
	pin_memory: bool,
) -> Optional[DataLoader]:
	data_cfg = config["data"]
	processed_dir = data_cfg["processed_dir"]
	archive = Path(processed_dir) / f"{split}_data.npz"
	if not archive.exists():
		return None

	subjects_key = f"{split}_subjects"
	subjects = data_cfg.get(subjects_key)
	dataset = WesadDataset(
		processed_dir=processed_dir,
		split=split,
		subjects=subjects,
		device_selection=data_cfg.get("device", "both"),
	)
	shuffle = split == "train"
	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		pin_memory=pin_memory,
	)
	return loader


def train_one_epoch(
	model: nn.Module,
	dataloader: DataLoader,
	criterion: nn.Module,
	optimizer: torch.optim.Optimizer,
	device: torch.device,
) -> Dict[str, float]:
	model.train()
	running_loss = 0.0
	correct = 0
	total = 0

	for inputs, targets in tqdm(dataloader, desc="Train", leave=False):
		inputs = inputs.to(device)
		targets = targets.to(device)

		optimizer.zero_grad()
		outputs = model(inputs)
		loss = criterion(outputs, targets)
		loss.backward()
		optimizer.step()

		running_loss += loss.item() * targets.size(0)
		predictions = outputs.argmax(dim=1)
		correct += (predictions == targets).sum().item()
		total += targets.size(0)

	epoch_loss = running_loss / total
	epoch_accuracy = correct / total
	return {"loss": epoch_loss, "accuracy": epoch_accuracy}


def evaluate(
	model: nn.Module,
	dataloader: DataLoader,
	criterion: nn.Module,
	device: torch.device,
) -> Dict[str, float]:
	model.eval()
	running_loss = 0.0
	correct = 0
	total = 0
	predictions_list = []
	probabilities_list = []
	targets_list = []

	with torch.no_grad():
		for inputs, targets in tqdm(dataloader, desc="Eval", leave=False):
			inputs = inputs.to(device)
			targets = targets.to(device)
			outputs = model(inputs)
			loss = criterion(outputs, targets)

			running_loss += loss.item() * targets.size(0)
			preds = outputs.argmax(dim=1)
			probs = torch.softmax(outputs, dim=1)

			predictions_list.append(preds.cpu().numpy())
			probabilities_list.append(probs.cpu().numpy())
			targets_list.append(targets.cpu().numpy())

			correct += (preds == targets).sum().item()
			total += targets.size(0)

	epoch_loss = running_loss / total
	epoch_accuracy = correct / total
	predictions = np.concatenate(predictions_list)
	probabilities = np.concatenate(probabilities_list)
	targets = np.concatenate(targets_list)
	metrics = metrics_utils.compute_classification_metrics(
		targets, predictions, probabilities
	)
	metrics.update({"loss": epoch_loss, "accuracy": epoch_accuracy})
	metrics["predictions"] = predictions
	metrics["probabilities"] = probabilities
	metrics["targets"] = targets
	return metrics


def save_checkpoint(model: nn.Module, path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), path)


def train(config: Dict) -> None:
	training_cfg = config["training"]
	logging_cfg = config.get("logging", {})

	set_seed(training_cfg.get("seed", 42))
	device = prepare_device(training_cfg.get("device", "cuda"))

	batch_size = training_cfg["batch_size"]
	num_workers = training_cfg.get("num_workers", 4)
	pin_memory = device.type == "cuda"

	train_loader = build_dataloader(config, "train", batch_size, num_workers, pin_memory)
	if train_loader is None:
		raise RuntimeError("Training split not found. Ensure preprocessing has been run.")
	val_loader = build_dataloader(config, "val", batch_size, num_workers, pin_memory)

	train_dataset: WesadDataset = train_loader.dataset  # type: ignore[assignment]
	input_channels = train_dataset.num_channels

	model_cfg = config.get("model", {}).copy()
	if not model_cfg.get("num_channels") or str(model_cfg["num_channels"]).upper() == "XX":
		model_cfg["num_channels"] = input_channels

	model = MultimodalStressNet(
		input_channels=model_cfg["num_channels"],
		num_classes=training_cfg.get("num_classes", 3),
		cnn_channels=model_cfg.get("cnn_channels", (32, 64)),
		cnn_kernel_sizes=model_cfg.get("cnn_kernel_sizes", (5, 3)),
		gru_hidden_size=model_cfg.get("gru_hidden_size", 128),
		gru_num_layers=model_cfg.get("gru_num_layers", 2),
		transformer_hidden_dim=model_cfg.get("transformer_hidden_dim", 128),
		transformer_num_heads=model_cfg.get("transformer_num_heads", 4),
		transformer_ff_multiplier=model_cfg.get("transformer_ff_multiplier", 4),
		transformer_num_layers=model_cfg.get("transformer_num_layers", 2),
		dropout=model_cfg.get("dropout", 0.3),
	).to(device)

	optimizer = AdamW(
		model.parameters(),
		lr=training_cfg.get("learning_rate", 1e-3),
		weight_decay=training_cfg.get("weight_decay", 1e-4),
	)
	criterion = nn.CrossEntropyLoss()

	scheduler = None
	if training_cfg.get("scheduler", {}).get("type") == "reduce_on_plateau":
		scheduler_cfg = training_cfg["scheduler"]
		scheduler = ReduceLROnPlateau(
			optimizer,
			mode="min",
			factor=scheduler_cfg.get("factor", 0.5),
			patience=scheduler_cfg.get("patience", 3),
		)

	results_dir = Path(logging_cfg.get("results_dir", "results"))
	plots_dir = Path(logging_cfg.get("plots_dir", results_dir / "plots"))
	confusion_dir = results_dir / "confusion_matrices"
	results_dir.mkdir(parents=True, exist_ok=True)
	plots_dir.mkdir(parents=True, exist_ok=True)
	confusion_dir.mkdir(parents=True, exist_ok=True)

	history = {
		"train_loss": [],
		"train_accuracy": [],
		"val_loss": [],
		"val_accuracy": [],
	}

	best_val_loss = float("inf")
	best_metrics: Dict[str, float] | None = None
	best_checkpoint = results_dir / "best_model.pt"

	for epoch in range(1, training_cfg.get("num_epochs", 30) + 1):
		print(f"Epoch {epoch}")
		train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device)
		history["train_loss"].append(train_stats["loss"])
		history["train_accuracy"].append(train_stats["accuracy"])

		if val_loader is not None:
			val_stats = evaluate(model, val_loader, criterion, device)
			history["val_loss"].append(val_stats["loss"])
			history["val_accuracy"].append(val_stats["accuracy"])
			if scheduler is not None:
				scheduler.step(val_stats["loss"])
			if val_stats["loss"] < best_val_loss:
				best_val_loss = val_stats["loss"]
				best_metrics = val_stats
				save_checkpoint(model, best_checkpoint)
		else:
			history["val_loss"].append(float("nan"))
			history["val_accuracy"].append(float("nan"))
			best_metrics = train_stats
			save_checkpoint(model, best_checkpoint)

	history_path = results_dir / "training_history.npz"
	np.savez(
		history_path,
		train_loss=history["train_loss"],
		train_accuracy=history["train_accuracy"],
		val_loss=history["val_loss"],
		val_accuracy=history["val_accuracy"],
	)

	visualization.plot_training_curves(history, plots_dir / "training_curves.png")

	if best_metrics is not None:
		predictions = best_metrics.pop("predictions", None)
		probabilities = best_metrics.pop("probabilities", None)
		targets = best_metrics.pop("targets", None)

		serialisable_metrics = {
			key: float(value) if isinstance(value, (np.floating, np.integer)) else value
			for key, value in best_metrics.items()
		}
		metrics_path = results_dir / "metrics.json"
		with metrics_path.open("w", encoding="utf-8") as handle:
			json.dump(serialisable_metrics, handle, indent=2)

		if predictions is not None and targets is not None:
			conf_mat = metrics_utils.confusion_matrix(targets, predictions)
			visualization.plot_confusion_matrix(
				conf_mat,
				class_names=["baseline", "stress", "amusement"],
				output_path=confusion_dir / "val_confusion_matrix.png",
			)


def main() -> None:
	args = parse_args()
	config = load_config(args.config)
	train(config)


if __name__ == "__main__":
	main()
