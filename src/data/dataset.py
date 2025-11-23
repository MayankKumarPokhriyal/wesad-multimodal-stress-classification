"""Dataset utilities for loading preprocessed WESAD windows into PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


DEVICE_OPTIONS = {"chest", "wrist", "both"}


class WesadDataset(Dataset):
	"""PyTorch dataset for preprocessed WESAD windowed data."""

	def __init__(
		self,
		processed_dir: str | Path,
		split: str = "train",
		subjects: Optional[Sequence[str]] = None,
		device_selection: str = "both",
		dtype: torch.dtype = torch.float32,
	) -> None:
		processed_dir = Path(processed_dir)
		if device_selection not in DEVICE_OPTIONS:
			raise ValueError(f"device_selection must be one of {DEVICE_OPTIONS}")

		archive_path = processed_dir / f"{split}_data.npz"
		if not archive_path.exists():
			raise FileNotFoundError(f"Processed split not found: {archive_path}")

		archive = np.load(archive_path, allow_pickle=True)
		data = archive["X"]
		labels = archive["y"].astype(np.int64)
		subject_ids = archive["subject_ids"].astype(str)
		channel_names = [str(name) for name in archive["channel_names"]]
		sampling_rate = int(archive.get("sampling_rate", np.asarray([0]))[0])

		if subjects:
			subjects = set(subjects)
			mask = np.isin(subject_ids, list(subjects))
			data = data[mask]
			labels = labels[mask]
			subject_ids = subject_ids[mask]

		data, channel_names = _select_channels_by_device(data, channel_names, device_selection)

		self.data = data.astype(np.float32)
		self.labels = labels
		self.subject_ids = subject_ids
		self.channel_names = channel_names
		self.sampling_rate = sampling_rate
		self.split = split
		self.dtype = dtype

	def __len__(self) -> int:
		return len(self.data)

	def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
		features = torch.as_tensor(self.data[index], dtype=self.dtype)
		label = torch.tensor(self.labels[index], dtype=torch.long)
		return features, label

	@property
	def num_channels(self) -> int:
		return self.data.shape[-1]

	@property
	def window_length(self) -> int:
		return self.data.shape[1]


def _select_channels_by_device(
	data: np.ndarray, channel_names: Sequence[str], device_selection: str
) -> Tuple[np.ndarray, List[str]]:
	"""Return data filtered to the requested device subset."""

	if device_selection == "both":
		return data, list(channel_names)

	if device_selection == "chest":
		mask = [name.startswith("chest_") for name in channel_names]
	else:
		mask = [name.startswith("wrist_") for name in channel_names]

	if not any(mask):
		raise ValueError(f"No channels found for device '{device_selection}'")

	indices = np.where(mask)[0]
	filtered = data[..., indices]
	filtered_names = [channel_names[idx] for idx in indices]
	return filtered, filtered_names


def create_dataloaders(
	processed_dir: str | Path,
	batch_size: int,
	device_selection: str = "both",
	num_workers: int = 4,
) -> Dict[str, DataLoader]:
	"""Create train/val/test dataloaders if the splits are available."""

	loaders: Dict[str, DataLoader] = {}
	for split in ("train", "val", "test"):
		archive_path = Path(processed_dir) / f"{split}_data.npz"
		if not archive_path.exists():
			continue
		dataset = WesadDataset(
			processed_dir=processed_dir,
			split=split,
			device_selection=device_selection,
		)
		loaders[split] = DataLoader(
			dataset,
			batch_size=batch_size,
			shuffle=(split == "train"),
			num_workers=num_workers,
			pin_memory=True,
		)
	if not loaders:
		raise ValueError("No processed splits found. Run preprocessing first.")
	return loaders
