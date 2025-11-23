"""Utilities for preprocessing the WESAD dataset for multimodal stress detection."""

from __future__ import annotations
import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import signal
import kagglehub
import shutil

def download_wesad(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = kagglehub.dataset_download(
        "orvile/wesad-wearable-stress-affect-detection-dataset"
    )

    dataset_path = Path(dataset_path)
    for item in dataset_path.iterdir():
        target = raw_dir / item.name
        if not target.exists():
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)

    return raw_dir

CHEST_SAMPLING_RATES: Dict[str, int] = {
    "ACC": 700,
    "ECG": 700,
    "EDA": 700,
    "EMG": 700,
    "Temp": 700,
    "Resp": 700,
}

WRIST_SAMPLING_RATES: Dict[str, int] = {
    "ACC": 32,
    "BVP": 64,
    "EDA": 4,
    "TEMP": 4,
}

@dataclass
class PreprocessConfig:
    raw_dir: Path
    processed_dir: Path
    target_sampling_rate: int = 64
    window_size_seconds: int = 60
    window_overlap_seconds: int = 30
    modalities: Sequence[str] = ("chest", "wrist")

def load_subject_payload(subject_dir: Path) -> Dict:
    pickle_files = sorted(subject_dir.glob("*.pkl"))
    if not pickle_files:
        raise FileNotFoundError(f"No pickle files found in {subject_dir}")
    with pickle_files[0].open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    return payload

def _flatten_signal_dict(signal_dict: Dict[str, np.ndarray], prefix: str) -> Tuple[List[str], List[np.ndarray]]:
    channel_names = []
    channels = []
    for sensor_name, values in signal_dict.items():
        data = np.asarray(values)
        if data.ndim == 1:
            channel_names.append(f"{prefix}_{sensor_name}")
            channels.append(data.astype(np.float64))
        elif data.ndim == 2:
            for axis in range(data.shape[1]):
                channel_names.append(f"{prefix}_{sensor_name}_{axis}")
                channels.append(data[:, axis].astype(np.float64))
        else:
            raise ValueError(f"Unexpected number of dimensions for sensor {sensor_name}: {data.shape}")
    return channel_names, channels

def extract_modalities(payload: Dict, modalities: Sequence[str]) -> Tuple[List[str], List[np.ndarray]]:
    available_modalities = payload.get("signal", {})
    channel_names = []
    channels = []
    for modality in modalities:
        if modality not in available_modalities:
            raise KeyError(f"Modality '{modality}' not found in payload")
        modality_dict = available_modalities[modality]
        names, arrays = _flatten_signal_dict(modality_dict, modality)
        channel_names.extend(names)
        channels.extend(arrays)
    return channel_names, channels

def _sampling_rate_for_channel(channel_name: str) -> int:
    if channel_name.startswith("chest_"):
        return CHEST_SAMPLING_RATES.get(channel_name.split("_")[1], 700)
    if channel_name.startswith("wrist_"):
        return WRIST_SAMPLING_RATES.get(channel_name.split("_")[1], 32)
    raise KeyError(f"Unable to infer sampling rate for channel '{channel_name}'")

def resample_channel(data: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    if orig_fs == target_fs:
        return data
    target_length = int(round(len(data) * target_fs / orig_fs))
    return signal.resample(data, target_length, axis=0)

def resample_signals(channel_names, channels, target_fs):
    resampled = []
    for name, channel in zip(channel_names, channels):
        orig_fs = _sampling_rate_for_channel(name)
        resampled.append(resample_channel(channel, orig_fs, target_fs))
    return np.stack(resampled, axis=-1), list(channel_names)

def resample_labels(labels: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    if orig_fs == target_fs:
        return labels
    n_samples = int(round(len(labels) * target_fs / orig_fs))
    indices = np.linspace(0, len(labels) - 1, n_samples).astype(int)
    return labels[indices]

def zscore_normalise(signals: np.ndarray) -> np.ndarray:
    mean = np.mean(signals, axis=0, keepdims=True)
    std = np.std(signals, axis=0, keepdims=True)
    std[std == 0.0] = 1.0
    return (signals - mean) / std

def segment_windows(signals, labels, window_size_seconds, overlap_seconds, sampling_rate):
    window_samples = window_size_seconds * sampling_rate
    step_size = max(window_samples - overlap_seconds * sampling_rate, 1)

    windows = []
    window_labels = []

    for start in range(0, len(signals) - window_samples + 1, step_size):
        end = start + window_samples
        window_signal = signals[start:end]
        window_label = labels[start:end]
        label = dominant_label(window_label)
        if label is not None:
            windows.append(window_signal.astype(np.float32))
            window_labels.append(label)

    return np.stack(windows), np.asarray(window_labels, dtype=np.int64)

def dominant_label(sequence):
    labels = sequence[sequence != 0]
    if len(labels) == 0:
        return None
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])

def process_subject(subject_id, config):
    subject_dir = config.raw_dir / subject_id
    payload = load_subject_payload(subject_dir)

    labels = np.asarray(payload.get("label"), dtype=np.int64).squeeze()

    channel_names, channels = extract_modalities(payload, config.modalities)
    signals_resampled, channel_names = resample_signals(channel_names, channels, config.target_sampling_rate)
    labels_resampled = resample_labels(labels, 700, config.target_sampling_rate)

    signals_normalised = zscore_normalise(signals_resampled)
    return segment_windows(
        signals_normalised,
        labels_resampled,
        config.window_size_seconds,
        config.window_overlap_seconds,
        config.target_sampling_rate
    ) + (channel_names,)

def aggregate_subjects(subject_ids, config):
    all_windows = []
    all_labels = []
    all_subject_ids = []
    channel_names = None

    for subject_id in subject_ids:
        windows, labels, current_channel_names = process_subject(subject_id, config)

        if channel_names is None:
            channel_names = current_channel_names
        elif channel_names != current_channel_names:
            raise ValueError("Channel mismatch across subjects")

        all_windows.append(windows)
        all_labels.append(labels)
        all_subject_ids.extend([subject_id] * len(labels))

    return (
        np.concatenate(all_windows, axis=0),
        np.concatenate(all_labels, axis=0),
        channel_names,
        all_subject_ids
    )

def save_processed_split(features, targets, channel_names, subject_ids, processed_dir, split_name, sampling_rate):
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        processed_dir / f"{split_name}_data.npz",
        X=features.astype(np.float32),
        y=targets.astype(np.int64),
        subject_ids=np.asarray(subject_ids),
        channel_names=np.asarray(channel_names),
        sampling_rate=np.asarray([sampling_rate], dtype=np.int64)
    )

def preprocess_pipeline(config, train_subjects, val_subjects=None, test_subjects=None):
    splits = {"train": train_subjects, "val": val_subjects or [], "test": test_subjects or []}

    reference_channel_names = None

    for split_name, subjects in splits.items():
        if not subjects:
            continue

        features, targets, channel_names, subject_ids = aggregate_subjects(subjects, config)

        if reference_channel_names is None:
            reference_channel_names = channel_names
        elif reference_channel_names != channel_names:
            raise ValueError(f"Channel mismatch in split {split_name}")

        save_processed_split(
            features,
            targets,
            channel_names,
            subject_ids,
            config.processed_dir,
            split_name,
            config.target_sampling_rate
        )

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess WESAD dataset.")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--window_size", type=int, default=60)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--target_fs", type=int, default=64)
    parser.add_argument("--train_subjects", nargs="+", required=True)
    parser.add_argument("--val_subjects", nargs="*", default=None)
    parser.add_argument("--test_subjects", nargs="*", default=None)
    parser.add_argument("--modalities", nargs="*", default=("chest", "wrist"))
    return parser.parse_args()

def main():
    args = parse_args()

    download_wesad(args.raw_dir)

    config = PreprocessConfig(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        target_sampling_rate=args.target_fs,
        window_size_seconds=args.window_size,
        window_overlap_seconds=args.overlap,
        modalities=tuple(args.modalities),
    )

    preprocess_pipeline(config, args.train_subjects, args.val_subjects, args.test_subjects)

if __name__ == "__main__":
    main()