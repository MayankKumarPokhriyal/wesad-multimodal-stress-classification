"""Deep neural architecture combining CNN, BiGRU, and Transformer blocks."""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn


class PositionalEncoding(nn.Module):
	"""Sinusoidal positional encoding for sequence data."""

	def __init__(self, hidden_dim: int, max_len: int = 1000) -> None:
		super().__init__()
		position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
		div_term = torch.exp(
			torch.arange(0, hidden_dim, 2, dtype=torch.float32)
			* (-torch.log(torch.tensor(10000.0)) / hidden_dim)
		)
		pe = torch.zeros(max_len, hidden_dim, dtype=torch.float32)
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		length = x.size(1)
		return x + self.pe[:, :length]


class MultimodalStressNet(nn.Module):
	"""CNN + BiGRU + Transformer architecture for WESAD classification."""

	def __init__(
		self,
		input_channels: int,
		num_classes: int = 3,
		cnn_channels: Sequence[int] = (32, 64),
		cnn_kernel_sizes: Sequence[int] = (5, 3),
		cnn_strides: Sequence[int] | None = None,
		gru_hidden_size: int = 128,
		gru_num_layers: int = 2,
		transformer_hidden_dim: int = 128,
		transformer_num_heads: int = 4,
		transformer_ff_multiplier: int = 4,
		transformer_num_layers: int = 2,
		dropout: float = 0.3,
	) -> None:
		super().__init__()

		if len(cnn_channels) != len(cnn_kernel_sizes):
			raise ValueError("cnn_channels and cnn_kernel_sizes must have equal length")
		if cnn_strides is None:
			cnn_strides = (1,) * len(cnn_channels)
		if len(cnn_strides) != len(cnn_channels):
			raise ValueError("cnn_strides must match number of CNN layers")

		self.input_channels = input_channels
		self.num_classes = num_classes

		layers = []
		in_channels = input_channels
		for out_channels, kernel_size, stride in zip(cnn_channels, cnn_kernel_sizes, cnn_strides):
			layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2))
			layers.append(nn.BatchNorm1d(out_channels))
			layers.append(nn.ReLU())
			layers.append(nn.Dropout(dropout))
			in_channels = out_channels
		self.cnn = nn.Sequential(*layers)

		self.bigru = nn.GRU(
			input_size=in_channels,
			hidden_size=gru_hidden_size,
			num_layers=gru_num_layers,
			dropout=dropout if gru_num_layers > 1 else 0.0,
			batch_first=True,
			bidirectional=True,
		)

		self.projection = nn.Sequential(
			nn.Linear(gru_hidden_size * 2, transformer_hidden_dim),
			nn.LayerNorm(transformer_hidden_dim),
			nn.Dropout(dropout),
		)

		encoder_layer = nn.TransformerEncoderLayer(
			d_model=transformer_hidden_dim,
			nhead=transformer_num_heads,
			dim_feedforward=transformer_hidden_dim * transformer_ff_multiplier,
			dropout=dropout,
			batch_first=True,
		)
		self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_num_layers)
		self.positional_encoding = PositionalEncoding(transformer_hidden_dim)

		classifier_hidden = max(transformer_hidden_dim // 2, 32)
		self.classifier = nn.Sequential(
			nn.Linear(transformer_hidden_dim, classifier_hidden),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(classifier_hidden, num_classes),
		)

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		"""Forward pass receiving data shaped (batch, seq_len, channels)."""

		x = inputs.transpose(1, 2)
		x = self.cnn(x)
		x = x.transpose(1, 2)

		gru_out, _ = self.bigru(x)
		transformer_input = self.projection(gru_out)
		transformer_input = self.positional_encoding(transformer_input)
		transformer_output = self.transformer(transformer_input)

		pooled = transformer_output.mean(dim=1)
		logits = self.classifier(pooled)
		return logits
