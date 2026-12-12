"""Text, image and late-fusion classifiers.

Every model is ``encoders -> concatenation -> MLPHead``. Both text encoders produce
a 300-d representation, so swapping TextCNN for BiLSTM inside the fusion model leaves
the image branch and the classifier head exactly unchanged (Part A comparison).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from crisismmd.features import FEATURE_DIM

MODELS = ("text_cnn", "text_bilstm", "image_mlp", "fusion_cnn", "fusion_bilstm")


@dataclass
class ModelConfig:
    embed_dim: int = 128
    cnn_filters: int = 100
    cnn_kernel_sizes: tuple[int, ...] = (3, 4, 5)
    lstm_hidden: int = 150          # per direction -> 300-d output, same as the TextCNN
    head_hidden: int = 256
    dropout: float = 0.5


class TextCNN(nn.Module):
    """Kim (2014)-style CNN: parallel convolutions, max-over-time pooling."""

    def __init__(self, vocab_size: int, cfg: ModelConfig, pad_index: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=pad_index)
        self.convs = nn.ModuleList(
            nn.Conv1d(cfg.embed_dim, cfg.cnn_filters, k, padding=k // 2) for k in cfg.cnn_kernel_sizes
        )
        self.out_dim = cfg.cnn_filters * len(cfg.cnn_kernel_sizes)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens).transpose(1, 2)           # (B, E, T)
        mask = (tokens != self.embedding.padding_idx).unsqueeze(1)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x))[..., : tokens.size(1)]   # (B, F, T)
            h = h.masked_fill(~mask, float("-inf"))          # ignore padding positions
            pooled.append(h.max(dim=2).values)
        out = torch.cat(pooled, dim=1)
        return torch.nan_to_num(out, neginf=0.0)             # all-padding tweets -> zeros


class BiLSTMEncoder(nn.Module):
    """One-layer bidirectional LSTM; final forward and backward states are concatenated."""

    def __init__(self, vocab_size: int, cfg: ModelConfig, pad_index: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=pad_index)
        self.lstm = nn.LSTM(cfg.embed_dim, cfg.lstm_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out_dim = 2 * cfg.lstm_hidden

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                         # h: (2, B, H)
        return torch.cat([h[0], h[1]], dim=1)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(in_dim, cfg.head_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Classifier(nn.Module):
    """Concatenates the representations of the enabled modalities and classifies them."""

    def __init__(self, n_classes: int, cfg: ModelConfig, text_encoder: nn.Module | None, use_image: bool):
        super().__init__()
        if text_encoder is None and not use_image:
            raise ValueError("a model needs at least one modality")
        self.text_encoder = text_encoder
        self.use_image = use_image
        in_dim = (text_encoder.out_dim if text_encoder is not None else 0) + (FEATURE_DIM if use_image else 0)
        self.head = MLPHead(in_dim, n_classes, cfg)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        if self.text_encoder is not None:
            parts.append(self.text_encoder(batch["tokens"], batch["lengths"]))
        if self.use_image:
            parts.append(batch["image"])
        return self.head(torch.cat(parts, dim=1))


def build_model(name: str, vocab_size: int, n_classes: int, cfg: ModelConfig | None = None) -> Classifier:
    cfg = cfg or ModelConfig()
    text = {
        "cnn": lambda: TextCNN(vocab_size, cfg),
        "bilstm": lambda: BiLSTMEncoder(vocab_size, cfg),
    }
    if name == "image_mlp":
        return Classifier(n_classes, cfg, None, use_image=True)
    kind, _, encoder = name.partition("_")
    if kind in ("text", "fusion") and encoder in text:
        return Classifier(n_classes, cfg, text[encoder](), use_image=kind == "fusion")
    raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
