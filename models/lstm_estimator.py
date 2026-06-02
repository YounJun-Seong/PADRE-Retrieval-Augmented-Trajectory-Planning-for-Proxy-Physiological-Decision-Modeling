"""
Phase 2: LSTM State Estimator with Self-Attention.

Architecture:
  input  (batch, seq_len=5, features=7)
  → 2-layer LSTM (hidden=64)
  → self-attention pooling
  → Linear → softmax (5-class)

Outputs (logits, confidence_vector).
confidence_vector is calibrated via temperature scaling after training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from config import N_FEATURES, N_CLASSES, LSTM_HIDDEN, LSTM_LAYERS, DROPOUT, LSTM_SEQ_LEN


class LSTMEstimator(nn.Module):

    def __init__(
        self,
        input_dim: int  = N_FEATURES,
        hidden_dim: int = LSTM_HIDDEN,
        n_layers: int   = LSTM_LAYERS,
        n_classes: int  = N_CLASSES,
        dropout: float  = DROPOUT,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        # Additive self-attention over time steps
        self.attn_w = nn.Linear(hidden_dim, 1, bias=False)
        self.drop   = nn.Dropout(dropout)
        self.head   = nn.Linear(hidden_dim, n_classes)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, features)
        returns: logits (B, C), confidence (B, C)
        """
        out, _ = self.lstm(x)                              # (B, T, H)
        scores  = self.attn_w(out).squeeze(-1)             # (B, T)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        context = (out * weights).sum(dim=1)               # (B, H)
        feat    = self.drop(context)
        logits  = self.head(feat)                          # (B, C)
        conf    = F.softmax(logits, dim=-1)
        return logits, conf

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[int, torch.Tensor]:
        """Single forward pass; returns (predicted_class, confidence_vector)."""
        self.eval()
        if x.dim() == 2:
            x = x.unsqueeze(0)   # (1, seq_len, features)
        logits, conf = self(x)
        pred = int(logits.argmax(dim=-1).item())
        return pred, conf.squeeze(0)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MLPEstimator(nn.Module):
    """MLP baseline (single window, no temporal context)."""

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dims: list = None,
        n_classes: int  = N_CLASSES,
        dropout: float  = DROPOUT,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat   = self.backbone(x)
        logits = self.head(feat)
        conf   = F.softmax(logits, dim=-1)
        return logits, conf

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[int, torch.Tensor]:
        self.eval()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        logits, conf = self(x)
        return int(logits.argmax(-1).item()), conf.squeeze(0)
