"""
Temperature Scaling for confidence calibration.
Platt/Guo et al. 2017 — single scalar T applied post-hoc to logits.
Minimizes NLL on validation set. Leaves accuracy unchanged.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple


class TemperatureScaler(nn.Module):

    def __init__(self, init_temp: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([init_temp]))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05)

    def calibrate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        lr: float = 0.01,
        n_epochs: int = 50,
    ) -> float:
        """Fit temperature on validation set. Returns final temperature."""
        model.eval()
        self.to(device)

        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=200)
        nll_loss  = nn.CrossEntropyLoss()

        # Collect all validation logits
        all_logits, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                all_logits.append(logits)
                all_labels.append(y)
        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)

        def _closure():
            optimizer.zero_grad()
            scaled = self.forward(all_logits)
            loss   = nll_loss(scaled, all_labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return float(self.temperature.item())

    @torch.no_grad()
    def calibrated_conf(self, logits: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        return F.softmax(self.forward(logits), dim=-1)
