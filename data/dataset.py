"""
PyTorch Dataset for LSTM State Estimator.

Returns sequences of LSTM_SEQ_LEN consecutive windows from the same subject.
Input:  (seq_len, n_features) normalized features
Target: risk_level of the LAST window in the sequence
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict
from collections import defaultdict

from config import LSTM_SEQ_LEN, N_FEATURES, N_CLASSES


class WESADSequenceDataset(Dataset):
    """
    Sliding-window sequence dataset.
    Each item: (features_seq, risk_label, confidence_mask)
      features_seq: (seq_len, n_features)  float32
      risk_label:   scalar int64
    """

    def __init__(self, windows: List[Dict], seq_len: int = LSTM_SEQ_LEN):
        self.seq_len = seq_len
        self.sequences = []
        self.labels    = []

        # Group by subject to avoid cross-subject sequences
        by_subject: Dict[str, List] = defaultdict(list)
        for w in windows:
            by_subject[w["subject"]].append(w)

        for sid, wins in by_subject.items():
            # Sort by window_idx to preserve temporal order
            wins = sorted(wins, key=lambda x: x["window_idx"])
            for i in range(len(wins) - seq_len + 1):
                seq_wins = wins[i: i + seq_len]
                # Ensure consecutive (no gap > 2 windows)
                idxs = [w["window_idx"] for w in seq_wins]
                if idxs[-1] - idxs[0] > seq_len * 3:
                    continue
                feat_seq = np.stack(
                    [w["features_norm"] for w in seq_wins], axis=0
                ).astype(np.float32)  # (seq_len, 7)
                label = seq_wins[-1]["risk_level"]
                self.sequences.append(feat_seq)
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.sequences[idx])              # (seq_len, 7)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights for imbalanced data."""
        counts = np.bincount(self.labels, minlength=N_CLASSES).astype(float)
        counts = np.where(counts == 0, 1.0, counts)
        weights = 1.0 / counts
        weights = weights / weights.sum() * N_CLASSES
        return torch.tensor(weights, dtype=torch.float32)


class WESADWindowDataset(Dataset):
    """
    Single-window dataset for MLP baseline.
    Each item: (features_norm, risk_label)
    """

    def __init__(self, windows: List[Dict]):
        self.features = [w["features_norm"] for w in windows]
        self.labels   = [w["risk_level"]    for w in windows]

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.features[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y
