"""
Phase 1: WESAD preprocessing (wrist-only, E4 signals).

raw SXX.pkl  →  list of window dicts
Each window: {features, features_norm, risk_level, subject, window_idx}

Wrist signals used:
  BVP  (64 Hz)  → hr_mean, hrv_rmssd
  EDA  ( 4 Hz)  → eda_mean, eda_std, eda_slope
  TEMP ( 4 Hz)  → temp_mean
  ACC  (32 Hz)  → acc_std  (motion intensity)

Risk label per window (5-class, 0-4):
  stress(label=2) ratio in window → thresholds in config.py
  Windows with >30% transition samples (label=0) are dropped.
"""
import pickle
import warnings
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from scipy import signal as sp_signal

from config import (
    WESAD_DIR, FS,
    WINDOW_SIZE_SEC, WINDOW_STRIDE_SEC,
    FEATURE_NAMES, N_FEATURES,
    STRESS_LABEL, BASELINE_LABEL, AMUSEMENT_LABEL, MEDITATION_LABEL,
    SKIP_LABELS, VALID_LABELS,
    RISK_THRESHOLDS, MIN_VALID_RATIO,
    LABEL_SENSITIVITY_SCHEMES, DEFAULT_LABEL_SCHEME,
    NORM_BOUNDS,
    TRAIN_SUBJECTS,
)

warnings.filterwarnings("ignore")


# ── BVP → HR / HRV ───────────────────────────────────────────────────────────

def _detect_bvp_peaks(bvp: np.ndarray, fs: float) -> np.ndarray:
    """Return indices of PPG peaks using neurokit2 when available, else scipy."""
    try:
        import neurokit2 as nk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sigs, _ = nk.ppg_process(bvp.astype(float), sampling_rate=int(fs))
        return np.where(sigs["PPG_Peaks"] == 1)[0]
    except Exception:
        # fallback: simple peak detection
        min_dist = int(fs * 0.4)  # minimum 400 ms between beats
        smoothed = np.convolve(bvp, np.ones(int(fs * 0.1)) / int(fs * 0.1), mode="same")
        peaks, _ = sp_signal.find_peaks(smoothed, distance=min_dist, prominence=0.1)
        return peaks


def _bvp_features(bvp_window: np.ndarray, fs: float) -> tuple:
    """Compute (hr_mean, hrv_rmssd) for a single window segment.

    Adds physiological RR-interval filtering (350–1500 ms) to remove
    motion-artifact false detections common in E4 wrist BVP.
    """
    peaks = _detect_bvp_peaks(bvp_window, fs)
    if len(peaks) < 4:
        return np.nan, np.nan
    rr_ms = np.diff(peaks) / fs * 1000.0
    # Keep only physiologically plausible RR intervals (40–170 bpm)
    rr_ms = rr_ms[(rr_ms >= 350) & (rr_ms <= 1500)]
    if len(rr_ms) < 3:
        return np.nan, np.nan
    hr    = 60_000.0 / float(np.mean(rr_ms))
    rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if len(rr_ms) > 1 else np.nan
    if not (30 < hr < 200):
        return np.nan, np.nan
    return hr, rmssd


# ── EDA features ─────────────────────────────────────────────────────────────

def _eda_features(eda_window: np.ndarray) -> tuple:
    """Compute (eda_mean, eda_std, eda_slope) for a window."""
    eda = eda_window.flatten().astype(float)
    if np.isnan(eda).all():
        return np.nan, np.nan, np.nan
    eda_mean  = float(np.nanmean(eda))
    eda_std   = float(np.nanstd(eda))
    t = np.arange(len(eda))
    valid = ~np.isnan(eda)
    if valid.sum() > 2:
        slope, _ = np.polyfit(t[valid], eda[valid], 1)
    else:
        slope = 0.0
    return eda_mean, eda_std, float(slope)


# ── Risk label ────────────────────────────────────────────────────────────────

def _window_risk(
    label_seg: np.ndarray,
    scheme: Optional[dict] = None,
) -> Optional[int]:
    """
    Map a 60-s label segment (700 Hz) to a 5-class risk level.
    Returns None if window should be dropped.

    scheme: dict with keys 'baseline', 'meditation', 'amusement' → int risk.
            Defaults to DEFAULT_LABEL_SCHEME (B_default).
    """
    if scheme is None:
        scheme = LABEL_SENSITIVITY_SCHEMES[DEFAULT_LABEL_SCHEME]

    total = len(label_seg)
    transition_count = np.sum(np.isin(label_seg, list(SKIP_LABELS)))
    if transition_count / total > (1.0 - MIN_VALID_RATIO):
        return None

    valid_mask = np.isin(label_seg, list(VALID_LABELS))
    valid_count = valid_mask.sum()
    if valid_count < total * MIN_VALID_RATIO:
        return None

    valid_seg = label_seg[valid_mask]
    stress_ratio = np.sum(valid_seg == STRESS_LABEL) / valid_count

    # Stress-dominant windows
    for thresh, risk in RISK_THRESHOLDS:   # [(0.60, 4), (0.30, 2)]
        if stress_ratio >= thresh:
            return risk

    # Non-stress: find dominant label (baseline / amusement / meditation)
    counts = {
        "baseline":   int(np.sum(valid_seg == BASELINE_LABEL)),
        "amusement":  int(np.sum(valid_seg == AMUSEMENT_LABEL)),
        "meditation": int(np.sum(valid_seg == MEDITATION_LABEL)),
    }
    dominant = max(counts, key=counts.__getitem__)
    return scheme[dominant]


# ── Normalization ─────────────────────────────────────────────────────────────

def _normalize(features_raw: np.ndarray, bounds: Dict[str, tuple]) -> np.ndarray:
    out = np.empty(N_FEATURES, dtype=np.float32)
    for i, name in enumerate(FEATURE_NAMES):
        lo, hi = bounds[name]
        val = features_raw[i]
        out[i] = float(np.clip((val - lo) / (hi - lo + 1e-8), 0.0, 1.0))
    return out


# ── Subject loader ────────────────────────────────────────────────────────────

def load_subject(
    subject_id: str,
    norm_bounds: Optional[Dict] = None,
    label_scheme: Optional[dict] = None,
) -> List[Dict]:
    """
    Load one WESAD subject and return a list of feature-window dicts.
    norm_bounds:   per-feature (min, max). Uses NORM_BOUNDS if None.
    label_scheme:  amusement/meditation/baseline → risk mapping.
                   Uses DEFAULT_LABEL_SCHEME (B_default) if None.
    """
    if norm_bounds is None:
        norm_bounds = NORM_BOUNDS
    if label_scheme is None:
        label_scheme = LABEL_SENSITIVITY_SCHEMES[DEFAULT_LABEL_SCHEME]

    pkl_path = WESAD_DIR / subject_id / f"{subject_id}.pkl"
    if not pkl_path.exists():
        print(f"[WARN] {pkl_path} not found, skipping {subject_id}")
        return []

    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    wrist     = data["signal"]["wrist"]
    label_raw = data["label"].flatten().astype(int)  # 700 Hz

    bvp  = wrist["BVP"].flatten().astype(np.float32)
    eda  = wrist["EDA"].flatten().astype(np.float32)
    temp = wrist["TEMP"].flatten().astype(np.float32)
    acc  = wrist["ACC"].astype(np.float32)           # (N, 3)

    # Compute ACC magnitude once
    acc_mag = np.linalg.norm(acc, axis=1)            # (N,)

    n_secs    = len(label_raw) // 700
    bvp_win   = int(FS["BVP"]  * WINDOW_SIZE_SEC)
    eda_win   = int(FS["EDA"]  * WINDOW_SIZE_SEC)
    temp_win  = int(FS["TEMP"] * WINDOW_SIZE_SEC)
    acc_win   = int(FS["ACC"]  * WINDOW_SIZE_SEC)
    label_win = 700 * WINDOW_SIZE_SEC

    bvp_stride  = int(FS["BVP"]  * WINDOW_STRIDE_SEC)
    eda_stride  = int(FS["EDA"]  * WINDOW_STRIDE_SEC)
    temp_stride = int(FS["TEMP"] * WINDOW_STRIDE_SEC)
    acc_stride  = int(FS["ACC"]  * WINDOW_STRIDE_SEC)
    label_stride = 700 * WINDOW_STRIDE_SEC

    windows = []
    n_windows = (n_secs - WINDOW_SIZE_SEC) // WINDOW_STRIDE_SEC + 1

    for w in range(n_windows):
        # Label segment
        l_start = w * label_stride
        l_end   = l_start + label_win
        if l_end > len(label_raw):
            break
        label_seg = label_raw[l_start:l_end]
        risk = _window_risk(label_seg, scheme=label_scheme)
        if risk is None:
            continue

        # BVP segment → HR, HRV
        b_start = w * bvp_stride
        b_end   = b_start + bvp_win
        if b_end > len(bvp):
            continue
        hr, hrv_rmssd = _bvp_features(bvp[b_start:b_end], FS["BVP"])

        # EDA segment
        e_start = w * eda_stride
        e_end   = e_start + eda_win
        if e_end > len(eda):
            continue
        eda_mean, eda_std, eda_slope = _eda_features(eda[e_start:e_end])

        # TEMP segment
        t_start = w * temp_stride
        t_end   = t_start + temp_win
        if t_end > len(temp):
            continue
        temp_mean = float(np.nanmean(temp[t_start:t_end]))

        # ACC segment
        a_start = w * acc_stride
        a_end   = a_start + acc_win
        if a_end > len(acc_mag):
            continue
        acc_std_val = float(np.nanstd(acc_mag[a_start:a_end]))

        features_raw = np.array(
            [hr, hrv_rmssd, eda_mean, eda_std, eda_slope, temp_mean, acc_std_val],
            dtype=np.float32,
        )

        # Skip windows with too many NaN
        nan_count = np.isnan(features_raw).sum()
        if nan_count > 2:
            continue

        # Fill remaining NaN with feature mean (safe default)
        for i in range(N_FEATURES):
            if np.isnan(features_raw[i]):
                features_raw[i] = 0.0

        features_norm = _normalize(features_raw, norm_bounds)

        windows.append({
            "features":      features_raw,
            "features_norm": features_norm,
            "risk_level":    risk,
            "subject":       subject_id,
            "window_idx":    w,
        })

    return windows


# ── Compute training-set normalization bounds ─────────────────────────────────

def compute_norm_bounds(subjects: List[str] = None) -> Dict[str, tuple]:
    """Compute per-feature (p1, p99) bounds over the training set."""
    if subjects is None:
        subjects = TRAIN_SUBJECTS

    # Load raw (unnormalized) with broad bounds
    broad_bounds = {k: (-1e6, 1e6) for k in FEATURE_NAMES}
    all_feats = []
    for sid in subjects:
        wins = load_subject(sid, norm_bounds=broad_bounds)
        for w in wins:
            all_feats.append(w["features"])

    if not all_feats:
        return NORM_BOUNDS

    mat = np.stack(all_feats, axis=0)  # (N, 7)
    bounds = {}
    for i, name in enumerate(FEATURE_NAMES):
        col = mat[:, i]
        col = col[~np.isnan(col)]
        lo  = float(np.percentile(col, 1))
        hi  = float(np.percentile(col, 99))
        bounds[name] = (lo, hi)
    return bounds


# ── Load all subjects ─────────────────────────────────────────────────────────

def load_all(
    subjects: List[str],
    norm_bounds: Optional[Dict] = None,
    label_scheme: Optional[dict] = None,
) -> List[Dict]:
    all_windows = []
    for sid in subjects:
        ws = load_subject(sid, norm_bounds=norm_bounds, label_scheme=label_scheme)
        print(f"  {sid}: {len(ws)} windows")
        all_windows.extend(ws)
    return all_windows
