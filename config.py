from pathlib import Path

BASE_DIR  = Path(__file__).parent
WESAD_DIR = Path("/home/tjdduswns/WESAD_dl/WESAD")
RESULTS_DIR = BASE_DIR / "results"
BANK_DIR    = BASE_DIR / "bank"
CKPT_DIR    = BASE_DIR / "checkpoints"

for d in (RESULTS_DIR, BANK_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Subjects ─────────────────────────────────────────────────────────────────
TRAIN_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]
VAL_SUBJECTS   = ["S11", "S13"]
TEST_SUBJECTS  = ["S14", "S15", "S16", "S17"]
ALL_SUBJECTS   = TRAIN_SUBJECTS + VAL_SUBJECTS + TEST_SUBJECTS

# ── Wrist E4 sampling rates ───────────────────────────────────────────────────
FS = {"BVP": 64.0, "EDA": 4.0, "TEMP": 4.0, "ACC": 32.0}

# ── Windowing ─────────────────────────────────────────────────────────────────
WINDOW_SIZE_SEC  = 60   # seconds
WINDOW_STRIDE_SEC = 30  # seconds

# ── Feature names (7 features, wrist-only) ───────────────────────────────────
FEATURE_NAMES = [
    "hr_mean",      # beats per minute, from BVP peak detection
    "hrv_rmssd",    # root mean square of successive differences (ms)
    "eda_mean",     # mean skin conductance (µS)
    "eda_std",      # std of EDA in window
    "eda_slope",    # linear slope of EDA (µS/s)
    "temp_mean",    # mean wrist temperature (°C)
    "acc_std",      # std of ACC magnitude (motion intensity)
]
N_FEATURES = len(FEATURE_NAMES)   # 7

# ── Risk label construction ───────────────────────────────────────────────────
# Based on fraction of label=2 (TSST/stress) samples within window
# WESAD labels: 0=transition(skip), 1=baseline, 2=stress, 3=amusement, 4=meditation
STRESS_LABEL   = 2
BASELINE_LABEL = 1
AMUSEMENT_LABEL  = 3
MEDITATION_LABEL = 4
SKIP_LABELS    = {0, 5, 6, 7}
VALID_LABELS   = {1, 2, 3, 4}

# Stress ratio thresholds → risk (WESAD is discrete: only 0/4 appear in practice;
# risk 2 stays for label sensitivity sweeps and naturalistic deployment).
# Note: risk 3 is structurally absent in WESAD lab data (no 60–80% stress windows).
RISK_THRESHOLDS = [
    (0.60, 4),   # ≥60% stress → risk 4 (TSST condition)
    (0.30, 2),   # 30–60% stress → risk 2 (partial/transition stress)
]

# Minimum fraction of valid (non-transition) samples to keep a window
MIN_VALID_RATIO = 0.70

# ── Label sensitivity schemes ─────────────────────────────────────────────────
# How non-stress WESAD labels (amusement=3, meditation=4, baseline=1) map to risk.
# Sweep over these 3 schemes in the label sensitivity experiment.
LABEL_SENSITIVITY_SCHEMES = {
    "A_conservative": {
        "baseline":   1,
        "meditation": 0,   # meditation treated same as amusement (full relaxation)
        "amusement":  0,
    },
    "B_default": {
        "baseline":   1,
        "meditation": 1,   # meditation = calm baseline (DEFAULT)
        "amusement":  0,
    },
    "C_aggressive": {
        "baseline":   1,
        "meditation": 2,   # meditation as moderate stress recovery
        "amusement":  1,   # amusement = light positive state
    },
}
DEFAULT_LABEL_SCHEME = "B_default"

# ── LSTM State Estimator ──────────────────────────────────────────────────────
LSTM_HIDDEN   = 64
LSTM_LAYERS   = 2
LSTM_SEQ_LEN  = 5      # consecutive windows as input sequence
DROPOUT       = 0.3
N_CLASSES     = 5
LEARNING_RATE = 1e-3
BATCH_SIZE    = 64
EPOCHS        = 50
PATIENCE      = 10     # early stopping patience

# Temperature scaling
TEMP_INIT = 1.5
TEMP_LR   = 0.01
TEMP_EPOCHS = 50

# ── RAG Trajectory Bank ───────────────────────────────────────────────────────
TRAJ_LEN     = 3          # look-back window for trajectory context
TOPK         = 7          # retrieved cases per query
SIM_TRAJ_W   = 0.8        # trajectory match weight  (tuned: ablation showed 0.8 > 0.6)
SIM_FEAT_W   = 0.2        # feature cosine similarity weight

# ── MCTS ─────────────────────────────────────────────────────────────────────
MCTS_ITERATIONS = 130
MCTS_C          = 1.414   # base exploration constant
MCTS_FLAT_ITERS = 130
MCTS_UNCERTAINTY_LAMBDA = 0.1  # uncertainty scaling: UCT bonus = C*(1+λ*uncertainty)*sqrt(...)

HIERARCHY = {
    "meta":         ["proactive", "reactive"],
    "cognitive":    ["short_focus", "long_focus", "mixed_focus"],
    "intervention": ["breathing", "music", "combined", "rest"],
    "execution":    ["immediate", "scheduled", "gradual"],
}
LEVELS = ["meta", "cognitive", "intervention", "execution"]

# 5 terminal actions
ACTIONS = {
    0: "passive_monitoring",
    1: "gentle_nudge",
    2: "guided_breathing",
    3: "multimodal_calming",
    4: "immediate_intensive",
}
ACTION_INTENSITY = {0: 0.0, 1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}


def path_to_action(meta: str, cog: str, interv: str, exec_: str) -> int:
    intensity = 0
    if meta == "proactive":      intensity += 1
    if cog == "long_focus":      intensity += 1
    if interv == "combined":     intensity += 2
    elif interv in ("breathing", "music"): intensity += 1
    if exec_ == "immediate":     intensity += 1
    return min(4, intensity)


# ── Reward weights (Phase 5) ──────────────────────────────────────────────────
REWARD_W = {
    "align":     0.30,
    "trend":     0.25,
    "retrieved": 0.20,
    "coherence": 0.15,
    "physio":    0.10,
}

# ── Late Decision Mechanism ───────────────────────────────────────────────────
LDM_CONFIDENCE_THRESH  = 0.60
LDM_MAX_WAIT           = 3      # max windows to defer
LDM_TOPK               = 5      # top-K candidates from MCTS for Stage-2 filter
LDM_REPEAT_BLOCK       = 3      # block action if repeated >= this many times

# ── Normalisation bounds (fixed from training stats) ─────────────────────────
# These are updated after running preprocessor on train set; defaults are broad
NORM_BOUNDS = {
    "hr_mean":   (40.0,  160.0),
    "hrv_rmssd": (0.0,   200.0),
    "eda_mean":  (0.0,   20.0),
    "eda_std":   (0.0,   5.0),
    "eda_slope": (-0.5,  0.5),
    "temp_mean": (28.0,  40.0),
    "acc_std":   (0.0,   3.0),
}

# ── GPU ───────────────────────────────────────────────────────────────────────
GPU_ID = 1   # GPU 0 is busy; use GPU 1

RANDOM_SEED = 42
