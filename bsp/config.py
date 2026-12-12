"""Fixed settings for the whole analysis.

Every number that affects a result is declared here, before any classifier is
scored, so that no setting is chosen by looking at test performance. The comments name the
course lecture or lab each setting comes from (Hatvani 2026, BSP lectures; Goda 2026, BSP labs).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "annotations"
OUTPUTS = ROOT / "outputs"

RECORDINGS = ["A1", "A2", "B1", "B2", "C1", "C2"]
TASKS = ["UP", "HM", "DN", "HD", "RT"]            # recorded in this order in every run
TASK_NAMES = {"UP": "Palm-up curl", "HM": "Hammer curl", "DN": "Palm-down curl",
              "HD": "Static hold", "RT": "Forearm rotation"}

EMG_HZ = 2000
PHONE_HZ = 100

# --- EMG preprocessing (Lecture 04: Butterworth band-pass, notch) -----------------
EMG_BAND_HZ = (20.0, 450.0)
EMG_FILTER_ORDER = 4
POWERLINE_HZ = 50.0
NOTCH_Q = 30.0

# --- EMG envelope and activity detection (Lecture 05) ----------------------------
ENVELOPE_WINDOW_S = 0.25          # Hanning window for the local-energy envelope
ENVELOPE_HZ = 50                  # envelope is evaluated at 50 Hz
QUIET_SEGMENT_S = (4.0, 20.0)     # seated rest at the start of every recording
LOCAL_BACKGROUND_S = 30.0         # running background (20th percentile) window
ON_FACTOR = 2.0                   # switch on above 2 x max(global, local) background
OFF_FACTOR = 1.5                  # switch off below 1.5 x background (hysteresis)
MIN_ACTIVE_S = 0.6
MERGE_GAP_S = 0.9
SEARCH_HALF_WIDTH_S = 7.0         # look for the episode this far from a reference centre
CLUSTER_GAP_S = 4.5               # fragments closer than this belong to one repetition
MIN_TRIAL_S = 1.5                 # shorter detected activity is flagged as weak
REST_MAX_ACTIVE = 0.2             # flag a rest baseline if EMG is active > 20 % of it

# --- Analysis windows -----------------------------------------------------------
WINDOW_S = 8.0                    # fixed length so that duration cannot act as a feature
REST_GAP_S = 3.0                  # keep rest windows this far from any activity
REST_MAX_S = 15.0                 # longest pre-block rest baseline
REST_MIN_S = 6.0

# --- EMG spectral / wavelet features (Lectures 06 and 08) -------------------------
WELCH_SEGMENT = 1000              # 0.5 s segments -> 2 Hz resolution
DWT_WAVELET = "db4"
DWT_LEVEL = 5                     # D2: 250-500 Hz, D3: 125-250, D4: 62-125, D5: 31-62 Hz

# --- PPG (Lab 03, Lab 05: pyPPG) -------------------------------------------------
PPG_CHANNEL = "r"                 # red is the only unsaturated channel (green > 0.99 in 5/6 files)
SQI_GOOD = 0.5                    # beat template-correlation SQI used to keep beats
MIN_BEATS = 3
BEAT_MAX_GAP_S = 3.0              # never interpolate PPG beat values across longer gaps
GOOD_PPG_RECORDING_SQI = 0.5      # sensitivity analysis: recordings with median beat SQI >= this

# --- Adaptive filtering check (Lecture 04) ----------------------------------------
NLMS_SETTINGS = [(10, 0.05), (5, 0.005), (10, 0.002)]   # (taps per axis, step size)

# --- Classification (Lecture 11) ---------------------------------------------------
SVM_C = 1.0
PRIMARY_SPLIT = "leave_one_person_out"
N_PERMUTATIONS = 1000
RANDOM_SEED = 2026

# --- Contraction validation --------------------------------------------------------
EPOCH_S = 2.0
ACTIVE_FRACTION = 0.5             # epoch counts as contraction if EMG active >= 50 %
REST_FRACTION = 0.0               # epoch counts as rest if EMG never active
ERP_WINDOW_S = (-15.0, 25.0)      # event-related average around EMG onsets
ERP_HZ = 4
# Response windows per repetition, both relative to the rest before the block:
#   during = detected EMG activity interval (onset -> offset)
#   after  = offset -> offset + POST_WINDOW_S, cut REST_GAP_S before the next onset
POST_WINDOW_S = 8.0
