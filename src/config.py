# ══════════════════════════════════════════════════════════════════════════
# src/config.py
# ══════════════════════════════════════════════════════════════════════════
# Single source of truth for file paths, column names, and signal
# definitions. Every notebook and every other src/ file imports from here —
# change a value once, it applies everywhere.
#
# Corresponds to: original notebook cells 1 (Configuration).
# ══════════════════════════════════════════════════════════════════════════

from pathlib import Path

# ── Project root, anchored to this file's location ──────────────────────
# NOT the current working directory — that varies depending on whether a
# notebook is run from notebooks/ or the project root, which was silently
# breaking relative paths like 'data/raw/...'. This is stable no matter
# where a notebook's cwd happens to be.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / 'data' / 'raw'
DATA_PROCESSED = PROJECT_ROOT / 'data' / 'processed'
QC_DIR = PROJECT_ROOT / 'qc'
RESULTS_DIR = PROJECT_ROOT / 'results'

# ── File paths ───────────────────────────────────────────────────────────
FILE_PATHS = {
    'cologne':   str(DATA_RAW / 'cologne_data-extended.csv'),
    'marburg':   str(DATA_RAW / 'marburg_data-extended.csv'),
    'london':    str(DATA_RAW / 'london_data-extended.csv'),
    'innsbruck': str(DATA_RAW / 'innsbruck_data-extended.csv'),
}

# ── Column names ─────────────────────────────────────────────────────────
COL_SUBJECT  = 'subject'
COL_ACTIVITY = 'activity'
COL_SIDE     = 'side'
COL_GROUP    = 'group'
COL_AGE      = 'age'
COL_SEX      = 'sex'
COL_REP      = 'rep_number'

# ── Correct signal per task (paper section 2.4.2) ───────────────────────
# Task 3.4 finger tapping: distance between THUMB_TIP and INDEX_FINGER_TIP
# Task 3.5 fist/hand movements: mean of wrist→DIP distances (5 fingers)
SIGNAL_34 = 'distance-THUMB_TIP-INDEX_FINGER_TIP'
SIGNAL_35 = 'dist-mean'

ACTIVITY_34 = 'finger-tapping'
ACTIVITY_35 = 'fist'

N_REPS      = 10
N_FEAT_34   = 20
N_FEAT_35   = 15
FPS_DEFAULT = 25.0  # paper used 25fps; timestamps give actual fps per recording

# ── Per-cohort frame rate (used throughout FFT/segmentation) ────────────
COHORT_FPS = {
    'cologne':   25.0,
    'innsbruck': 30.0,
    'marburg':   25.0,
    'london':    60.0,
}

# ── FFT / motion-segmentation thresholds ────────────────────────────────
# Consolidated from original cells 47 (finger-tapping) and 49-50 (fist v2 —
# the version used because it's compatible with London's data).
RHYTHM_TOLERANCE = 0.8

DEPTH_THRESH_FT, PROMINENCE_FT, FREQ_MIN_FT, FREQ_MAX_FT = 0.35, 0.05, 0.5, 5.0
DEPTH_THRESH_FIST, PROMINENCE_FIST, FREQ_MIN_FIST, FREQ_MAX_FIST = 0.55, 0.08, 0.3, 10.0
MIN_CLOSURE_SEC, MIN_RHYTHM_CHECK_SEC = 0.1, 10.0

MAX_SPIKE_RATIO = 5.0
MAX_FLAT_RATIO = 0.3

SEG_COLORS = {
    'TAPPING':       '#1D9E75',
    'CLOSURE':       '#1D9E75',
    'DELAYED_START': '#264653',
    'TAIL':          '#264653',
    'PAUSE':         '#9B5DE5',
}


def print_config_summary():
    """Optional sanity-check print, same as the original notebook cell."""
    print('Configuration set')
    print(f'  Task 3.4 signal : {SIGNAL_34}')
    print(f'  Task 3.5 signal : {SIGNAL_35}')
