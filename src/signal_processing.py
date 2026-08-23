# ══════════════════════════════════════════════════════════════════════════
# src/signal_processing.py
# ══════════════════════════════════════════════════════════════════════════
# THE consolidation file. Before this, your FFT/valley-detection logic
# existed as slightly-different copies in notebook cells 43, 47, 49-50,
# AND in every manual-QC tool script you've been using this week. That's
# the duplication cell 39 flagged. From now on, this is the one copy —
# both your notebooks and your QC tools should import from here.
#
# Two parts:
#   1. Final signal construction  (from cells 7-8)
#   2. FFT + motion segmentation  (consolidated from cells 43, 47, 49-50,
#      and matches what qc_manual.py has been using)
# ══════════════════════════════════════════════════════════════════════════

import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, detrend

from src.config import (
    COL_SUBJECT, COL_SIDE, COL_ACTIVITY,
    RHYTHM_TOLERANCE, DEPTH_THRESH_FT, PROMINENCE_FT, FREQ_MIN_FT, FREQ_MAX_FT,
    DEPTH_THRESH_FIST, PROMINENCE_FIST, FREQ_MIN_FIST, FREQ_MAX_FIST,
    MIN_CLOSURE_SEC, MIN_RHYTHM_CHECK_SEC, MAX_SPIKE_RATIO, MAX_FLAT_RATIO,
)


def check_signal_quality(signal, max_spike_ratio=MAX_SPIKE_RATIO, max_flat_ratio=MAX_FLAT_RATIO):
    """
    Rejects a recording before segmentation if it's a spike artifact or
    flat/dead signal. Used by the fist-closure pipeline (not finger-tapping).
    Returns (is_good: bool, reason: str).
    """
    signal = np.nan_to_num(signal, nan=np.nanmean(signal))
    median_val = np.median(signal)
    max_val = np.max(signal)
    if median_val > 0 and (max_val / median_val) > max_spike_ratio:
        return False, f'spike_ratio={max_val/median_val:.1f} > {max_spike_ratio}'
    diffs = np.abs(np.diff(signal))
    flat_ratio = (diffs < 0.001).mean()
    if flat_ratio > max_flat_ratio:
        return False, f'flat_ratio={flat_ratio:.2f} > {max_flat_ratio}'
    return True, 'ok'


# ═══════════════════════════════════════════════════════════════════════
# PART 1 — Final signal construction  (original cells 7-8)
# ═══════════════════════════════════════════════════════════════════════

def vec_len(df, p1, p2):
    """Euclidean distance between two landmark points (row-wise). From cell 5."""
    return np.sqrt(
        (df[f'{p1}_X'] - df[f'{p2}_X']) ** 2 +
        (df[f'{p1}_Y'] - df[f'{p2}_Y']) ** 2 +
        (df[f'{p1}_Z'] - df[f'{p2}_Z']) ** 2
    )


def cross_product_magnitude(df, origin, p1, p2):
    """
    Area of the triangle formed by origin→p1 and origin→p2, via the
    magnitude of their cross product. From cell 5. Used to build
    signal_35_triangle (palm-triangle area — shrinks as the fist closes).
    """
    v1x = df[f'{p1}_X'] - df[f'{origin}_X']
    v1y = df[f'{p1}_Y'] - df[f'{origin}_Y']
    v1z = df[f'{p1}_Z'] - df[f'{origin}_Z']

    v2x = df[f'{p2}_X'] - df[f'{origin}_X']
    v2y = df[f'{p2}_Y'] - df[f'{origin}_Y']
    v2z = df[f'{p2}_Z'] - df[f'{origin}_Z']

    cx = v1y * v2z - v1z * v2y
    cy = v1z * v2x - v1x * v2z
    cz = v1x * v2y - v1y * v2x

    return 0.5 * np.sqrt(cx ** 2 + cy ** 2 + cz ** 2)


def compute_final_signals(df):
    """
    Builds signal_34_supervisor_norm (finger-tapping) and
    signal_35_fist_new (fist closure) — the two final signals used for
    everything downstream (segmentation, features, classifiers).

    Fully self-contained: computes its own signal_35_triangle
    (palm-triangle area, cell 5's cross_product_magnitude) internally —
    no separate exploratory notebook needs to run first.
    """
    df = df.copy()

    # ── signal_34_supervisor_norm: frame-by-frame normalised finger-tapping ──
    vtx = df['THUMB_TIP_X'] - df['WRIST_X']
    vty = df['THUMB_TIP_Y'] - df['WRIST_Y']
    vtz = df['THUMB_TIP_Z'] - df['WRIST_Z']

    vix = df['INDEX_FINGER_TIP_X'] - df['WRIST_X']
    viy = df['INDEX_FINGER_TIP_Y'] - df['WRIST_Y']
    viz = df['INDEX_FINGER_TIP_Z'] - df['WRIST_Z']

    df['signal_34_raw'] = np.sqrt((vtx - vix) ** 2 + (vty - viy) ** 2 + (vtz - viz) ** 2)

    df['thumb_length_perframe'] = (
        vec_len(df, 'THUMB_CMC', 'THUMB_MCP') +
        vec_len(df, 'THUMB_MCP', 'THUMB_TIP')
    )

    df['signal_34_supervisor_norm'] = df['signal_34_raw'] / df['thumb_length_perframe']

    # ── signal_35_fist_new: frame-by-frame normalised fist closure ──
    # palm-triangle area = cross product of wrist→INDEX_FINGER_MCP and
    # wrist→PINKY_MCP (shrinks as the fist closes, cell 5)
    df['signal_35_triangle'] = cross_product_magnitude(
        df, 'WRIST', 'INDEX_FINGER_MCP', 'PINKY_MCP'
    )

    v1 = vec_len(df, 'WRIST', 'MIDDLE_FINGER_DIP')
    v2 = vec_len(df, 'WRIST', 'RING_FINGER_DIP')
    df['signal_35_fist_new'] = ((v1 + v2) / 2) / df['signal_35_triangle']

    return df


def add_zscore_signal(df, signal_col):
    """Z-score normalize signal_col per subject x side x activity. From cell 8."""
    norm_col = signal_col + '_zscore'
    df = df.copy()
    df[norm_col] = np.nan
    for (subj, side, act), g in df.groupby([COL_SUBJECT, COL_SIDE, COL_ACTIVITY]):
        s = g[signal_col].values.astype(float)
        mean = np.nanmean(s)
        std = np.nanstd(s)
        df.loc[g.index, norm_col] = (s - mean) / std if std > 0 else 0.0
    return df, norm_col


# ═══════════════════════════════════════════════════════════════════════
# PART 2 — FFT + motion segmentation  (consolidated from cells 43, 47,
# 49-50 — this is the SAME logic src/qc_manual.py imports, so the manual
# QC tool and your main pipeline can never silently disagree again.)
# ═══════════════════════════════════════════════════════════════════════

def _is_fist(activity):
    return str(activity).startswith('fist')


def get_dominant_freq(signal, fps, freq_min, freq_max):
    """FFT-based dominant tapping/closure frequency for one recording."""
    signal = np.nan_to_num(signal, nan=np.nanmean(signal))
    sig_range = signal.max() - signal.min()
    if sig_range == 0:
        return None, None
    max_frames = int(30 * fps)
    s = signal[:max_frames] if len(signal) > max_frames else signal
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    s = detrend(s)
    n = len(s)
    freqs = fftfreq(n, d=1.0 / fps)
    fft_vals = np.abs(fft(s))
    mask = (freqs >= freq_min) & (freqs <= freq_max)
    pf, pv = freqs[mask], fft_vals[mask]
    if len(pv) == 0:
        return None, None
    dom = pf[np.argmax(pv)]
    return dom, fps / dom


def segment_recording(signal, activity, fps):
    """
    Full valley-detection + flagging + segment-labeling pipeline for one
    recording. Automatically branches finger-tapping vs fist-closure
    thresholds (from src/config.py) based on the activity name.

    Returns: (clipped_signal, valleys, valley_flags, seg_flags)
      valley_flags : list of lists, e.g. ['TOO_SHALLOW'], ['BAD_RHYTHM'], []
      seg_flags    : list of segment labels, e.g. 'TAPPING'/'CLOSURE',
                     'DELAYED_START', 'TAIL', 'PAUSE'
    """
    signal = np.nan_to_num(signal, nan=np.nanmean(signal))
    fist = _is_fist(activity)

    if fist:
        p01, p99 = np.percentile(signal, 1), np.percentile(signal, 99)
        signal = np.clip(signal, p01, p99)
        prominence, depth_thresh = PROMINENCE_FIST, DEPTH_THRESH_FIST
        freq_min, freq_max = FREQ_MIN_FIST, FREQ_MAX_FIST
    else:
        prominence, depth_thresh = PROMINENCE_FT, DEPTH_THRESH_FT
        freq_min, freq_max = FREQ_MIN_FT, FREQ_MAX_FT

    n = len(signal)
    sig_min = signal.min()
    sig_range = signal.max() - sig_min
    sig_norm = (signal - sig_min) / sig_range if sig_range > 0 else signal

    dom_freq, expected_interval = get_dominant_freq(signal, fps, freq_min, freq_max)

    if fist:
        min_distance = max(3, int(MIN_CLOSURE_SEC * fps))
    else:
        min_distance = max(3, int(expected_interval * 0.4)) if expected_interval else 3

    valleys, _ = find_peaks(-signal, prominence=prominence * sig_range, distance=min_distance)
    if len(valleys) == 0:
        return signal, valleys, [], []

    recording_sec = n / fps
    apply_rhythm_check = (not fist) or (recording_sec >= MIN_RHYTHM_CHECK_SEC)
    big_pause_frames = int(1.0 * fps)

    valley_flags = []
    for i, v in enumerate(valleys):
        flags = []
        if sig_norm[v] > depth_thresh:
            flags.append('TOO_SHALLOW')
        if apply_rhythm_check and dom_freq is not None and i > 0:
            lo = expected_interval * (1 - RHYTHM_TOLERANCE)
            hi = expected_interval * (1 + RHYTHM_TOLERANCE)
            if not (lo <= (v - valleys[i - 1]) <= hi):
                flags.append('BAD_RHYTHM')
        valley_flags.append(flags)

    boundaries = np.concatenate([[0], valleys, [n]])
    seg_flags = []
    move_label = 'CLOSURE' if fist else 'TAPPING'
    for i in range(len(boundaries) - 1):
        dur = boundaries[i + 1] - boundaries[i]
        if i == 0:
            seg_flags.append('DELAYED_START')
        elif i == len(boundaries) - 2:
            seg_flags.append('TAIL')
        elif apply_rhythm_check and dom_freq is not None:
            lo = expected_interval * (1 - RHYTHM_TOLERANCE)
            hi = expected_interval * (1 + RHYTHM_TOLERANCE)
            seg_flags.append('PAUSE' if (dur > hi and dur > big_pause_frames) else move_label)
        else:
            seg_flags.append('PAUSE' if dur > big_pause_frames else move_label)

    return signal, valleys, valley_flags, seg_flags
