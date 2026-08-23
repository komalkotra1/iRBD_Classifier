# ══════════════════════════════════════════════════════════════════════════
# src/features.py
# ══════════════════════════════════════════════════════════════════════════
# Per-repetition and aggregate feature extraction — amplitude, speed,
# frequency, acceleration, consistency, fatigue.
#
# Corresponds to: original notebook cell 10.
#
# ONE DELIBERATE CHANGE from the original: the original relied on
# SIGNAL_34_Z / SIGNAL_35_Z as implicit global variables, created
# dynamically by add_zscore_signal() in cell 8 and only existing if that
# cell had already run. Here, build_feature_table() takes the z-score
# column names as explicit parameters instead — same behavior, but no
# hidden dependency on notebook execution order.
# ══════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.fft import rfftfreq
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LinearRegression

from src.config import (
    COL_SUBJECT, COL_SIDE, COL_ACTIVITY, COL_REP, COL_AGE, COL_SEX,
    ACTIVITY_34, ACTIVITY_35, N_REPS, FPS_DEFAULT, SIGNAL_34, SIGNAL_35,
)


def get_fps(group_df, fps_default=FPS_DEFAULT):
    if 'timestamp' in group_df.columns:
        t = group_df['timestamp'].dropna().values
        if len(t) > 1:
            d = np.diff(np.sort(t))
            d = d[d > 0]
            if len(d) > 0:
                return float(1000.0 / np.median(d))
    return fps_default


def trapz_safe(y):
    return np.trapezoid(y) if hasattr(np, 'trapezoid') else np.trapz(y)


def compute_rep_features(rep_signal, fps):
    s = np.array(rep_signal, dtype=float)
    N = len(s)
    if N < 3:
        return {}
    amplitude = float(s.max() - s.min())
    duration = float(N / fps)
    speed = amplitude / duration if duration > 0 else 0.0
    freqs = rfftfreq(N, d=1.0 / fps)
    fft_mag = np.abs(np.fft.rfft(s))
    dom_freq = float(freqs[np.argmax(fft_mag[1:]) + 1]) if len(freqs) > 1 else 0.0
    dt = 1.0 / fps
    velocity = np.diff(s) / dt
    accel = np.diff(velocity) / dt if len(velocity) > 1 else np.array([0.0])
    return {
        'amplitude': amplitude,
        'duration': duration,
        'speed': speed,
        'freq': dom_freq,
        'accel_mean': float(np.mean(accel)),
        'accel_max': float(np.max(accel)),
        'accel_min': float(np.min(accel)),
        'accel_std': float(np.std(accel)),
    }


def compute_consistency(full_signal):
    s = np.array(full_signal, dtype=float)
    L2 = np.sqrt(np.sum(s ** 2))
    if L2 == 0:
        return {'consistency': 0.0, 'auc_ratio': 0.0}
    autocorr = np.correlate(s, s, mode='full') / (L2 ** 2)
    autocorr = autocorr[len(autocorr) // 2:]
    D = len(autocorr)
    Pmax = float(autocorr[0])
    x = np.arange(D)
    triangle = np.maximum(-2 * Pmax / D * x + Pmax, 0)
    envelope = uniform_filter1d(np.abs(autocorr), size=max(1, D // 10))
    peaks, _ = scipy_signal.find_peaks(autocorr, height=0)
    if len(peaks) == 0:
        return {'consistency': 0.0, 'auc_ratio': 0.0}
    consistency = float(np.sum(np.abs(triangle[peaks] - autocorr[peaks])))
    AT = float(trapz_safe(triangle))
    AE = float(trapz_safe(envelope))
    auc_ratio = (AE / AT * 100) if AT != 0 else 0.0
    return {'consistency': consistency, 'auc_ratio': auc_ratio}


def compute_trend(values, name):
    if len(values) < 2:
        return {f'trend_{name}': 0.0}
    x = np.arange(len(values)).reshape(-1, 1)
    y = np.array(values, dtype=float)
    mean = np.mean(y)
    if mean == 0:
        return {f'trend_{name}': 0.0}
    slope = float(LinearRegression().fit(x, y).coef_[0])
    return {f'trend_{name}': slope / mean * 100}


def extract_features(group_df, signal_col, n_reps=N_REPS, per_rep_minmax=True):
    fps = get_fps(group_df)
    group_df = group_df[group_df[COL_REP] < n_reps].copy()
    rep_ids = sorted(group_df[COL_REP].unique())
    if len(rep_ids) < 5:
        return {}
    if signal_col not in group_df.columns:
        return {}

    per_rep = {k: [] for k in ['amplitude', 'duration', 'speed', 'freq',
                                'accel_mean', 'accel_max', 'accel_min', 'accel_std']}
    full_signal = []
    for rid in rep_ids:
        rd = group_df[group_df[COL_REP] == rid][signal_col].dropna().values
        if len(rd) < 3:
            continue
        if per_rep_minmax:
            s_min, s_max = rd.min(), rd.max()
            rep_signal = (rd - s_min) / (s_max - s_min) if s_max > s_min else np.zeros_like(rd, dtype=float)
        else:
            rep_signal = rd.astype(float)
        full_signal.extend(rep_signal.tolist())
        rf = compute_rep_features(rep_signal, fps)
        if rf:
            for k in per_rep:
                per_rep[k].append(rf[k])

    if len(per_rep['amplitude']) < 5:
        return {}

    features = {}
    for name, vals in per_rep.items():
        a = np.array(vals)
        features[f'{name}_mean'] = float(np.mean(a))
        features[f'{name}_median'] = float(np.median(a))
        features[f'{name}_min'] = float(np.min(a))
        features[f'{name}_max'] = float(np.max(a))
        features[f'{name}_std'] = float(np.std(a))

    features.update(compute_trend(per_rep['amplitude'], 'amplitude'))
    features.update(compute_trend(per_rep['duration'], 'duration'))
    if len(full_signal) > 10:
        features.update(compute_consistency(np.array(full_signal)))

    amps, spds = per_rep['amplitude'], per_rep['speed']
    if len(amps) >= 6:
        features['fatigue_amplitude'] = float(np.mean(amps[-3:]) / (np.mean(amps[:3]) + 1e-9))
        features['fatigue_speed'] = float(np.mean(spds[-3:]) / (np.mean(spds[:3]) + 1e-9))

    return features


def build_feature_table(df, signal_34_col=SIGNAL_34, signal_35_col=SIGNAL_35,
                         n_reps=N_REPS, per_rep_minmax=True):
    """
    signal_34_col / signal_35_col: which columns to use for each activity.
    Pass SIGNAL_34/SIGNAL_35 (raw) for per_rep_minmax=True, or your
    z-score column names (e.g. from add_zscore_signal()) for
    per_rep_minmax=False.
    """
    records = []
    grouped = df.groupby([COL_SUBJECT, COL_SIDE, COL_ACTIVITY])
    skipped = 0
    print(f'Extracting features ({len(grouped)} recordings, per_rep_minmax={per_rep_minmax})...')
    for i, ((subj, side, act), g) in enumerate(grouped):
        if (i + 1) % 200 == 0:
            print(f'  {i+1}/{len(grouped)}...')
        if act == ACTIVITY_34:
            sig_col = signal_34_col
        elif act == ACTIVITY_35:
            sig_col = signal_35_col
        else:
            skipped += 1
            continue
        f = extract_features(g, signal_col=sig_col, n_reps=n_reps, per_rep_minmax=per_rep_minmax)
        if not f:
            skipped += 1
            continue
        meta = dict(
            subject=subj, side=side, activity=act,
            cohort=g['cohort'].iloc[0],
            label=int(g['label'].iloc[0]),
            age=float(g[COL_AGE].iloc[0]) if COL_AGE in g.columns else np.nan,
            sex=g[COL_SEX].iloc[0] if COL_SEX in g.columns else '',
        )
        meta.update(f)
        records.append(meta)
    feature_df = pd.DataFrame(records)
    print(f'Done: {len(feature_df)} recordings, {skipped} skipped')
    return feature_df


def build_feature_table_dual_fist(df, n_reps=N_REPS):
    """Dual-task fist features — uses triangle + chain signals (raw, no min-max)."""
    records = []
    skipped = 0
    grouped = df.groupby([COL_SUBJECT, COL_SIDE, COL_ACTIVITY, 'cohort'])
    print(f'Extracting dual-fist features ({len(grouped)} recordings)...')
    for i, ((subj, side, act, cohort), g) in enumerate(grouped):
        if (i + 1) % 200 == 0:
            print(f'  {i+1}/{len(grouped)}...')
        labels = g['label'].dropna().unique()
        if len(labels) == 0:
            skipped += 1
            continue
        label = int(labels[0])

        if act == ACTIVITY_34:
            f = extract_features(g, signal_col=SIGNAL_34, per_rep_minmax=True)
            if not f:
                skipped += 1
                continue
        elif act == ACTIVITY_35:
            f_tri = extract_features(g, signal_col='signal_35_triangle', per_rep_minmax=False)
            f_chain = extract_features(g, signal_col='signal_35_chain', per_rep_minmax=False)
            if not f_tri and not f_chain:
                skipped += 1
                continue
            f = {}
            for k, v in (f_tri or {}).items():
                f[f'tri_{k}'] = v
            for k, v in (f_chain or {}).items():
                f[f'chain_{k}'] = v
        else:
            continue

        if 'study_group' in g.columns:
            sg = g['study_group'].dropna()
            sv = sg.iloc[0] if len(sg) > 0 else np.nan
            subcohort = 'CogTrAIL' if sv == 0.0 else 'ID-CON' if sv == 1.0 else 'unknown'
        else:
            subcohort = 'unknown'

        f.update({
            'subject': subj, 'side': side, 'activity': act, 'cohort': cohort,
            'label': label,
            'age': float(g[COL_AGE].iloc[0]) if COL_AGE in g.columns else np.nan,
            'sex': g[COL_SEX].iloc[0] if COL_SEX in g.columns else '',
            'subcohort': subcohort,
        })
        records.append(f)
    feature_df_dual = pd.DataFrame(records)
    print(f'Done: {len(feature_df_dual)} recordings, {skipped} skipped')
    return feature_df_dual


def add_subcohort_column(df, *feature_dfs):
    """Maps Cologne study_group (0.0=CogTrAIL, 1.0=ID-CON) onto feature tables."""
    subgroup_map = df[df['cohort'] == 'cologne'].groupby('subject')['study_group'].first()
    for fdf in feature_dfs:
        fdf['subcohort'] = fdf['subject'].map(subgroup_map).apply(
            lambda v: 'CogTrAIL' if v == 0.0 else ('ID-CON' if v == 1.0 else 'unknown')
        )
    return feature_dfs


META_COLS = {'subject', 'side', 'activity', 'cohort', 'label', 'age', 'sex', 'subcohort'}


def get_feature_columns(feature_df, prefix_filter=None):
    """
    Returns numeric, non-meta column names.
    prefix_filter: e.g. ('tri_', 'chain_') to restrict to dual-fist columns.
    """
    cols = [c for c in feature_df.columns
            if c not in META_COLS and pd.api.types.is_numeric_dtype(feature_df[c])]
    if prefix_filter:
        cols = [c for c in cols if c.startswith(prefix_filter)]
    return cols
