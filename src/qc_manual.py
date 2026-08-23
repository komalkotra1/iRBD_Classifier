# ══════════════════════════════════════════════════════════════════════════
# src/qc_manual.py
# ══════════════════════════════════════════════════════════════════════════
# Your manual QC tool, refactored into importable functions. Notably:
# segment_recording() is NOT duplicated here — it's imported from
# src/signal_processing.py, the same copy your main pipeline uses. This is
# the fix for the duplication problem (original cell 39).
#
# What changed vs the flat script version:
#   - segment_recording/get_dominant_freq now imported, not copy-pasted
#   - the whole interactive review session is wrapped in start_review(),
#     so a notebook cell just calls it instead of pasting ~300 lines
#   - REMOVAL_FILE now defaults to 'qc/manual_frame_removals.csv' to match
#     the new folder structure — see IMPORTANT note below before first use.
# ══════════════════════════════════════════════════════════════════════════

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector
from matplotlib.ticker import MultipleLocator
from matplotlib.backends.backend_pdf import PdfPages
import ipywidgets as widgets
from IPython.display import display

from src.config import (
    COL_SUBJECT, COL_SIDE, COL_ACTIVITY, COHORT_FPS, SEG_COLORS, SIGNAL_34, SIGNAL_35,
    QC_DIR,
)
from src.signal_processing import segment_recording

# ══════════════════════════════════════════════════════════════════════════
# IMPORTANT — path migration from your old flat-folder setup:
# Your existing manual_frame_removals.csv (with all your finger-tapping,
# fist, and fist-dual work) is sitting in the OLD Lara_classifier folder,
# at the top level. Copy it into Lara_classifier_v2/qc/ before running
# anything here, or you'll start from an empty file and lose nothing —
# but you'd have to redo the review. The path below expects it at:
#   Lara_classifier_v2/qc/manual_frame_removals.csv
# ══════════════════════════════════════════════════════════════════════════
DEFAULT_REMOVAL_FILE = str(QC_DIR / 'manual_frame_removals.csv')

SIGNAL_COL_BY_ACTIVITY = {
    'finger-tapping':      SIGNAL_34,
    'finger-tapping-dual': SIGNAL_34,
    'fist':                'signal_35_fist_new',
    'fist-dual':           'signal_35_fist_new',
}


def _get_group(df, cohort, subject, side, activity):
    g = df[(df['cohort'] == cohort) & (df[COL_SUBJECT] == subject) &
           (df[COL_SIDE] == side) & (df[COL_ACTIVITY] == activity)]
    if 'timestamp' in g.columns:
        g = g.sort_values('timestamp')
    return g


def _expand_entry(entry):
    if isinstance(entry, tuple):
        subject, side = entry
        return [(subject, side)]
    return [(entry, 'left'), (entry, 'right')]


# ── Building the review queue ────────────────────────────────────────────

def build_review_queue(df, activities, review_all=True, bad_subjects_by_cohort=None):
    """
    Returns a list of {'cohort','subject','side','activity'} dicts to review.

    review_all=True  → every recording for `activities`, sorted worst-first
                        by FFT suspicion score (shallow/bad-rhythm valleys).
    review_all=False → only entries in bad_subjects_by_cohort (same format
                        as before: bare ID = both sides, (ID, side) = one side).
    """
    if review_all:
        print(f'Scanning all recordings for {activities} and scoring by QC '
              f'suspicion (worst-first ordering)...')
        base = (df[['cohort', COL_SUBJECT, COL_SIDE, COL_ACTIVITY]]
                .drop_duplicates().reset_index(drop=True))
        rows = []
        for _, r in base.iterrows():
            cohort, subj, side, act = r['cohort'], r[COL_SUBJECT], r[COL_SIDE], r[COL_ACTIVITY]
            if act not in activities:
                continue
            sig_col = SIGNAL_COL_BY_ACTIVITY.get(act)
            if sig_col is None:
                continue
            g = _get_group(df, cohort, subj, side, act)
            if sig_col not in g.columns or len(g) < 10:
                continue
            fps = COHORT_FPS.get(cohort, 25.0)
            _, valleys, valley_flags, seg_flags = segment_recording(g[sig_col].values, act, fps)
            n_shallow = sum('TOO_SHALLOW' in vf for vf in valley_flags)
            n_bad_rhy = sum('BAD_RHYTHM' in vf for vf in valley_flags)
            n_pause = seg_flags.count('PAUSE')
            n_valleys = max(len(valleys), 1)
            score = (n_shallow + n_bad_rhy) / n_valleys + 0.3 * n_pause
            rows.append({'cohort': cohort, 'subject': subj, 'side': side,
                         'activity': act, 'score': round(score, 3)})
        all_df = pd.DataFrame(rows).sort_values('score', ascending=False).reset_index(drop=True)
        patients = all_df[['cohort', 'subject', 'side', 'activity']].to_dict('records')
    else:
        bad_subjects_by_cohort = bad_subjects_by_cohort or {}
        patients = [
            {'cohort': cohort, 'subject': subj, 'side': side, 'activity': act}
            for cohort, entries in bad_subjects_by_cohort.items()
            for entry in entries
            for subj, side in _expand_entry(entry)
            for act in activities
        ]

    print(f'{len(patients)} recordings queued for review' + (' (worst-first)' if review_all else ''))
    if not review_all:
        for p in patients:
            print(f"  {p['cohort']:10s} {str(p['subject']):10s} {p['side']:6s} {p['activity']}")
    return patients


# ── Storage ───────────────────────────────────────────────────────────────

def load_removals(removal_file=DEFAULT_REMOVAL_FILE):
    if os.path.exists(removal_file):
        return pd.read_csv(removal_file, dtype={'subject': str})
    return pd.DataFrame(columns=['cohort', 'subject', 'side', 'activity',
                                  'start_frame', 'end_frame', 'note', 'timestamp'])


def append_removals(cohort, subject, side, activity, ranges, note='', removal_file=DEFAULT_REMOVAL_FILE):
    if not ranges:
        return
    existing = load_removals(removal_file)
    new_rows = pd.DataFrame([{
        'cohort': cohort, 'subject': str(subject), 'side': side, 'activity': activity,
        'start_frame': s, 'end_frame': e, 'note': note,
        'timestamp': pd.Timestamp.now().isoformat(timespec='seconds'),
    } for s, e in ranges])
    out = pd.concat([existing, new_rows], ignore_index=True)
    os.makedirs(os.path.dirname(removal_file) or '.', exist_ok=True)
    out.to_csv(removal_file, index=False)


# ── Interactive review session ───────────────────────────────────────────

def start_review(df, patients_to_review, removal_file=DEFAULT_REMOVAL_FILE):
    """
    Launches the click-drag interactive review widget. Requires %matplotlib
    qt (set automatically here) — a native window pops up per recording.
    """
    get_ipython().run_line_magic('matplotlib', 'qt')

    session = {'idx': 0, 'ranges': [], 'spans': [], 'span_selector': None, 'fig': None, 'ax': None}

    def draw_patient(pos):
        if session['fig'] is not None:
            plt.close(session['fig'])

        p = patients_to_review[pos]
        cohort, subject, side, activity = p['cohort'], p['subject'], p['side'], p['activity']
        sig_col = SIGNAL_COL_BY_ACTIVITY.get(activity)
        g = _get_group(df, cohort, subject, side, activity)

        if sig_col is None or sig_col not in g.columns or len(g) < 5:
            print(f'⚠️  Could not find data for {p} — skipping.')
            return False

        fps = COHORT_FPS.get(cohort, 25.0)
        signal, valleys, valley_flags, seg_flags = segment_recording(g[sig_col].values, activity, fps)
        session['ranges'] = []
        session['spans'] = []

        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(signal, color='black', lw=0.9, zorder=3)

        boundaries = np.concatenate([[0], valleys, [len(signal)]])
        seen = set()
        for i, sflag in enumerate(seg_flags):
            color = SEG_COLORS.get(sflag, 'gray')
            label = sflag if sflag not in seen else ''
            ax.axvspan(boundaries[i], boundaries[i + 1], alpha=0.2, color=color, label=label)
            seen.add(sflag)
        for v, vflags in zip(valleys, valley_flags):
            color = 'orange' if 'TOO_SHALLOW' in vflags else 'red' if 'BAD_RHYTHM' in vflags else 'green'
            ax.scatter(v, signal[v], color=color, zorder=5, s=30)

        ax.set_title(f'[{pos+1}/{len(patients_to_review)}]  {cohort} | {subject} | {side} | {activity}  '
                     f'({len(signal)} frames)  —  drag to mark a bad range')
        ax.set_xlabel('frame index')
        ax.xaxis.set_major_locator(MultipleLocator(max(1, len(signal) // 40)))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(which='major', alpha=0.35)
        ax.grid(which='minor', alpha=0.08)
        ax.legend(fontsize=7, loc='upper right', ncol=4)
        fig.tight_layout()

        def onselect(xmin, xmax):
            start, end = int(round(xmin)), int(round(xmax))
            start = max(0, start)
            end = min(len(signal) - 1, end)
            if end <= start:
                return
            session['ranges'].append((start, end))
            span = ax.axvspan(start, end, color='red', alpha=0.35)
            session['spans'].append(span)
            fig.canvas.draw_idle()
            status.value = f'Marked frames {start}–{end}. Total this patient: {session["ranges"]}'

        span_selector = SpanSelector(ax, onselect, 'horizontal', useblit=True,
                                      props=dict(alpha=0.25, facecolor='red'), interactive=False)
        session['span_selector'] = span_selector
        session['fig'], session['ax'] = fig, ax
        plt.show()
        return True

    def undo_last(b):
        if session['ranges']:
            session['ranges'].pop()
            span = session['spans'].pop()
            span.remove()
            session['fig'].canvas.draw_idle()
            status.value = f'Removed last mark. Remaining: {session["ranges"]}'
        else:
            status.value = 'Nothing to undo.'

    def save_and_advance(b):
        p = patients_to_review[session['idx']]
        append_removals(p['cohort'], p['subject'], p['side'], p['activity'],
                         session['ranges'], note=note_box.value, removal_file=removal_file)
        note_box.value = ''
        status.value = f'Saved {len(session["ranges"])} range(s) for {p}.'
        if session['idx'] < len(patients_to_review) - 1:
            session['idx'] += 1
            draw_patient(session['idx'])
        else:
            status.value = 'All patients in your list are done. Removals saved to ' + removal_file

    undo_btn = widgets.Button(description='Undo last', button_style='warning')
    save_btn = widgets.Button(description='Save & Next ➡', button_style='success')
    note_box = widgets.Text(placeholder='optional note for this patient', layout=widgets.Layout(width='400px'))
    status = widgets.HTML()

    undo_btn.on_click(undo_last)
    save_btn.on_click(save_and_advance)

    display(widgets.VBox([status, note_box, widgets.HBox([undo_btn, save_btn])]))
    draw_patient(session['idx'])


# ── Applying removals ─────────────────────────────────────────────────────

def apply_manual_frame_removal(df, removal_file=DEFAULT_REMOVAL_FILE):
    """
    Removes specific frame ranges marked via start_review(). Frame indices
    are positional (0-based) within each recording, ordered by timestamp —
    matches exactly what was shown on screen during review.
    Original CSVs are never touched; returns a filtered copy of df.
    """
    if not os.path.exists(removal_file):
        print('No frame removals file found — returning df unchanged.')
        return df.copy()

    rem = pd.read_csv(removal_file, dtype={'subject': str})
    df = df.copy()
    keep_mask = pd.Series(True, index=df.index)
    total_removed = 0

    for _, r in rem.iterrows():
        cohort, subj, side, act = r['cohort'], str(r['subject']), r['side'], r['activity']
        start, end = int(r['start_frame']), int(r['end_frame'])

        grp = df[(df['cohort'] == cohort) & (df[COL_SUBJECT].astype(str) == subj) &
                  (df[COL_SIDE] == side) & (df[COL_ACTIVITY] == act)]
        if 'timestamp' in grp.columns:
            grp = grp.sort_values('timestamp')
        ordered_index = grp.index.to_numpy()
        if len(ordered_index) == 0:
            continue

        end = min(end, len(ordered_index) - 1)
        remove_idx = ordered_index[start:end + 1]
        keep_mask.loc[remove_idx] = False
        total_removed += len(remove_idx)

    df_clean = df[keep_mask]
    print(f'Removed {total_removed:,} frames from {len(rem)} marked range(s) '
          f'across {rem[["cohort","subject","side","activity"]].drop_duplicates().shape[0]} recordings.')
    return df_clean


# ── Before/after report ───────────────────────────────────────────────────

def _get_group_from(df_use, cohort, subject, side, activity):
    g = df_use[(df_use['cohort'] == cohort) & (df_use[COL_SUBJECT].astype(str) == str(subject)) &
               (df_use[COL_SIDE] == side) & (df_use[COL_ACTIVITY] == activity)]
    if 'timestamp' in g.columns:
        g = g.sort_values('timestamp')
    return g


def generate_before_after_report(df_before, df_after, patients, output_pdf=None):
    """
    Re-runs segmentation on both the original and cleaned signal for each
    patient and saves a two-panel comparison PDF (one page per recording).
    """
    if output_pdf is None:
        output_pdf = str(QC_DIR / 'manual_qc_before_after.pdf')
    with PdfPages(output_pdf) as pdf:
        for p in patients:
            cohort, subject, side, activity = p['cohort'], p['subject'], p['side'], p['activity']
            sig_col = SIGNAL_COL_BY_ACTIVITY.get(activity)
            fps = COHORT_FPS.get(cohort, 25.0)

            g_before = _get_group_from(df_before, cohort, subject, side, activity)
            g_after = _get_group_from(df_after, cohort, subject, side, activity)

            if sig_col not in g_before.columns or len(g_before) < 5:
                print(f'⚠️  Skipping {p} — no data found.')
                continue

            sig_before, val_b, vf_b, sf_b = segment_recording(g_before[sig_col].values, activity, fps)
            fig, axes = plt.subplots(2, 1, figsize=(14, 8))

            ax = axes[0]
            ax.plot(sig_before, color='black', lw=0.9, zorder=3)
            boundaries = np.concatenate([[0], val_b, [len(sig_before)]])
            seen = set()
            for i, sflag in enumerate(sf_b):
                color = SEG_COLORS.get(sflag, 'gray')
                lbl = sflag if sflag not in seen else ''
                ax.axvspan(boundaries[i], boundaries[i + 1], alpha=0.2, color=color, label=lbl)
                seen.add(sflag)
            for v, vflags in zip(val_b, vf_b):
                c = 'orange' if 'TOO_SHALLOW' in vflags else 'red' if 'BAD_RHYTHM' in vflags else 'green'
                ax.scatter(v, sig_before[v], color=c, zorder=5, s=25)
            ax.set_title(f'BEFORE  ({len(sig_before)} frames)')
            ax.legend(fontsize=7, loc='upper right', ncol=4)
            ax.grid(alpha=0.3)

            if sig_col in g_after.columns and len(g_after) >= 5:
                sig_after, val_a, vf_a, sf_a = segment_recording(g_after[sig_col].values, activity, fps)
                ax = axes[1]
                ax.plot(sig_after, color='black', lw=0.9, zorder=3)
                boundaries = np.concatenate([[0], val_a, [len(sig_after)]])
                seen = set()
                for i, sflag in enumerate(sf_a):
                    color = SEG_COLORS.get(sflag, 'gray')
                    lbl = sflag if sflag not in seen else ''
                    ax.axvspan(boundaries[i], boundaries[i + 1], alpha=0.2, color=color, label=lbl)
                    seen.add(sflag)
                for v, vflags in zip(val_a, vf_a):
                    c = 'orange' if 'TOO_SHALLOW' in vflags else 'red' if 'BAD_RHYTHM' in vflags else 'green'
                    ax.scatter(v, sig_after[v], color=c, zorder=5, s=25)
                n_removed = len(sig_before) - len(sig_after)
                ax.set_title(f'AFTER manual cleaning  ({len(sig_after)} frames, {n_removed} removed)')
                ax.legend(fontsize=7, loc='upper right', ncol=4)
                ax.grid(alpha=0.3)
            else:
                axes[1].text(0.5, 0.5, 'No change / no data after cleaning',
                             ha='center', va='center', transform=axes[1].transAxes)

            fig.suptitle(f'{cohort} | {subject} | {side} | {activity}', fontsize=12, fontweight='bold')
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    print(f'Saved before/after report: {output_pdf}  ({len(patients)} recordings)')