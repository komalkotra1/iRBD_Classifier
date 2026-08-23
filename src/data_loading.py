# ══════════════════════════════════════════════════════════════════════════
# src/data_loading.py
# ══════════════════════════════════════════════════════════════════════════
# Loads the 4 raw cohort CSVs, merges them, and cleans the group labels
# into a binary 0/1 'label' column.
#
# Corresponds to: original notebook cell 3 (Load and clean data).
# NOTE: cell 3 defined clean_labels() twice (the second silently overwrote
# the first — same logic either way). Only one copy kept here.
# ══════════════════════════════════════════════════════════════════════════

import os
import pandas as pd

from src.config import COL_SUBJECT, COL_GROUP, COL_ACTIVITY, FILE_PATHS


def load_all_cohorts(file_paths=FILE_PATHS):
    """Reads each cohort CSV, tags it with a 'cohort' column, concatenates."""
    frames = []
    for name, path in file_paths.items():
        if not os.path.exists(path):
            print(f'  [WARNING] {path} not found — skipping {name}')
            continue
        d = pd.read_csv(path)
        d['cohort'] = name
        frames.append(d)
        print(f'  {name:12s}: {len(d):>8,} rows | {d[COL_SUBJECT].nunique():>3} subjects')
    return pd.concat(frames, ignore_index=True)


def clean_labels(df):
    """Maps the raw 'group' column to a binary 0 (HC) / 1 (RBD) 'label' column."""
    def mg(x):
        s = str(x).strip().upper()
        return 1 if 'RBD' in s else (0 if s == 'HC' else None)

    df = df.copy()
    df['label'] = df[COL_GROUP].map(mg)
    n = len(df)
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    print(f'  Dropped {n - len(df):,} rows with missing/unknown group')
    return df


def load_and_clean(file_paths=FILE_PATHS, verbose=True):
    """One-call convenience: load all cohorts + clean labels + print summary.

    This is what notebooks/01_load_data.ipynb calls — equivalent to the
    bottom half of the original notebook's cell 3.
    """
    print('Loading cohorts...')
    df_raw = load_all_cohorts(file_paths)
    df = clean_labels(df_raw)

    if verbose:
        print(f'\nTotal rows    : {len(df):,}')
        print(f'Total subjects: {df[COL_SUBJECT].nunique()}')
        print('\nClass distribution:')
        print(df.groupby(['cohort', 'group'])['subject'].nunique().unstack(fill_value=0))
        print('\nActivities found:')
        print(df[COL_ACTIVITY].value_counts())

        assert 'study_group' in df.columns, \
            'study_group column missing — needed for Cologne subcohort split'
        print('\nstudy_group values in Cologne cohort:')
        print(df[df['cohort'] == 'cologne']['study_group'].value_counts())
        print('\nCologne subjects by study_group and group:')
        print(df[df['cohort'] == 'cologne']
              .groupby(['study_group', 'group'])['subject']
              .nunique().unstack(fill_value=0))
        print('\nstudy_group mapping:')
        print('  0.0 = CogTrAIL (numeric subject IDs: RBD-NNN, HC-RBD-NNN)')
        print('  1.0 = ID-CON   (alphanum subject IDs: RBD-XXNN, HC-RBD-XXNN)')
        print('  NaN = dropped by clean_labels (group=NaN, e.g. HC-RBD-670)')

    return df
