# iRBD Classifier — Project README

This document explains the whole repo: what every file does, what order to run things in, and the key decisions/findings made while building it. Read this whenever you've lost track of what's going on.

---

## The big idea

Raw motion-capture data flows through a pipeline of steps. Each step is a short notebook that calls reusable functions from `src/`, and saves its output as a checkpoint file for the next step to read. Nothing is one giant script anymore.

```
data/raw/*.csv
      ↓  (01_load_data.ipynb)
data/processed/loaded_data.csv
      ↓  (04_manual_qc.ipynb)
data/processed/manual_cleaned_data.csv
      ↓  (05_feature_extraction.ipynb)
data/processed/feature_df.csv, feature_df_z.csv, feature_df_dual.csv
      ↓  (06_classifiers_auroc.ipynb)
AUROC results
```

`02_signal_construction.ipynb` and `03_automated_qc.ipynb` are supporting/exploratory notebooks — useful, not blocking.

---

## Folder structure

```
Lara_classifier_v2/
├── src/                    ← reusable code, never run directly
├── notebooks/               ← the pipeline steps, run in order
├── data/
│   ├── raw/                 ← original CSVs, never modified
│   └── processed/           ← checkpoints between pipeline stages
├── qc/                      ← your manual review's saved decisions
├── results/                 ← (for final figures/outputs, if used)
├── .git/, .gitignore
```

---

## `src/` — the engine

You never run these files directly. Notebooks `import` functions from them. Edit one, then re-run the reload cell at the top of your notebook to pick up the change without restarting the kernel.

### `config.py`
Every constant used everywhere: raw file paths, column names (`COL_SUBJECT`, `COL_SIDE`, etc.), the two final signal column names, FFT/segmentation thresholds (`RHYTHM_TOLERANCE`, `DEPTH_THRESH_FT`, `PROMINENCE_FIST`, `MIN_CLOSURE_SEC`, etc.), and `PROJECT_ROOT`/`DATA_RAW`/`DATA_PROCESSED`/`QC_DIR` (anchored to this file's location, not the notebook's working directory — this fixed a real bug where relative paths broke depending on where a notebook was run from).

**Known-fixed bug:** `MIN_CLOSURE_SEC` was originally mis-copied as `0.2`; the actual value used in your real fist-closure pipeline is `0.1`. Corrected.

### `data_loading.py`
- `load_all_cohorts()` — reads the 4 raw cohort CSVs, tags each row with a `cohort` column.
- `clean_labels()` — maps the raw `group` column to a clean binary `label` (0=HC, 1=RBD).
- `load_and_clean()` — does both, plus prints a verification summary (subject counts, class balance, Cologne subcohort breakdown).

### `signal_processing.py`
The most-reused file. Two parts:
1. **Final signal construction** — `compute_final_signals()` builds `signal_34_supervisor_norm` (finger tapping) and `signal_35_fist_new` (fist closure) from raw hand-landmark coordinates. Verified byte-for-byte identical to the original notebook's output (`.describe()` matched exactly on all 8 summary stats, both signals).
2. **FFT + motion segmentation** — `segment_recording()` and `get_dominant_freq()`: the algorithm that finds valleys (taps/closures) in a signal, flags shallow/off-rhythm ones, and labels segments as TAPPING/CLOSURE/PAUSE/DELAYED_START/TAIL. Used by both the automated QC notebook (`03`) and the manual QC tool (`04`) — same function, so what you see in manual review matches what the automated pass would produce. Also includes `check_signal_quality()` (rejects spike-artifact or flat-signal recordings, used by the fist-closure pipeline only).

### `qc_manual.py`
Your interactive manual review tool. Not from the original notebook — built during this project.
- `build_review_queue()` — either every recording (worst-first, scored by FFT suspicion) or a hand-picked list.
- `start_review()` — the click-drag interactive window (matplotlib `qt` backend). Click-drag marks a bad frame range; Undo/Save & Next buttons.
- `apply_manual_frame_removal()` — reads everything you've ever saved and returns a cleaned copy of your dataframe. Never touches raw CSVs.
- `generate_before_after_report()` — two-panel comparison PDF per reviewed recording.

### `features.py`
Turns cleaned per-frame signal data into per-recording features: amplitude, speed, dominant frequency, acceleration stats, consistency (autocorrelation-based), fatigue ratios. `build_feature_table()` for single-task, `build_feature_table_dual_fist()` for dual-task fist (triangle + chain signals).

**Not yet independently verified** against the original notebook's exact numbers (unlike `signal_processing.py`, which was).

### `classifiers.py`
- `build_and_train()` / `build_and_train_mi()` — StandardScaler → SelectKBest → GridSearchCV(LogisticRegression) + GridSearchCV(SVC) → soft-voting ensemble. The `_mi` version uses mutual-info feature selection (used for the fist task).
- `combine_subject_scores()` — sums probabilities across both hands/tasks per subject. **Uses `sum`, matching the original exactly** (a `mean`-based alternative was considered and reverted — see "Key decisions" below).
- `run_three_splits()` — the paper's three train/test splits (CogTrAIL↔ID-CON, and a random 10HC+10iRBD holdout, `seed=42`, confirmed to match the original notebook's seed exactly).
- `run_external_validation()` — train once on all of Cologne, test separately on Innsbruck/London/Marburg. This is where the paper's target numbers (Innsbruck~0.71, London~0.82, Marburg~0.60) come from — **not** from the three splits.

---

## `notebooks/` — the pipeline, in order

| # | Notebook | Reads | Writes |
|---|---|---|---|
| 01 | `01_load_data.ipynb` | raw CSVs | `loaded_data.csv` |
| 02 | `02_signal_construction.ipynb` | `loaded_data.csv` | (nothing downstream — exploratory only) |
| 03 | `03_automated_qc.ipynb` | `loaded_data.csv` | `automated_qc_finger_tapping.csv`, `automated_qc_fist.csv` |
| 04 | `04_manual_qc.ipynb` | `loaded_data.csv` | `manual_cleaned_data.csv` (via `qc/manual_frame_removals.csv`) |
| 05 | `05_feature_extraction.ipynb` | `manual_cleaned_data.csv` | `feature_df.csv`, `feature_df_z.csv`, `feature_df_dual.csv` |
| 06 | `06_classifiers_auroc.ipynb` | `feature_df*.csv` | AUROC results (printed, not saved) |

Every notebook starts with a **reload cell** — always run it first. It re-imports everything from `src/` fresh, so edits to `.py` files take effect without a kernel restart.

**Not built yet:** `07` (SHAP/explainability), `08` (exploratory plots), `09` (clustering), `99` (scratch diagnostics). None of these block the core pipeline.

---

## `data/` and `qc/`

- **`data/raw/`** — your 4 original cohort CSVs. Never modified, ever.
- **`data/processed/`** — every checkpoint. This is how notebooks hand off to each other.
- **`qc/manual_frame_removals.csv`** — every bad frame range you've ever clicked and saved, across every session. Cumulative, forever. Applying it never touches raw data.
- **`qc/manual_review_log.csv`** — (if using the resume-log version) tracks what you've already reviewed, so re-running doesn't repeat work.

---

## Key decisions & findings (project history)

**1. `sum` vs `mean` in `combine_subject_scores()`.** Sum was flagged as potentially biased (subjects have different numbers of contributing recordings after QC), and briefly changed to `mean`. **Reverted to `sum`** to match the original notebook exactly — this is a decision you can revisit later, deliberately, not something that should silently differ from your original.

**2. The "0.82" mystery — solved.** 0.82 is not from the three-split evaluation at all. It's the *paper's target* for external validation on London (see `run_external_validation`), printed in the original notebook's cell 18 alongside your actual achieved result: **0.759** (finger-tapping only, raw data). Your own notebook already explained the gap: *"Paper used finger-tapping + fist combined. Your result uses finger-tapping only."* Not yet tested on manually-cleaned data.

**3. Cell 51 of the original notebook (automated `clean_data_*.csv` extraction) is dead code** — every line is commented out, with three competing draft versions stacked inside it. The `clean_data_*.csv` files on disk were produced by some earlier, no-longer-present version of this logic, not by anything currently in the notebook. `03_automated_qc.ipynb` was rebuilt instead from your actual working finger-tapping and fist-closure v2 cells (pasted directly, not from cell 51).

**4. `MIN_CLOSURE_SEC` bug** — was `0.2` in early ports, corrected to `0.1` to match your real working fist-closure code (the original had a comment/value mismatch: code said `0.1` but a leftover comment said "0.2s").

**5. `signal_processing.py` is verified exact** — `compute_final_signals()`'s output was checked via `.describe()` against the original notebook, matching on every statistic (count, mean, std, min, all quartiles, max) for both final signals.

**6. Random seed for Split 3's holdout (`np.random.seed(42)`) — confirmed to match the original exactly**, checked directly against cell 16's source.

---

## How to actually use this

**Run the whole thing fresh:** `01` → `04` → `05` → `06`, in order.

**Changed something in `src/`?** Save it, then re-run the reload cell at the top of whichever notebook you're using — no kernel restart needed.

**Only need new results after one change?** Re-run only the notebook after the thing you changed, plus everything downstream of it. You don't need to redo everything from `01`.

**Want to review more recordings?** Use `build_review_queue()` + `start_review()` in `04` again — it's fully resumable, and every session adds to the same `manual_frame_removals.csv`.
