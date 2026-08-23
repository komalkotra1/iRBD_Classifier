# ══════════════════════════════════════════════════════════════════════════
# src/classifiers.py
# ══════════════════════════════════════════════════════════════════════════
# Training functions (paper replication, section 2.4.3) + the three-split
# evaluation. Corresponds to original notebook cells 12, 15, 16.
#
# ONE DELIBERATE CHANGE: cell 16 ran near-identical ~60-line blocks three
# times (once per split) with only train/test subcohort filters differing.
# That's consolidated here into run_single_split(), called three times by
# run_three_splits() — same output, a third of the code.
# ══════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import ACTIVITY_34, ACTIVITY_35, N_FEAT_34, N_FEAT_35


# ═══════════════════════════════════════════════════════════════════════
# Core training functions  (cell 12, 15)
# ═══════════════════════════════════════════════════════════════════════

def get_class_weights(y_train):
    """Compute weight-hc and weight-rbd from training distribution."""
    n_hc = int((y_train == 0).sum())
    n_rbd = int((y_train == 1).sum())
    w_hc = (n_hc + n_rbd) / (2 * n_hc) if n_hc > 0 else 1.0
    w_rbd = (n_hc + n_rbd) / (2 * n_rbd) if n_rbd > 0 else 1.0
    return w_hc, w_rbd


def _lr_svm_ensemble(X_sel, y_train, w_hc, w_rbd, cv):
    """Shared LR+SVM grid-search-then-vote logic, used by both selection methods."""
    lr_gs = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        param_grid={
            'C': [0.01, 0.1, 1, 1.09, 1.9],
            'class_weight': [
                {0: 1.3, 1: 1.0}, {0: 1.2, 1: 1.0},
                {0: 1.0, 1: 1.0}, {0: w_hc, 1: w_rbd},
                'balanced', None,
            ]
        },
        scoring='roc_auc', cv=cv, n_jobs=-1
    )
    svm_gs = GridSearchCV(
        SVC(kernel='linear', probability=True, random_state=42),
        param_grid={
            'C': [0.01, 0.1, 1, 10],
            'class_weight': [
                {0: 1.2, 1: 1.0}, {0: 1.0, 1: 1.0},
                {0: w_hc, 1: w_rbd}, 'balanced', None,
            ]
        },
        scoring='roc_auc', cv=cv, n_jobs=-1
    )
    lr_gs.fit(X_sel, y_train)
    svm_gs.fit(X_sel, y_train)
    clf = VotingClassifier(
        estimators=[('lr', lr_gs.best_estimator_), ('svm', svm_gs.best_estimator_)],
        voting='soft'
    )
    clf.fit(X_sel, y_train)
    return clf


def build_and_train(X_train, y_train, n_features, model='ensemble'):
    """Full paper method: StandardScaler → SelectKBest(f_classif) → GridSearchCV."""
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from xgboost import XGBClassifier

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    k = min(n_features, X_train.shape[1])
    selector = SelectKBest(f_classif, k=k)
    X_sel = selector.fit_transform(X_scaled, y_train)

    w_hc, w_rbd = get_class_weights(y_train)
    cv = StratifiedKFold(n_splits=15, shuffle=True, random_state=42)

    if model == 'lr':
        clf = GridSearchCV(
            LogisticRegression(max_iter=1000, random_state=42),
            param_grid={'C': [0.01, 0.1, 1, 1.09, 1.9],
                        'class_weight': [{0: 1.3, 1: 1.0}, {0: 1.2, 1: 1.0}, {0: 1.0, 1: 1.0},
                                          {0: 1.0, 1: 1.2}, {0: 1.0, 1: 1.3}, {0: w_hc, 1: w_rbd},
                                          'balanced', None]},
            scoring='roc_auc', cv=cv, n_jobs=-1)
    elif model == 'svm':
        clf = GridSearchCV(
            SVC(kernel='linear', probability=True, random_state=42),
            param_grid={'C': [0.01, 0.1, 1, 10],
                        'class_weight': [{0: 1.2, 1: 1.0}, {0: 1.0, 1: 1.0}, {0: 1.0, 1: 1.2},
                                          {0: w_hc, 1: w_rbd}, 'balanced', None]},
            scoring='roc_auc', cv=cv, n_jobs=-1)
    elif model == 'xgb':
        clf = GridSearchCV(
            XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
            param_grid={'max_depth': [2, 3], 'min_child_weight': [1, 2, 3, 4, 5],
                        'subsample': [0.4, 0.6, 0.8], 'colsample_bytree': [0.4, 0.6, 0.8, 1.0]},
            scoring='roc_auc', cv=cv, n_jobs=-1)
    elif model == 'rf':
        clf = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid={'n_estimators': [10, 50, 100], 'max_depth': [3, 5],
                        'min_samples_split': [5, 10], 'min_samples_leaf': [4, 6],
                        'max_features': [0.5, 'sqrt'],
                        'class_weight': [{0: 1.0, 1: 1.0}, {0: 1.2, 1: 1.0}, {0: w_hc, 1: w_rbd}]},
            scoring='roc_auc', cv=cv, n_jobs=-1)
    elif model == 'ensemble':
        clf = _lr_svm_ensemble(X_sel, y_train, w_hc, w_rbd, cv)
        return scaler, selector, clf
    else:
        raise ValueError(f"Unknown model: {model}")

    clf.fit(X_sel, y_train)
    return scaler, selector, clf


def build_and_train_mi(X_train, y_train, n_features, model='ensemble'):
    """
    Same as build_and_train but uses mutual_info_classif for feature
    selection instead of f_classif — better for non-normal acceleration
    features (used for the fist/3.5 task). From cell 15.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    k = min(n_features, X_train.shape[1])
    selector = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=42), k=k)
    X_sel = selector.fit_transform(X_scaled, y_train)

    w_hc, w_rbd = get_class_weights(y_train)
    cv = StratifiedKFold(n_splits=15, shuffle=True, random_state=42)
    clf = _lr_svm_ensemble(X_sel, y_train, w_hc, w_rbd, cv)
    return scaler, selector, clf


def predict_proba(scaler, selector, clf, X_test):
    return clf.predict_proba(selector.transform(scaler.transform(X_test)))[:, 1]


def evaluate_cohort(train_df, test_df, fcols, n_features, label='', model='ensemble'):
    X_train = train_df[fcols].fillna(0).values
    y_train = train_df['label'].values
    X_test = test_df[fcols].fillna(0).values
    y_test = test_df['label'].values

    empty = dict(label=label, auroc=np.nan, n=len(y_test),
                 n_rbd=int(y_test.sum()), n_hc=int((1 - y_test).sum()))

    if len(np.unique(y_train)) < 2:
        print(f'  [SKIP] {label}: one class in train')
        return empty
    if len(np.unique(y_test)) < 2:
        print(f'  [SKIP] {label}: one class in test')
        return empty

    scaler, selector, clf = build_and_train(X_train, y_train, n_features, model=model)
    proba = predict_proba(scaler, selector, clf, X_test)
    auroc = float(roc_auc_score(y_test, proba))

    pdf = test_df[['subject', 'cohort', 'label', 'activity', 'side']].copy()
    pdf['proba_rbd'] = proba

    return dict(label=label, auroc=round(auroc, 3), n=len(y_test),
                n_rbd=int(y_test.sum()), n_hc=int((1 - y_test).sum()),
                proba_df=pdf, scaler=scaler, selector=selector, clf=clf)


def combine_subject_scores(results):
    """Sum probabilities across both hands x both tasks per subject.

    NOTE: this is the ORIGINAL notebook's logic (sum), restored as-is.
    A possible concern was raised during porting: subjects contribute a
    different number of rows (2-8 recordings after manual QC), so summing
    scales each subject's combined score by how much data they had —
    unrelated to their true label. Switching to .agg(combined_score=
    ('proba_rbd', 'mean')) is the fix if you want to address this later.
    Left as sum for now to match the original exactly.
    """
    all_proba = [r['proba_df'] for r in results if 'proba_df' in r]
    if not all_proba:
        return None
    pdf = pd.concat(all_proba, ignore_index=True)
    return (pdf.groupby(['subject', 'cohort', 'label'])
               .agg(combined_score=('proba_rbd', 'sum'))
               .reset_index())


def run_external_validation(feature_df, feature_cols, train_cohort='cologne',
                             test_cohorts=('innsbruck', 'london', 'marburg'),
                             activity=ACTIVITY_34, n_features=N_FEAT_34,
                             paper_targets=None):
    """
    Train once on ALL subjects from train_cohort (both subcohorts combined),
    test separately on each cohort in test_cohorts. Matches paper section 2.4.4.

    paper_targets: optional dict {cohort: target_auroc} to print alongside
    your actual results, e.g. {'innsbruck': 0.71, 'london': 0.82, 'marburg': 0.595}.

    Returns dict {cohort: {'auroc_single':.., 'auroc_combined':.., 'n_recordings':.., 'n_subjects':..}}.
    """
    print('=' * 60)
    print(f'EXTERNAL VALIDATION — {activity}')
    print(f'Train: ALL {train_cohort} | Test: {", ".join(test_cohorts)}')
    print('=' * 60)

    train_df = feature_df[(feature_df['cohort'] == train_cohort) &
                           (feature_df['activity'] == activity)].copy()
    fcols = [c for c in feature_cols if c in train_df.columns]

    X_train = train_df[fcols].fillna(0).values
    y_train = train_df['label'].values

    print(f'\nTraining on ALL {train_cohort} {activity}:')
    print(f'  Recordings: {len(train_df)}')
    print(f'  HC={int((y_train==0).sum())}  iRBD={int((y_train==1).sum())}')
    print(f'  Subjects: {train_df["subject"].nunique()}')
    print()

    sc, sel, clf = build_and_train(X_train, y_train, n_features, model='ensemble')

    results = {}
    for cohort in test_cohorts:
        test_df = feature_df[(feature_df['cohort'] == cohort) &
                              (feature_df['activity'] == activity)].copy()
        if len(test_df) == 0:
            print(f'  {cohort}: no data')
            continue

        X_te = test_df[fcols].fillna(0).values
        y_te = test_df['label'].values
        if len(np.unique(y_te)) < 2:
            print(f'  {cohort}: only one class in test set')
            continue

        proba = predict_proba(sc, sel, clf, X_te)
        auroc_single = roc_auc_score(y_te, proba)

        pdf = test_df[['subject', 'cohort', 'label', 'activity', 'side']].copy()
        pdf['proba_rbd'] = proba
        combined = combine_subject_scores([{'proba_df': pdf}])
        auroc_combined = (roc_auc_score(combined['label'], combined['combined_score'])
                           if combined is not None and len(np.unique(combined['label'])) == 2
                           else float('nan'))

        results[cohort] = dict(
            auroc_single=round(auroc_single, 3),
            auroc_combined=round(auroc_combined, 3),
            n_recordings=len(test_df),
            n_subjects=test_df['subject'].nunique(),
            n_hc=int((y_te == 0).sum()),
            n_rbd=int((y_te == 1).sum()),
        )
        print(f'{cohort.capitalize()}:')
        print(f'  Recordings: {len(test_df)} (HC={results[cohort]["n_hc"]} iRBD={results[cohort]["n_rbd"]})')
        print(f'  Subjects:   {results[cohort]["n_subjects"]}')
        print(f'  Single hand AUROC:   {auroc_single:.3f}')
        print(f'  Combined both hands: {auroc_combined:.3f}')
        print()

    print('=' * 60)
    print('EXTERNAL VALIDATION SUMMARY')
    print('=' * 60)
    print(f'  {"Cohort":<12} {"Combined AUROC":>15} {"Paper target":>14}  Status')
    print(f'  {"-"*12} {"-"*15} {"-"*14}  {"-"*12}')
    combined_vals = []
    for cohort, r in results.items():
        target = paper_targets.get(cohort) if paper_targets else None
        combined_vals.append(r['auroc_combined'])
        if target is not None:
            gap = r['auroc_combined'] - target
            status = '✓' if gap >= -0.05 else '~' if gap >= -0.15 else '✗'
            print(f'  {cohort.capitalize():<12} {r["auroc_combined"]:>15.3f} {target:>14.3f}  {gap:+.3f}  {status}')
        else:
            print(f'  {cohort.capitalize():<12} {r["auroc_combined"]:>15.3f} {"N/A":>14}')
    if combined_vals:
        avg = sum(combined_vals) / len(combined_vals)
        avg_target = (sum(paper_targets.values()) / len(paper_targets)) if paper_targets else None
        if avg_target is not None:
            print(f'  {"Average":<12} {avg:>15.3f} {avg_target:>14.3f}  {avg-avg_target:+.3f}')
        else:
            print(f'  {"Average":<12} {avg:>15.3f}')

    return results


# ═══════════════════════════════════════════════════════════════════════
# Three-split evaluation  (cell 16, consolidated from 3 copy-pasted blocks)
# ═══════════════════════════════════════════════════════════════════════

def run_single_split(split_name, train_df, test_df, feature_df, feature_df_z,
                      feature_cols, feature_cols_z):
    """
    Runs both tasks (3.4 finger-tapping, 3.5 fist) for one train/test split,
    prints per-task and combined AUROC. Returns combined AUROC (or None).

    train_df/test_df: dicts like {'minmax': df_subset, 'zscore': df_subset}
    filtered to the right subcohort/holdout for THIS split — see
    run_three_splits() for how these get built for each of the 3 splits.
    """
    print(f'\n{split_name}')
    print('-' * 40)
    split_results = []

    for task, act, n_feat, fcols_all in [
        ('3.4 finger-tapping', ACTIVITY_34, N_FEAT_34, feature_cols),
        ('3.5 fist',           ACTIVITY_35, N_FEAT_35, feature_cols_z),
    ]:
        key = 'minmax' if act == ACTIVITY_34 else 'zscore'
        tr = train_df[key][train_df[key]['activity'] == act]
        te = test_df[key][test_df[key]['activity'] == act]
        fcols = [c for c in fcols_all if c in tr.columns]

        if len(np.unique(tr['label'].values)) < 2 or len(np.unique(te['label'].values)) < 2:
            print(f'  {task}: skipped (missing class in train or test)')
            continue

        X_tr, y_tr = tr[fcols].fillna(0).values, tr['label'].values
        X_te, y_te = te[fcols].fillna(0).values, te['label'].values

        if act == ACTIVITY_34:
            sc, sel, clf = build_and_train(X_tr, y_tr, n_feat, model='ensemble')
        else:
            sc, sel, clf = build_and_train_mi(X_tr, y_tr, n_feat, model='ensemble')

        proba = predict_proba(sc, sel, clf, X_te)
        auroc = roc_auc_score(y_te, proba)
        print(f'  {task}: AUROC={auroc:.3f}  '
              f'Train=({int((y_tr==0).sum())}HC/{int((y_tr==1).sum())}iRBD)  '
              f'Test=({int((y_te==0).sum())}HC/{int((y_te==1).sum())}iRBD)')

        pdf = te[['subject', 'cohort', 'label', 'activity', 'side']].copy()
        pdf['proba_rbd'] = proba
        split_results.append({'auroc': auroc, 'proba_df': pdf})

    combined = combine_subject_scores(split_results)
    if combined is not None and len(np.unique(combined['label'])) == 2:
        a = roc_auc_score(combined['label'], combined['combined_score'])
        print(f'  Combined AUROC: {a:.3f}')
        return a
    return None


def run_three_splits(feature_df, feature_df_z, feature_cols, feature_cols_z, random_seed=42):
    """
    Runs all three paper splits (section 2.4.3):
      1. Train CogTrAIL → Test ID-CON
      2. Train ID-CON → Test CogTrAIL
      3. Train both → Test 10 HC + 10 iRBD holdout
    Returns dict of {split_name: combined_auroc}.
    """
    print('=' * 60)
    print('ALL THREE PAPER SPLITS')
    print('=' * 60)

    cologne_minmax = feature_df[feature_df['cohort'] == 'cologne'].copy()
    cologne_zscore = feature_df_z[feature_df_z['cohort'] == 'cologne'].copy()

    results = {}

    # Split 1
    train1 = {'minmax': cologne_minmax[cologne_minmax['subcohort'] == 'CogTrAIL'],
              'zscore': cologne_zscore[cologne_zscore['subcohort'] == 'CogTrAIL']}
    test1 = {'minmax': cologne_minmax[cologne_minmax['subcohort'] == 'ID-CON'],
             'zscore': cologne_zscore[cologne_zscore['subcohort'] == 'ID-CON']}
    a1 = run_single_split('SPLIT 1: Train CogTrAIL → Test ID-CON', train1, test1,
                           feature_df, feature_df_z, feature_cols, feature_cols_z)
    if a1 is not None:
        results['Split1_CogTrAIL→ID-CON'] = a1

    # Split 2 (same data, reversed)
    train2, test2 = test1, train1
    a2 = run_single_split('SPLIT 2: Train ID-CON → Test CogTrAIL', train2, test2,
                           feature_df, feature_df_z, feature_cols, feature_cols_z)
    if a2 is not None:
        results['Split2_ID-CON→CogTrAIL'] = a2

    # Split 3: both Cologne → 10/10 holdout
    np.random.seed(random_seed)
    cologne_subjects = cologne_minmax['subject'].unique()
    cologne_labels = cologne_minmax.groupby('subject')['label'].first().to_dict()
    hc_subjs = [s for s in cologne_subjects if cologne_labels.get(s) == 0]
    rbd_subjs = [s for s in cologne_subjects if cologne_labels.get(s) == 1]
    hc_test = np.random.choice(hc_subjs, 10, replace=False)
    rbd_test = np.random.choice(rbd_subjs, 10, replace=False)
    test_subjs = set(np.concatenate([hc_test, rbd_test]))
    print(f'\n  Split 3 holdout: {len(hc_test)} HC + {len(rbd_test)} iRBD subjects')

    train3 = {'minmax': cologne_minmax[~cologne_minmax['subject'].isin(test_subjs)],
              'zscore': cologne_zscore[~cologne_zscore['subject'].isin(test_subjs)]}
    test3 = {'minmax': cologne_minmax[cologne_minmax['subject'].isin(test_subjs)],
             'zscore': cologne_zscore[cologne_zscore['subject'].isin(test_subjs)]}
    a3 = run_single_split('SPLIT 3: Train both Cologne → 10 subjects/group holdout',
                          train3, test3, feature_df, feature_df_z, feature_cols, feature_cols_z)
    if a3 is not None:
        results['Split3_Both→10holdout'] = a3

    print('\n' + '=' * 60)
    print('SUMMARY — all three splits')
    print('=' * 60)
    for split_name, auroc in results.items():
        gap = auroc - 0.800
        status = '✓ replicated' if gap >= -0.05 else '~ close' if gap >= -0.15 else '✗ gap'
        print(f'  {split_name:<30} AUROC={auroc:.3f}  gap={gap:+.3f}  {status}')
    print(f'\n  Paper target: 0.800')

    return results
