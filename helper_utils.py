"""Shared Step 4–5 utilities for the CMU NLP in Finance final project.

Public interface (exactly two functions)
----------------------------------------
get_quarterly_splits(panel)
    Quarterly expanding-window train/evaluation week lists.
evaluate_predictions(y_true, y_prob, threshold=0.5)
    Unified binary classification metrics from predicted probabilities.

Timing convention (IMPORTANT)
-----------------------------
Each observation's feature week ends at the last trading session of that
calendar week; the prediction is made at 16:15 America/New_York on week_end.
We refit the model on the *first feature-week prediction cutoff* in each
evaluation quarter and hold it fixed for the rest of that quarter.

By that first evaluation cutoff, the immediately preceding feature week's
next-week return label has become observable. All earlier feature weeks can
therefore enter that quarter's training set. The first evaluation week itself
must NOT enter training. If you instead refit at the *start* of a quarter, or
predict at a different time, this split definition must be adjusted.

All model variants must use the same canonical calendar and matched
permco + week_end observation keys for a fair comparison.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)


def get_quarterly_splits(panel: pd.DataFrame) -> dict:
    """Create 11 quarterly expanding-window splits, 2024Q1 through 2026Q3.

    Parameters
    ----------
    panel : pandas.DataFrame
        The ORIGINAL complete ``weekly_stock_panel.csv`` with columns
        ``week_end`` and ``quarter``. Accepts week_end strings such as
        '2024-01-05' or pandas datetime values. The company identifiers,
        targets, and model features are not used to form the calendar.

    Returns
    -------
    collections.OrderedDict
        Keys: '2024Q1', ..., '2026Q3' in chronological order.
        Values: dictionaries with
            'train_weeks': list[pandas.Timestamp],
            'eval_weeks':  list[pandas.Timestamp],
            'split_type': 'validation' (2024) or 'test' (2025–2026Q3).

    Example
    -------
    >>> panel = pd.read_csv('outputs/weekly_stock_panel.csv',
    ...                     parse_dates=['week_end'])
    >>> split = get_quarterly_splits(panel)['2025Q1']
    >>> train_df = panel[panel['week_end'].isin(split['train_weeks'])]
    >>> eval_df = panel[panel['week_end'].isin(split['eval_weeks'])]

    Notes
    -----
    The returned lists represent FEATURE weeks, not target-realization weeks.
    Quarter is assigned using feature week_end. Always call this function
    on the *full M1 panel*, not a filtered M2/M4 feature table, so missing
    feature rows cannot silently change the reference split calendar.
    """
    if not isinstance(panel, pd.DataFrame):
        raise TypeError('panel must be a pandas DataFrame')
    required = {'week_end', 'quarter'}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f'Missing panel columns: {sorted(missing)}')
    if panel.empty:
        raise ValueError('panel is empty')

    calendar = panel[['week_end', 'quarter']].copy()
    calendar['week_end'] = pd.to_datetime(calendar['week_end'], errors='coerce')
    if calendar['week_end'].isna().any() or calendar['quarter'].isna().any():
        raise ValueError('panel contains missing or invalid week_end/quarter')
    if (calendar['week_end'] != calendar['week_end'].dt.normalize()).any():
        raise ValueError('week_end must be a date without intraday time')
    calendar['quarter'] = calendar['quarter'].astype(str)
    actual_quarter = calendar['week_end'].dt.to_period('Q').astype(str)
    if not (calendar['quarter'] == actual_quarter).all():
        raise ValueError('quarter must match the calendar quarter of week_end')
    if (calendar['week_end'].dt.dayofweek >= 5).any():
        raise ValueError('week_end must be a trading weekday')

    calendar = (
        calendar.drop_duplicates(['week_end', 'quarter'])
        .sort_values('week_end')
        .reset_index(drop=True)
    )
    splits = OrderedDict()
    for year in (2024, 2025, 2026):
        for quarter_num in range(1, (3 if year == 2026 else 4) + 1):
            name = f'{year}Q{quarter_num}'
            eval_weeks = calendar.loc[
                calendar['quarter'].eq(name), 'week_end'
            ].tolist()
            if not eval_weeks:
                raise ValueError(f'No weeks found for required quarter {name}')
            first_eval_week = eval_weeks[0]
            train_weeks = calendar.loc[
                calendar['week_end'].lt(first_eval_week), 'week_end'
            ].tolist()
            if not train_weeks:
                raise ValueError(f'No past training weeks available for {name}')
            splits[name] = {
                'train_weeks': train_weeks,
                'eval_weeks': eval_weeks,
                'split_type': 'validation' if year == 2024 else 'test',
            }
    return splits


def evaluate_predictions(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Evaluate binary class-1 probabilities on a matched set of observations.

    Parameters
    ----------
    y_true : one-dimensional array-like
        True target labels, exactly 0 or 1; order must match y_prob.
    y_prob : one-dimensional array-like
        Predicted P(y = 1), not the raw model scores or hard predicted class.
        Probabilities must be finite and in [0, 1].
    threshold : float, default 0.5
        Classify as 1 when P(y = 1) >= threshold. Strictly within (0, 1).

    Returns
    -------
    dict
        accuracy, roc_auc, precision, recall, f1, log_loss (all float).

    Notes
    -----
    - If y_true has only one class, roc_auc is np.nan (undefined).
    - If the model predicts no positives, precision and F1 use 0 rather
      than an undefined/raised metric (zero_division=0).
    - log_loss requires proper probabilities; for deterministic 0/1
      baseline forecasts it gives a large loss on wrong predictions.
    - Do NOT pass company IDs, use unmatched observations, or select the
      best 2025–2026 test result as your target/model choice. Decide
      on candidate specifications using 2024 validation only.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp) or len(yt) == 0:
        raise ValueError('y_true and y_prob must be nonempty equal-length 1D sequences')
    if not np.isscalar(threshold) or not np.isfinite(threshold) or not (0 < threshold < 1):
        raise ValueError('threshold must be a finite number strictly between 0 and 1')

    try:
        y = pd.to_numeric(pd.Series(yt), errors='raise').to_numpy(dtype=float)
        p = pd.to_numeric(pd.Series(yp), errors='raise').to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('y_true and y_prob must contain numeric values') from exc
    if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError('y_true must contain only 0/1 labels (no missing values)')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('y_prob must contain only finite values in [0, 1]')

    y = y.astype(int)
    predicted = (p >= threshold).astype(int)
    auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan
    return {
        'accuracy': float(accuracy_score(y, predicted)),
        'roc_auc': auc,
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'f1': float(f1_score(y, predicted, zero_division=0)),
        'log_loss': float(log_loss(y, p, labels=[0, 1])),
    }
