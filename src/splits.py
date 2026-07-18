"""Leakage-safe evaluation design.

Never randomly split earnings calls: (1) future quarters leak macro/temporal
information backwards, and (2) a company's persistent communication style leaks
across train/test, letting the model memorize speakers instead of learning
divergence.

Three disjoint sets:
  TRAIN        : quarters  0..11, "seen" companies (80% of tickers)
  TEST_FUTURE  : quarters 12..15, same seen companies  -> temporal generalization
  TEST_UNSEEN  : ALL quarters of held-out companies    -> speaker generalization
Within TRAIN, the last 2 quarters are carved out as VAL for calibration and
early stopping (still strictly earlier than TEST_FUTURE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_splits(df: pd.DataFrame, train_q_end=11, val_quarters=2, unseen_frac=0.2, seed=13):
    rng = np.random.default_rng(seed)
    tickers = np.array(sorted(df.ticker.unique()))
    unseen = set(rng.choice(tickers, size=int(len(tickers) * unseen_frac), replace=False))
    seen_mask = ~df.ticker.isin(unseen)

    val_start = train_q_end - val_quarters + 1
    idx = {
        "train": df.index[seen_mask & (df.quarter < val_start)],
        "val": df.index[seen_mask & (df.quarter >= val_start) & (df.quarter <= train_q_end)],
        "test_future": df.index[seen_mask & (df.quarter > train_q_end)],
        "test_unseen": df.index[df.ticker.isin(unseen)],
    }
    assert not set(idx["train"]) & set(idx["test_future"])
    assert not set(df.loc[idx["train"], "ticker"]) & set(df.loc[idx["test_unseen"], "ticker"])
    return idx, sorted(unseen)
