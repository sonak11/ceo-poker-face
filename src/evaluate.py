"""Evaluation: multiclass metrics, calibration error, SHAP, and a simple backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, roc_auc_score, confusion_matrix,
                             balanced_accuracy_score)
import shap


def evaluate_split(model, X, y, classes, bluff_idx) -> dict:
    proba = model.predict_proba(X)
    pred = np.array(classes)[proba.argmax(1)]
    bluff_p = proba[:, bluff_idx]
    y_bluff = (y == "bluff").astype(int)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "bluff_auc": float(roc_auc_score(y_bluff, bluff_p)) if y_bluff.nunique() > 1 else None,
        "bluff_f1": float(f1_score(y, pred, labels=["bluff"], average="macro")),
        "ece_bluff": expected_calibration_error(y_bluff.values, bluff_p),
        "confusion": confusion_matrix(y, pred, labels=classes).tolist(),
    }


def expected_calibration_error(y_true, p, n_bins=10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece, n = 0.0, len(p)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            ece += m.sum() / n * abs(y_true[m].mean() - p[m].mean())
    return float(ece)


def shap_top_features(calibrated, X_test: pd.DataFrame, k=12) -> pd.DataFrame:
    """Global |SHAP| importance for the fused XGBoost model (bluff class)."""
    booster = calibrated.base  # explain the uncalibrated tree model
    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(X_test)  # (n, features, classes) or list
    arr = np.array(sv)
    if arr.ndim == 3:  # (n, f, c)
        vals = np.abs(arr).mean(axis=(0, 2))
        bluff_vals = np.abs(arr[:, :, 1]).mean(axis=0)  # class order set by caller
    else:
        vals = np.abs(arr).mean(axis=0)
        bluff_vals = vals
    out = (pd.DataFrame({"feature": X_test.columns,
                         "mean_abs_shap": vals,
                         "bluff_mean_abs_shap": bluff_vals})
           .sort_values("bluff_mean_abs_shap", ascending=False))
    return out.head(k).reset_index(drop=True)


def backtest_bluff_signal(df_test: pd.DataFrame, bluff_p: np.ndarray, n_bins=5) -> pd.DataFrame:
    """Does the model's bluff probability predict forward drawdowns?

    Rank test-set calls into quintiles by predicted bluff probability and
    compare mean forward 63-day returns. Methodology demo — on real data,
    control for sector/beta and transaction costs before believing anything.
    """
    t = df_test[["ticker", "period", "fwd_return_63d"]].copy()
    t["bluff_p"] = bluff_p
    t["bin"] = pd.qcut(t.bluff_p, n_bins, labels=False, duplicates="drop")
    g = t.groupby("bin").agg(mean_fwd_ret=("fwd_return_63d", "mean"),
                             mean_bluff_p=("bluff_p", "mean"),
                             n=("fwd_return_63d", "size")).reset_index()
    spread = g.mean_fwd_ret.iloc[0] - g.mean_fwd_ret.iloc[-1]
    g.attrs["low_minus_high_spread"] = float(spread)
    return g
