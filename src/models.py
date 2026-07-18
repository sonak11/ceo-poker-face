"""Model zoo for the divergence classifier (4 classes).

  logreg_financial : logistic regression, fundamentals only
  logreg_language  : logistic regression, interpretable language features only
  embed_linear     : linear probe on text embeddings (transformer stand-in)
  xgb_fused        : XGBoost on language + fundamentals + embeddings (main model)

All models get class weights (bluff/sandbag are minority classes) and are
probability-calibrated on the time-respecting validation set (sigmoid/Platt —
better behaved than isotonic at this sample size).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.base import clone
import xgboost as xgb


def _logreg():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )


def _xgb(n_classes: int):
    return xgb.XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.7, reg_lambda=2.0,
        objective="multi:softprob", num_class=n_classes,
        eval_metric="mlogloss", random_state=0, n_jobs=4,
    )


class Calibrated:
    """Fit base model on train, then Platt-calibrate on the val set."""

    def __init__(self, base):
        self.base = base

    def fit(self, X_tr, y_tr, X_val, y_val):
        w = compute_sample_weight("balanced", y_tr)
        self.le = LabelEncoder().fit(y_tr)
        yt, yv = self.le.transform(y_tr), self.le.transform(y_val)
        if isinstance(self.base, xgb.XGBClassifier):
            self.base.fit(X_tr, yt, sample_weight=w)
        else:
            self.base.fit(X_tr, yt)
        self.cal = CalibratedClassifierCV(FrozenEstimator(self.base), method="sigmoid")
        self.cal.fit(X_val, yv)
        return self

    def predict_proba(self, X):
        """Columns ordered by sorted class name (LabelEncoder order)."""
        return self.cal.predict_proba(X)

    def predict(self, X):
        return self.le.inverse_transform(self.cal.predict(X))


def build_models(n_classes, lang_cols, fin_cols, emb_cols):
    return {
        "logreg_financial": (Calibrated(_logreg()), fin_cols),
        "logreg_language": (Calibrated(_logreg()), lang_cols),
        "embed_linear": (Calibrated(_logreg()), emb_cols),
        "xgb_fused": (Calibrated(_xgb(n_classes)), lang_cols + fin_cols + emb_cols),
    }
