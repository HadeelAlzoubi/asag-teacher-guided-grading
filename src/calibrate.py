"""Support calibration of a K=0 model: the teacher's K graded answers are used to adapt the
model's scores to THIS teacher on THIS question.

For every question, the K=0 model also scores the K support answers (it never sees their
grades), giving pairs (s_k, y_k). Two calibrations, both fixed in advance:

  shift   y_hat = clip(s + mean_k(y_k - s_k), 0, 1)
          one parameter per question: corrects a systematic offset (teacher stricter or
          more lenient than the model).
  linear  y_hat = clip(a + b s, 0, 1), with (a, b) from ridge regression shrunk toward the
          identity (a = 0, b = 1), strength lambda = 1:
              (a, b) = (X'X + lambda I)^-1 (X'y + lambda [0, 1]'),  X = [1, s_k]
          also corrects a scale difference; with K = 7 points the shrinkage keeps it stable.

Usage as a library: calibrate(pred_df, sup_df, method) -> pred_df with calibrated y_hat.
Both frames need question_id, response_id, y, y_hat (and seed/fold if several runs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA = 1.0


def _params(s, y, method):
    if method == "shift":
        return float(np.mean(y - s)), 1.0
    if method == "linear":
        X = np.stack([np.ones_like(s), s], 1)
        A = X.T @ X + LAMBDA * np.eye(2)
        rhs = X.T @ y + LAMBDA * np.array([0.0, 1.0])
        a, b = np.linalg.solve(A, rhs)
        return float(a), float(b)
    raise ValueError(method)


def calibrate(pred: pd.DataFrame, sup: pd.DataFrame, method: str) -> pd.DataFrame:
    keys = [k for k in ("seed", "fold", "question_id") if k in pred.columns and k in sup.columns]
    out = []
    sup_groups = {k: g for k, g in sup.groupby(keys)}
    for k, g in pred.groupby(keys):
        s = sup_groups.get(k)
        if s is None or len(s) == 0:
            raise ValueError(f"no support scores for {k}")
        a, b = _params(s.y_hat.to_numpy(float), s.y.to_numpy(float), method)
        out.append(g.assign(y_hat=np.clip(a + b * g.y_hat.to_numpy(float), 0, 1)))
    return pd.concat(out, ignore_index=True)
