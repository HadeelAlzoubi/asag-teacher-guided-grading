"""Metrics and statistics.

QWK NOTE (check your current code!): sklearn's cohen_kappa_score builds the quadratic
weights from the POSITION of each label among the labels that occur, not from the
label value, unless `labels=` is passed. If the observed levels are unevenly spaced
(e.g. {0, 10, 40}), sklearn treats them as positions {0, 1, 2} and QWK changes
(0.739 vs 0.725 in tests/test_pipeline.py). Here labels are always passed explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

C = 41  # levels on [0, 1] (step 0.025), as in the paper


def to_levels(y, c=C):
    return np.rint(np.clip(np.asarray(y, float), 0, 1) * (c - 1)).astype(int)


def qwk_normalized(y_true, y_pred, c=C):
    return cohen_kappa_score(to_levels(y_true, c), to_levels(y_pred, c),
                             weights="quadratic", labels=list(range(c)))


def grade_step(grades) -> float:
    """Finest grid the gold grades live on: 1, 0.5, 0.25 or 0.125."""
    g = np.asarray(grades, float)
    for s in (1.0, 0.5, 0.25, 0.125):
        if np.allclose(np.round(g / s) * s, g):
            return s
    return 0.125


def qwk_original(y_true, y_pred, max_grade):
    """QWK on the native grade scale. The grid is the one the gold
    grades use (integers for AraScore and dataset4, halves for ASASG, eighths for the
    AR-ASAG rater averages). Predictions are mapped back with y * G_q and snapped to it."""
    g = np.asarray(max_grade, float)
    true_orig = np.asarray(y_true, float) * g
    s = grade_step(true_orig)
    t = np.rint(true_orig / s).astype(int)
    p = np.rint(np.clip(np.asarray(y_pred, float), 0, 1) * g / s).astype(int)
    return cohen_kappa_score(t, p, weights="quadratic", labels=list(range(int(round(g.max() / s)) + 1)))


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:  # constant input: correlation undefined
        return np.nan
    return float(stats.pearsonr(a, b)[0])


def all_metrics(y_true, y_pred, max_grade=None):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = {
        "QWK": qwk_normalized(y_true, y_pred),
        "Pearson": _pearson(y_true, y_pred),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }
    if max_grade is not None:
        m["QWK_orig"] = qwk_original(y_true, y_pred, max_grade)
    return m


def pooled_and_macro(pred: pd.DataFrame):
    """pred: columns question_id, y, y_hat, max_grade. Returns (pooled, macro, per_question)."""
    pooled = all_metrics(pred.y, pred.y_hat, pred.max_grade)
    per_q = pd.DataFrame([{"question_id": q, "n": len(g), **all_metrics(g.y, g.y_hat, g.max_grade)}
                          for q, g in pred.groupby("question_id")])
    macro = per_q.drop(columns=["question_id", "n"]).mean(numeric_only=True).to_dict()
    return pooled, macro, per_q


# ---------- statistics: resampling QUESTIONS, not responses ----------

def bootstrap_ci(pred: pd.DataFrame, metric="QWK", n_boot=2000, alpha=0.05, seed=0):
    """Question-level bootstrap CI of a pooled metric."""
    rng = np.random.default_rng(seed)
    groups = {q: g for q, g in pred.groupby("question_id")}
    qs = list(groups)
    vals = []
    for _ in range(n_boot):
        sample = pd.concat([groups[q] for q in rng.choice(qs, size=len(qs), replace=True)])
        vals.append(all_metrics(sample.y, sample.y_hat, sample.max_grade)[metric])
    vals = np.asarray(vals)
    point = all_metrics(pred.y, pred.y_hat, pred.max_grade)[metric]
    return point, float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def paired_bootstrap(pred_a: pd.DataFrame, pred_b: pd.DataFrame, metric="QWK", n_boot=2000, seed=0):
    """CI and one-sided p-value of metric(A) - metric(B), same questions/queries in both."""
    key = ["question_id", "response_id"]
    m = pred_a[key + ["y", "y_hat", "max_grade"]].merge(pred_b[key + ["y_hat"]], on=key, suffixes=("_a", "_b"))
    if len(m) != len(pred_a):
        raise ValueError("A and B must score the same query responses")
    rng = np.random.default_rng(seed)
    groups = {q: g for q, g in m.groupby("question_id")}
    qs = list(groups)

    def diff(d):
        a = all_metrics(d.y, d.y_hat_a, d.max_grade)[metric]
        b = all_metrics(d.y, d.y_hat_b, d.max_grade)[metric]
        return a - b

    point = diff(m)
    boots = np.asarray([diff(pd.concat([groups[q] for q in rng.choice(qs, len(qs))])) for _ in range(n_boot)])
    lower_is_better = metric in ("MAE", "RMSE")
    p_one_sided = float(np.mean(boots >= 0) if lower_is_better else np.mean(boots <= 0))
    return {"diff": point, "ci_low": float(np.nanpercentile(boots, 2.5)),
            "ci_high": float(np.nanpercentile(boots, 97.5)), "p_one_sided": p_one_sided}


def wilcoxon_by_question(per_q_a: pd.DataFrame, per_q_b: pd.DataFrame, metric="MAE"):
    """Paired Wilcoxon signed-rank test over questions on a per-question metric.
    MAE is the safest choice: per-question QWK is undefined when a question has one grade.
    Effect size: matched-pairs rank-biserial correlation."""
    m = per_q_a[["question_id", metric]].merge(per_q_b[["question_id", metric]], on="question_id",
                                               suffixes=("_a", "_b")).dropna()
    d = (m[f"{metric}_a"] - m[f"{metric}_b"]).to_numpy()
    d = d[d != 0]
    if len(d) < 2:
        return {"n_questions": len(m), "statistic": np.nan, "p": np.nan, "rank_biserial": np.nan}
    res = stats.wilcoxon(d)
    ranks = stats.rankdata(np.abs(d))
    rbc = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return {"n_questions": len(m), "median_diff": float(np.median(d)), "statistic": float(res.statistic),
            "p": float(res.pvalue), "rank_biserial": float(rbc)}


def human_agreement(pred: pd.DataFrame, data: pd.DataFrame):
    """Model vs. each rater, compared with rater vs. rater, on the SAME
    query responses. data needs mark1, mark2 (AR-ASAG). Model-vs-gold is NOT comparable to
    rater-vs-rater (gold is the average of the raters, so it is less noisy); compare
    model-vs-rater with rater-vs-rater instead."""
    d = pred.merge(data[["response_id", "mark1", "mark2"]], on="response_id")
    G = d["max_grade"].astype(float)
    m1, m2 = d["mark1"] / G, d["mark2"] / G
    rows = {
        "rater1 vs rater2": all_metrics(m1, m2),
        "model vs rater1": all_metrics(m1, d["y_hat"]),
        "model vs rater2": all_metrics(m2, d["y_hat"]),
        "model vs gold (avg)": all_metrics(d["y"], d["y_hat"]),
    }
    return pd.DataFrame(rows).T[["QWK", "Pearson", "MAE", "RMSE"]].assign(n=len(d))
