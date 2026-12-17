"""Simple support-conditioned baselines (no training). All use the SAME support sets as
the main model, so the comparison is fair.

  * support_mean   - y_hat = mean grade of the K supports. Shows whether a model does
                     more than copy the question's grade level.
  * knn            - y_hat = softmax(cos(query, support) / tau)-weighted mean of the
                     support grades, on per-question CENTERED embeddings. tau is chosen on
                     VALIDATION questions only.
  * ref_sim_calib  - classic similarity to the reference answer, calibrated per question:
                     a line y = a + b * cos(answer, reference) is fitted on the K supports
                     and applied to the queries. Unsupervised ASAG + few-shot calibration.

Each function takes one question's frame plus the support record and returns a
DataFrame of query predictions with columns question_id, response_id, y, y_hat, max_grade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAU_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def _center(S, Q):
    """Remove the question's mean answer vector and re-normalize (label-blind).
    Frozen encoder embeddings are anisotropic: all cosines are close to 1, so without this
    the softmax weights are almost uniform and kNN collapses to the support mean."""
    mu = np.concatenate([S, Q]).mean(0, keepdims=True)
    S, Q = S - mu, Q - mu
    return (S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12),
            Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12))


def _frame(g, ids, y_hat):
    q = g.set_index("response_id").loc[ids]
    return pd.DataFrame({"question_id": q["question_id"].to_numpy(), "response_id": ids,
                         "y": q["y"].to_numpy(), "y_hat": np.clip(y_hat, 0, 1),
                         "max_grade": q["max_grade"].to_numpy()})


def support_mean(g, rec, **_):
    y = g.set_index("response_id")["y"]
    return _frame(g, rec["query"], np.full(len(rec["query"]), y.loc[rec["support"]].mean()))


def knn(g, rec, emb, tau=0.1, center=True, **_):
    y = g.set_index("response_id")["y"]
    S = np.stack([emb[i] for i in rec["support"]])
    Q = np.stack([emb[i] for i in rec["query"]])
    if center:
        S, Q = _center(S, Q)
    sim = Q @ S.T / tau
    w = np.exp(sim - sim.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return _frame(g, rec["query"], w @ y.loc[rec["support"]].to_numpy())


def ref_sim_calib(g, rec, emb, ref_emb, **_):
    y = g.set_index("response_id")["y"]
    qid = g["question_id"].iloc[0]
    r = ref_emb[qid]
    xs = np.array([emb[i] @ r for i in rec["support"]])
    xq = np.array([emb[i] @ r for i in rec["query"]])
    ys = y.loc[rec["support"]].to_numpy()
    if np.std(xs) < 1e-8 or np.std(ys) < 1e-8:
        pred = np.full(len(xq), ys.mean())
    else:
        b, a = np.polyfit(xs, ys, 1)
        pred = a + b * xq
    return _frame(g, rec["query"], pred)


BASELINES = {"support_mean": support_mean, "knn": knn, "ref_sim_calib": ref_sim_calib}


def predict(df, support_record, name, question_ids, **kw) -> pd.DataFrame:
    fn = BASELINES[name]
    out = []
    for qid in question_ids:
        if qid not in support_record["questions"]:
            continue
        out.append(fn(df[df.question_id == qid], support_record["questions"][qid], **kw))
    return pd.concat(out, ignore_index=True)


def tune_tau(df, support_record, val_questions, emb, metric_fn):
    """Pick tau for kNN on validation questions (never on test)."""
    best = None
    for tau in TAU_GRID:
        p = predict(df, support_record, "knn", val_questions, emb=emb, tau=tau)
        s = metric_fn(p)
        if best is None or s > best[1]:
            best = (tau, s)
    return best[0]
