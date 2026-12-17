"""Transductive grade propagation within a question (training-free).

All answers to a new question are available when the teacher grades the K selected ones.
The K grades are spread over a similarity graph of ALL the question's answers
(label spreading, Zhou et al. 2004), in the spirit of clustering-based grading
(Powergrading, Basu et al. 2013):

    W   = symmetric k-NN graph (k = 10) on per-question centered, L2-normalized embeddings,
          edge weight = max(cos, 0)
    S   = D^-1/2 W D^-1/2
    F_y = (I - a S)^-1 Y,   F_m = (I - a S)^-1 M      (a = 0.9; Y = grades on supports, 0 elsewhere;
                                                        M = 1 on supports, 0 elsewhere)
    y_hat = F_y / F_m   for every query (a similarity-weighted average of the support grades
                        along paths through the unlabeled answers)

Hyperparameters are fixed in advance (no tuning). Only the K support grades are used.

Usage (writes <results>/predictions_lp.csv for every strategy/seed/draw support file found):
    python label_prop.py --data data/ar_asag.csv --results results_e5/ar_asag \
        --emb-model intfloat/multilingual-e5-large
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

import support_selection as SS
from data import filter_min_responses, fingerprint, load_dataset


def propagate(E, sup_idx, ys, k=10, alpha=0.9):
    n = E.shape[0]
    X = E - E.mean(0, keepdims=True)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = np.clip(X @ X.T, 0, None)
    np.fill_diagonal(C, 0)
    kk = min(k, n - 1)
    W = np.zeros_like(C)
    nn = np.argsort(-C, axis=1)[:, :kk]
    rows = np.repeat(np.arange(n), kk)
    W[rows, nn.ravel()] = C[rows, nn.ravel()]
    W = np.maximum(W, W.T)
    d = W.sum(1)
    dinv = 1 / np.sqrt(np.maximum(d, 1e-12))
    S = W * dinv[:, None] * dinv[None, :]
    A = np.eye(n) - alpha * S
    Y = np.zeros(n)
    Mk = np.zeros(n)
    Y[sup_idx] = ys
    Mk[sup_idx] = 1.0
    Fy, Fm = np.linalg.solve(A, np.stack([Y, Mk], 1)).T
    out = np.where(Fm > 1e-9, Fy / np.maximum(Fm, 1e-12), np.mean(ys))   # isolated node -> support mean
    return np.clip(out, 0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--emb-model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--k", type=int, default=7, help="support size of the files to use")
    a = ap.parse_args(argv)
    df = filter_min_responses(load_dataset(a.data), a.k)
    fp = fingerprint(df)
    path = os.path.join(a.results, "emb_cache", f"{a.emb_model.replace('/', '_')}_{fp}_answers.npy")
    E = np.load(path)
    assert len(E) == len(df), "embedding cache does not match the data"
    emb = dict(zip(df.response_id, E))
    y = df.set_index("response_id")["y"]
    G = df.set_index("response_id")["max_grade"]
    rows = []
    for f in sorted(glob.glob(os.path.join(a.results, "supports", f"*_k{a.k}_seed*_draw*.json"))):
        rec = SS.load(f)
        for qid, r in rec["questions"].items():
            ids = r["support"] + r["query"]
            Eq = np.stack([emb[i] for i in ids])
            pred = propagate(Eq, np.arange(len(r["support"])), y.loc[r["support"]].to_numpy())
            for rid, p in zip(r["query"], pred[len(r["support"]):]):
                rows.append({"question_id": qid, "response_id": rid, "y": float(y[rid]), "y_hat": float(p),
                             "max_grade": float(G[rid]), "strategy": rec["strategy"], "seed": rec["seed"],
                             "draw": rec["draw"], "baseline": "label_prop"})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.results, "predictions_lp.csv"), index=False)
    print(f"wrote {len(out)} predictions")


if __name__ == "__main__":
    main()
