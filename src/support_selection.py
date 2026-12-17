"""Support-set selection strategies.

Label-blind (never read a grade; usable in a real classroom):
  * random     - K responses drawn uniformly at random. Use several draws per question.
  * diversity  - k-means with K clusters on the answer embeddings; the response closest
                 to each centroid (medoid) is selected. The system tells the teacher
                 "grade these K", so this is the proposed realistic setting.
  * kcenter    - greedy farthest-point selection on the embeddings (maximal coverage;
                 tends to pick outliers). Optional extra comparison.

Oracle (reads the grades of the whole response pool, including future queries):
  * stratified - the paper's original grade-stratified procedure. Reported only as an
                 upper bound.

Every function receives ONE question's responses and returns the list of selected
response ids. `select_supports` loops over questions and returns a JSON-serializable
record that also lists the queries, so support/query disjointness can be checked.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

LABEL_BLIND = {"random", "diversity", "kcenter"}


def _stable_int(s: str) -> int:
    # Python's hash() of str is salted per process; crc32 is stable across runs.
    import zlib

    return zlib.crc32(str(s).encode())


def select_random(ids, k, rng, **_):
    return list(rng.choice(np.asarray(ids), size=k, replace=False))


def select_diversity(ids, k, rng, emb, **_):
    from sklearn.cluster import KMeans

    ids = np.asarray(ids)
    n_unique = len(np.unique(np.round(emb, 6), axis=0))
    if n_unique < k:  # too many identical answers for k clusters
        return select_kcenter(ids, k, rng, emb)
    km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(2**31 - 1))).fit(emb)
    chosen = []
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        d = np.linalg.norm(emb[members] - km.cluster_centers_[c], axis=1)
        chosen.append(members[np.argmin(d)])
    return list(ids[chosen])


def select_kcenter(ids, k, rng, emb, **_):
    ids = np.asarray(ids)
    # start from the response closest to the mean (a typical answer), not a random outlier
    first = int(np.argmin(np.linalg.norm(emb - emb.mean(0), axis=1)))
    chosen = [first]
    dist = np.linalg.norm(emb - emb[first], axis=1)
    while len(chosen) < k:
        dist[chosen] = -1
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(emb - emb[nxt], axis=1))
    return list(ids[chosen])


def select_stratified(ids, k, rng, grades, **_):
    """ORACLE. Shuffle (random tie-breaking), stable sort by grade, K quantile bins,
    one random response per bin."""
    ids, grades = np.asarray(ids), np.asarray(grades, dtype=float)
    perm = rng.permutation(len(ids))
    ids, grades = ids[perm], grades[perm]
    order = np.argsort(grades, kind="stable")
    bins = np.array_split(order, k)
    return [ids[rng.choice(b)] for b in bins]


STRATEGIES = {
    "random": select_random,
    "diversity": select_diversity,
    "kcenter": select_kcenter,
    "stratified": select_stratified,
}


def select_supports(df: pd.DataFrame, strategy: str, k: int, seed: int,
                    embeddings: dict | None = None, draw: int = 0) -> dict:
    """Select a fixed support set for every question in df.

    embeddings: {response_id: vector}; required for diversity / kcenter.
    draw: index of the draw (for several random draws with the same seed).
    """
    fn = STRATEGIES[strategy]
    out = {"strategy": strategy, "k": k, "seed": seed, "draw": draw,
           "label_blind": strategy in LABEL_BLIND, "questions": {}}
    for qid, g in df.groupby("question_id", sort=True):
        ids = g["response_id"].tolist()
        if len(ids) < k + 1:
            continue
        rng = np.random.default_rng([seed, draw, _stable_int(qid)])
        kwargs = {}
        if strategy in ("diversity", "kcenter"):
            kwargs["emb"] = np.stack([embeddings[i] for i in ids])
        if strategy == "stratified":
            kwargs["grades"] = g["grade"].to_numpy()
        sup = [str(s) for s in fn(ids, k, rng, **kwargs)] if k > 0 else []
        assert len(set(sup)) == len(sup) == k, (qid, sup)
        queries = [i for i in ids if i not in set(sup)]
        out["questions"][str(qid)] = {"support": sup, "query": queries}
    check_disjoint(out)
    return out


def check_disjoint(record: dict):
    for qid, r in record["questions"].items():
        s, q = set(r["support"]), set(r["query"])
        if s & q:
            raise AssertionError(f"support/query overlap in question {qid}: {s & q}")
        if not q:
            raise AssertionError(f"question {qid} has no queries")


def save(record: dict, path: str, data_fingerprint: str | None = None):
    if data_fingerprint:
        record = {**record, "data_fingerprint": data_fingerprint}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    check_disjoint(rec)
    return rec


def support_grade_coverage(df: pd.DataFrame, record: dict) -> pd.DataFrame:
    """Diagnostics per question: how well the support covers the pool's grade range.
    Useful for the paper (how close diversity gets to the oracle without seeing grades)."""
    y = df.set_index("response_id")["y"]
    rows = []
    for qid, r in record["questions"].items():
        ys, yq = y.loc[r["support"]].to_numpy(), y.loc[r["query"]].to_numpy()
        rows.append({
            "question_id": qid,
            "support_range": ys.max() - ys.min(),
            "pool_range": yq.max() - yq.min(),
            "n_distinct_support_grades": len(np.unique(ys)),
            "abs_mean_gap": abs(ys.mean() - yq.mean()),
        })
    return pd.DataFrame(rows)
