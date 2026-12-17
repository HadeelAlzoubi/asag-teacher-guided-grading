import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import metrics as M  # noqa: E402
import splits as SP  # noqa: E402
import support_selection as SS  # noqa: E402
from data import load_dataset  # noqa: E402
from embed import TfidfEmbedder  # noqa: E402
from tests.make_synthetic import make  # noqa: E402


def setup(tmp="/tmp/syn.csv"):
    make(tmp)
    df = load_dataset(tmp)
    e = TfidfEmbedder().fit(df.answer)
    return df, dict(zip(df.response_id, e.encode(df.answer)))


def test_supports_disjoint_and_label_blind():
    df, emb = setup()
    for strat in ["random", "diversity", "kcenter", "stratified"]:
        rec = SS.select_supports(df, strat, 7, seed=1, embeddings=emb)
        for q, r in rec["questions"].items():
            assert len(r["support"]) == 7 and not set(r["support"]) & set(r["query"])
            assert len(r["support"]) + len(r["query"]) == (df.question_id == q).sum()
    # label-blind strategies must not change when grades change
    shuffled = df.copy()
    shuffled["grade"] = np.random.default_rng(0).permutation(shuffled["grade"].to_numpy())
    for strat in ["random", "diversity", "kcenter"]:
        a = SS.select_supports(df, strat, 7, seed=1, embeddings=emb)
        b = SS.select_supports(shuffled, strat, 7, seed=1, embeddings=emb)
        assert a["questions"] == b["questions"], strat
    # ... and the oracle does change
    a = SS.select_supports(df, "stratified", 7, seed=1)
    b = SS.select_supports(shuffled, "stratified", 7, seed=1)
    assert a["questions"] != b["questions"]


def test_reproducible():
    df, emb = setup()
    for strat in ["random", "diversity"]:
        assert SS.select_supports(df, strat, 7, 3, emb)["questions"] == SS.select_supports(df, strat, 7, 3, emb)["questions"]
    assert SS.select_supports(df, "random", 7, 3, draw=0)["questions"] != SS.select_supports(df, "random", 7, 3, draw=1)["questions"]


def test_splits():
    df, _ = setup()
    qg = df.groupby("question_id")["group"].first().to_dict()
    folds = SP.leave_one_group_out(qg)
    assert len(folds) == 3
    assert sorted(q for f in folds for q in f["test"]) == sorted(qg)  # each question tested once
    for f in SP.leave_one_question_out(["a", "b", "c", "d", "e"]):
        assert len(f["test"]) == 1 and len(f["train"]) == 3
    folds = SP.question_kfold([f"q{i}" for i in range(22)], 5)
    assert sorted(q for f in folds for q in f["test"]) == sorted(f"q{i}" for i in range(22))


def test_qwk_uses_label_values():
    y = np.array([0, 0, 1, 1, 0.25, 1.0])
    p = np.array([0, 0.25, 1, 0.25, 0.25, 1])
    # observed levels {0, 10, 40}: without labels= sklearn uses positions {0, 1, 2}
    full = M.qwk_normalized(y, p)
    from sklearn.metrics import cohen_kappa_score
    naive = cohen_kappa_score(M.to_levels(y), M.to_levels(p), weights="quadratic")
    assert not np.isclose(full, naive)
    assert np.isclose(M.qwk_normalized(y, y), 1.0)


def test_stats():
    df, emb = setup()
    import baselines as B
    rec = SS.select_supports(df, "diversity", 7, 0, emb)
    qs = sorted(df.question_id.unique())
    pa = B.predict(df, rec, "knn", qs, emb=emb, tau=0.1)
    pb = B.predict(df, rec, "support_mean", qs)
    _, _, qa = M.pooled_and_macro(pa)
    _, _, qb = M.pooled_and_macro(pb)
    w = M.wilcoxon_by_question(qa, qb, "MAE")
    pbt = M.paired_bootstrap(pa, pb, "QWK", n_boot=200)
    assert w["n_questions"] == len(qs) and pbt["ci_low"] <= pbt["diff"] <= pbt["ci_high"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
