"""Question-level splits. Every split is a dict {"train": [...], "val": [...], "test": [...]}
of question ids; all responses of a question stay in one partition.

  * leave_one_group_out  - test = all questions of one group. The released AR-ASAG has no
                           exam ids, so for AR-ASAG the group is the question TYPE
                           (define / explain / ...): a leave-one-type-out stress test.
  * leave_one_question_out - AraScore (5 questions): every question is tested once.
  * question_kfold       - main scheme for AR-ASAG (stratified by type), ASASG, dataset4.
  * inner_splits         - nested CV: folds over the TRAINING questions of one outer
                           fold, for hyperparameter / component selection.

Rule for the paper: any choice (backbone, K, components, temperature of kNN, ...) is
made using train/val questions of the outer fold only; test questions are touched once.
"""
from __future__ import annotations

import numpy as np


def _check(split):
    a, b, c = map(set, (split["train"], split["val"], split["test"]))
    assert not (a & b or a & c or b & c), "question overlap between partitions"
    assert a and c, "empty train or test"
    return split


def leave_one_group_out(question_groups: dict, val_frac=0.15, seed=0):
    """question_groups: {question_id: group_id}."""
    groups = sorted(set(question_groups.values()))
    rng = np.random.default_rng(seed)
    out = []
    for g in groups:
        test = sorted(q for q, gg in question_groups.items() if gg == g)
        rest = sorted(q for q, gg in question_groups.items() if gg != g)
        rest = list(rng.permutation(rest))
        n_val = max(1, int(round(val_frac * len(rest))))
        out.append(_check({"name": f"test_group={g}", "train": sorted(rest[n_val:]),
                           "val": sorted(rest[:n_val]), "test": test}))
    return out


def leave_one_question_out(question_ids, seed=0):
    """Test = one question, val = one other question (rotating), train = the rest."""
    qs = sorted(question_ids)
    out = []
    for i, q in enumerate(qs):
        v = qs[(i + 1) % len(qs)]
        out.append(_check({"name": f"test_q={q}", "test": [q], "val": [v],
                           "train": [x for x in qs if x not in (q, v)]}))
    return out


def question_kfold(question_ids, n_folds=5, val_frac=0.15, seed=0, strata: dict | None = None):
    """strata: optional {question_id: label} (e.g. question type). Questions of each label are
    spread over the folds round-robin, so every test fold mixes the question types."""
    rng = np.random.default_rng(seed)
    qs = sorted(question_ids)
    if strata:
        order, offset = [], 0
        folds_l = [[] for _ in range(n_folds)]
        for lab in sorted(set(strata[q] for q in qs)):
            members = list(rng.permutation([q for q in qs if strata[q] == lab]))
            for j, q in enumerate(members):
                folds_l[(j + offset) % n_folds].append(q)
            offset += len(members)
        folds = folds_l
    else:
        folds = np.array_split(list(rng.permutation(qs)), n_folds)
    out = []
    for i, test in enumerate(folds):
        rest = list(rng.permutation([q for j, f in enumerate(folds) if j != i for q in f]))
        n_val = max(1, int(round(val_frac * len(rest))))
        out.append(_check({"name": f"fold={i}", "test": sorted(test), "val": sorted(rest[:n_val]),
                           "train": sorted(rest[n_val:])}))
    return out


def inner_splits(train_questions, n_folds=3, seed=0):
    """Nested CV inside one outer fold: returns train/val splits of the outer TRAIN set."""
    qs = list(np.random.default_rng(seed).permutation(sorted(train_questions)))
    folds = np.array_split(qs, n_folds)
    return [{"name": f"inner={i}", "train": sorted(q for j, f in enumerate(folds) if j != i for q in f),
             "val": sorted(f)} for i, f in enumerate(folds)]
