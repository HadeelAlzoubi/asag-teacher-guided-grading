"""Data loading and validation.

Expected input: one CSV (or DataFrame) per dataset with one row per student response
and these columns:

    question_id   unique id of the question
    response_id   unique id of the response (unique across the whole file)
    question      question text
    reference     reference answer text
    answer        student answer text
    grade         teacher grade on the question's own scale [0, max_grade]
    max_grade     maximum grade of the question (G_q)
    group         (optional) label used to stratify k-fold splits and for --scheme loeo
                  (leave-one-group-out). For AR-ASAG it is the question type.

Optional columns kept as they are: mark1, mark2 (two raters, AR-ASAG), qtype.

Grades are NOT rounded to half points: AR-ASAG gold grades are averages of two raters
(steps of 1/8 on 0-5), and rounding them creates ties (x.25, x.75) that have no
'nearest' half point. Values are only snapped to the 1/8 grid (a no-op for all four
datasets), clipped to [0, max_grade] and normalized to y = grade / max_grade.
On 0-5, steps of 1/8 are exactly the 41-level grid (0.025) used for QWK.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

REQUIRED = ["question_id", "response_id", "question", "reference", "answer", "grade", "max_grade"]


def load_dataset(path_or_df) -> pd.DataFrame:
    df = pd.read_csv(path_or_df) if isinstance(path_or_df, str) else path_or_df.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["question_id"] = df["question_id"].astype(str)
    df["response_id"] = df["response_id"].astype(str)
    df["answer"] = df["answer"].fillna("").astype(str)
    if df["response_id"].duplicated().any():
        raise ValueError("response_id must be unique")

    # one question text and one max grade per question
    per_q = df.groupby("question_id").agg(nq=("question", "nunique"), ng=("max_grade", "nunique"))
    bad = per_q[(per_q.nq > 1) | (per_q.ng > 1)]
    if len(bad):
        raise ValueError(f"questions with several texts or max grades: {list(bad.index)}")

    df["grade"] = (np.round(df["grade"].astype(float) * 8) / 8).clip(lower=0)
    df["grade"] = np.minimum(df["grade"], df["max_grade"].astype(float))
    df["y"] = df["grade"] / df["max_grade"].astype(float)
    return df.reset_index(drop=True)


def filter_min_responses(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep questions with at least k + 1 responses (k supports + >= 1 query)."""
    counts = df.groupby("question_id")["response_id"].transform("size")
    return df[counts >= k + 1].reset_index(drop=True)


def fingerprint(df: pd.DataFrame) -> str:
    """Short hash of ids and grades, stored with every support file for reproducibility."""
    s = df.sort_values("response_id")[["question_id", "response_id", "grade"]].to_csv(index=False)
    return hashlib.sha256(s.encode()).hexdigest()[:16]
