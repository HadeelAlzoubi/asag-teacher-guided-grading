"""End-to-end runner for the label-blind protocol and the simple baselines.

Example (AR-ASAG, 6-fold question-level CV stratified by question type, 5 seeds, 5 random draws):

  python run_experiments.py --data ar_asag.csv --scheme kfold --n-folds 6 --k 7 \
      --strategies random diversity stratified --seeds 0 1 2 3 4 --draws 5 \
      --embedder hf:xlm-roberta-large --out results/ar_asag

Outputs in --out:
  supports/<strategy>_k<K>_seed<S>_draw<D>.json   fixed support sets (reuse them for the
                                                  main model and the LLM baselines)
  splits_seed<S>.json                             question-level splits
  predictions.csv                                 every test prediction (all runs)
  summary.csv                                     mean +- std over runs + bootstrap CI
  coverage.csv                                    support grade-coverage diagnostics
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import baselines as B
import metrics as M
import splits as SP
import support_selection as SS
from data import filter_min_responses, fingerprint, load_dataset
from embed import make_embedder


def make_splits(df, scheme, seed, n_folds):
    qs = sorted(df.question_id.unique())
    if scheme == "loeo":
        if "group" not in df.columns:
            raise ValueError("scheme loeo needs a 'group' column")
        return SP.leave_one_group_out(df.groupby("question_id")["group"].first().astype(str).to_dict(), seed=seed)
    if scheme == "loqo":
        return SP.leave_one_question_out(qs, seed=seed)
    if scheme == "kfold":
        strata = (df.groupby("question_id")["group"].first().astype(str).to_dict()
                  if "group" in df.columns else None)
        return SP.question_kfold(qs, n_folds=n_folds, seed=seed, strata=strata)
    raise ValueError(scheme)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scheme", choices=["loeo", "loqo", "kfold"], required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--strategies", nargs="+", default=["random", "diversity", "stratified"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--draws", type=int, default=5, help="support draws per seed for 'random'")
    ap.add_argument("--baselines", nargs="+", default=list(B.BASELINES))
    ap.add_argument("--embedder", default="tfidf")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    os.makedirs(os.path.join(a.out, "supports"), exist_ok=True)
    df = filter_min_responses(load_dataset(a.data), a.k)
    fp = fingerprint(df)
    print(f"{df.question_id.nunique()} questions, {len(df)} responses, fingerprint {fp}")

    # embeddings of answers and references: text only, no grades (label-blind)
    embedder = make_embedder(a.embedder)
    refs = df.groupby("question_id")["reference"].first()
    if a.embedder == "tfidf":
        embedder.fit(list(df.answer) + list(refs))
    if a.embedder == "tfidf":
        E, R = embedder.encode(df.answer.tolist()), embedder.encode(refs.tolist())
    else:  # cache on disk: embeddings are computed once per dataset (keyed by the data fingerprint)
        embedder.cache_dir = os.path.join(a.out, "emb_cache")
        E = embedder.encode(df.answer.tolist(), cache_key=f"{fp}_answers")
        R = embedder.encode(refs.tolist(), cache_key=f"{fp}_refs")
    emb = dict(zip(df.response_id, E))
    ref_emb = dict(zip(refs.index, R))

    all_pred, coverage = [], []
    for seed in a.seeds:
        splits = make_splits(df, a.scheme, seed, a.n_folds)
        with open(os.path.join(a.out, f"splits_seed{seed}.json"), "w") as f:
            json.dump(splits, f, indent=1)
        for strat in a.strategies:
            n_draws = a.draws if strat == "random" else 1
            for draw in range(n_draws):
                rec = SS.select_supports(df, strat, a.k, seed, embeddings=emb, draw=draw)
                SS.save(rec, os.path.join(a.out, "supports", f"{strat}_k{a.k}_seed{seed}_draw{draw}.json"), fp)
                cov = SS.support_grade_coverage(df, rec)
                coverage.append(cov.assign(strategy=strat, seed=seed, draw=draw))
                for sp in splits:
                    for bl in a.baselines:
                        kw = {"emb": emb, "ref_emb": ref_emb}
                        if bl == "knn":
                            kw["tau"] = B.tune_tau(df, rec, sp["val"], emb,
                                                   lambda p: M.all_metrics(p.y, p.y_hat)["QWK"])
                        p = B.predict(df, rec, bl, sp["test"], **kw)
                        all_pred.append(p.assign(strategy=strat, baseline=bl, seed=seed, draw=draw,
                                                 fold=sp["name"], tau=kw.get("tau", np.nan)))

    pred = pd.concat(all_pred, ignore_index=True)
    pred.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    pd.concat(coverage).to_csv(os.path.join(a.out, "coverage.csv"), index=False)

    # one "run" = (seed, draw): all folds together, so every question is tested once
    rows = []
    for (strat, bl), g in pred.groupby(["strategy", "baseline"]):
        runs = pd.DataFrame([{**M.pooled_and_macro(r)[0]} for _, r in g.groupby(["seed", "draw"])])
        row = {"strategy": strat, "baseline": bl, "label_blind": strat in SS.LABEL_BLIND, "n_runs": len(runs)}
        for mname in ["QWK", "QWK_orig", "Pearson", "MAE", "RMSE"]:
            row[f"{mname}_mean"], row[f"{mname}_std"] = runs[mname].mean(), runs[mname].std(ddof=1)
        pt, lo, hi = M.bootstrap_ci(g, "QWK", n_boot=a.n_boot)
        row.update({"QWK_ci_low": lo, "QWK_ci_high": hi})
        macro = pd.DataFrame([M.pooled_and_macro(r)[1] for _, r in g.groupby(["seed", "draw"])])
        row["QWK_macro_mean"], row["MAE_macro_mean"] = macro["QWK"].mean(), macro["MAE"].mean()
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["baseline", "strategy"])
    summary.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        print(summary[["strategy", "baseline", "n_runs", "QWK_mean", "QWK_std", "QWK_ci_low", "QWK_ci_high",
                       "QWK_orig_mean", "Pearson_mean", "MAE_mean", "RMSE_mean"]])
    return summary


if __name__ == "__main__":
    main()
