"""Recompute every number reported in the paper from the released predictions.

  python scripts/make_tables.py --data data/prepared --results results [--n-boot 1000]

Writes CSV tables to results/tables/ and prints them. Bootstrap intervals resample test
questions (seed 0), so small differences in the last digit can occur with another seed.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import metrics as M  # noqa: E402

DSETS = ["ar_asag", "arascore", "asasg", "dataset4"]


def rd(p):
    return pd.read_csv(p, dtype={"response_id": str, "question_id": str})


def qwk(d, col="y_hat"):
    return M.qwk_normalized(d.y, d[col])


def ci(d, col="y_hat", n=1000):
    _, lo, hi = M.bootstrap_ci(d.assign(y_hat=d[col]), "QWK", n_boot=n)
    return lo, hi


def paired(a, b, n=1000):
    """QWK(a) - QWK(b) on the same queries; a and b are frames with y, y_hat, question_id."""
    a = a.sort_values("response_id").reset_index(drop=True)
    b = b.sort_values("response_id").reset_index(drop=True)
    assert (a.response_id.values == b.response_id.values).all()
    r = M.paired_bootstrap(a, b, "QWK", n_boot=n)
    return r["diff"], r["ci_low"], r["ci_high"]


def fmt(x, lo=None, hi=None, sign=False):
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s if lo is None else f"{s} [{lo:+.3f}, {hi:+.3f}]" if sign else f"{s} [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    nb = a.n_boot
    P = os.path.join(a.results, "predictions")
    T = os.path.join(a.results, "tables")
    os.makedirs(T, exist_ok=True)
    out = {}

    def save(name, df):
        df.to_csv(os.path.join(T, f"{name}.csv"), index=False)
        print(f"\n=== {name} ===\n{df.to_string(index=False)}")

    main_ = {}
    for ds in DSETS:
        m = rd(f"{P}/{ds}/main_diversity.csv")
        m["ens"] = (m.model + m.knn + m.ref) / 3
        main_[ds] = m

    # ---- Table: main results ------------------------------------------------------------
    rows = []
    for ds, m in main_.items():
        for col, name in [("model", "Trained model"), ("knn", "kNN"), ("ref", "Reference similarity"),
                          ("ens", "Final system")]:
            per = [M.all_metrics(g.y, g[col], g.max_grade) for _, g in m.groupby("seed")]
            q = [p["QWK"] for p in per]
            lo, hi = ci(m, col, nb)
            rows.append({"dataset": ds, "system": name, "seeds": len(q), "QWK": np.mean(q),
                         "QWK_sd": np.std(q, ddof=1) if len(q) > 1 else np.nan, "ci_low": lo, "ci_high": hi,
                         "QWK_orig": np.mean([p["QWK_orig"] for p in per]),
                         "Pearson": np.mean([p["Pearson"] for p in per]),
                         "MAE": np.mean([p["MAE"] for p in per]), "RMSE": np.mean([p["RMSE"] for p in per])})
    save("main_results", pd.DataFrame(rows).round(3))

    rows = []
    for ds, m in main_.items():
        for s, g in m.groupby("seed"):
            for x, y in [("ens", "knn"), ("model", "knn")]:
                d, lo, hi = paired(g.assign(y_hat=g[x]), g.assign(y_hat=g[y]), nb)
                _, _, qa = M.pooled_and_macro(g.assign(y_hat=g[x]))
                _, _, qb = M.pooled_and_macro(g.assign(y_hat=g[y]))
                w = M.wilcoxon_by_question(qa, qb, "MAE")
                rows.append({"dataset": ds, "seed": s, "comparison": f"{x} - {y}", "dQWK": d, "ci_low": lo,
                             "ci_high": hi, "wilcoxon_p_MAE": w["p"], "rank_biserial": w["rank_biserial"]})
    save("main_paired_tests", pd.DataFrame(rows).round(4))

    # ---- Table: diversity vs random -----------------------------------------------------
    rows = []
    for ds in DSETS:
        dv = main_[ds][main_[ds].seed == 0]
        rn = rd(f"{P}/{ds}/main_random.csv")
        rn["ens"] = (rn.model + rn.knn + rn.ref) / 3
        com = set(dv.response_id) & set(rn.response_id)
        A, B = dv[dv.response_id.isin(com)], rn[rn.response_id.isin(com)]
        for col in ["model", "knn", "ens"]:
            d, lo, hi = paired(A.assign(y_hat=A[col]), B.assign(y_hat=B[col]), nb)
            rows.append({"dataset": ds, "system": col, "n_common": len(com), "diversity": qwk(A, col),
                         "random": qwk(B, col), "diff": d, "ci_low": lo, "ci_high": hi})
        o = rd(f"{P}/{ds}/oracle_stratified_baselines.csv")
        com = set(dv.response_id) & set(o.response_id)
        A, B = dv[dv.response_id.isin(com)], o[o.response_id.isin(com)]
        for col in ["knn", "ref"]:
            d, lo, hi = paired(A.assign(y_hat=A[col]), B.assign(y_hat=B[col]), nb)
            rows.append({"dataset": ds, "system": f"{col} (vs stratified oracle)", "n_common": len(com),
                         "diversity": qwk(A, col), "random": qwk(B, col), "diff": d, "ci_low": lo, "ci_high": hi})
    save("support_selection", pd.DataFrame(rows).round(3))

    # ---- K sensitivity (AR-ASAG) --------------------------------------------------------
    ar0 = main_["ar_asag"][main_["ar_asag"].seed == 0]
    ks = rd(f"{P}/ar_asag/k_sensitivity_model_seed0.csv")
    kn = rd(f"{P}/knn_k_sensitivity_seed0.csv")
    k0 = rd(f"{P}/ar_asag/k0_seed0.csv").merge(ar0[["response_id", "question_id", "y", "max_grade"]], on="response_id")
    rows = [{"K": 0, "model": qwk(k0, "model"), **dict(zip(["ci_low", "ci_high"], ci(k0, "model", nb))), "knn": np.nan},
            {"K": 7, "model": qwk(ar0, "model"), **dict(zip(["ci_low", "ci_high"], ci(ar0, "model", nb))),
             "knn": qwk(ar0, "knn")}]
    for K, g in ks.groupby("K"):
        kk = kn[(kn.dataset == "ar_asag") & (kn.K == K)].set_index("response_id").loc[g.response_id]
        lo, hi = ci(g, "model", nb)
        rows.append({"K": K, "model": qwk(g, "model"), "ci_low": lo, "ci_high": hi, "knn": M.qwk_normalized(kk.y, kk.knn)})
    save("k_sensitivity_ar_asag", pd.DataFrame(rows).sort_values("K").round(3))
    rows = []
    for (ds, K), g in kn.groupby(["dataset", "K"]):
        rows.append({"dataset": ds, "K": K, "knn": M.qwk_normalized(g.y, g.knn)})
    for ds in DSETS:
        g = main_[ds][main_[ds].seed == 0]
        rows.append({"dataset": ds, "K": 7, "knn": qwk(g, "knn")})
    save("k_sensitivity_knn_all", pd.DataFrame(rows).sort_values(["dataset", "K"]).round(3))

    # ---- K = 0 vs K = 7 -----------------------------------------------------------------
    rows = []
    for ds in ["ar_asag", "asasg"]:
        g = main_[ds][main_[ds].seed == 0]
        z = rd(f"{P}/{ds}/k0_seed0.csv").set_index("response_id").loc[g.response_id].model.values
        d, lo, hi = paired(g.assign(y_hat=g.model), g.assign(y_hat=z), nb)
        rows.append({"dataset": ds, "K7": qwk(g, "model"), "K0": M.qwk_normalized(g.y, z), "diff": d, "ci_low": lo, "ci_high": hi})
    save("k0_vs_k7", pd.DataFrame(rows).round(3))

    # ---- Ablation (AR-ASAG, seed 0) -----------------------------------------------------
    ab = rd(f"{P}/ar_asag/ablations_seed0.csv").set_index("response_id").loc[ar0.response_id]
    rows = [{"variant": "final", "QWK": qwk(ar0, "model"), "diff": 0.0, "ci_low": np.nan, "ci_high": np.nan}]
    for v in ab.columns:
        d, lo, hi = paired(ar0.assign(y_hat=ab[v].values), ar0.assign(y_hat=ar0.model), nb)
        _, _, qa = M.pooled_and_macro(ar0.assign(y_hat=ab[v].values))
        _, _, qb = M.pooled_and_macro(ar0.assign(y_hat=ar0.model))
        w = M.wilcoxon_by_question(qa, qb, "MAE")
        rows.append({"variant": v, "QWK": M.qwk_normalized(ar0.y, ab[v]), "diff": d, "ci_low": lo, "ci_high": hi,
                     "wilcoxon_p_MAE": w["p"]})
    save("ablation_ar_asag", pd.DataFrame(rows).round(3))

    # ---- Human agreement (AR-ASAG) ------------------------------------------------------
    data = pd.read_csv(os.path.join(a.data, "ar_asag.csv"), encoding="utf-8-sig", dtype={"response_id": str})
    rows = []
    for col in ["model", "ens", "knn"]:
        hs = [M.human_agreement(g.assign(y_hat=g[col]), data) for _, g in main_["ar_asag"].groupby("seed")]
        h = sum(x[["QWK", "Pearson", "MAE"]] for x in hs) / len(hs)
        for pair, r in h.iterrows():
            rows.append({"system": col, "pair": pair, **r.to_dict()})
    save("human_agreement_ar_asag", pd.DataFrame(rows).round(3))

    # ---- Leave-one-dataset-out ----------------------------------------------------------
    rows = []
    for ds in DSETS:
        g = main_[ds][main_[ds].seed == 0]
        lo_ = rd(f"{P}/{ds}/lodo.csv").set_index("response_id").loc[g.response_id]
        for k in ["k0", "k7"]:
            l, h = ci(g.assign(y_hat=lo_[k].values), "y_hat", nb)
            rows.append({"dataset": ds, "setting": k, "QWK": M.qwk_normalized(g.y, lo_[k]), "ci_low": l, "ci_high": h})
        d, l, h = paired(g.assign(y_hat=lo_.k7.values), g.assign(y_hat=lo_.k0.values), nb)
        rows.append({"dataset": ds, "setting": "k7 - k0", "QWK": d, "ci_low": l, "ci_high": h})
        d, l, h = paired(g.assign(y_hat=lo_.k7.values), g.assign(y_hat=g.model), nb)
        rows.append({"dataset": ds, "setting": "k7 - in-dataset", "QWK": d, "ci_low": l, "ci_high": h})
    save("lodo", pd.DataFrame(rows).round(3))

    # ---- LLM baselines ------------------------------------------------------------------
    rows = []
    for ds in DSETS:
        g = main_[ds][main_[ds].seed == 0]
        L = rd(f"{P}/{ds}/llm_qwen25_14b_awq.csv").set_index("response_id").loc[g.response_id]
        for mo in ["zero", "few", "retrieval"]:
            x = g.assign(y_hat=L[mo].values)
            l, h = ci(x, "y_hat", nb)
            mm = M.all_metrics(x.y, x.y_hat, x.max_grade)
            d, dl, dh = paired(g.assign(y_hat=g.ens), x, nb)
            rows.append({"dataset": ds, "mode": mo, "QWK": mm["QWK"], "ci_low": l, "ci_high": h, "QWK_orig": mm["QWK_orig"],
                         "MAE": mm["MAE"], "final_minus_llm": d, "d_low": dl, "d_high": dh})
    save("llm_baselines", pd.DataFrame(rows).round(3))

    # ---- Error analysis -----------------------------------------------------------------
    data_all = {ds: pd.read_csv(os.path.join(a.data, f"{ds}.csv"), encoding="utf-8-sig",
                                dtype={"response_id": str, "question_id": str}) for ds in DSETS}
    m = main_["ar_asag"].merge(data_all["ar_asag"][["response_id", "qtype"]], on="response_id")
    rows = []
    for t, g in m.groupby("qtype"):
        rows.append({"qtype": t, "questions": g.question_id.nunique(), "queries": len(g) // g.seed.nunique(),
                     **{c: np.mean([qwk(x, c) for _, x in g.groupby("seed")]) for c in ["model", "knn", "ens"]}})
    save("error_question_type_ar_asag", pd.DataFrame(rows).round(3))

    rows = []
    for ds in DSETS:
        g = main_[ds].copy()
        g["bin"] = pd.cut(g.y, [-0.01, 1 / 3, 2 / 3, 1.0], labels=["low", "mid", "high"])
        for b, x in g.groupby("bin", observed=True):
            rows.append({"dataset": ds, "gold_range": b, "n": len(x) // g.seed.nunique(),
                         "bias_model": (x.model - x.y).mean(), "bias_final": (x.ens - x.y).mean(),
                         "MAE_model": (x.model - x.y).abs().mean(), "MAE_knn": (x.knn - x.y).abs().mean()})
    save("error_grade_range", pd.DataFrame(rows).round(3))

    import json
    rows = []
    for ds in DSETS:
        g = main_[ds][main_[ds].seed == 0].copy()
        sup = json.load(open(os.path.join(a.results, "splits_supports", ds, "diversity_k7_seed0_draw0.json")))
        txt = data_all[ds].set_index("response_id").answer.astype(str).map(lambda s: " ".join(s.split()))
        stext = {q: {txt[r] for r in v["support"]} for q, v in sup["questions"].items()}
        g["match"] = [txt[r] in stext[q] for r, q in zip(g.response_id, g.question_id)]
        for k, x in g.groupby("match"):
            rows.append({"dataset": ds, "query_matches_a_support": k, "n": len(x),
                         **{c: qwk(x, c) for c in ["model", "knn", "ens"]}})
    save("error_identical_to_support", pd.DataFrame(rows).round(3))

    rows = []
    for ds in DSETS:
        g = main_[ds]
        for q, x in g.groupby("question_id"):
            rows.append({"dataset": ds, "question": q, "queries": len(x) // x.seed.nunique(),
                         **{c: np.mean([qwk(y, c) for _, y in x.groupby("seed")]) for c in ["model", "knn", "ens"]}})
    save("per_question", pd.DataFrame(rows).round(3))

    rows = []
    for ds in DSETS:
        g = main_[ds][main_[ds].seed == 0]
        v = rd(f"{P}/{ds}/variant_knn_prior_seed0.csv").set_index("response_id").loc[g.response_id].model.values
        d, lo, hi = paired(g.assign(y_hat=g.model), g.assign(y_hat=v), nb)
        rows.append({"dataset": ds, "final": qwk(g, "model"), "knn_prior_variant": M.qwk_normalized(g.y, v),
                     "diff": d, "ci_low": lo, "ci_high": hi})
    save("variant_knn_prior", pd.DataFrame(rows).round(3))


if __name__ == "__main__":
    main()
