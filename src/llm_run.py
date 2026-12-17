"""Run the LLM baselines (zero-shot, few-shot, retrieval) on all datasets, in parallel.

Uses the SAME label-free supports (diversity, K=7, seed 0) and the SAME queries as the
trained model, and llm_baseline.build_prompt / parse_grade, so prompts and parsing are
identical to the earlier AR-ASAG run. Requests are sent concurrently so that a local vLLM
server can batch them. Answers are cached (JSONL, one file per dataset), so an interrupted
run resumes where it stopped.

Step 1 (before starting vLLM, needs the GPU briefly if the embeddings are not cached):
  python llm_run.py embed --data-dir D --res R --datasets ar_asag arascore asasg dataset4
Step 2 (vLLM server running):
  python llm_run.py grade --data-dir D --res R --datasets ... --model M --base-url URL
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import metrics as M
import support_selection as SS
from data import filter_min_responses, fingerprint, load_dataset
from llm_baseline import SYSTEM, build_prompt, parse_grade

E5 = "intfloat/multilingual-e5-large"


def load(data_dir, res, ds, k=7):
    df = filter_min_responses(load_dataset(os.path.join(data_dir, f"{ds}.csv")), k)
    fp = fingerprint(df)
    rec = SS.load(os.path.join(res, ds, "supports", f"diversity_k{k}_seed0_draw0.json"))
    return df, fp, rec


def emb_path(res, ds, fp):
    return os.path.join(res, ds, "emb_cache", f"{E5.replace('/', '_')}_{fp}_answers.npy")


def cmd_embed(a):
    from embed import HFEmbedder
    emb = None
    for ds in a.datasets:
        df, fp, _ = load(a.data_dir, a.res, ds)
        p = emb_path(a.res, ds, fp)
        if os.path.exists(p):
            print(f"{ds}: embeddings cached ({p})")
            continue
        emb = emb or HFEmbedder(E5)
        emb.cache_dir = os.path.dirname(p)
        emb.encode(df.answer.tolist(), cache_key=f"{fp}_answers")
        print(f"{ds}: embeddings computed")


def cmd_grade(a):
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    for ds in a.datasets:
        df, fp, rec = load(a.data_dir, a.res, ds)
        E = np.load(emb_path(a.res, ds, fp))
        emb = dict(zip(df.response_id, E))
        idx = df.set_index("response_id")
        cache_path = os.path.join(a.res, ds, "llm_cache.jsonl")
        cache, lock = {}, threading.Lock()
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    cache[r["key"]] = r["text"]

        for mode in a.modes:
            jobs = []
            for qid, qrec in rec["questions"].items():
                sup = qrec["support"]
                for rid in qrec["query"]:
                    r = idx.loc[rid]
                    G = float(r["max_grade"])
                    if mode == "zero":
                        ex = None
                    elif mode == "few":
                        ex = [(idx.loc[s, "answer"], idx.loc[s, "grade"]) for s in sup]
                    else:  # retrieval: the m supports most similar to the query (cosine, E5)
                        sims = [float(emb[rid] @ emb[s]) for s in sup]
                        top = [sup[i] for i in np.argsort(sims)[::-1][:a.m]]
                        ex = [(idx.loc[s, "answer"], idx.loc[s, "grade"]) for s in top]
                    prompt = build_prompt(r["question"], r["reference"], r["answer"], G, ex)
                    key = f"{a.model}|{mode}|{a.m}|diversity|{rid}|{','.join(sup) if ex else ''}"
                    jobs.append((qid, rid, float(r["y"]), G, key, prompt))

            def call(job):
                key, prompt = job[4], job[5]
                with lock:
                    if key in cache:
                        return cache[key]
                for attempt in range(3):
                    try:
                        out = client.chat.completions.create(
                            model=a.model, temperature=0.0, max_tokens=10,
                            messages=[{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": prompt}])
                        text = out.choices[0].message.content
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 2:
                            print("[llm] request failed:", e)
                            return None
                with lock:
                    cache[key] = text
                    with open(cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
                return text

            n_cached = sum(j[4] in cache for j in jobs)
            print(f"{ds} | {mode}: {len(jobs)} queries ({n_cached} cached)", flush=True)
            with ThreadPoolExecutor(a.workers) as ex_:
                texts = list(ex_.map(call, jobs))

            rows = []
            for (qid, rid, y, G, _, _), t in zip(jobs, texts):
                g = parse_grade(t, G) if t is not None else np.nan
                rows.append({"question_id": qid, "response_id": rid, "y": y,
                             "y_hat": g / G if not np.isnan(g) else np.nan, "max_grade": G})
            out = pd.DataFrame(rows)
            n_bad = int(out.y_hat.isna().sum())
            out["y_hat"] = out.y_hat.fillna(0.5)
            out["unparsed"] = n_bad
            path = os.path.join(a.res, ds, f"llm_{mode}_diversity_seed0.csv")
            out.to_csv(path, index=False)
            m = M.all_metrics(out.y, out.y_hat, out.max_grade)
            print(f"   QWK {m['QWK']:.3f}  MAE {m['MAE']:.3f}  unparsed {n_bad}  -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "grade"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--datasets", nargs="+", default=["ar_asag", "arascore", "asasg", "dataset4"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--modes", nargs="+", default=["zero", "few", "retrieval"])
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    cmd_embed(a) if a.cmd == "embed" else cmd_grade(a)


if __name__ == "__main__":
    main()
