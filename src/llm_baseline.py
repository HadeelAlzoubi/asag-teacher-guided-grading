"""LLM grading baselines:

  * zero-shot : question + reference answer + student answer.
  * few-shot  : the same + the SAME K teacher-graded supports the model receives.
  * retrieval : few-shot, but only the m supports most similar to the query are shown
                (Fateen et al. style retrieval, restricted to the question's own graded
                responses, so label availability is identical to our model).

Works with any OpenAI-compatible endpoint: OpenAI, or a local vLLM server running an
open model (e.g. Qwen2.5-72B-Instruct / Llama-3.3-70B) - set base_url and model.
Answers are cached in a JSONL file so a crashed run can resume and costs are not repeated.

The model is asked for a grade on the question's OWN scale (0..G_q, half points), which
is then normalized by G_q, so all systems are evaluated identically.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

SYSTEM = ("You are an experienced teacher grading short answers written in Arabic. "
          "Grade strictly according to the reference answer and, if given, the graded examples "
          "from the same teacher. Reply with the grade only, as a number.")


def build_prompt(question, reference, answer, max_grade, examples=None):
    lines = [f"Question:\n{question}", f"\nReference answer:\n{reference}",
             f"\nGrading scale: 0 to {max_grade:g} (half points allowed)."]
    if examples:
        lines.append("\nExamples graded by the teacher for this same question:")
        for i, (a, gr) in enumerate(examples, 1):
            lines.append(f"\nExample {i}:\nStudent answer: {a}\nGrade: {gr:g}")
    lines.append(f"\nNow grade this student answer:\n{answer}\n\nGrade (number only):")
    return "\n".join(lines)


def parse_grade(text, max_grade):
    m = re.search(r"-?\d+(?:[.,]\d+)?", text or "")
    if not m:
        return np.nan
    v = float(m.group().replace(",", "."))
    return float(np.clip(np.round(v * 2) / 2, 0, max_grade))


class LLMGrader:
    def __init__(self, model, base_url=None, api_key=None, cache_path="llm_cache.jsonl", temperature=0.0):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.model, self.temperature, self.cache_path = model, temperature, cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.cache[r["key"]] = r["text"]

    def _call(self, key, prompt):
        if key in self.cache:
            return self.cache[key]
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=10,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        text = r.choices[0].message.content
        self.cache[key] = text
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        return text

    def grade(self, df, support_record, question_ids, mode="few", m=3, emb=None, tag=""):
        """mode: 'zero' | 'few' | 'retrieval' (needs emb and m)."""
        rows = []
        idx = df.set_index("response_id")
        for qid in question_ids:
            rec = support_record["questions"].get(qid)
            if rec is None:
                continue
            sup = rec["support"]
            for rid in rec["query"]:
                r = idx.loc[rid]
                G = float(r["max_grade"])
                if mode == "zero":
                    ex = None
                elif mode == "few":
                    ex = [(idx.loc[s, "answer"], idx.loc[s, "grade"]) for s in sup]
                elif mode == "retrieval":
                    sims = [emb[rid] @ emb[s] for s in sup]
                    top = [sup[i] for i in np.argsort(sims)[::-1][:m]]
                    ex = [(idx.loc[s, "answer"], idx.loc[s, "grade"]) for s in top]
                else:
                    raise ValueError(mode)
                prompt = build_prompt(r["question"], r["reference"], r["answer"], G, ex)
                key = f"{self.model}|{mode}|{m}|{tag}|{rid}|{','.join(sup) if ex else ''}"
                g = parse_grade(self._call(key, prompt), G)
                rows.append({"question_id": qid, "response_id": rid, "y": r["y"],
                             "y_hat": g / G if not np.isnan(g) else np.nan, "max_grade": G})
        out = pd.DataFrame(rows)
        n_bad = out.y_hat.isna().sum()
        if n_bad:
            print(f"[llm] {n_bad} unparsable outputs -> filled with 0.5 (report this count)")
            out["y_hat"] = out["y_hat"].fillna(0.5)
        return out
