"""Build the four prepared CSV files used in the paper from the original releases.

Inputs (put them in one folder, --raw):
  Arabic_1.csv  AR-ASAG as distributed with the original submission (question, reference, answer)
  Arabic_2.csv  AraScore
  Arabic_3.csv  ASASG
  Arabic_4.csv  GLUPS-ASAG (Islamic education, Soulimani et al., 2024)
  AR-ASAG-Dataset/  the original AR-ASAG release (Mendeley Data v1), unzipped;
                    its "XML Version" folder provides both raters' marks.
Output (--out): ar_asag.csv, arascore.csv, asasg.csv, dataset4.csv with columns
  question_id, response_id, question, reference, answer, grade, max_grade
  (ar_asag also has mark1, mark2, qtype, group).
Texts are only stripped of leading and trailing spaces. See data/README.md for every change.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd

TYPES = {1: "define", 2: "explain", 3: "consequences", 4: "justify", 5: "difference"}


def strip(s):
    return "" if pd.isna(s) else str(s).strip()


def simple(raw_csv, prefix, rename=None):
    r = pd.read_csv(raw_csv, encoding="utf-8-sig")
    r = r[[c for c in r.columns if not c.startswith("Unnamed")]]
    qid = r["id"].astype(str).str.strip()
    if rename:
        qid = qid.replace(rename)
    return pd.DataFrame({
        "question_id": qid,
        "response_id": [f"{prefix}{i:05d}" for i in range(len(r))],
        "question": r["question"].map(strip),
        "reference": r["reference_answer"].map(strip),
        "answer": r["student_answer"].map(strip),
        "grade": r["grade"].astype(float),
        "max_grade": r["max_grade"],
    })


def norm(s):
    return re.sub(r"\s+", " ", strip(s))


def ar_asag(raw_csv, xml_dir):
    r = pd.read_csv(raw_csv, encoding="utf-8-sig")
    q = ET.parse(os.path.join(xml_dir, "Questions-Model Answers.xml")).getroot()
    # the model-answer file lists the 48 questions in order; the numeric ids 1..48 of the
    # distributed CSV follow that order, and the XML answers use "<type>.<index within type>"
    order = [(int(e.findtext("Question_Type")), int(e.findtext("Question_ID"))) for e in q]
    code = {k + 1: f"{t}.{j}" for k, (t, j) in enumerate(order)}
    qtype = {k + 1: t for k, (t, _) in enumerate(order)}
    a = ET.parse(os.path.join(xml_dir, "Questions- Students Answers - Grade1 - Grade2 - Average Gold.xml")).getroot()
    pool = {}
    for e in a:
        pool.setdefault(e.findtext("Question_ID").strip(), []).append({
            "text": norm(e.findtext("Answer_Arabic")), "m1": float(e.findtext("Mark1")),
            "m2": float(e.findtext("Mark2")), "avg": float(e.findtext("Average_Mark")), "used": False})
    rows = []
    for i, row in r.iterrows():
        n = int(row["id"])
        ans = strip(row["student_answer"])
        if re.match(r"^5\s{2,}", ans):           # stray leading "5   " in three rows of the old file
            ans = re.sub(r"^5\s+", "", ans)
        cand = [c for c in pool[code[n]] if not c["used"] and c["text"] == norm(ans)]
        if not cand:                               # the one empty answer in the XML
            cand = [c for c in pool[code[n]] if not c["used"] and c["text"] == ""]
        if not cand:
            raise ValueError(f"row {i}: no match in the original release for question {code[n]}")
        c = cand[0]
        c["used"] = True
        rows.append({
            "question_id": f"{n:02d}", "response_id": f"AR{i:05d}",
            "question": strip(row["question"]), "reference": strip(row["reference_answer"]),
            "answer": ans, "grade": c["avg"], "max_grade": row["max_grade"],
            "mark1": c["m1"], "mark2": c["m2"], "qtype": TYPES[qtype[n]], "group": TYPES[qtype[n]]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    xml_dir = glob.glob(os.path.join(a.raw, "**", "XML Version"), recursive=True)[0]
    out = {
        "ar_asag": ar_asag(os.path.join(a.raw, "Arabic_1.csv"), xml_dir),
        "arascore": simple(os.path.join(a.raw, "Arabic_2.csv"), "AS"),
        "asasg": simple(os.path.join(a.raw, "Arabic_3.csv"), "SG", rename={"N1N9": "N19"}),
        "dataset4": simple(os.path.join(a.raw, "Arabic_4.csv"), "D4"),
    }
    for name, df in out.items():
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False, encoding="utf-8-sig")
        print(f"{name}: {df.question_id.nunique()} questions, {len(df)} answers")


if __name__ == "__main__":
    main()
