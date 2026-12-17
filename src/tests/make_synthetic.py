"""Synthetic Arabic-like dataset for testing the pipeline only (NOT for results).
A response's grade grows with the number of reference key phrases it contains."""
import sys

import numpy as np
import pandas as pd

WORDS = "الخلية النواة الطاقة البروتين الغشاء الماء الضوء النبات الحمض الانزيم الدم القلب الرئة الجهاز العصب الخلايا".split()
FILL = "هو هي في من الى على ان كان هذا ذلك التي الذي عند بعد قبل ايضا".split()


def make(path, n_exams=3, q_per_exam=16, seed=0):
    rng = np.random.default_rng(seed)
    rows, rid = [], 0
    for e in range(n_exams):
        for qi in range(q_per_exam):
            qid = f"E{e}Q{qi}"
            G = int(rng.choice([2, 3, 5]))
            keys = list(rng.choice(WORDS, size=G, replace=False))
            ref = " ".join(keys)
            for _ in range(int(rng.integers(25, 50))):
                n_keys = int(rng.binomial(G, rng.beta(2, 1.5)))
                parts = list(rng.choice(keys, size=n_keys, replace=False)) + list(rng.choice(FILL, size=rng.integers(2, 6)))
                rng.shuffle(parts)
                grade = min(G, max(0, n_keys + rng.choice([-0.5, 0, 0, 0, 0.5])))
                rows.append(dict(question_id=qid, response_id=f"r{rid}", question=f"سؤال {qid}", reference=ref,
                                 answer=" ".join(parts), grade=grade, max_grade=G, group=f"exam{e}"))
                rid += 1
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    make(sys.argv[1])
