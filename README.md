# Teacher-Guided Few-Shot Arabic Short-Answer Grading on Unseen Questions

Code, splits, support sets and predictions for the paper
**"Teacher-Guided Few-Shot Adaptation for Arabic Short-Answer Grading on Unseen Questions"**
(H. M. Alzoubi, *IEEE Access*, under review).

A teacher grades seven answers to a new question, and the system grades the rest. The seven
answers are chosen **without any grade information**: the answers to the question are embedded,
clustered into seven groups, and the answer closest to each cluster centre is given to the teacher.
Every result is obtained on questions that the model never saw during training.

## Main results

QWK on unseen questions with seven label-free (diversity-selected) teacher-graded answers.
95% confidence intervals come from a bootstrap over test questions. For AR-ASAG, the trained model, kNN and the final system are the mean of three training seeds;
all other numbers use seed 0 (the LLM was run once, with greedy decoding).

| Dataset | Questions | Trained model | kNN | LLM few-shot (Qwen2.5-14B) | **Final system** |
|---|---|---|---|---|---|
| AR-ASAG | 48 | 0.718 | 0.624 | 0.691 | **0.714** |
| AraScore | 5 | 0.765 | 0.890 | 0.881 | **0.852** |
| ASASG | 22 | 0.926 | 0.905 | 0.913 | **0.941** |
| GLUPS-ASAG | 18 | 0.808 | 0.795 | 0.847 | **0.821** |

The final system is the unweighted mean of the trained grader, the kNN scorer and the
reference-similarity scorer; the averaging rule was fixed before the test folds were scored.
All tables of the paper can be regenerated from the files in `results/` (see below).

## Repository layout

```
src/                      model, training, baselines, support selection, splits, metrics
  model.py                support-conditioned grader (shared encoder, cross-attention, fusion)
  train_model.py          question-level cross-validation training and prediction
  run_experiments.py      support selection, splits and similarity baselines
  support_selection.py    diversity (k-means medoids), random, stratified (oracle only)
  splits.py               question k-fold, leave-one-question-out
  baselines.py            kNN and calibrated reference similarity
  llm_baseline.py         prompt and grade parsing for the LLM baselines
  llm_run.py              runs the LLM baselines against an OpenAI-compatible server (vLLM)
  metrics.py              QWK (41 levels and original scale), bootstrap, paired tests, rater agreement
  tests/                  unit tests (synthetic data)
scripts/
  prepare_data.py         builds the four prepared CSV files from the original releases
  reproduce.sh            every command used for the paper, in order
  make_tables.py          recomputes every table of the paper from results/predictions
data/README.md            where to get the datasets, and every change made to them
results/
  splits_supports/        question-level splits and the support sets used (response ids only)
  predictions/            predictions of every system on every test answer
  tables/                 the tables written by make_tables.py
```

## Setup

```bash
pip install -r requirements.txt
```

Training needs one GPU. On an NVIDIA A100, one fold takes 12 to 28 minutes. The LLM baselines
need a GPU with at least 24 GB for the 4-bit 14B model (we used an NVIDIA L4).

## Data

The datasets are not redistributed here. `data/README.md` lists their sources. Put the original
files in one folder and run:

```bash
python scripts/prepare_data.py --raw path/to/raw --out data/prepared
```

The script reproduces the prepared files used in the paper exactly; their SHA-256 checksums are
listed in `data/README.md`, and each support file records the fingerprint of the data it was
built from.

## Reproducing the experiments

`scripts/reproduce.sh` lists every command, in the order we ran them:

1. support selection, splits and similarity baselines (`run_experiments.py`);
2. the final model on all four datasets (`train_model.py`);
3. random supports, the query-only model (`K = 0`), the ablations, the `K` sensitivity
   analysis and leave-one-dataset-out transfer;
4. the LLM baselines (`llm_run.py` with a vLLM server).

Each fold writes its own prediction file, and a rerun skips finished folds.

## Regenerating the tables

```bash
python scripts/make_tables.py --data data/prepared --results results
```

This needs only the prepared data (for the two rater marks of AR-ASAG and the answer texts) and
the released predictions. It does not need a GPU.

## Tests

```bash
cd src && python -m pytest -q tests
```

## Citation

```bibtex
@article{alzoubi2027teacher,
  title   = {Teacher-Guided Few-Shot Adaptation for Arabic Short-Answer Grading on Unseen Questions},
  author  = {Alzoubi, Hadeel M.},
  journal = {IEEE Access},
  year    = {2027},
  note    = {Under review}
}
```

## Datasets

AR-ASAG (Ouahrani and Bennouar, 2020), AraScore (ElNaka et al., 2021), ASASG (Lotfy et al., 2023) and
GLUPS-ASAG (Soulimani et al., 2024). See `data/README.md`.

## Acknowledgment

This work was supported by the Deanship of Scientific Research, Vice Presidency for Graduate
Studies and Scientific Research, King Faisal University, Saudi Arabia [Grant No. KFU267276].

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep the licenses of
their original releases.
