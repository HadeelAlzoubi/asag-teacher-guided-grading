# Datasets

The datasets are not redistributed in this repository. Obtain them from their original sources
and build the prepared files with `scripts/prepare_data.py`.

| File | Source | Questions | Answers | Scale |
|---|---|---|---|---|
| `ar_asag.csv` | AR-ASAG (Ouahrani and Bennouar, 2020), Mendeley Data v1, plus the CSV version used in the original submission (`Arabic_1.csv`) | 48 | 2,133 | 0-5, two raters |
| `arascore.csv` | AraScore (Elnaka et al., 2021), `Arabic_2.csv` | 5 | 2,486 | 0-3 |
| `asasg.csv` | ASASG (Lotfy et al., 2023), `Arabic_3.csv` | 22 | 6,597 | 0-5 |
| `dataset4.csv` | GLUPS-ASAG, Islamic education, 6th grade, Morocco (Soulimani et al., 2024; https://github.com/FSTT-LIST/GLUPS-ASAG-Dataset), `Arabic_4.csv` | 18 | 1,278 | 0-2 |

## Format

One CSV per dataset (UTF-8 with BOM) with the columns
`question_id, response_id, question, reference, answer, grade, max_grade`.
`ar_asag.csv` also has `mark1`, `mark2` (the two raters), `qtype` and `group` (question type).

## Changes made by `prepare_data.py`

Texts are only stripped of leading and trailing spaces. No other normalization is applied.

* **AR-ASAG** is matched, answer by answer, to the original XML release, so that every answer carries
  both raters' marks. `grade` is the original `Average_Mark` (mean of the two raters, steps of 1/8).
  The grades in the CSV of the original submission were rounded and are not used.
  Three answers started with a stray "5   ", which is removed. Question types
  (define, explain, consequences, justify, difference) come from the release and are used to
  stratify the cross-validation folds. The release has no exam identifiers.
* **ASASG**: question id `N1N9` is renamed to `N19` (the only missing number in N1-N22), and five
  empty unnamed columns are dropped.
* Response ids are assigned in file order: `AR`, `AS`, `SG` and `D4` followed by a 5-digit index.

## Checksums of the prepared files

```
0a1b63f0939136d94eecb7a48dba6b839b295de71c5c8efd292ba226dd881d99  ar_asag.csv
ed5a75f526c4fccf71294a1d9fa7dd04f3220641bbcfded3aa0c4c0acb921cb2  arascore.csv
d3eb112489186453b6d653cd88e9a73785e341749980965b481fc16659b2b0c3  asasg.csv
9bc0d935a2c89f0a2ca1c3b8ac7ffdde4be54bfe07f0cf8d02742f214b1802ae  dataset4.csv
```

The code also computes a content fingerprint (`data.fingerprint`) and stores it in every support
file: `bd9b34a5888ad9da` (AR-ASAG), `76afefb6ba0a520e` (AraScore), `44084f8ab4b48856` (ASASG),
`63670b0a75dc7093` (GLUPS-ASAG).

## Properties worth knowing

* Many answers are identical to an earlier answer to the same question: 54.0% in AraScore, 35.5% in
  ASASG, 32.3% in GLUPS-ASAG, but 0.2% in AR-ASAG. On AraScore question `score1`, 97% of the answers share their text with at
  least one other answer (548 answers, 112 distinct texts).
* Some identical answers received different grades (1 group in AR-ASAG, 4 in AraScore, 25 in ASASG,
  6 in GLUPS-ASAG), which caps the agreement any grader can reach.
* The two AR-ASAG raters agree with QWK 0.837 on all 2,133 answers (41-level grid) and agree exactly on
  34.8% of the answers.

The public GLUPS-ASAG release has 1,278 answers; its paper reports 1,276.
