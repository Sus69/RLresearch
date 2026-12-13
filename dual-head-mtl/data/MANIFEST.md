# Data Manifest

All row counts verified directly against the raw files at build time.
Regenerate only with `python src/build_datasets.py` (seed 42 is embedded in
the script and in the locked-subset index).

## e-SNLI (primary; github.com/OanaMariaCamburu/e-SNLI, `dataset/esnli_*.csv`)

| Split | Rows | Note |
|---|---|---|
| train (merged `esnli_train_1.csv` + `esnli_train_2.csv`) | 549,367 | |
| validation (`esnli_dev.csv`) | 9,842 | official size, verified |
| test (`esnli_test.csv`) | 9,824 | official size, verified; FROZEN until Week 6 |
| **locked 25k subset** (`esnli_25k.jsonl` + `esnli_25k_idx.json`) | 25,000 | stratified by label, seed 42: entailment 8,347 / neutral 8,317 / contradiction 8,336 |

Explanations: 549,342 / 549,367 train rows carry a non-empty `Explanation_1`;
the remaining 25 rows are blank in the upstream release (annotator dropouts,
not a processing artifact). The explanation loss skips blank rows via `-100`
masking; they still contribute to the decision head.

## ComVE (secondary; github.com/wangcunxiang/SemEval2020-Task4..., CC BY-SA 4.0)

| Split | Rows (verified) | Sources |
|---|---|---|
| train | 10,000 | `subtaskA_data_all.csv` (10,001 lines incl. header) + `subtaskA_answers_all.csv` + `subtaskC_answers_all.csv` |
| dev | 997 | `subtaskA_dev_data.csv` (998) + `subtaskA_gold_answers_dev.csv` + `subtaskC_gold_answers_dev.csv` |
| test | 1,000 | `subtaskA_test_data.csv` (1,001) + `subtaskA_gold_answers_test.csv` + `subtaskC_gold_answers.csv` |

Full counts match the paper (10,000 / 997 / 1,000). No rows are dropped.

### Data-format landmine (documented 2026-07, bug found and fixed)

The ComVE **data** CSVs have a header line (`id,sent0,sent1`); the
**answers and explanation CSVs are headerless** (first line is `0,0`).
Reading the headerless files with a header assumption eats row 0 and shifts
every label/explanation by one position when pairing by row order. The first
build hit exactly this: its labels disagreed with the corrected join on
**49.9% of rows** (and 9,998/9,999 explanations) — i.e. the shifted dataset
was ~50% label noise. The fix joins strictly on `id` (never position) and
asserts `len(joined) == len(data) == len(answers)`. Verification after the
fix (train ids 0/1/2/5/9, checked by eye): `label` selects the nonsensical
sentence and the paired explanation describes that sentence in all cases.

### Dev/test gold filename note

Upstream paths `Dev Data/subtaskA_gold_answers.csv` and
`Test Data/subtaskA_gold_answers.csv` collide on one filename; the local raw
copies carry `_dev` / `_test` suffixes (`subtaskA_gold_answers_dev.csv`,
`subtaskA_gold_answers_test.csv`, `subtaskC_gold_answers_dev.csv`). The
unsuffixed `subtaskC_gold_answers.csv` is the TEST explanations.

## Files

- `raw/esnli/`, `raw/comve/` — upstream CSVs (gitignored; re-downloadable)
- `processed/*.jsonl` — unified schema (gitignored)
- `esnli_25k_idx.json` — **the locked subset index (committed; never
  regenerate with a different seed or method)**
