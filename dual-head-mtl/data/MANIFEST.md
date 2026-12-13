# Data Manifest

All row counts verified from the raw files at build time. Regenerate only with
`python src/build_datasets.py` (seed 42 is embedded in the script and the
manifest of the locked subset).

## e-SNLI (primary; github.com/OanaMariaCamburu/e-SNLI, `dataset/esnli_*.csv`)

| Split | Rows | Note |
|---|---|---|
| train (merged `esnli_train_1.csv` + `esnli_train_2.csv`) | 549,367 | |
| validation (`esnli_dev.csv`) | 9,842 | official size, verified |
| test (`esnli_test.csv`) | 9,824 | official size, verified; FROZEN until Week 6 |
| **locked 25k subset** (`esnli_25k.jsonl` + `data/esnli_25k_idx.json`) | 25,000 | stratified by label, seed 42: entailment 8,347 / neutral 8,317 / contradiction 8,336 |

Explanations: 549,342 / 549,367 train rows carry a non-empty `Explanation_1`;
the remaining **25 rows are blank in the upstream release** (annotator dropouts
in the source CSV, not a processing artifact — count was taken directly from the
raw files). The explanation loss simply skips blank rows via `-100` masking, so
they still contribute to the decision head.

The 25k subset was drawn from the full 549,367-row train split (explanations
present in ~99.995% of rows, so stratification by label is unaffected).

## ComVE (secondary; github.com/wangcunxiang/SemEval2020-Task4..., CC BY-SA 4.0)

| Split | Raw data rows | Usable (with gold label) | Discrepancy |
|---|---|---|---|
| train | 10,000 (`subtaskA_data_all.csv`) | 9,999 | 1 item has no released gold label; `subtaskA_answers_all.csv` ships 9,999 rows |
| dev | 997 (`subtaskA_dev_data.csv`) | 996 | 1 item without gold label (`subtaskA_gold_answers_dev.csv` has 996 rows) |
| test | 1,000 (`subtaskA_test_data.csv`) | 999 | 1 item without gold label (`subtaskA_gold_answers_test.csv` has 999 rows); FROZEN until Week 6 |

The "missing" rows vs. the paper's 10,000 / 997 / 1,000 are items whose gold
labels were not released in the official answer files, not dropped duplicates
(train ids: 10,000 unique, 0 missing from the answers set). Build pairs rows by
position and drops the unpaired remainder, hence the usable counts above.

Subtask C references: `subtaskC_answers_all.csv` (train, 9,999) and
`subtaskC_gold_answers{,_dev}.csv` (test 999 / dev 996) each carry 3 human
reference explanations per item; the first reference is stored as `explanation`,
all three as `explanations`.

## Files

- `raw/esnli/` — upstream CSVs (gitignored; re-downloadable)
- `raw/comve/` — upstream CSVs (gitignored); dev/test gold files carry
  `_dev`/`_test` suffixes because the upstream paths collide on one filename
- `processed/*.jsonl` — unified schema (gitignored)
- `esnli_25k_idx.json` — **the locked subset index (committed; never regenerate
  with a different seed or method)**
