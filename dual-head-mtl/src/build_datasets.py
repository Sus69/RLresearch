"""Build processed datasets in the unified schema + lock the 25k e-SNLI subset.

Outputs (data/processed/):
  esnli_train_full.jsonl   merged train_1 + train_2 (549,367 rows)
  esnli_dev.jsonl          official validation (9,842)
  esnli_test.jsonl         official test (9,824) — FROZEN until Week 6
  esnli_25k.jsonl          stratified 25k training subset (seed=42)
  esnli_25k_idx.json       locked row indices (never regenerate with another seed)
  comve_train.jsonl        subtask A pairs + subtask C references
  comve_dev.jsonl / comve_test.jsonl

Run:  python -m src.build_datasets   (from dual-head-mtl/)
"""

import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEED = 42
N_SUBSET = 25000

ESNLI_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}


def build_esnli():
    train = []
    for part in ("esnli_train_1.csv", "esnli_train_2.csv"):
        with open(os.path.join(RAW, "esnli", part), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                train.append({
                    "id": row["pairID"],
                    "premise": row["Sentence1"],
                    "hypothesis": row["Sentence2"],
                    "label": ESNLI_LABELS[row["gold_label"]],
                    "explanation": row["Explanation_1"].strip(),
                })
    with open(os.path.join(RAW, "esnli", "esnli_dev.csv"), encoding="utf-8") as f:
        dev = [{
            "id": r["pairID"], "premise": r["Sentence1"], "hypothesis": r["Sentence2"],
            "label": ESNLI_LABELS[r["gold_label"]],
            "explanation": r.get("Explanation_1", "").strip(),
        } for r in csv.DictReader(f)]
    with open(os.path.join(RAW, "esnli", "esnli_test.csv"), encoding="utf-8") as f:
        test = [{
            "id": r["pairID"], "premise": r["Sentence1"], "hypothesis": r["Sentence2"],
            "label": ESNLI_LABELS[r["gold_label"]],
            "explanation": r.get("Explanation_1", "").strip(),
        } for r in csv.DictReader(f)]
    return train, dev, test


def stratified_subset(rows, n, seed):
    """Stratify by label; proportions follow the full train distribution."""
    rng = random.Random(seed)
    by_label = {}
    for i, row in enumerate(rows):
        by_label.setdefault(row["label"], []).append(i)
    total = len(rows)
    counts = {lab: round(n * len(ix) / total) for lab, ix in by_label.items()}
    # fix rounding drift so the total is exactly n
    drift = n - sum(counts.values())
    if drift:
        lab = max(by_label, key=lambda l: len(by_label[l]))
        counts[lab] += drift
    idx = []
    for lab, ix in sorted(by_label.items()):
        rng.shuffle(ix)
        idx.extend(ix[: counts[lab]])
    rng.shuffle(idx)  # final training-order shuffle
    return idx, counts


def build_comve():
    def read_csv(path):
        with open(path, encoding="utf-8") as f:
            return list(csv.reader(f))

    def parse_split(data_csv, answers_csv, refs_csv=None):
        """Joins on ID, never by row position.

        File formats (verified against the raw files):
          * data CSVs HAVE a header line (id,sent0,sent1) -> skip it
          * answers/reference CSVs are HEADERLESS (first line is 'id,...',
            e.g. '0,0') -> do NOT skip; treating them as headered eats row 0
            and shifts every label by one position (the classic bug).
        """
        data = read_csv(data_csv)[1:]
        answers = read_csv(answers_csv)
        refs = read_csv(refs_csv) if refs_csv else None
        ans_by_id = {row[0]: row for row in answers}
        refs_by_id = ({row[0]: row for row in refs} if refs else {})
        rows = []
        for d in data:
            key = d[0]
            a = ans_by_id.get(key)
            if a is None:
                raise ValueError(f"no gold label for data id {key}")
            refs_row = refs_by_id.get(key)
            refs_i = [c.strip() for c in refs_row[1:] if c.strip()] if refs_row else []
            rows.append({
                "id": key, "sent0": d[1], "sent1": d[2],
                "label": int(a[1]),
                "explanation": refs_i[0] if refs_i else "",
                "explanations": refs_i,
            })
        # strict-id join leaves nothing behind
        assert len(rows) == len(data) == len(answers), \
            (len(rows), len(data), len(answers))
        return rows

    train = parse_split(
        os.path.join(RAW, "comve", "subtaskA_data_all.csv"),
        os.path.join(RAW, "comve", "subtaskA_answers_all.csv"),
        os.path.join(RAW, "comve", "subtaskC_answers_all.csv"),
    )
    dev = parse_split(
        os.path.join(RAW, "comve", "subtaskA_dev_data.csv"),
        os.path.join(RAW, "comve", "subtaskA_gold_answers_dev.csv"),
        os.path.join(RAW, "comve", "subtaskC_gold_answers_dev.csv"),
    )
    test = parse_split(
        os.path.join(RAW, "comve", "subtaskA_test_data.csv"),
        os.path.join(RAW, "comve", "subtaskA_gold_answers_test.csv"),
        os.path.join(RAW, "comve", "subtaskC_gold_answers.csv"),
    )
    return train, dev, test


def main():
    os.makedirs(OUT, exist_ok=True)

    def dump(rows, name):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {name}: {len(rows)} rows")

    print("e-SNLI:")
    train, dev, test = build_esnli()
    with_expl = sum(1 for r in train if r["explanation"])
    print(f"  train rows with explanations: {with_expl}/{len(train)}")
    dump(train, "esnli_train_full.jsonl")
    dump(dev, "esnli_dev.jsonl")
    dump(test, "esnli_test.jsonl")  # frozen until Week 6

    idx, counts = stratified_subset(train, N_SUBSET, SEED)
    subset = [train[i] for i in idx]
    dump(subset, "esnli_25k.jsonl")
    lock = {
        "seed": SEED,
        "n": N_SUBSET,
        "source_files": ["esnli_train_1.csv", "esnli_train_2.csv"],
        "global_row_indices": idx,
        "label_counts": {str(k): v for k, v in sorted(counts.items())},
        "note": "LOCKED. Do not regenerate with a different seed or method. "
                "Row indices refer to the merged esnli_train_full.jsonl order.",
    }
    with open(os.path.join(ROOT, "data", "esnli_25k_idx.json"), "w") as f:
        json.dump(lock, f, indent=1)
    print(f"  locked 25k subset: {counts}")

    print("ComVE:")
    ctrain, cdev, ctest = build_comve()
    dump(ctrain, "comve_train.jsonl")
    dump(cdev, "comve_dev.jsonl")
    dump(ctest, "comve_test.jsonl")


if __name__ == "__main__":
    main()
