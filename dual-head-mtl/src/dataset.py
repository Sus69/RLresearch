"""Unified dataset schema, prompt formatting, and prefix-boundary index calculation.

Unified row schema in data/processed/*.jsonl:
  esnli:  {"id", "premise", "hypothesis", "label" (0/1/2), "explanation"}
  comve:  {"id", "sent0", "sent1", "label" (0/1), "explanation", "explanations": [3 refs]}

Every batch exposes:
  input_ids     prefix tokens + explanation tokens (+ eos), right-padded
  boundary_idx  index of the LAST prefix token per sample (decision pooling site)
  lm_labels     -100 on the prefix, explanation ids elsewhere
  dec_label     ground-truth class for the decision head
"""

import json

import torch
from torch.utils.data import Dataset

ESNLI_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
ESNLI_LABEL_NAMES = ["entailment", "neutral", "contradiction"]
COMVE_LABEL_NAMES = ["sent0", "sent1"]  # label 0: sent0 violates common sense


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def esnli_prefix(row):
    return (
        f"Premise: {row['premise']} Hypothesis: {row['hypothesis']} "
        "The relation is"
    )


def comve_prefix(row):
    return (
        f"Which statement violates common sense? "
        f"Statement 1: {row['sent0']} Statement 2: {row['sent1']} "
        "The statement that violates common sense is"
    )


PREFIX_FNS = {"esnli": esnli_prefix, "comve": comve_prefix}
LABEL_NAMES = {"esnli": ESNLI_LABEL_NAMES, "comve": COMVE_LABEL_NAMES}


class DualHeadDataset(Dataset):
    """prefix + explanation tokens + prefix-boundary index.

    supervise="explanation": LM loss on explanation tokens (E1b/E2/E3/E4).
    supervise="label_token": LM loss on the label word right after the prefix,
        used by the E5 single-head token-logit baseline.
    """

    def __init__(self, rows, tokenizer, dataset_name, max_seq_len=128,
                 max_expl_len=64, supervise="explanation", k_shot=0,
                 shot_rows=None):
        self.rows = rows
        self.tok = tokenizer
        self.dataset_name = dataset_name
        self.prefix_fn = PREFIX_FNS[dataset_name]
        self.max_seq_len = max_seq_len
        self.max_expl_len = max_expl_len
        self.supervise = supervise
        self.k_shot = k_shot
        self.shot_rows = shot_rows or []
        self.eos_id = tokenizer.eos_token_id
        assert tokenizer.pad_token_id is not None, "tokenizer needs a pad token"

    def __len__(self):
        return len(self.rows)

    def _few_shot_context(self):
        if not self.k_shot:
            return ""
        names = LABEL_NAMES[self.dataset_name]
        parts = [
            self.prefix_fn(r) + " " + names[r["label"]] + "."
            for r in self.shot_rows[: self.k_shot]
        ]
        return " ".join(parts) + " "

    def __getitem__(self, i):
        row = self.rows[i]
        prefix = self._few_shot_context() + self.prefix_fn(row)
        prefix_ids = self.tok(prefix, add_special_tokens=True)["input_ids"]

        if self.supervise == "label_token":
            label_word = LABEL_NAMES[self.dataset_name][row["label"]]
            sup_ids = self.tok(" " + label_word,
                               add_special_tokens=False)["input_ids"]
            sup_ids = sup_ids + [self.eos_id]
        else:
            sup_ids = self.tok(" " + row.get("explanation", ""),
                               add_special_tokens=False)["input_ids"]
            sup_ids = sup_ids[: self.max_expl_len]
            if sup_ids:
                sup_ids = sup_ids + [self.eos_id]

        input_ids = (prefix_ids + sup_ids)[: self.max_seq_len]
        boundary_idx = min(len(prefix_ids) - 1, len(input_ids) - 1)
        lm_labels = ([-100] * len(prefix_ids) + sup_ids)[: len(input_ids)]

        return {
            "input_ids": input_ids,
            "boundary_idx": boundary_idx,
            "lm_labels": lm_labels,
            "dec_label": row["label"],
        }


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def collate_dual_head(batch, pad_id):
    """Right-padded collate. Use num_workers=0 on Windows initially (spawn)."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn, labels, boundary, dec = [], [], [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        attn.append([1] * n + [0] * pad)
        labels.append(b["lm_labels"] + [-100] * pad)
        boundary.append(b["boundary_idx"])
        dec.append(b["dec_label"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "lm_labels": torch.tensor(labels, dtype=torch.long),
        "boundary_idx": torch.tensor(boundary, dtype=torch.long),
        "dec_label": torch.tensor(dec, dtype=torch.long),
    }
