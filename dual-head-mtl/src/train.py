"""Shared training loop for E0/E1/E1b/E2/E3/E4/E5.

Run from dual-head-mtl/:   python -m src.train --config configs/e2.yaml
"""

import argparse
import json
import math
import os

os.environ["HF_HUB_OFFLINE"] = "1"  # never touch the network; cached assets only

import torch
import yaml

ROOT0 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT0, '..', '.hf-cache'))

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

try:
    from .dataset import (DualHeadDataset, LABEL_NAMES, collate_dual_head,
                          load_jsonl)
    from .eval import accuracy, evaluate_decision, macro_f1, perplexity
    from .model import build_dual_head
    from .optim_mtl import METHODS
except ImportError:  # run as a flat script (tests/smoke_test.py path setup)
    from dataset import (DualHeadDataset, LABEL_NAMES, collate_dual_head,
                         load_jsonl)
    from eval import accuracy, evaluate_decision, macro_f1, perplexity
    from model import build_dual_head
    from optim_mtl import METHODS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.join(ROOT, "configs", "base.yaml")
    with open(base, encoding="utf-8") as f:
        merged = yaml.safe_load(f)
    merged.update(cfg)
    return merged


def label_token_ids(tokenizer, dataset_name):
    ids = []
    for name in LABEL_NAMES[dataset_name]:
        tok = tokenizer(name, add_special_tokens=False)["input_ids"]
        ids.append(tok[0])
    return ids


def make_loader(cfg, rows, tokenizer, dataset_name, shuffle, supervise,
                k_shot=0, shot_rows=None):
    ds = DualHeadDataset(
        rows, tokenizer, dataset_name,
        max_seq_len=cfg["max_seq_len"], max_expl_len=cfg["max_expl_len"],
        supervise=supervise, k_shot=k_shot, shot_rows=shot_rows,
    )
    return DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=shuffle,
        collate_fn=lambda b: collate_dual_head(b, tokenizer.pad_token_id),
        num_workers=cfg["num_workers"],  # Windows spawn: keep 0 initially
        drop_last=shuffle,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp = cfg["experiment"]
    dataset_name = cfg["dataset"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_classes = len(LABEL_NAMES[dataset_name])
    train_rows = load_jsonl(os.path.join(ROOT, cfg["data_dir"], cfg["train_file"]))
    val_rows = load_jsonl(os.path.join(ROOT, cfg["data_dir"], cfg["val_file"]))
    shot_rows = val_rows[: cfg.get("k_shot", 0)]

    model = build_dual_head(
        cfg["model_name"], n_classes,
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], dtype=cfg["dtype"],
    ).to(device)
    params = model.trainable_parameters()
    print(f"[{exp}] model={cfg['model_name']} device={device} "
          f"trainable_tensors={sum(1 for p in params)}")

    supervise = cfg.get("supervise", "explanation")
    train_loader = make_loader(cfg, train_rows, tokenizer, dataset_name,
                               shuffle=True, supervise=supervise,
                               shot_rows=shot_rows)
    val_loader = make_loader(cfg, val_rows, tokenizer, dataset_name,
                             shuffle=False, supervise=supervise,
                             k_shot=cfg.get("k_shot", 0), shot_rows=shot_rows)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    run_name = os.path.splitext(os.path.basename(args.config))[0]
    log_path = os.path.join(ROOT, "results", f"{run_name}.jsonl")
    log_file = open(log_path, "a", encoding="utf-8")

    run_meta = {"exp": exp, "run": run_name, "model": cfg["model_name"],
                "lambda_dec": cfg.get("lambda_dec"),
                "method": cfg.get("method")}

    def log(rec):
        rec = run_meta | {"step": rec.pop("step", None), **rec}
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    # ---------------- E0: eval only ----------------
    if not cfg.get("train", True):
        # E0 = UNTUNED zero-shot / k-shot. The MLP decision head is randomly
        # initialized, so E0 reads the decision off the FROZEN lm_head logits
        # at the prefix boundary over the label-word tokens instead.
        label_ids = label_token_ids(tokenizer, dataset_name)
        ys, ps = [], []
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                out = model(batch["input_ids"].to(device),
                            batch["attention_mask"].to(device),
                            batch["boundary_idx"].to(device))
                dec = model.decision_from_token_logits(
                    out["lm_logits"].float(),
                    batch["boundary_idx"].to(device), label_ids)
                ps.extend(dec.argmax(-1).cpu().tolist())
                ys.extend(batch["dec_label"].tolist())
        metrics = {"mode": "e0_eval", "k_shot": cfg.get("k_shot", 0),
                   "readout": "token_logits",
                   "accuracy": accuracy(ys, ps), "macro_f1": macro_f1(ys, ps),
                   "n": len(ys)}
        log(metrics)
        print(f"[{exp}] {metrics}")
        return

    optimizer = torch.optim.AdamW(params, lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    method = METHODS[cfg.get("method", "joint_sum")] if "method" in cfg else None
    w_dec = cfg.get("lambda_dec", 1.0)
    nash_rescale = cfg.get("nash_rescale", True)
    tasks = cfg.get("loss_tasks", ["decision", "explanation"])

    model.train()
    step = 0
    micro = 0
    running = {"dec": 0.0, "exp": 0.0}
    preclip_norm = None
    neg_window = []  # trailing window of conflict flags for pct_negative_steps

    while step < cfg["max_steps"]:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            b_idx = batch["boundary_idx"].to(device)
            lm_labels = batch["lm_labels"].to(device)
            dec_label = batch["dec_label"].to(device)

            out = model(input_ids, attn, b_idx, lm_labels=lm_labels)
            l_dec = (torch.nn.functional.cross_entropy(out["dec_logits"],
                                                       dec_label)
                     if "decision" in tasks or exp == "e1" else None)
            if exp == "e1":
                l_dec = torch.nn.functional.cross_entropy(out["dec_logits"],
                                                          dec_label)
            if exp == "e1b":
                l_dec, l_exp = None, out["lm_loss"]
            elif exp == "e1":
                l_dec, l_exp = l_dec, None
            elif exp == "e5":
                # E5: single-head token-logit CE at the boundary position
                logits = out["lm_logits"].float()
                rows = logits[torch.arange(logits.size(0), device=device), b_idx]
                cols = torch.as_tensor(
                    label_token_ids(tokenizer, dataset_name), device=device)
                l_dec = torch.nn.functional.cross_entropy(rows[:, cols],
                                                          dec_label)
                l_exp = None
            else:
                l_dec = torch.nn.functional.cross_entropy(out["dec_logits"],
                                                          dec_label)
                l_exp = out["lm_loss"]

            if l_exp is not None:
                running["exp"] += l_exp.item()
            if l_dec is not None:
                running["dec"] += l_dec.item()
            micro += 1

            if exp == "e2" and method is not None:
                metrics = method(l_dec, l_exp, params, w_dec=w_dec,
                                 accumulate=False)
            elif method is not None and exp == "e4":
                metrics = method(l_dec, l_exp, params, rescale=nash_rescale,
                                 accumulate=False)
            elif method is not None:
                metrics = method(l_dec, l_exp, params, accumulate=False)
            elif exp == "e1":
                (l_dec / cfg["grad_accum"]).backward()
                metrics = {}
            elif exp == "e1b":
                (l_exp / cfg["grad_accum"]).backward()
                metrics = {}
            elif exp == "e5":
                (l_dec / cfg["grad_accum"]).backward()
                metrics = {}
            else:  # e2 without explicit method
                metrics = {}

            if (micro % cfg["grad_accum"] == 0) and (
                    method is not None or exp in ("e1", "e1b", "e5")):
                preclip_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                # per-step conflict telemetry (the E2/E3/E4 diagnostic series)
                if metrics:
                    conflict = metrics.get("grad_cosine", 1.0) < 0
                    neg_window.append(conflict)
                    if len(neg_window) > 100:
                        neg_window.pop(0)
                    log({"mode": "train_step", "step": step,
                         "grad_cosine": metrics.get("grad_cosine"),
                         "grad_norm_dec": metrics.get("grad_norm_dec"),
                         "grad_norm_exp": metrics.get("grad_norm_exp"),
                         "grad_norm_ratio": metrics.get("grad_norm_ratio"),
                         "conflict": conflict,
                         "pct_neg_100": (sum(neg_window) / len(neg_window))
                         if neg_window else None})

                if step % 20 == 0:
                    vram = torch.cuda.max_memory_allocated() / 2**20
                    rec = {"mode": "train", "step": step,
                           "dec_loss": running["dec"] / (20 * cfg["grad_accum"]),
                           "exp_loss": running["exp"] / (20 * cfg["grad_accum"]),
                           "peak_mib": round(vram, 1),
                           "preclip_norm": preclip_norm,
                           "pct_neg_100": (sum(neg_window) / len(neg_window))
                           if neg_window else None, **metrics}
                    log(rec)
                    print(f"[{exp}] step {step}: {rec}", flush=True)
                    running = {"dec": 0.0, "exp": 0.0}

                if step % cfg["eval_steps"] == 0:
                    m, _, _, _ = evaluate_decision(model, val_loader, device,
                                                   n_classes)
                    log({"mode": "eval", "step": step, **m})
                    print(f"[{exp}] eval step {step}: {m}", flush=True)
                    model.train()

                if step >= cfg["max_steps"]:
                    break

    m, _, _, _ = evaluate_decision(model, val_loader, device, n_classes)
    log({"mode": "final_eval", "step": step, "ppl": perplexity(
        running["exp"] / max(1, micro)) if running["exp"] else None, **m})
    print(f"[{exp}] final: {m}")


if __name__ == "__main__":
    main()
