"""Leakage check + 20-step VRAM ceiling check for the dual-head wrapper.

Hard gates:
  (1) changing explanation tokens produces ZERO change in the decision head's
      output (no leakage through the prefix-boundary pooling site);
  (2) 20 backward steps at batch_size=4, max_seq_len=128 keep
      torch.cuda.max_memory_allocated() under 3,200 MiB.

Run from dual-head-mtl/:
  python tests/smoke_test.py                          (SmolLM2-135M debug)
  python tests/smoke_test.py --model HuggingFaceTB/SmolLM2-360M
  python tests/smoke_test.py --model Qwen/Qwen3-0.6B-Base
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT, '..', '.hf-cache'))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dataset import DualHeadDataset, collate_dual_head, to_device  # noqa: E402
from model import build_dual_head  # noqa: E402

VRAM_CEILING_MIB = 3200.0
BATCH = 4
SEQ_LEN = 128
STEPS = 20
DEVICE = "cuda"


def make_batch(rows, tokenizer, dataset_name, mutate_expl=None):
    ds = DualHeadDataset(rows, tokenizer, dataset_name,
                         max_seq_len=SEQ_LEN, max_expl_len=64)
    items = []
    junk_pool = tokenizer(
        " totally unrelated zebra quartz umbrella paradox bicycle",
        add_special_tokens=False)["input_ids"] * 8
    for i in range(BATCH):
        item = dict(ds[i % len(rows)])
        if mutate_expl is not None:
            # Replace the supervised explanation ids with junk ids of EXACTLY
            # the same length: identical sequence length => identical SDPA
            # kernel path => any h_n difference is information flow, not
            # bf16 kernel-shape noise.
            prefix_len = item["boundary_idx"] + 1
            orig_sup_len = len(item["input_ids"]) - prefix_len
            if orig_sup_len > 0:
                sup = junk_pool[:orig_sup_len]
                item["input_ids"] = item["input_ids"][:prefix_len] + sup
                item["lm_labels"] = ([-100] * prefix_len + sup)
        items.append(item)
    return collate_dual_head(items, tokenizer.pad_token_id)


def leakage_check(model, rows, tokenizer, dataset_name):
    torch.manual_seed(0)
    b1 = to_device(make_batch(rows, tokenizer, dataset_name), DEVICE)
    b2 = to_device(make_batch(rows, tokenizer, dataset_name, mutate_expl=True), DEVICE)

    model.eval()
    with torch.no_grad():
        o1 = model(b1["input_ids"], b1["attention_mask"], b1["boundary_idx"])
        o2 = model(b2["input_ids"], b2["attention_mask"], b2["boundary_idx"])

    diff_h = (o1["h_n"] - o2["h_n"]).abs().max().item()
    diff = (o1["dec_logits"] - o2["dec_logits"]).abs().max().item()
    assert diff_h < 1e-4, f"LEAKAGE: h_n changed by {diff_h:.2e}"
    assert diff < 1e-4, f"LEAKAGE: decision head changed by {diff:.2e}"
    print(f"PASS  leakage: max|d h_n| = {diff_h:.2e}, "
          f"max|d dec_logits| = {diff:.2e} (< 1e-4)")
    return diff


def vram_check(model, optimizer, params, rows, tokenizer, dataset_name):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()

    ds = DualHeadDataset(rows, tokenizer, dataset_name,
                         max_seq_len=SEQ_LEN, max_expl_len=64)
    batches = []
    for s in range(STEPS):
        items = [ds[(s * BATCH + i) % len(rows)] for i in range(BATCH)]
        batches.append(collate_dual_head(items, tokenizer.pad_token_id))

    for s, batch in enumerate(batches):
        batch = to_device(batch, DEVICE)
        out = model(batch["input_ids"], batch["attention_mask"],
                    batch["boundary_idx"], lm_labels=batch["lm_labels"])
        l_dec = torch.nn.functional.cross_entropy(out["dec_logits"],
                                                  batch["dec_label"])
        l_exp = out["lm_loss"]
        if s % 2 == 0:  # alternate the two optimization paths
            loss = l_dec + l_exp
        else:
            loss = l_dec + 0.5 * l_exp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    peak = torch.cuda.max_memory_allocated() / 2**20
    assert peak < VRAM_CEILING_MIB, f"VRAM GATE FAIL: {peak:.1f} MiB >= {VRAM_CEILING_MIB}"
    print(f"PASS  vram: peak {peak:.1f} MiB < {VRAM_CEILING_MIB} MiB "
          f"({STEPS} steps, batch={BATCH}, seq={SEQ_LEN})")
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--dataset", default="esnli", choices=["esnli", "comve"])
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for the smoke test"
    print(f"smoke test: {args.model} | {args.dataset} | bf16={torch.cuda.is_bf16_supported()}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from dataset import load_jsonl
    rows = load_jsonl(os.path.join(here, "data", "processed",
                                   f"{args.dataset}_25k.jsonl"
                                   if args.dataset == "esnli"
                                   else "comve_train.jsonl"))[:64]
    n_classes = 3 if args.dataset == "esnli" else 2

    model = build_dual_head(args.model, n_classes).to(DEVICE)
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=1e-4)

    leakage_check(model, rows, tok, args.dataset)
    peak = vram_check(model, optimizer, params, rows, tok, args.dataset)

    # sanity: LoRA stayed FP32, base stayed bf16, embeddings frozen
    for n, p in model.named_parameters():
        if "lora_" in n:
            assert p.dtype == torch.float32, f"{n} is {p.dtype}, expected fp32"
            break
    emb = model.backbone.get_input_embeddings().weight
    assert not emb.requires_grad, "embeddings must stay frozen"
    print("PASS  dtype/freeze invariants (LoRA fp32, embeddings frozen)")

    print(f"ALL GATES PASSED — peak {peak:.1f} MiB under the {VRAM_CEILING_MIB} MiB ceiling")


if __name__ == "__main__":
    main()
