"""Dual-head wrapper: LoRA backbone + FP32 MLP decision head + (sliced) LM head.

Design constraints honored here:
  * base model + tied embeddings frozen, loaded in bfloat16
  * FP32 LoRA (r=16, alpha=32) on all attention and MLP linear projections
  * gradient checkpointing enabled
  * decision head pools ONLY the hidden state at the last prefix token (h_n)
  * Transformers 5.2x cache API: pass `cache=`, never both `past_key_values`
    and `cache` (that combination raises ValueError)
"""

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}

# attention + MLP linear projections for LLaMA-style archs (SmolLM2, Qwen3)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def build_dual_head(model_name, n_classes, lora_r=16, lora_alpha=32,
                    lora_dropout=0.05, dtype="bfloat16", gradient_checkpointing=True):
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=DTYPE_MAP[dtype],
        attn_implementation="sdpa",
    )

    # Freeze base weights including tied embeddings / lm_head.
    base.get_input_embeddings().weight.requires_grad_(False)
    out_emb = base.get_output_embeddings()
    if out_emb is not None and out_emb.weight is not base.get_input_embeddings().weight:
        out_emb.weight.requires_grad_(False)

    if gradient_checkpointing:
        # non-reentrant variant works with PEFT on frozen inputs
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.enable_input_require_grads()

    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=TARGET_MODULES,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    backbone = get_peft_model(base, cfg)

    # Force LoRA adapters to FP32 (they would otherwise inherit bf16).
    for name, p in backbone.named_parameters():
        if "lora_" in name:
            p.data = p.data.to(torch.float32)

    hidden = base.config.hidden_size
    dec_head = nn.Sequential(
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, n_classes),
    ).to(torch.float32)

    return DualHeadMTL(backbone, dec_head)


class DualHeadMTL(nn.Module):
    """Wraps the PEFT backbone and the decision head.

    forward() returns:
      lm_logits   (B, T, V)  bf16 (frozen lm_head; used by E5 slice)
      lm_loss     scalar CE over explanation tokens (None if no labels)
      dec_logits  (B, n_classes) fp32
      h_n         (B, H) hidden state at the last prefix token
    """

    def __init__(self, backbone, dec_head):
        super().__init__()
        self.backbone = backbone
        self.dec_head = dec_head

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, input_ids, attention_mask, boundary_idx, lm_labels=None):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=lm_labels,
            use_cache=False,  # required together with gradient checkpointing
            output_hidden_states=True,
        )
        hs = out.hidden_states[-1]  # (B, T, H), bf16
        b_idx = torch.arange(hs.size(0), device=hs.device)
        h_n = hs[b_idx, boundary_idx]  # strictly the last PREFIX token
        dec_logits = self.dec_head(h_n.to(torch.float32))
        return {
            "lm_logits": out.logits,
            "lm_loss": out.loss,
            "dec_logits": dec_logits,
            "h_n": h_n,
        }

    def decision_from_token_logits(self, lm_logits, boundary_idx, label_token_ids):
        """E5 baseline: class scores read off the frozen lm_head at h_n.

        label_token_ids: list of first-token ids, one per class name.
        """
        rows = lm_logits[torch.arange(lm_logits.size(0), device=lm_logits.device),
                         boundary_idx]  # (B, V)
        cols = torch.as_tensor(label_token_ids, device=lm_logits.device)
        return rows[:, cols].to(torch.float32)

    @torch.no_grad()
    def cache_safe_decode(self, input_ids, attention_mask, max_new_tokens=32):
        """Decode through the 5.2x cache API (`cache=`, not past_key_values)."""
        model = self.backbone.get_base_model() if hasattr(self.backbone, "get_base_model") else self.backbone
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.backbone.config.pad_token_id
            or self.backbone.config.eos_token_id,
        )
        return out
