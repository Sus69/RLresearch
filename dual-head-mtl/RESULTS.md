# Step 5 Results — E0–E2 on locked 25k e-SNLI (dev, n=9,842)

Backbone: SmolLM2-360M (LoRA r=16/α=32, FP32 adapters, bf16 base, frozen embeddings).
1,000 optimizer steps each, B_eff=32 (batch 4 × grad-accum 4) ≈ 1.28 epochs.
All runs exit 0. Peak VRAM 1,278 MiB of the 3,200 MiB gate.

## (1) E0 — untuned

| Readout | Accuracy | Macro-F1 |
|---|---|---|
| zero-shot (token-logit @ h_n) | 34.34% | 0.2792 |
| 3-shot | 34.85% | 0.2857 |

Chance-level, as expected for an untuned model — all learning below comes from training.

## (2) Final dev metrics

| Run | Accuracy | Macro-F1 | Peak VRAM |
|---|---|---|---|
| E1 decision-only | **87.98%** | 0.8806 | 1,227 MiB |
| E1b explanation-only | (decision head untrained: 30.8%) | — | 1,227 MiB |
| E2 λ=0.1 | 79.07% | 0.7903 | 1,278 MiB |
| E2 λ=0.3 | 83.58% | 0.8371 | 1,278 MiB |
| E2 λ=1.0 | 86.56% | 0.8656 | 1,278 MiB |
| E2 λ=3.0 | **86.92%** | 0.8684 | 1,278 MiB |
| E2 λ=10.0 | 86.44% | 0.8633 | 1,278 MiB |

Explanation-loss trajectory (train, late steps): E1b ≈ 1.44 (PPL ≈ 4.2),
E2 λ=0.1 ≈ 1.50, λ=1 ≈ 1.56, λ=3 ≈ 1.67, λ=10 ≈ 2.1+ (explanation quality
collapses at high λ).

## (3) Convergence check (steps 600–1,000)

- E1 dev accuracy: 86.81 → 85.88 (dip) → 87.98. Still +2.1% in the last 200
  steps → **under-trained at 1 epoch**. Multi-seed runs should use 2–3 epochs
  (~2,340–4,700 steps).
- E1b: decision accuracy flat at chance (30.8–33.6%) as designed; explanation
  loss still descending slowly at step 1,000.

## (4) Late-training conflict telemetry (steps 600–1,000)

| λ | mean cos(g_dec, g_exp) | mean norm ratio | % negative-cosine steps | mean pre-clip norm |
|---|---|---|---|---|
| 0.1 | +0.029 | 6.42 | 23.5% | 1.8 |
| 0.3 | +0.029 | 5.87 | 23.5% | 3.0 |
| 1.0 | +0.028 | 5.25 | 24.2% | 7.4 |
| 3.0 | +0.015 | 5.03 | 29.3% | 19.7 |
| 10.0 | +0.019 | 5.97 | 33.0% | 75.9 |

Clipping was active at every sampled point in every λ-run (pre-clip norm > 1
throughout), so E2-vs-E4 clip-rate comparisons must come from the per-step
records, not sampled means.

## (5) Regime classification

Borderline between "PCGrad mostly a no-op" and "classic PCGrad regime":
mean cosine stays slightly positive (~+0.02) but **23–33% of steps have
genuinely conflicting gradients** and the norm ratio holds at 5–6× through
late training (it does NOT collapse to 1 after MLP warmup). λ=3 and λ=10
raise the conflict rate (29–33%) — more decision pressure, more fighting.

## (6) Locked hyperparameters for E3/E4/E5 (multi-seed)

- λ* = 3.0 is the best E2 operating point (86.92%, only −1.06% vs E1, but note
  explanation degradation 1.44 → 1.67).
- E3 (PCGrad) and E4 (Nash-MTL, rescaled): unweighted losses (w_dec = 1),
  3 seeds × 2,340 steps (2 epochs), batch 4 × grad-accum 4, same LoRA config.
- E5 (token-logit single-head baseline): 2,340 steps to match.
- Compare at matched steps 2,340; report decision acc + macro-F1, explanation
  PPL, and the conflict telemetry series.
