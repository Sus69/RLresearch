"""Metrics: Accuracy, Macro-F1, ECE, Brier, PPL, BERTScore, Consistency."""

import numpy as np
import torch


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro"))


def expected_calibration_error(y_true, probs, n_bins=15):
    """Multiclass ECE with equal-width bins over max-prob confidence."""
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    y_true = np.asarray(y_true)
    correct = (pred == y_true).astype(float)
    ece, n = 0.0, len(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_score(y_true, probs):
    """Multiclass Brier: mean over samples of sum_k (p_k - onehot_k)^2."""
    probs = np.asarray(probs)
    n_classes = probs.shape[1]
    onehot = np.eye(n_classes)[np.asarray(y_true)]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def perplexity(mean_lm_loss):
    """From the mean token-level CE (natural log) of the explanation head."""
    return float(np.exp(mean_lm_loss))


def consistency(preds_a, preds_b):
    """Self-consistency: agreement rate between two prediction runs of the
    same model (e.g., sampled twice, or before/after a perturbation)."""
    a, b = np.asarray(preds_a), np.asarray(preds_b)
    return float((a == b).mean())


def bert_score(references, candidates):
    """BERTScore wrapper; requires the optional `bert-score` package."""
    try:
        from bert_score import score as bscore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "bert-score is not installed. `pip install bert-score` when "
            "explanation-quality evaluation is needed (not required for "
            "steps 1-4)."
        ) from exc
    P, R, F1 = bscore(candidates, references, lang="en", verbose=False)
    return {"P": P.mean().item(), "R": R.mean().item(), "F1": F1.mean().item()}


@torch.no_grad()
def evaluate_decision(model, loader, device, n_classes):
    """Runs the decision head over a DataLoader; returns metrics + probs."""
    model.eval()
    ys, ps, all_probs = [], [], []
    for batch in loader:
        out = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["boundary_idx"].to(device),
        )
        probs = torch.softmax(out["dec_logits"], dim=-1)
        all_probs.append(probs.cpu())
        ps.extend(probs.argmax(-1).cpu().tolist())
        ys.extend(batch["dec_label"].tolist())
    probs = torch.cat(all_probs).numpy()
    return {
        "accuracy": accuracy(ys, ps),
        "macro_f1": macro_f1(ys, ps),
        "ece": expected_calibration_error(ys, probs),
        "brier": brier_score(ys, probs),
        "n": len(ys),
    }, ys, ps, probs
