"""Multi-task gradient methods for the two shared-task losses.

All methods take (loss_decision, loss_explanation, params) and write the joint
update into `p.grad` (pass 2 of the two-pass accumulated scheme), then return
diagnostics: gradient cosine similarity and norm ratio between the decision and
explanation gradients on the shared parameters (the E2/E3/E4 log quantities).

Nash-MTL two-task closed form (Multi-Task Learning as a Bargaining Game,
Navon et al., ICML 2022 — arXiv:2202.01017): "the optimal solution under
Nash-MTL for the two tasks case is equivalent to independently normalizing each
gradient and summing with equal weights."
"""

import torch

EPS = 1e-12


def _per_task_grads(l_dec, l_exp, params):
    """Pass 1: per-task gradients on the shared params (no side effects)."""
    g_dec = torch.autograd.grad(l_dec, params, retain_graph=True,
                                allow_unused=True)
    g_exp = torch.autograd.grad(l_exp, params, retain_graph=True,
                                allow_unused=True)
    g_dec = [torch.zeros_like(p) if g is None else g for g, p in zip(g_dec, params)]
    g_exp = [torch.zeros_like(p) if g is None else g for g, p in zip(g_exp, params)]
    return g_dec, g_exp


def _write_grads(params, lists_of_grads, accumulate=False):
    """Pass 2: accumulate projected per-task grads into p.grad."""
    for p, gs in zip(params, zip(*lists_of_grads)):
        joint = torch.stack(gs).sum(dim=0)
        if accumulate and p.grad is not None:
            p.grad = p.grad + joint
        else:
            p.grad = joint


def _cosine_and_ratio(g_dec, g_exp):
    dot = sum((a * b).sum() for a, b in zip(g_dec, g_exp))
    n_dec = torch.sqrt(sum((a * a).sum() for a in g_dec))
    n_exp = torch.sqrt(sum((a * a).sum() for a in g_exp))
    cos = (dot / (n_dec * n_exp + EPS)).item()
    ratio = (n_dec / (n_exp + EPS)).item()
    return {"grad_cosine": cos, "grad_norm_ratio": ratio,
            "grad_norm_dec": n_dec.item(), "grad_norm_exp": n_exp.item()}


def joint_sum_step(l_dec, l_exp, params, accumulate=False, w_dec=1.0):
    """E2: standard joint loss w_dec * l_dec + l_exp (lambda sweep over w_dec).

    Metrics are computed on the UNWEIGHTED per-task grads so the logged
    cosine/norm-ratio stays comparable across lambda values.
    """
    g_dec, g_exp = _per_task_grads(l_dec, l_exp, params)
    metrics = _cosine_and_ratio(g_dec, g_exp)
    g_dec_w = [w_dec * g for g in g_dec]
    _write_grads(params, [g_dec_w, g_exp], accumulate=accumulate)
    return {"joint_loss": (w_dec * l_dec + l_exp).item()} | metrics


def pcgrad_step(l_dec, l_exp, params, accumulate=False):
    """E3: two-pass accumulated PCGrad.

    Pass 1 collects per-task grads; projection removes the conflicting
    component; pass 2 writes the sum into p.grad.
    """
    g_dec, g_exp = _per_task_grads(l_dec, l_exp, params)
    metrics = _cosine_and_ratio(g_dec, g_exp)

    dot = sum((a * b).sum() for a, b in zip(g_dec, g_exp))
    if dot.item() < 0:  # conflict: project each onto the other's normal plane
        n_dec = torch.sqrt(sum((a * a).sum() for a in g_dec))
        n_exp = torch.sqrt(sum((a * a).sum() for a in g_exp))
        coef = (dot / (n_exp * n_exp + EPS)).item()
        g_dec = [a - coef * b for a, b in zip(g_dec, g_exp)]
        coef = (dot / (n_dec * n_dec + EPS)).item()
        g_exp = [b - coef * a for a, b in zip(g_exp, g_dec)]

    _write_grads(params, [g_dec, g_exp], accumulate=accumulate)
    return metrics


def nash_mtl_step(l_dec, l_exp, params, accumulate=False, rescale=True):
    """E4: exact two-task Nash-MTL, closed form.

    Normalize each task gradient to unit norm over the shared params, then sum
    with equal weights (see module docstring for the paper citation).

    rescale=True restores the joint vector's magnitude to the mean per-task
    norm, joint = ((n1 + n2) / 2) * (g1_hat + g2_hat) / 2. Without this the
    step norm stays pinned near sqrt(2(1+cos)) ~ 1.41 even as true gradients
    decay, which makes grad clipping and AdamW behave differently on E4 than
    on E2/E3. Direction (the Nash solution) is unchanged.
    """
    g_dec, g_exp = _per_task_grads(l_dec, l_exp, params)
    metrics = _cosine_and_ratio(g_dec, g_exp)

    n_dec = torch.sqrt(sum((a * a).sum() for a in g_dec))
    n_exp = torch.sqrt(sum((a * a).sum() for a in g_exp))
    g_dec_n = [a / (n_dec + EPS) for a in g_dec]
    g_exp_n = [b / (n_exp + EPS) for b in g_exp]

    if rescale:
        scale = ((n_dec + n_exp) / 2).item()
        g_dec_n = [scale * g for g in g_dec_n]
        g_exp_n = [scale * g for g in g_exp_n]

    _write_grads(params, [g_dec_n, g_exp_n], accumulate=accumulate)
    return metrics


METHODS = {
    "joint_sum": joint_sum_step,
    "pcgrad": pcgrad_step,
    "nash_mtl": nash_mtl_step,
}
