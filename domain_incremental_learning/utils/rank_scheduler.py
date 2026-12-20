"""Spectral-capacity rank allocation for SPAR.

For each adapted layer, a one-epoch probe update delta_t is measured per task.
Its spectral demand combines the probe update's magnitude (Frobenius norm) and
effective dimensionality (entropy-based effective rank). The task's share of
the cumulative demand observed in the same layer is mapped onto the rank
interval [rank_min, rank_max].
"""

import torch


def effective_rank(mat, eps=1e-12):
    """Roy & Vetterli effective rank: ``exp(H)`` with ``H = -sum p_i log p_i``
    and ``p_i = sigma_i^2 / sum_j sigma_j^2`` (energy-normalized singular values).
    """
    mat = mat.float()
    S = torch.linalg.svdvals(mat)
    sq = S * S
    total = sq.sum()
    if total < eps:
        return 1.0
    p = sq / total
    p = p[p > 0]
    H = -(p * torch.log(p)).sum()
    return float(torch.exp(H))


def update_score(eff_r, delta):
    """Demand score of a probe update: ``||delta||_F * r_eff``."""
    n = float(torch.norm(delta).item())
    return eff_r * n


def compute_rank(task, d_out, rank_min, rank_max, scores):
    """Allocate the LoRA rank of a 1-indexed task from cumulative demand scores:
    ``rank = round(rank_min + (rank_max - rank_min) * s_t / sum(s_1..s_t))``.
    """
    if scores is None or len(scores) < task:
        raise ValueError("explore_task() must run before add_task()")
    if rank_min is None:
        rank_min = 8
    if rank_max is None:
        rank_max = d_out
    coef = scores[task - 1] / sum(scores)
    return int(round(rank_min + (rank_max - rank_min) * coef))
