from __future__ import annotations

import torch
from torch.nn import functional as F


def reconstruction_loss(xs: list[torch.Tensor], recs: list[torch.Tensor]) -> torch.Tensor:
    return sum(F.mse_loss(rec, x) for x, rec in zip(xs, recs))


def cross_view_instance_contrastive_loss(zs: list[torch.Tensor], tau: float = 0.5) -> torch.Tensor:
    if len(zs) < 2:
        return torch.zeros((), device=zs[0].device, dtype=zs[0].dtype)
    target = torch.arange(zs[0].size(0), device=zs[0].device)
    norm_zs = [F.normalize(z, dim=-1) for z in zs]
    losses = []
    for i in range(len(norm_zs)):
        for j in range(i + 1, len(norm_zs)):
            logits = (norm_zs[i] @ norm_zs[j].t()) / tau
            losses.append(F.cross_entropy(logits, target))
            losses.append(F.cross_entropy(logits.t(), target))
    return torch.stack(losses).mean()


def feature_calibration_loss(
    fused: torch.Tensor,
    zs: list[torch.Tensor],
    q: torch.Tensor,
    q_views: list[torch.Tensor],
    xi: float = 0.8,
) -> torch.Tensor:
    losses = []
    eye = torch.eye(fused.size(0), device=fused.device, dtype=fused.dtype)
    for z, qv in zip(zs, q_views):
        pseudo = q @ qv.t()
        w = torch.where((pseudo >= xi) | (eye > 0), pseudo, torch.zeros_like(pseudo))
        w = w * (1.0 - eye) + eye
        sim = F.normalize(fused, dim=-1) @ F.normalize(z, dim=-1).t()
        log_prob = F.log_softmax(sim, dim=1)
        denom = w.sum().clamp_min(1.0)
        losses.append(-(w.detach() * log_prob).sum() / denom)
    return torch.stack(losses).mean()


def category_contrastive_loss(q: torch.Tensor, q_views: list[torch.Tensor], tau: float = 1.0) -> torch.Tensor:
    q_cols = F.normalize(q.t(), dim=1)
    losses = []
    for qv in q_views:
        qv_cols = F.normalize(qv.t(), dim=1)
        logits = (q_cols @ qv_cols.t()) / tau
        target = torch.arange(q.size(1), device=q.device)
        losses.append(F.cross_entropy(logits, target))
        losses.append(F.cross_entropy(logits.t(), target))
    return torch.stack(losses).mean()


def high_confidence_kl_loss(q: torch.Tensor, q_views: list[torch.Tensor]) -> torch.Tensor:
    losses = []
    for qv in q_views:
        high = torch.maximum(q, qv)
        p = high.pow(2)
        p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
        losses.append((p.detach() * (torch.log(p.detach().clamp_min(1e-8)) - torch.log(q.clamp_min(1e-8)))).sum(dim=1).mean())
    return torch.stack(losses).mean()


def semantic_calibration_loss(q: torch.Tensor, q_views: list[torch.Tensor], tau: float = 1.0) -> torch.Tensor:
    return category_contrastive_loss(q, q_views, tau) + high_confidence_kl_loss(q, q_views)


def dec_self_training_loss(q: torch.Tensor, q_views: list[torch.Tensor] | None = None) -> torch.Tensor:
    probs = [q]
    if q_views:
        probs.extend(q_views)
    losses = []
    for prob in probs:
        weight = prob.pow(2) / prob.sum(dim=0, keepdim=True).clamp_min(1e-8)
        target = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-8)
        losses.append((target.detach() * (torch.log(target.detach().clamp_min(1e-8)) - torch.log(prob.clamp_min(1e-8)))).sum(dim=1).mean())
    return torch.stack(losses).mean()


def pseudo_label_loss(out: dict, targets: torch.Tensor) -> torch.Tensor:
    losses = [F.cross_entropy(out["logits"], targets)]
    losses.extend(F.cross_entropy(logits, targets) for logits in out["view_logits"])
    return torch.stack(losses).mean()


def cluster_balance_loss(q: torch.Tensor, q_views: list[torch.Tensor] | None = None) -> torch.Tensor:
    probs = [q]
    if q_views:
        probs.extend(q_views)
    losses = []
    for prob in probs:
        marginal = prob.mean(dim=0)
        losses.append((marginal * torch.log(marginal.clamp_min(1e-8))).sum() + torch.log(torch.tensor(prob.size(1), device=prob.device, dtype=prob.dtype)))
    return torch.stack(losses).mean()


def assignment_entropy_loss(q: torch.Tensor, q_views: list[torch.Tensor] | None = None) -> torch.Tensor:
    probs = [q]
    if q_views:
        probs.extend(q_views)
    losses = [-(prob * torch.log(prob.clamp_min(1e-8))).sum(dim=1).mean() for prob in probs]
    return torch.stack(losses).mean()


def total_mglc_loss(
    xs: list[torch.Tensor],
    out: dict,
    lambda_fcc: float,
    lambda_scc: float,
    xi: float,
    tau: float,
    lambda_balance: float = 0.0,
    lambda_entropy: float = 0.0,
    lambda_dec: float = 0.0,
    lambda_pseudo: float = 0.0,
    pseudo_targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    rec = reconstruction_loss(xs, out["recs"])
    fcc = feature_calibration_loss(out["fused"], out["zs"], out["q"], out["q_views"], xi)
    scc = semantic_calibration_loss(out["q"], out["q_views"], tau)
    bal = cluster_balance_loss(out["q"], out["q_views"])
    ent = assignment_entropy_loss(out["q"], out["q_views"])
    dec = dec_self_training_loss(out["q"], out["q_views"])
    pseudo = (
        pseudo_label_loss(out, pseudo_targets)
        if pseudo_targets is not None and lambda_pseudo > 0
        else torch.zeros((), device=rec.device, dtype=rec.dtype)
    )
    total = (
        rec
        + lambda_fcc * fcc
        + lambda_scc * scc
        + lambda_balance * bal
        + lambda_entropy * ent
        + lambda_dec * dec
        + lambda_pseudo * pseudo
    )
    logs = {
        "loss": float(total.detach().cpu()),
        "rec": float(rec.detach().cpu()),
        "fcc": float(fcc.detach().cpu()),
        "scc": float(scc.detach().cpu()),
        "bal": float(bal.detach().cpu()),
        "ent": float(ent.detach().cpu()),
        "dec": float(dec.detach().cpu()),
        "pseudo": float(pseudo.detach().cpu()),
    }
    return total, logs
