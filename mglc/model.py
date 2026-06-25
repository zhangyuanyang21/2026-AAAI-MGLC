from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .mamba import MambaSequenceBlock


def make_mlp(dims: list[int], final_activation: bool = False, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_activation:
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ViewAutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden: list[int], decoder_hidden: list[int], dropout: float):
        super().__init__()
        self.encoder = make_mlp([input_dim, *hidden, latent_dim], final_activation=False, dropout=dropout)
        self.decoder = make_mlp([latent_dim, *decoder_hidden, input_dim], final_activation=False, dropout=dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        rec = self.decoder(z)
        return z, rec


class CosineClassifier(nn.Module):
    def __init__(self, dim: int, num_clusters: int, init_scale: float = 10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_clusters, dim))
        self.bias = nn.Parameter(torch.zeros(num_clusters))
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale)).log())
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1), self.bias)


class CrossMambaFusion(nn.Module):
    def __init__(self, dim: int, backend: str, expand: int, conv_kernel: int, dropout: float):
        super().__init__()
        self.h_state = MambaSequenceBlock(dim, backend, expand, conv_kernel, dropout)
        self.m_state = MambaSequenceBlock(dim, backend, expand, conv_kernel, dropout)
        self.weight = nn.Linear(dim, dim)
        self.fuse = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fh = self.h_state(h)
        fm = self.m_state(m)
        gate = F.silu(self.weight(h))
        fh_prime = fh * gate
        fm_prime = fm * gate
        fused_views = self.norm(self.fuse(fh_prime + fm_prime) + fh_prime + h)
        return fused_views.mean(dim=1), fused_views


class MGLC(nn.Module):
    def __init__(self, input_dims: list[int], num_clusters: int, cfg: dict):
        super().__init__()
        latent_dim = int(cfg["latent_dim"])
        hidden = list(cfg.get("encoder_hidden", [500, 500]))
        decoder_hidden = list(cfg.get("decoder_hidden", list(reversed(hidden))))
        dropout = float(cfg.get("dropout", 0.0))
        backend = cfg.get("mamba_backend", "auto")
        expand = int(cfg.get("mamba_expand", 2))
        conv_kernel = int(cfg.get("mamba_conv_kernel", 3))

        self.num_views = len(input_dims)
        self.latent_dim = latent_dim
        self.use_cvl = bool(cfg.get("use_cvl", True))
        self.use_gsm = bool(cfg.get("use_gsm", True))
        self.use_lsm = bool(cfg.get("use_lsm", True))
        self.use_cmf = bool(cfg.get("use_cmf", True))

        self.autoencoders = nn.ModuleList(
            [ViewAutoEncoder(d, latent_dim, hidden, decoder_hidden, dropout) for d in input_dims]
        )
        self.cross_mamba = MambaSequenceBlock(latent_dim, backend, expand, conv_kernel, dropout)
        self.global_mamba = MambaSequenceBlock(latent_dim, backend, expand, conv_kernel, dropout)
        self.local_mamba = MambaSequenceBlock(latent_dim, backend, expand, conv_kernel, dropout)
        self.cmf = CrossMambaFusion(latent_dim, backend, expand, conv_kernel, dropout)
        self.concat_fuse = nn.Linear(latent_dim * 2, latent_dim)

        cls_hidden = int(cfg.get("classifier_hidden", 0))
        classifier_type = cfg.get("classifier_type", "cosine")
        if classifier_type == "cosine" and cls_hidden <= 0:
            self.classifier = CosineClassifier(latent_dim, num_clusters, float(cfg.get("classifier_scale", 10.0)))
        elif cls_hidden > 0:
            self.classifier = nn.Sequential(
                nn.Linear(latent_dim, cls_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(cls_hidden, num_clusters),
            )
        else:
            self.classifier = nn.Linear(latent_dim, num_clusters)

    def encode(self, xs: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        zs, recs = [], []
        for x, ae in zip(xs, self.autoencoders):
            z, rec = ae(x)
            zs.append(z)
            recs.append(rec)
        return zs, recs

    def _global_structural(self, z_view: torch.Tensor) -> torch.Tensor:
        if not self.use_gsm:
            return z_view.transpose(0, 1)
        return self.global_mamba(z_view.transpose(0, 1))

    def _local_structural(self, z_view: torch.Tensor, k: int) -> torch.Tensor:
        views = []
        batch = z_view.size(0)
        k = min(k, max(batch - 1, 1))
        for v in range(z_view.size(1)):
            z = z_view[:, v, :]
            if batch == 1:
                views.append(z.unsqueeze(1))
                continue
            dist = torch.cdist(z, z, p=2)
            dist = dist + torch.eye(batch, device=z.device, dtype=z.dtype) * 1e6
            knn_dist, knn_idx = torch.topk(dist, k=k, dim=1, largest=False)
            neigh = z[knn_idx]
            local = self.local_mamba(neigh)
            weights = torch.softmax(-knn_dist, dim=1).unsqueeze(-1)
            views.append((weights * local).sum(dim=1, keepdim=True))
        return torch.cat(views, dim=1).transpose(0, 1)

    def forward(self, xs: list[torch.Tensor], knn_k: int = 8) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        zs, recs = self.encode(xs)
        z_view = torch.stack(zs, dim=1)
        if self.use_cvl:
            h = self.cross_mamba(z_view)
        else:
            h = z_view

        m_global = self._global_structural(z_view)
        if self.use_lsm:
            m_local = self._local_structural(z_view, knn_k)
        else:
            m_local = torch.zeros_like(m_global)
        m = (m_global + m_local).transpose(0, 1)

        if self.use_cmf:
            fused, fused_views = self.cmf(h, m)
        else:
            fused_views = torch.tanh(self.concat_fuse(torch.cat([h, m], dim=-1)))
            fused = fused_views.mean(dim=1)

        logits = self.classifier(fused)
        q = torch.softmax(logits, dim=-1)
        view_logits = [self.classifier(z) for z in zs]
        q_views = [torch.softmax(logit, dim=-1) for logit in view_logits]
        return {
            "zs": zs,
            "recs": recs,
            "fused": fused,
            "fused_views": fused_views,
            "q": q,
            "q_views": q_views,
            "logits": logits,
            "view_logits": view_logits,
        }
