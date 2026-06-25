from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SelectiveScanFallback(nn.Module):
    """A lightweight Mamba-style gated state-space block.

    The paper specifies Mamba blocks but does not expose implementation code.
    This fallback keeps the same data flow: linear projection, depthwise Conv1D,
    input-dependent recurrent state mixing, SiLU gate, output projection, and
    residual connection. If `mamba_ssm` is installed, `MambaSequenceBlock` can
    use the official backend instead.
    """

    def __init__(self, dim: int, expand: int = 2, conv_kernel: int = 3, dropout: float = 0.0):
        super().__init__()
        inner = dim * expand
        self.in_proj = nn.Linear(dim, inner * 2)
        self.conv = nn.Conv1d(
            inner,
            inner,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=inner,
        )
        self.a_log = nn.Parameter(torch.randn(inner) * 0.02 - 2.0)
        self.b_proj = nn.Linear(inner, inner)
        self.c_proj = nn.Linear(inner, inner)
        self.out_proj = nn.Linear(inner, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = self.conv(u.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)
        u = F.silu(u)
        decay = torch.exp(-torch.exp(self.a_log)).view(1, 1, -1)
        b = torch.sigmoid(self.b_proj(u))
        c = torch.sigmoid(self.c_proj(u))
        state = torch.zeros_like(u[:, 0])
        ys = []
        for t in range(u.size(1)):
            state = decay[:, 0] * state + b[:, t] * u[:, t]
            ys.append(c[:, t] * state)
        y = torch.stack(ys, dim=1) * F.silu(gate)
        return residual + self.dropout(self.out_proj(y))


class GatedMixerFallback(nn.Module):
    """Stable CUDA-free replacement used when mamba-ssm is unavailable.

    It keeps the Mamba block interface and the same selective/gated spirit, but
    avoids the fragile Python recurrent loop. This works on older Torch/CUDA
    stacks such as torch 1.12 + cu113.
    """

    def __init__(self, dim: int, expand: int = 2, conv_kernel: int = 3, dropout: float = 0.0):
        super().__init__()
        inner = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2)
        self.local_conv = nn.Conv1d(
            inner,
            inner,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=inner,
        )
        self.global_gate = nn.Sequential(
            nn.Linear(dim, inner),
            nn.SiLU(),
            nn.Linear(inner, inner),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(inner, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)
        u, gate = self.in_proj(x_norm).chunk(2, dim=-1)
        local = self.local_conv(u.transpose(1, 2)).transpose(1, 2)
        global_context = x_norm.mean(dim=1)
        selective = self.global_gate(global_context).unsqueeze(1)
        y = F.silu(local) * F.silu(gate) * selective
        return residual + self.dropout(self.out_proj(y))


class MambaSequenceBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        backend: str = "auto",
        expand: int = 2,
        conv_kernel: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.backend_name = "mixer"
        if backend in ("auto", "official"):
            try:
                from mamba_ssm import Mamba

                self.norm = nn.LayerNorm(dim)
                self.block = Mamba(d_model=dim, d_state=16, d_conv=conv_kernel, expand=expand)
                self.dropout = nn.Dropout(dropout)
                self.backend_name = "official"
            except Exception:
                if backend == "official":
                    raise
                self.block = GatedMixerFallback(dim, expand, conv_kernel, dropout)
        elif backend == "fallback":
            self.block = SelectiveScanFallback(dim, expand, conv_kernel, dropout)
            self.backend_name = "fallback"
        elif backend == "mixer":
            self.block = GatedMixerFallback(dim, expand, conv_kernel, dropout)
        else:
            raise ValueError(f"Unknown Mamba backend: {backend}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend_name == "official":
            return x + self.dropout(self.block(self.norm(x)))
        return self.block(x)
