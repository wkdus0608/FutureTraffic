"""Pure-PyTorch Actor-Critic architectures for Phase 2 (MLP vs Phase-Card Attention vs Neighbor GNN).

All models accept a dict of batched torch tensors (`obs_dict`) and return:
- Actor:  logits of shape (B, P)
- Critic: scalar values of shape (B,)

Architectural guarantees:
- `attn` (Version 1): 100% permutation-equivariant across phases P, supports arbitrary P >= 2, no intersection IDs.
- `gnn`  (Version 2): 100% permutation-equivariant across phases P AND permutation-invariant across neighbor ordering K;
  handles 0, 1, ..., K_max controlled neighbors cleanly without NaN and requires no PyG/DGL dependencies.
- `mlp`  (Baseline): exact 68-dim no-ID shared MLP matching EQ12UN for apples-to-apples PoC comparison.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ft2.features import PHASE_DIM
from ft2.graph import EDGE_DIM

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_MLP_SCALE_PATH = PROJECT / "config/eq12_un_v1.json"
ARCHS = ("mlp", "attn", "gnn")


def load_eq12un_mlp_scale(path: Path | None = None) -> dict[str, np.ndarray]:
    p = path or DEFAULT_MLP_SCALE_PATH
    if p.exists():
        cfg = json.loads(p.read_text())
        return {
            "mean": np.asarray(cfg["scale"]["mean"], dtype=np.float32),
            "std": np.asarray(cfg["scale"]["std"], dtype=np.float32),
        }
    return {"mean": np.zeros(68, dtype=np.float32), "std": np.ones(68, dtype=np.float32)}


# ----------------------------------------------------------------------------- Baseline: EQ12UN 68-dim MLP
class MlpActor(nn.Module):
    def __init__(self, obs_dim: int = 68, n_actions: int = 4, hidden: tuple[int, ...] = (64, 64),
                 scale: dict[str, np.ndarray] | None = None):
        super().__init__()
        sc = scale if scale is not None else load_eq12un_mlp_scale()
        self.register_buffer("mean", torch.as_tensor(sc["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(sc["std"], dtype=torch.float32))
        layers: list[nn.Module] = []
        last = obs_dim
        for w in hidden:
            layers += [nn.Linear(last, int(w)), nn.ReLU()]
            last = int(w)
        head = nn.Linear(last, n_actions)
        nn.init.orthogonal_(head.weight, 0.01)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = (obs["obs"] - self.mean) / self.std
        return self.net(x)


class MlpCritic(nn.Module):
    def __init__(self, obs_dim: int = 68, hidden: tuple[int, ...] = (64, 64),
                 scale: dict[str, np.ndarray] | None = None):
        super().__init__()
        sc = scale if scale is not None else load_eq12un_mlp_scale()
        self.register_buffer("mean", torch.as_tensor(sc["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(sc["std"], dtype=torch.float32))
        layers: list[nn.Module] = []
        last = obs_dim
        for w in hidden:
            lin = nn.Linear(last, int(w))
            nn.init.orthogonal_(lin.weight, math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            last = int(w)
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(last, 1)
        nn.init.orthogonal_(self.out.weight, 1.0)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = (obs["obs"] - self.mean) / self.std
        return self.out(self.body(x)).squeeze(-1)


# ----------------------------------------------------------------------------- Shared Backbone: Phase-Card Self-Attention
class PhaseCardEncoder(nn.Module):
    """Permutation-equivariant Transformer block across phases P of a single intersection."""

    def __init__(self, phase_dim: int = PHASE_DIM, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(phase_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        cards: torch.Tensor,
        phase_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # cards: (B, P, D)
        h = self.embed(cards)
        qkv = self.norm1(h)
        attn_out, attn_w = self.attn(
            qkv, qkv, qkv,
            key_padding_mask=phase_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return self.out_norm(h), attn_w


def _pool_phases(h: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant [mean, max] pooling over phase dimension -> (B, 2*H)."""
    return torch.cat([h.mean(dim=-2), h.max(dim=-2).values], dim=-1)


# ----------------------------------------------------------------------------- Version 1: Phase-Card Attention (No Comm)
class PhaseCardAttentionActor(nn.Module):
    def __init__(self, phase_dim: int = PHASE_DIM, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.encoder = PhaseCardEncoder(phase_dim=phase_dim, hidden_dim=hidden_dim, num_heads=num_heads)
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _ = self.encoder(obs["self_cards"])
        return self.head(h).squeeze(-1)

    def forward_with_attn(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h, attn_w = self.encoder(obs["self_cards"], need_weights=True)
        return self.head(h).squeeze(-1), attn_w


class PhaseCardAttentionCritic(nn.Module):
    def __init__(self, phase_dim: int = PHASE_DIM, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.encoder = PhaseCardEncoder(phase_dim=phase_dim, hidden_dim=hidden_dim, num_heads=num_heads)
        self.v_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.v_head[0].weight, math.sqrt(2.0))
        nn.init.zeros_(self.v_head[0].bias)
        nn.init.orthogonal_(self.v_head[2].weight, 1.0)
        nn.init.zeros_(self.v_head[2].bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _ = self.encoder(obs["self_cards"])
        return self.v_head(_pool_phases(h)).squeeze(-1)


# ----------------------------------------------------------------------------- Version 2: Phase-Card Attention + Neighbor GNN
class NeighborGnnBackbone(nn.Module):
    """Shared 1-hop Edge-Conditioned GAT + Phase-Targeted Directional Message Passing.

    Combines:
    1. Intersection-level GAT message `msg_node` (general corridor congestion & wave awareness).
    2. Phase-targeted `msg_out` (state of downstream neighbor(s) fed by phase p) and
       `msg_in` (state of upstream neighbor(s) sending platoons into phase p).
    3. Gated residual fusion initialized conservatively (`gate_bias = -1.0`) for stable RL learning.
    """

    def __init__(self, phase_dim: int = PHASE_DIM, edge_dim: int = EDGE_DIM,
                 hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = PhaseCardEncoder(phase_dim=phase_dim, hidden_dim=hidden_dim, num_heads=num_heads)
        self.node_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attn_q = nn.Linear(hidden_dim, hidden_dim)
        self.attn_k = nn.Linear(hidden_dim, hidden_dim)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
        self.leaky = nn.LeakyReLU(0.2)

        self.fuse_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.0)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        self_cards = obs["self_cards"]       # (B, P, D)
        nbr_cards = obs["nbr_cards"]         # (B, K, P, D)
        nbr_mask = obs["nbr_mask"].bool()    # (B, K)
        nbr_edge = obs["nbr_edge"]           # (B, K, E)
        phase_to_nbr = obs["phase_to_nbr"]   # (B, P, K, 2)

        bsz, n_phases, phase_dim = self_cards.shape
        k_max = nbr_cards.shape[1]

        h_self, self_attn = self.encoder(self_cards, need_weights=need_weights)  # (B, P, H)
        z_self = self.node_proj(_pool_phases(h_self))                            # (B, H)

        # Encode all neighbor slots with shared PhaseCardEncoder
        flat_nbr = nbr_cards.reshape(bsz * k_max, n_phases, phase_dim)
        h_nbr, _ = self.encoder(flat_nbr)
        h_nbr = h_nbr.reshape(bsz, k_max, n_phases, self.hidden_dim)
        z_nbr = self.node_proj(_pool_phases(h_nbr))                              # (B, K, H)

        # Edge-conditioned neighbor messages (masked to 0 on invalid/padded slots)
        mask_f = nbr_mask.unsqueeze(-1).float()                                  # (B, K, 1)
        m_k = self.msg_mlp(torch.cat([z_nbr, nbr_edge], dim=-1)) * mask_f        # (B, K, H)

        # Masked intersection-level GAT attention (safe when all neighbors are masked out)
        e_scores = self.attn_v(
            self.leaky(self.attn_q(z_self).unsqueeze(1) + self.attn_k(m_k))
        ).squeeze(-1)                                                            # (B, K)
        has_nbr = nbr_mask.any(dim=1, keepdim=True)                              # (B, 1)
        safe_scores = e_scores.masked_fill(~nbr_mask, -1e9)
        alpha = torch.softmax(safe_scores, dim=1) * nbr_mask.float()
        alpha = torch.where(has_nbr, alpha, torch.zeros_like(alpha))             # (B, K)
        msg_node = torch.sum(alpha.unsqueeze(-1) * m_k, dim=1)                   # (B, H)

        # Phase-targeted directional aggregation (outgoing & incoming corridor links)
        w_out = phase_to_nbr[..., 0] * nbr_mask.unsqueeze(1).float()             # (B, P, K)
        w_in = phase_to_nbr[..., 1] * nbr_mask.unsqueeze(1).float()              # (B, P, K)
        msg_out = torch.bmm(w_out, m_k) / w_out.sum(dim=-1, keepdim=True).clamp_min(1.0)
        msg_in = torch.bmm(w_in, m_k) / w_in.sum(dim=-1, keepdim=True).clamp_min(1.0)

        msg_node_exp = msg_node.unsqueeze(1).expand(-1, n_phases, -1)
        delta = self.fuse_mlp(torch.cat([msg_node_exp, msg_out, msg_in], dim=-1))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_self, delta], dim=-1)))
        h_out = self.out_norm(h_self + gate * delta)
        return h_out, self_attn, alpha


class NeighborGnnActor(nn.Module):
    def __init__(self, phase_dim: int = PHASE_DIM, edge_dim: int = EDGE_DIM,
                 hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.backbone = NeighborGnnBackbone(phase_dim, edge_dim, hidden_dim, num_heads)
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _, _ = self.backbone(obs)
        return self.head(h).squeeze(-1)

    def forward_with_attn(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, self_attn, nbr_alpha = self.backbone(obs, need_weights=True)
        return self.head(h).squeeze(-1), self_attn, nbr_alpha


class NeighborGnnCritic(nn.Module):
    def __init__(self, phase_dim: int = PHASE_DIM, edge_dim: int = EDGE_DIM,
                 hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.backbone = NeighborGnnBackbone(phase_dim, edge_dim, hidden_dim, num_heads)
        self.v_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.v_head[0].weight, math.sqrt(2.0))
        nn.init.zeros_(self.v_head[0].bias)
        nn.init.orthogonal_(self.v_head[2].weight, 1.0)
        nn.init.zeros_(self.v_head[2].bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _, _ = self.backbone(obs)
        return self.v_head(_pool_phases(h)).squeeze(-1)


# ----------------------------------------------------------------------------- Factory
def build_actor_critic(
    arch: str,
    hidden_dim: int = 64,
    num_heads: int = 4,
    mlp_scale: dict[str, np.ndarray] | None = None,
) -> tuple[nn.Module, nn.Module]:
    if arch == "mlp":
        return (
            MlpActor(hidden=(hidden_dim, hidden_dim), scale=mlp_scale),
            MlpCritic(hidden=(hidden_dim, hidden_dim), scale=mlp_scale),
        )
    if arch == "attn":
        return (
            PhaseCardAttentionActor(hidden_dim=hidden_dim, num_heads=num_heads),
            PhaseCardAttentionCritic(hidden_dim=hidden_dim, num_heads=num_heads),
        )
    if arch == "gnn":
        return (
            NeighborGnnActor(hidden_dim=hidden_dim, num_heads=num_heads),
            NeighborGnnCritic(hidden_dim=hidden_dim, num_heads=num_heads),
        )
    raise ValueError(f"Unknown architecture: {arch!r} (expected one of {ARCHS})")


def param_count(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)
