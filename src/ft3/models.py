"""FT3 Stage 1: Unified Actor-Critic Architectures (MLP, Masked Attention, Legacy GNN, Directional-GNN, CoLight).

Key architectural advances over FT2:
1. `MaskedPhaseCardEncoder` + `_masked_pool_phases`: 100% NaN-free key-padding-masked self-attention
   and pooling supporting heterogeneous phase counts P in [2, MAX_PHASES] in the same batch.
2. `DirectionalGnnBackbone` (`dir_gnn`): injects neighbor-phase-to-self incidence (`nbr_p2self`:
   `[feeds_self, receives_from_self]`) into neighbor phase encoding and computes separate directional
   messages (`z_all`, `z_feeding`, `z_receiving`) so the ego intersection knows whether a neighbor's
   active green is sending a platoon INTO ego vs perpendicular to ego.
3. `PopArtValueHead`: van Hasselt et al. (NeurIPS 2016) adaptive value normalization preserving
   unnormalized value predictions exactly while normalizing Critic MSE targets to O(1).
4. Optional CTDE Critic (`ctde_critic=True`): appends 8-dim network/2-hop `global_ctx` to Critic
   during training while keeping Actor 100% decentralized (1-hop only).
5. `CoLightActor` / `CoLightCritic` (`colight`): Wei et al. (CIKM 2019) node-level multi-head GAT
   external literature baseline under identical safety rules and PPO budget.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.features import PHASE_DIM  # noqa: E402
from ft2.graph import EDGE_DIM  # noqa: E402
from ft2.models import load_eq12un_mlp_scale  # noqa: E402
from ft3.features import COLIGHT_NODE_DIM, GLOBAL_CTX_DIM  # noqa: E402
from ft3.graph import MAX_PHASES  # noqa: E402

ARCHS: tuple[str, ...] = ("mlp", "attn", "gnn_legacy", "dir_gnn", "colight")


# ----------------------------------------------------------------------------- PopArt Value Head
class PopArtValueHead(nn.Module):
    """Adaptive Return Normalization (PopArt) preserving unnormalized outputs precisely on stat updates."""

    def __init__(self, in_dim: int, *, enabled: bool = True, beta: float = 0.05, min_sigma: float = 0.1):
        super().__init__()
        self.enabled = bool(enabled)
        self.beta = float(beta)
        self.min_sigma = float(min_sigma)
        self.linear = nn.Linear(in_dim, 1)
        nn.init.orthogonal_(self.linear.weight, 1.0)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("nu", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("sigma", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("updates", torch.tensor(0, dtype=torch.long))

    def forward_normalized(self, feat: torch.Tensor) -> torch.Tensor:
        return self.linear(feat).squeeze(-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        v_norm = self.forward_normalized(feat)
        if not self.enabled:
            return v_norm
        return v_norm * self.sigma + self.mu

    def normalize_targets(self, targets: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return targets
        return (targets - self.mu) / self.sigma

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor) -> tuple[float, float]:
        if not self.enabled or targets.numel() == 0:
            return float(self.mu.item()), float(self.sigma.item())
        t64 = targets.detach().to(dtype=torch.float64)
        batch_mu = t64.mean()
        batch_nu = (t64 * t64).mean()

        old_mu = self.mu.to(dtype=torch.float64)
        old_sigma = self.sigma.to(dtype=torch.float64)

        n_u = int(self.updates.item()) + 1
        eff_beta = max(self.beta, 1.0 / n_u)
        if n_u == 1:
            new_mu = batch_mu
            new_nu = batch_nu
        else:
            new_mu = (1.0 - eff_beta) * old_mu + eff_beta * batch_mu
            new_nu = (1.0 - eff_beta) * self.nu.to(dtype=torch.float64) + eff_beta * batch_nu

        var = torch.clamp(new_nu - new_mu * new_mu, min=self.min_sigma * self.min_sigma)
        new_sigma = torch.sqrt(var)

        # Preserve unnormalized output: old_sigma * (w*h + b) + old_mu == new_sigma * (w'*h + b') + new_mu
        ratio = (old_sigma / new_sigma).to(dtype=self.linear.weight.dtype)
        self.linear.weight.mul_(ratio)
        new_bias = ((old_sigma * self.linear.bias.to(dtype=torch.float64) + old_mu - new_mu) / new_sigma)
        self.linear.bias.copy_(new_bias.to(dtype=self.linear.bias.dtype))

        self.mu.copy_(new_mu.to(dtype=torch.float32))
        self.nu.copy_(new_nu.to(dtype=torch.float32))
        self.sigma.copy_(new_sigma.to(dtype=torch.float32))
        self.updates.fill_(n_u)
        return float(self.mu.item()), float(self.sigma.item())


# ----------------------------------------------------------------------------- Masked Phase-Card Backbone
class MaskedPhaseCardEncoder(nn.Module):
    """Permutation-equivariant Transformer block with strict padding-mask safety for arbitrary P >= 2."""

    def __init__(self, in_dim: int = PHASE_DIM, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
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
        phase_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # cards: (B, P, D), phase_mask: (B, P) True=valid
        bsz, n_p, _ = cards.shape
        if phase_mask is None:
            phase_mask = torch.ones((bsz, n_p), dtype=torch.bool, device=cards.device)
        mask_f = phase_mask.unsqueeze(-1).float()
        has_valid = phase_mask.any(dim=-1, keepdim=True)  # (B, 1)

        # Safe key_padding_mask: True means IGNORE. Keep slot 0 unmasked on completely empty rows to avoid NaN softmax.
        kpm = ~phase_mask
        if not bool(has_valid.all()):
            kpm = kpm.clone()
            empty_rows = ~has_valid.squeeze(-1)
            kpm[empty_rows, 0] = False

        h = self.embed(cards) * mask_f
        qkv = self.norm1(h)
        attn_out, attn_w = self.attn(
            qkv, qkv, qkv,
            key_padding_mask=kpm,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        h = (h + attn_out) * mask_f
        h = (h + self.ffn(self.norm2(h))) * mask_f
        out = self.out_norm(h) * mask_f
        if attn_w is not None:
            attn_w = attn_w * mask_f
        return out, attn_w


def _masked_pool_phases(h: torch.Tensor, phase_mask: torch.Tensor) -> torch.Tensor:
    """Strictly masked [mean, max] pooling over phase axis (-2) -> (..., 2*H)."""
    m_f = phase_mask.unsqueeze(-1).float()
    denom = m_f.sum(dim=-2).clamp_min(1.0)
    mean_p = (h * m_f).sum(dim=-2) / denom

    has_any = phase_mask.any(dim=-1, keepdim=True).float()
    max_p = h.masked_fill(~phase_mask.unsqueeze(-1), -1e9).max(dim=-2).values * has_any
    return torch.cat([mean_p, max_p], dim=-1)


def _weighted_masked_pool(h: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Masked [mean, max] over phase axis (-2) restricted to phases where weights > 0 -> (..., 2*H)."""
    active = weights > 0.5
    return _masked_pool_phases(h, active)


class _CriticTrunk(nn.Module):
    """Shared Critic head with optional CTDE global_ctx fusion and PopArt output."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, *, ctde_critic: bool = False, use_popart: bool = True):
        super().__init__()
        self.ctde_critic = bool(ctde_critic)
        total_in = in_dim + (GLOBAL_CTX_DIM if self.ctde_critic else 0)
        self.fc = nn.Linear(total_in, hidden_dim)
        nn.init.orthogonal_(self.fc.weight, math.sqrt(2.0))
        nn.init.zeros_(self.fc.bias)
        self.act = nn.Tanh()
        self.popart = PopArtValueHead(hidden_dim, enabled=use_popart)

    def _feat(self, z: torch.Tensor, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.ctde_critic:
            z = torch.cat([z, obs["global_ctx"]], dim=-1)
        return self.act(self.fc(z))

    def forward(self, z: torch.Tensor, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.popart(self._feat(z, obs))

    def forward_normalized(self, z: torch.Tensor, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.popart.forward_normalized(self._feat(z, obs))


# ----------------------------------------------------------------------------- A0: Stabilized 68-dim No-ID MLP
class Ft3MlpActor(nn.Module):
    def __init__(self, hidden_dim: int = 64, max_phases: int = MAX_PHASES, scale: dict[str, np.ndarray] | None = None):
        super().__init__()
        sc = scale if scale is not None else load_eq12un_mlp_scale()
        self.max_phases = int(max_phases)
        self.register_buffer("mean", torch.as_tensor(sc["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(sc["std"], dtype=torch.float32))
        self.body = nn.Sequential(
            nn.Linear(COLIGHT_NODE_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, 4)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = (obs["obs"] - self.mean) / self.std
        logits4 = self.head(self.body(x))
        if self.max_phases == 4:
            return logits4
        pad = torch.zeros((logits4.shape[0], self.max_phases - 4), dtype=logits4.dtype, device=logits4.device)
        return torch.cat([logits4, pad], dim=-1)


class Ft3MlpCritic(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        ctde_critic: bool = False,
        use_popart: bool = True,
        scale: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        sc = scale if scale is not None else load_eq12un_mlp_scale()
        self.register_buffer("mean", torch.as_tensor(sc["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(sc["std"], dtype=torch.float32))
        l1 = nn.Linear(COLIGHT_NODE_DIM, hidden_dim)
        l2 = nn.Linear(hidden_dim, hidden_dim)
        for lin in (l1, l2):
            nn.init.orthogonal_(lin.weight, math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
        self.body = nn.Sequential(l1, nn.Tanh(), l2, nn.Tanh())
        self.trunk = _CriticTrunk(hidden_dim, hidden_dim, ctde_critic=ctde_critic, use_popart=use_popart)

    @property
    def popart(self) -> PopArtValueHead:
        return self.trunk.popart

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.body((obs["obs"] - self.mean) / self.std)
        return self.trunk(z, obs)

    def forward_normalized(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.body((obs["obs"] - self.mean) / self.std)
        return self.trunk.forward_normalized(z, obs)


# ----------------------------------------------------------------------------- A1 / A2: Masked Phase-Card Attention
class Ft3AttentionActor(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.encoder = MaskedPhaseCardEncoder(in_dim=PHASE_DIM, hidden_dim=hidden_dim, num_heads=num_heads)
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _ = self.encoder(obs["self_cards"], obs["self_phase_mask"])
        return self.head(h).squeeze(-1)

    def forward_with_attn(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h, attn_w = self.encoder(obs["self_cards"], obs["self_phase_mask"], need_weights=True)
        return self.head(h).squeeze(-1), attn_w


class Ft3AttentionCritic(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_heads: int = 4, *, ctde_critic: bool = False, use_popart: bool = True):
        super().__init__()
        self.encoder = MaskedPhaseCardEncoder(in_dim=PHASE_DIM, hidden_dim=hidden_dim, num_heads=num_heads)
        self.trunk = _CriticTrunk(hidden_dim * 2, hidden_dim, ctde_critic=ctde_critic, use_popart=use_popart)

    @property
    def popart(self) -> PopArtValueHead:
        return self.trunk.popart

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _ = self.encoder(obs["self_cards"], obs["self_phase_mask"])
        return self.trunk(_masked_pool_phases(h, obs["self_phase_mask"]), obs)

    def forward_normalized(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _ = self.encoder(obs["self_cards"], obs["self_phase_mask"])
        return self.trunk.forward_normalized(_masked_pool_phases(h, obs["self_phase_mask"]), obs)


# ----------------------------------------------------------------------------- A3: Legacy FT2-GNN (Undirected Neighbor Pool, Masked)
class LegacyGnnBackbone(nn.Module):
    """Exact FT2 GNN architecture upgraded with NaN-safe variable-P masking (ablation control A3)."""

    def __init__(self, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = MaskedPhaseCardEncoder(in_dim=PHASE_DIM, hidden_dim=hidden_dim, num_heads=num_heads)
        self.node_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim + EDGE_DIM, hidden_dim),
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
        self_cards = obs["self_cards"]
        self_pm = obs["self_phase_mask"].bool()
        nbr_cards = obs["nbr_cards"]
        nbr_pm = obs["nbr_phase_mask"].bool()
        nbr_mask = obs["nbr_mask"].bool()
        nbr_edge = obs["nbr_edge"]
        self_p2n = obs["self_p2n"]

        bsz, n_p, d_p = self_cards.shape
        k_max = nbr_cards.shape[1]

        h_self, self_attn = self.encoder(self_cards, self_pm, need_weights=need_weights)
        z_self = self.node_proj(_masked_pool_phases(h_self, self_pm))

        flat_nbr = nbr_cards.reshape(bsz * k_max, n_p, d_p)
        flat_npm = (nbr_pm & nbr_mask.unsqueeze(-1)).reshape(bsz * k_max, n_p)
        h_nbr, _ = self.encoder(flat_nbr, flat_npm)
        h_nbr = h_nbr.reshape(bsz, k_max, n_p, self.hidden_dim)
        z_nbr = self.node_proj(_masked_pool_phases(h_nbr, nbr_pm & nbr_mask.unsqueeze(-1)))

        mask_f = nbr_mask.unsqueeze(-1).float()
        m_k = self.msg_mlp(torch.cat([z_nbr, nbr_edge], dim=-1)) * mask_f

        e_scores = self.attn_v(self.leaky(self.attn_q(z_self).unsqueeze(1) + self.attn_k(m_k))).squeeze(-1)
        has_nbr = nbr_mask.any(dim=1, keepdim=True)
        alpha = torch.softmax(e_scores.masked_fill(~nbr_mask, -1e9), dim=1) * nbr_mask.float()
        alpha = torch.where(has_nbr, alpha, torch.zeros_like(alpha))
        msg_node = torch.sum(alpha.unsqueeze(-1) * m_k, dim=1)

        w_out = self_p2n[..., 0] * nbr_mask.unsqueeze(1).float()
        w_in = self_p2n[..., 1] * nbr_mask.unsqueeze(1).float()
        msg_out = torch.bmm(w_out, m_k) / w_out.sum(dim=-1, keepdim=True).clamp_min(1.0)
        msg_in = torch.bmm(w_in, m_k) / w_in.sum(dim=-1, keepdim=True).clamp_min(1.0)

        delta = self.fuse_mlp(torch.cat([msg_node.unsqueeze(1).expand(-1, n_p, -1), msg_out, msg_in], dim=-1))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_self, delta], dim=-1)))
        h_out = self.out_norm(h_self + gate * delta) * self_pm.unsqueeze(-1).float()
        return h_out, self_attn, alpha


# ----------------------------------------------------------------------------- A4 / A5: Directional Phase-to-Phase GNN
class DirectionalGnnBackbone(nn.Module):
    """FT3 Directional Phase-to-Phase Neighbor GNN.

    Fixes FT2 GNN's neighbor-direction blindness:
    - Augments neighbor k's phase cards with `nbr_p2self[k, q] = [feeds_self, receives_from_self]`.
    - Extracts THREE distinct neighbor representations:
      1. `z_all`: overall neighbor intersection state (for corridor-level GAT).
      2. `z_feed`: pooled ONLY over neighbor phases that discharge platoons INTO ego (`feeds_self == 1`).
      3. `z_recv`: pooled ONLY over neighbor phases that clear/accept traffic FROM ego (`receives_from_self == 1`).
    - Routes `m_feed` specifically into ego phases receiving from neighbor k (`self_p2n[:, k, 1]`),
      and `m_recv` specifically into ego phases discharging into neighbor k (`self_p2n[:, k, 0]`).
    """

    def __init__(self, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.self_encoder = MaskedPhaseCardEncoder(in_dim=PHASE_DIM, hidden_dim=hidden_dim, num_heads=num_heads)
        self.nbr_encoder = MaskedPhaseCardEncoder(in_dim=PHASE_DIM + 2, hidden_dim=hidden_dim, num_heads=num_heads)

        self.self_node_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.nbr_all_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.nbr_feed_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.nbr_recv_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Edge-conditioned messages: corridor node message, upstream platoon-feed message, downstream accept message
        self.msg_node_mlp = nn.Sequential(
            nn.Linear(hidden_dim + EDGE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_feed_mlp = nn.Sequential(
            nn.Linear(hidden_dim + EDGE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_recv_mlp = nn.Sequential(
            nn.Linear(hidden_dim + EDGE_DIM, hidden_dim),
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
        self_cards = obs["self_cards"]         # (B, P, 24)
        self_pm = obs["self_phase_mask"].bool()
        nbr_cards = obs["nbr_cards"]           # (B, K, P, 24)
        nbr_pm = obs["nbr_phase_mask"].bool()  # (B, K, P)
        nbr_mask = obs["nbr_mask"].bool()      # (B, K)
        nbr_edge = obs["nbr_edge"]             # (B, K, 4)
        self_p2n = obs["self_p2n"]             # (B, P, K, 2)
        nbr_p2self = obs["nbr_p2self"]         # (B, K, P, 2)

        bsz, n_p, _ = self_cards.shape
        k_max = nbr_cards.shape[1]

        # 1. Encode ego phases
        h_self, self_attn = self.self_encoder(self_cards, self_pm, need_weights=need_weights)
        z_self = self.self_node_proj(_masked_pool_phases(h_self, self_pm))  # (B, H)

        # 2. Encode neighbor phases augmented with directional incidence [feeds_self, receives_from_self]
        valid_npm = nbr_pm & nbr_mask.unsqueeze(-1)
        nbr_in = torch.cat([nbr_cards, nbr_p2self], dim=-1)  # (B, K, P, 26)
        h_nbr, _ = self.nbr_encoder(
            nbr_in.reshape(bsz * k_max, n_p, PHASE_DIM + 2),
            valid_npm.reshape(bsz * k_max, n_p),
        )
        h_nbr = h_nbr.reshape(bsz, k_max, n_p, self.hidden_dim)

        # 3. Three directional summaries per neighbor k
        z_all = self.nbr_all_proj(_masked_pool_phases(h_nbr, valid_npm))  # (B, K, H)
        feed_w = nbr_p2self[..., 0] * valid_npm.float()                   # (B, K, P)
        recv_w = nbr_p2self[..., 1] * valid_npm.float()                   # (B, K, P)
        has_feed = (feed_w.sum(dim=-1, keepdim=True) > 0.5).float()
        has_recv = (recv_w.sum(dim=-1, keepdim=True) > 0.5).float()
        z_feed = self.nbr_feed_proj(_weighted_masked_pool(h_nbr, feed_w)) * has_feed
        z_recv = self.nbr_recv_proj(_weighted_masked_pool(h_nbr, recv_w)) * has_recv

        # 4. Edge-conditioned directional messages
        mask_f = nbr_mask.unsqueeze(-1).float()
        m_node = self.msg_node_mlp(torch.cat([z_all, nbr_edge], dim=-1)) * mask_f
        m_feed = self.msg_feed_mlp(torch.cat([z_feed, nbr_edge], dim=-1)) * mask_f * has_feed
        m_recv = self.msg_recv_mlp(torch.cat([z_recv, nbr_edge], dim=-1)) * mask_f * has_recv

        # 5. Corridor-level GAT attention
        e_scores = self.attn_v(self.leaky(self.attn_q(z_self).unsqueeze(1) + self.attn_k(m_node))).squeeze(-1)
        has_nbr = nbr_mask.any(dim=1, keepdim=True)
        alpha = torch.softmax(e_scores.masked_fill(~nbr_mask, -1e9), dim=1) * nbr_mask.float()
        alpha = torch.where(has_nbr, alpha, torch.zeros_like(alpha))
        msg_node = torch.sum(alpha.unsqueeze(-1) * m_node, dim=1)  # (B, H)

        # 6. Phase-targeted directional routing:
        #    - self phase p discharging into k gets k's `m_recv` (is k accepting/clearing my outflow?)
        #    - self phase p receiving from k gets k's `m_feed` (is k actively discharging a platoon at me?)
        w_out = self_p2n[..., 0] * nbr_mask.unsqueeze(1).float()  # (B, P, K)
        w_in = self_p2n[..., 1] * nbr_mask.unsqueeze(1).float()   # (B, P, K)
        msg_out = torch.bmm(w_out, m_recv) / w_out.sum(dim=-1, keepdim=True).clamp_min(1.0)
        msg_in = torch.bmm(w_in, m_feed) / w_in.sum(dim=-1, keepdim=True).clamp_min(1.0)

        delta = self.fuse_mlp(torch.cat([msg_node.unsqueeze(1).expand(-1, n_p, -1), msg_out, msg_in], dim=-1))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_self, delta], dim=-1)))
        h_out = self.out_norm(h_self + gate * delta) * self_pm.unsqueeze(-1).float()
        return h_out, self_attn, alpha


class Ft3GnnActor(nn.Module):
    def __init__(self, *, directional: bool = True, hidden_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.directional = bool(directional)
        self.backbone = (
            DirectionalGnnBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
            if self.directional
            else LegacyGnnBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
        )
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _, _ = self.backbone(obs)
        return self.head(h).squeeze(-1)

    def forward_with_attn(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, self_attn, nbr_alpha = self.backbone(obs, need_weights=True)
        return self.head(h).squeeze(-1), self_attn, nbr_alpha


class Ft3GnnCritic(nn.Module):
    def __init__(
        self,
        *,
        directional: bool = True,
        hidden_dim: int = 64,
        num_heads: int = 4,
        ctde_critic: bool = False,
        use_popart: bool = True,
    ):
        super().__init__()
        self.directional = bool(directional)
        self.backbone = (
            DirectionalGnnBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
            if self.directional
            else LegacyGnnBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
        )
        self.trunk = _CriticTrunk(hidden_dim * 2, hidden_dim, ctde_critic=ctde_critic, use_popart=use_popart)

    @property
    def popart(self) -> PopArtValueHead:
        return self.trunk.popart

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _, _ = self.backbone(obs)
        return self.trunk(_masked_pool_phases(h, obs["self_phase_mask"].bool()), obs)

    def forward_normalized(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        h, _, _ = self.backbone(obs)
        return self.trunk.forward_normalized(_masked_pool_phases(h, obs["self_phase_mask"].bool()), obs)


# ----------------------------------------------------------------------------- B_ext: CoLight External Baseline (Wei et al., CIKM 2019)
class CoLightBackbone(nn.Module):
    """Authentic CoLight node-level Multi-Head Graph Attention (fixed node vector, no phase-card equivariance)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        scale: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        sc = scale if scale is not None else load_eq12un_mlp_scale()
        self.register_buffer("mean", torch.as_tensor(sc["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(sc["std"], dtype=torch.float32))
        self.node_embed = nn.Sequential(
            nn.Linear(COLIGHT_NODE_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gat = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x_self = (obs["obs"] - self.mean) / self.std                      # (B, 68)
        x_nbr = (obs["nbr_obs"] - self.mean) / self.std                   # (B, K, 68)
        nbr_mask = obs["nbr_mask"].bool()                                 # (B, K)

        h_self = self.node_embed(x_self).unsqueeze(1)                     # (B, 1, H)
        h_nbr = self.node_embed(x_nbr) * nbr_mask.unsqueeze(-1).float()   # (B, K, H)

        # CoLight attends over [self, neighbor_1, ..., neighbor_K] with key_padding_mask on invalid neighbors
        kv = torch.cat([h_self, h_nbr], dim=1)                            # (B, 1+K, H)
        self_valid = torch.ones((x_self.shape[0], 1), dtype=torch.bool, device=x_self.device)
        kpm = ~torch.cat([self_valid, nbr_mask], dim=1)                   # (B, 1+K), False=keep
        attn_out, _ = self.gat(h_self, kv, kv, key_padding_mask=kpm, need_weights=False)
        h = self.norm1(h_self.squeeze(1) + attn_out.squeeze(1))
        return self.norm2(h + self.ffn(h))


class CoLightActor(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_heads: int = 4, max_phases: int = MAX_PHASES):
        super().__init__()
        self.max_phases = int(max_phases)
        self.backbone = CoLightBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
        self.head = nn.Linear(hidden_dim, 4)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        logits4 = self.head(self.backbone(obs))
        if self.max_phases == 4:
            return logits4
        pad = torch.zeros((logits4.shape[0], self.max_phases - 4), dtype=logits4.dtype, device=logits4.device)
        return torch.cat([logits4, pad], dim=-1)


class CoLightCritic(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_heads: int = 4, *, ctde_critic: bool = False, use_popart: bool = True):
        super().__init__()
        self.backbone = CoLightBackbone(hidden_dim=hidden_dim, num_heads=num_heads)
        self.trunk = _CriticTrunk(hidden_dim, hidden_dim, ctde_critic=ctde_critic, use_popart=use_popart)

    @property
    def popart(self) -> PopArtValueHead:
        return self.trunk.popart

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.trunk(self.backbone(obs), obs)

    def forward_normalized(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.trunk.forward_normalized(self.backbone(obs), obs)


# ----------------------------------------------------------------------------- Factory
def build_ft3_actor_critic(
    arch: str,
    *,
    hidden_dim: int = 64,
    num_heads: int = 4,
    ctde_critic: bool = False,
    use_popart: bool = True,
) -> tuple[nn.Module, nn.Module]:
    if arch == "mlp":
        return (
            Ft3MlpActor(hidden_dim=hidden_dim),
            Ft3MlpCritic(hidden_dim=hidden_dim, ctde_critic=ctde_critic, use_popart=use_popart),
        )
    if arch == "attn":
        return (
            Ft3AttentionActor(hidden_dim=hidden_dim, num_heads=num_heads),
            Ft3AttentionCritic(hidden_dim=hidden_dim, num_heads=num_heads, ctde_critic=ctde_critic, use_popart=use_popart),
        )
    if arch == "gnn_legacy":
        return (
            Ft3GnnActor(directional=False, hidden_dim=hidden_dim, num_heads=num_heads),
            Ft3GnnCritic(directional=False, hidden_dim=hidden_dim, num_heads=num_heads, ctde_critic=ctde_critic, use_popart=use_popart),
        )
    if arch == "dir_gnn":
        return (
            Ft3GnnActor(directional=True, hidden_dim=hidden_dim, num_heads=num_heads),
            Ft3GnnCritic(directional=True, hidden_dim=hidden_dim, num_heads=num_heads, ctde_critic=ctde_critic, use_popart=use_popart),
        )
    if arch == "colight":
        return (
            CoLightActor(hidden_dim=hidden_dim, num_heads=num_heads),
            CoLightCritic(hidden_dim=hidden_dim, num_heads=num_heads, ctde_critic=ctde_critic, use_popart=use_popart),
        )
    raise ValueError(f"Unknown FT3 architecture: {arch!r} (expected one of {ARCHS})")


def param_count(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)
