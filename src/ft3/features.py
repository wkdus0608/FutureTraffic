"""FT3 Stage 1: Variable-Phase Masked Phase-Cards, Directional Ego-Graph, CTDE Context, and CoLight Features.

Key improvements over FT2 `ft2/features.py`:
1. Zero truncation / zero unmasked padding bugs: every intersection's phase cards are cleanly padded
   to `MAX_PHASES` (6) with explicit boolean `self_phase_mask` and `nbr_phase_mask`.
2. Includes `nbr_p2self` `(K_MAX, P_MAX, 2)` (`[feeds_self, receives_from_self]`) so Directional-GNN
   knows which neighbor phase discharges into or accepts traffic from the ego intersection.
3. Supports `include_downstream=False` for exact 1-factor ablation (`A1: Attention without downstream`
   vs `A2: Attention + downstream`).
4. Provides compact 8-dim `global_ctx` for Centralized-Training Decentralized-Execution (CTDE) Critic
   (never visible to decentralized Actor).
5. Provides authentic node-level observation tensors for `CoLight` (Wei et al., CIKM 2019) external baseline.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.features import (  # noqa: E402
    PHASE_DIM,
    PhaseSpec,
    _neighbor_allowed_safe,
    extract_phase_cards,
    phase_spec_of,
)
from ft2.graph import EDGE_DIM, MAX_NEIGHBORS  # noqa: E402
from ft3.graph import MAX_PHASES, DirectionalRoadGraph  # noqa: E402

GLOBAL_CTX_DIM = 8
COLIGHT_NODE_DIM = ec.OBS_SIZE  # 68-dim standard fixed-order intersection vector (no IDs)
DOWNSTREAM_CARD_SLICE = slice(13, 16)  # indices 13, 14, 15: ds_occ_mean, ds_occ_max, ds_halted_log


def _log_norm(x: float) -> float:
    return math.log1p(max(0.0, float(x))) / 3.0


def extract_padded_phase_cards(
    lay: ec.Layout,
    meter: ec.Meter,
    sig: ec.Signal,
    t: int,
    tod_s: float,
    allowed: list[int] | tuple[int, ...],
    *,
    spec: PhaseSpec | None = None,
    include_downstream: bool = True,
    max_phases: int = MAX_PHASES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(cards_padded (P_MAX, 24), phase_mask (P_MAX,))` with exact masking for arbitrary P >= 2."""
    raw = extract_phase_cards(lay, meter, sig, t, tod_s, allowed, spec=spec)
    if not include_downstream:
        raw = raw.copy()
        raw[:, DOWNSTREAM_CARD_SLICE] = 0.0
    p = raw.shape[0]
    if p > max_phases:
        raise ValueError(f"{lay.tls}: n_phases={p} exceeds max_phases={max_phases}")
    padded = np.zeros((max_phases, PHASE_DIM), dtype=np.float32)
    mask = np.zeros((max_phases,), dtype=bool)
    padded[:p, :] = raw
    mask[:p] = True
    return padded, mask


def extract_global_context(
    tls: str,
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    graph: DirectionalRoadGraph,
) -> np.ndarray:
    """Build compact 8-dim CTDE Critic context (network & 2-hop congestion summary; hidden from Actor)."""
    active = graph.active_tls
    ds_occ_map = getattr(meter, "ds_occupancy", {})

    tot_halted = 0
    tot_vehs = 0
    tot_pend = 0
    self_halted = 0
    ds_occs: list[float] = []

    h2_set = set(graph.two_hop_neighbors.get(tls, ()))
    h2_halted = 0
    h2_occs: list[float] = []

    for x in active:
        q_x = sum(meter.queue.get(x, {}).values())
        n_x = len(meter.now_in.get(x, ()))
        p_x = len(meter.pending.get(x, ()))
        tot_halted += q_x
        tot_vehs += n_x + p_x
        tot_pend += p_x
        if x == tls:
            self_halted = q_x
        if x in h2_set:
            h2_halted += q_x

        lay_x = lays[x]
        outs_x = {to_e for _, to_e in lay_x.pairs}
        for e in outs_x:
            if e in ds_occ_map:
                v = float(ds_occ_map[e])
                ds_occs.append(v)
                if x in h2_set:
                    h2_occs.append(v)

    n_act = max(1, len(active))
    n_h2 = max(1, len(h2_set))
    ctx = np.array([
        _log_norm(tot_halted / n_act),
        _log_norm(tot_vehs / n_act),
        _log_norm(tot_pend / n_act),
        float(sum(ds_occs) / len(ds_occs)) if ds_occs else 0.0,
        float(max(ds_occs)) if ds_occs else 0.0,
        float(self_halted) / (float(tot_halted) + 1.0),
        _log_norm(h2_halted / n_h2) if h2_set else 0.0,
        float(sum(h2_occs) / len(h2_occs)) if h2_occs else 0.0,
    ], dtype=np.float32)
    return ctx


def extract_ft3_obs(
    arch: str,
    tls: str,
    sigs: dict[str, ec.Signal],
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    t: int,
    allowed: list[int] | tuple[int, ...],
    graph: DirectionalRoadGraph,
    *,
    specs: dict[str, PhaseSpec] | None = None,
    include_downstream: bool = True,
    include_global_ctx: bool = False,
    max_neighbors: int = MAX_NEIGHBORS,
    max_phases: int = MAX_PHASES,
) -> dict[str, np.ndarray]:
    """Unified FT3 observation extractor for all architectures (`mlp`, `attn`, `gnn_legacy`, `dir_gnn`, `colight`)."""
    sig = sigs[tls]
    tod_s = sig.origin + float(t)
    sp_self = specs[tls] if specs is not None else phase_spec_of(tls)

    if arch == "mlp":
        out = {
            "obs": np.asarray(sig.obs(t, list(allowed)), dtype=np.float32),
            "self_phase_mask": np.array([k < lays[tls].n for k in range(max_phases)], dtype=bool),
        }
        if include_global_ctx:
            out["global_ctx"] = extract_global_context(tls, lays, meter, graph)
        return out

    if arch == "colight":
        self_obs = np.asarray(sig.obs(t, list(allowed)), dtype=np.float32)
        nbr_obs = np.zeros((max_neighbors, COLIGHT_NODE_DIM), dtype=np.float32)
        nbr_mask = np.zeros((max_neighbors,), dtype=bool)
        for k, nb in enumerate(graph.neighbors.get(tls, ())):
            if k >= max_neighbors:
                break
            sig_nb = sigs.get(nb)
            if sig_nb is None or sig_nb.cur is None:
                continue
            nb_allowed = _neighbor_allowed_safe(sig_nb, t)
            nbr_obs[k] = np.asarray(sig_nb.obs(t, nb_allowed), dtype=np.float32)
            nbr_mask[k] = True
        out = {
            "obs": self_obs,
            "nbr_obs": nbr_obs,
            "nbr_mask": nbr_mask,
            "self_phase_mask": np.array([k < lays[tls].n for k in range(max_phases)], dtype=bool),
        }
        if include_global_ctx:
            out["global_ctx"] = extract_global_context(tls, lays, meter, graph)
        return out

    self_cards, self_phase_mask = extract_padded_phase_cards(
        lays[tls], meter, sig, t, tod_s, allowed,
        spec=sp_self, include_downstream=include_downstream, max_phases=max_phases,
    )

    if arch == "attn":
        out = {
            "self_cards": self_cards,
            "self_phase_mask": self_phase_mask,
        }
        if include_global_ctx:
            out["global_ctx"] = extract_global_context(tls, lays, meter, graph)
        return out

    if arch in ("gnn_legacy", "dir_gnn"):
        nbr_cards = np.zeros((max_neighbors, max_phases, PHASE_DIM), dtype=np.float32)
        nbr_phase_mask = np.zeros((max_neighbors, max_phases), dtype=bool)
        nbr_mask = np.zeros((max_neighbors,), dtype=bool)
        nbr_edge = graph.edge_feats.get(tls, np.zeros((max_neighbors, EDGE_DIM), dtype=np.float32)).copy()
        self_p2n = graph.self_p2n.get(tls, np.zeros((max_phases, max_neighbors, 2), dtype=np.float32)).copy()
        nbr_p2self = graph.nbr_p2self.get(tls, np.zeros((max_neighbors, max_phases, 2), dtype=np.float32)).copy()

        for k, nb in enumerate(graph.neighbors.get(tls, ())):
            if k >= max_neighbors:
                break
            sig_nb = sigs.get(nb)
            if sig_nb is None or sig_nb.cur is None:
                continue
            nb_allowed = _neighbor_allowed_safe(sig_nb, t)
            sp_nb = specs[nb] if specs is not None else phase_spec_of(nb)
            c_nb, m_nb = extract_padded_phase_cards(
                lays[nb], meter, sig_nb, t, tod_s, nb_allowed,
                spec=sp_nb, include_downstream=include_downstream, max_phases=max_phases,
            )
            nbr_cards[k] = c_nb
            nbr_phase_mask[k] = m_nb
            nbr_mask[k] = True

        out = {
            "self_cards": self_cards,
            "self_phase_mask": self_phase_mask,
            "nbr_cards": nbr_cards,
            "nbr_phase_mask": nbr_phase_mask,
            "nbr_mask": nbr_mask,
            "nbr_edge": nbr_edge,
            "self_p2n": self_p2n,
            "nbr_p2self": nbr_p2self,
        }
        if include_global_ctx:
            out["global_ctx"] = extract_global_context(tls, lays, meter, graph)
        return out

    raise ValueError(f"Unknown FT3 architecture: {arch!r}")
