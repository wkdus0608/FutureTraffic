"""FT3 Stage 1: Topology-Agnostic Directional Phase-to-Phase Road Graph (Arbitrary P >= 2).

Fixes the two graph limitations found in FT2:
1. Adds `nbr_p2self[u]` of shape `(K_MAX, P_MAX, 2)` encoding WHICH of neighbor k's phases
   discharge traffic INTO `u` (`feeds_self`) and WHICH receive traffic FROM `u` (`receives_from_self`).
   This resolves FT2 GNN's mathematical blindness to neighbor green-wave direction.
2. Pads all phase matrices cleanly to `MAX_PHASES = 6` alongside boolean masks so heterogeneous
   intersections (3-phase T-junctions, 4-phase, 5-phase, 6-phase) work in the same graph & batch.
"""
from __future__ import annotations

import functools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.graph import (  # noqa: E402
    EDGE_DIM,
    MAX_LINK_DIST_M,
    MAX_NEIGHBORS,
    DirectedLink,
    extract_directed_links,
    protected_pairs_by_phase,
)

MAX_PHASES = 6  # Supports 2-, 3-, 4-, 5-, and 6-phase intersections seamlessly


@dataclass
class DirectionalRoadGraph:
    """1-hop directional ego-graph with both self->neighbor and neighbor->self phase incidence."""

    active_tls: tuple[str, ...]
    directed: dict[tuple[str, str], DirectedLink]
    neighbors: dict[str, tuple[str, ...]]
    two_hop_neighbors: dict[str, tuple[str, ...]]
    edge_feats: dict[str, np.ndarray]        # tls -> (K_MAX, EDGE_DIM)
    self_p2n: dict[str, np.ndarray]          # tls -> (P_MAX, K_MAX, 2) [self_p feeds k, self_p receives from k]
    nbr_p2self: dict[str, np.ndarray]        # tls -> (K_MAX, P_MAX, 2) [nbr_q feeds self, nbr_q receives from self]
    n_phases: dict[str, int]                 # tls -> actual P_u

    def max_degree(self) -> int:
        return max((len(v) for v in self.neighbors.values()), default=0)


def build_directional_road_graph(
    net,
    lays: dict[str, ec.Layout],
    active_tls: tuple[str, ...] | list[str] | None = None,
    max_neighbors: int = MAX_NEIGHBORS,
    max_phases: int = MAX_PHASES,
    max_dist_m: float = MAX_LINK_DIST_M,
) -> DirectionalRoadGraph:
    """Build 1-hop directional graph including neighbor-phase-to-self incidence (`nbr_p2self`)."""
    active = tuple(sorted(active_tls)) if active_tls is not None else tuple(sorted(lays))
    directed = extract_directed_links(net, lays, active_tls=active, max_dist_m=max_dist_m)

    # Precompute outgoing edges & incoming legs per phase for every active intersection
    phase_out_edges: dict[str, list[set[str]]] = {}
    phase_in_legs: dict[str, list[set[str]]] = {}
    n_phases_map: dict[str, int] = {}
    for u in active:
        lay_u = lays[u]
        if lay_u.n > max_phases:
            raise ValueError(f"{u}: has {lay_u.n} phases > max_phases={max_phases}")
        n_phases_map[u] = int(lay_u.n)
        served_u = protected_pairs_by_phase(lay_u)
        phase_out_edges[u] = [{to_e for _, to_e in pairs} for pairs in served_u]
        phase_in_legs[u] = [
            {lay_u.leg_of_in[fr_e] for fr_e, _ in pairs if fr_e in lay_u.leg_of_in}
            for pairs in served_u
        ]

    neighbors: dict[str, tuple[str, ...]] = {}
    edge_feats: dict[str, np.ndarray] = {}
    self_p2n: dict[str, np.ndarray] = {}
    nbr_p2self: dict[str, np.ndarray] = {}

    for u in active:
        cand_nbrs: list[tuple[float, str]] = []
        nbr_set = {v for (a, v) in directed if a == u} | {a for (a, v) in directed if v == u}
        for nb in nbr_set:
            d_out = directed[(u, nb)].dist_m if (u, nb) in directed else float("inf")
            d_in = directed[(nb, u)].dist_m if (nb, u) in directed else float("inf")
            cand_nbrs.append((min(d_out, d_in), nb))
        cand_nbrs.sort(key=lambda x: (x[0], x[1]))
        chosen = tuple(nb for _, nb in cand_nbrs[:max_neighbors])
        neighbors[u] = chosen

        ef = np.zeros((max_neighbors, EDGE_DIM), dtype=np.float32)
        sp2n = np.zeros((max_phases, max_neighbors, 2), dtype=np.float32)
        np2s = np.zeros((max_neighbors, max_phases, 2), dtype=np.float32)

        for k, nb in enumerate(chosen):
            link_out = directed.get((u, nb))   # u -> nb
            link_in = directed.get((nb, u))    # nb -> u
            dist = min(
                link_out.dist_m if link_out else float("inf"),
                link_in.dist_m if link_in else float("inf"),
            )
            lanes = max(
                link_out.lanes if link_out else 0,
                link_in.lanes if link_in else 0,
            )
            ef[k, 0] = min(2.0, dist / 500.0)
            ef[k, 1] = 1.0 if link_in is not None else 0.0   # nb is upstream of u
            ef[k, 2] = 1.0 if link_out is not None else 0.0  # nb is downstream of u
            ef[k, 3] = min(2.0, lanes / 4.0)

            # Self phases -> neighbor k
            out_set_u = set(link_out.src_out_edges) if link_out is not None else set()
            in_legs_u = set(link_in.dst_in_legs) if link_in is not None else set()
            for p in range(n_phases_map[u]):
                if out_set_u and (phase_out_edges[u][p] & out_set_u):
                    sp2n[p, k, 0] = 1.0  # self phase p feeds traffic into neighbor k
                if in_legs_u and (phase_in_legs[u][p] & in_legs_u):
                    sp2n[p, k, 1] = 1.0  # self phase p receives traffic from neighbor k

            # Neighbor k's phases -> self u (THE KEY DIRECTIONAL SIGNAL!)
            out_set_nb = set(link_in.src_out_edges) if link_in is not None else set()
            in_legs_nb = set(link_out.dst_in_legs) if link_out is not None else set()
            for q in range(n_phases_map[nb]):
                if out_set_nb and (phase_out_edges[nb][q] & out_set_nb):
                    np2s[k, q, 0] = 1.0  # neighbor k's phase q discharges platoon INTO self u
                if in_legs_nb and (phase_in_legs[nb][q] & in_legs_nb):
                    np2s[k, q, 1] = 1.0  # neighbor k's phase q receives/clears traffic FROM self u

        edge_feats[u] = ef
        self_p2n[u] = sp2n
        nbr_p2self[u] = np2s

    # Precompute 2-hop neighbor sets (used for CTDE Critic context without leaking into Actor)
    two_hop: dict[str, tuple[str, ...]] = {}
    for u in active:
        h1 = set(neighbors[u])
        h2 = set(h1)
        for nb in h1:
            h2.update(neighbors.get(nb, ()))
        h2.discard(u)
        two_hop[u] = tuple(sorted(h2))

    return DirectionalRoadGraph(
        active_tls=active,
        directed=directed,
        neighbors=neighbors,
        two_hop_neighbors=two_hop,
        edge_feats=edge_feats,
        self_p2n=self_p2n,
        nbr_p2self=nbr_p2self,
        n_phases=n_phases_map,
    )


@functools.lru_cache(maxsize=16)
def cached_directional_road_graph(
    active_tls: tuple[str, ...],
    max_neighbors: int = MAX_NEIGHBORS,
    max_phases: int = MAX_PHASES,
) -> DirectionalRoadGraph:
    return build_directional_road_graph(
        ec._sumo_net(), ec.layouts(),
        active_tls=active_tls, max_neighbors=max_neighbors, max_phases=max_phases,
    )
