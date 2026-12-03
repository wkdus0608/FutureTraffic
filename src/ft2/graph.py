"""Topology-agnostic arterial road graph extractor for Neighbor GNN & corridor analysis.

Automatically derives 1-hop directed road links between any active subset of signalized
intersections directly from the SUMO network and eq12_common.Layout objects—no hardcoded
intersection IDs or compass directions.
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

EDGE_DIM = 4  # [dist_norm, is_upstream_j_to_i, is_downstream_i_to_j, lane_cap_norm]
MAX_NEIGHBORS = 4
MAX_LINK_DIST_M = 800.0


def protected_pairs_by_phase(lay: ec.Layout) -> list[list[tuple[str, str]]]:
    """Return protected-green ('G') (from_edge, to_edge) pairs for each phase k."""
    out: list[list[tuple[str, str]]] = [[] for _ in range(lay.n)]
    for pair, info in lay.pairs.items():
        links = info["links"]
        for k, g in enumerate(lay.greens):
            if any(g[idx] == "G" for idx in links):
                out[k].append(pair)
    return out


@dataclass(frozen=True)
class DirectedLink:
    src: str
    dst: str
    dist_m: float
    src_out_edges: tuple[str, ...]
    dst_in_legs: tuple[str, ...]
    lanes: int


@dataclass
class RoadGraph:
    """Ego-graph topology for a set of active controlled intersections."""

    active_tls: tuple[str, ...]
    directed: dict[tuple[str, str], DirectedLink]
    neighbors: dict[str, tuple[str, ...]]
    edge_feats: dict[str, np.ndarray]        # tls -> (K, EDGE_DIM)
    phase_to_nbr: dict[str, np.ndarray]      # tls -> (P, K, 2) [feeds_into_k, receives_from_k]

    def max_degree(self) -> int:
        return max((len(v) for v in self.neighbors.values()), default=0)


def extract_directed_links(
    net,
    lays: dict[str, ec.Layout],
    active_tls: tuple[str, ...] | list[str] | None = None,
    max_dist_m: float = MAX_LINK_DIST_M,
) -> dict[tuple[str, str], DirectedLink]:
    """Trace main arterial continuations ('s', 'L', 'R') from every active TLS outgoing edge."""
    active = tuple(sorted(active_tls)) if active_tls is not None else tuple(sorted(lays))
    active_set = set(active)
    in_edge_owner = {
        lays[tls].in_edge[leg]: (tls, leg)
        for tls in active
        for leg in lays[tls].legs
    }

    raw: dict[tuple[str, str], dict] = {}
    for u in active:
        lay_u = lays[u]
        out_edges = sorted({to_e for _, to_e in lay_u.pairs})
        for oe in out_edges:
            cur = net.getEdge(oe)
            dist = 0.0
            visited = {oe}
            lanes = int(cur.getLaneNumber())
            while True:
                eid = cur.getID()
                dist += float(cur.getLength())
                if eid in in_edge_owner:
                    v, v_leg = in_edge_owner[eid]
                    if v != u and v in active_set:
                        rec = raw.setdefault(
                            (u, v),
                            {"dist_m": dist, "u_out": set(), "v_legs": set(), "lanes": lanes},
                        )
                        rec["dist_m"] = min(rec["dist_m"], dist)
                        rec["u_out"].add(oe)
                        rec["v_legs"].add(v_leg)
                        rec["lanes"] = max(rec["lanes"], int(cur.getLaneNumber()))
                    break
                if dist > max_dist_m or cur.getToNode().getType() == "traffic_light":
                    break
                cand = [
                    c.getTo()
                    for conns in cur.getOutgoing().values()
                    for c in conns
                    if c.getDirection() in ("s", "L", "R")
                    and c.getTo().getFunction() != "internal"
                    and c.getTo().getID() not in visited
                ]
                if not cand:
                    break
                cur = max(cand, key=lambda e: (e.getLaneNumber(), e.getSpeed()))
                visited.add(cur.getID())

    return {
        (u, v): DirectedLink(
            src=u,
            dst=v,
            dist_m=float(info["dist_m"]),
            src_out_edges=tuple(sorted(info["u_out"])),
            dst_in_legs=tuple(sorted(info["v_legs"])),
            lanes=int(info["lanes"]),
        )
        for (u, v), info in raw.items()
    }


def build_road_graph(
    net,
    lays: dict[str, ec.Layout],
    active_tls: tuple[str, ...] | list[str] | None = None,
    max_neighbors: int = MAX_NEIGHBORS,
    max_dist_m: float = MAX_LINK_DIST_M,
) -> RoadGraph:
    """Build ego-graph adjacency, edge features, and phase-to-neighbor incidence matrices."""
    active = tuple(sorted(active_tls)) if active_tls is not None else tuple(sorted(lays))
    directed = extract_directed_links(net, lays, active_tls=active, max_dist_m=max_dist_m)

    neighbors: dict[str, tuple[str, ...]] = {}
    edge_feats: dict[str, np.ndarray] = {}
    phase_to_nbr: dict[str, np.ndarray] = {}

    for u in active:
        lay_u = lays[u]
        served_u = protected_pairs_by_phase(lay_u)
        phase_out_edges = [{to_e for _, to_e in pairs} for pairs in served_u]
        phase_in_legs = [
            {lay_u.leg_of_in[fr_e] for fr_e, _ in pairs if fr_e in lay_u.leg_of_in}
            for pairs in served_u
        ]

        # Collect undirected 1-hop neighbors sorted by shortest physical link distance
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
        p2n = np.zeros((lay_u.n, max_neighbors, 2), dtype=np.float32)
        for k, nb in enumerate(chosen):
            link_out = directed.get((u, nb))
            link_in = directed.get((nb, u))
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

            for p in range(lay_u.n):
                if link_out is not None and (phase_out_edges[p] & set(link_out.src_out_edges)):
                    p2n[p, k, 0] = 1.0  # phase p feeds traffic into neighbor k
                if link_in is not None and (phase_in_legs[p] & set(link_in.dst_in_legs)):
                    p2n[p, k, 1] = 1.0  # phase p receives traffic from neighbor k

        edge_feats[u] = ef
        phase_to_nbr[u] = p2n

    return RoadGraph(
        active_tls=active,
        directed=directed,
        neighbors=neighbors,
        edge_feats=edge_feats,
        phase_to_nbr=phase_to_nbr,
    )


@functools.lru_cache(maxsize=16)
def cached_road_graph(active_tls: tuple[str, ...], max_neighbors: int = MAX_NEIGHBORS) -> RoadGraph:
    return build_road_graph(ec._sumo_net(), ec.layouts(), active_tls=active_tls, max_neighbors=max_neighbors)
