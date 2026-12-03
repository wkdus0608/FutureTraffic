"""Downstream link monitoring (spillback / occupancy / halting) without modifying eq12_common.

Shared by both Step 0 (Max-Pressure baseline) and Step 1 (Phase-Centric Attention downstream features).
Uses TraCI edge subscriptions for minimal overhead.
"""
from __future__ import annotations

import contextlib
import functools
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

DOWNSTREAM_M = 100.0


def build_downstream_chains(net, lays: dict[str, ec.Layout], max_m: float = DOWNSTREAM_M) -> dict[str, list[str]]:
    """For every outgoing edge `to_edge` of controlled intersections, trace straight downstream up to `max_m`.

    Stops before crossing the next signalized intersection (traffic_light node) so downstream spillback
    strictly measures storage space directly past this intersection.
    """
    out_edges = sorted({to_e for lay in lays.values() for (_, to_e) in lay.pairs})
    chains: dict[str, list[str]] = {}
    for eid in out_edges:
        edge = net.getEdge(eid)
        chain = [eid]
        length = float(edge.getLength())
        cur = edge
        while length < max_m:
            to_node = cur.getToNode()
            if to_node is not None and to_node.getType() == "traffic_light":
                break
            nxt = [
                c.getTo()
                for conns in cur.getOutgoing().values()
                for c in conns
                if c.getDirection() == "s" and c.getTo().getFunction() != "internal"
            ]
            if not nxt or nxt[0].getID() in chain:
                break
            cur = nxt[0]
            chain.append(cur.getID())
            length += float(cur.getLength())
        chains[eid] = chain
    return chains


@functools.lru_cache(maxsize=4)
def cached_edge_lengths(max_m: float = DOWNSTREAM_M) -> tuple[dict[str, list[str]], dict[str, float]]:
    net = ec._sumo_net()
    lays = ec.layouts()
    chains = build_downstream_chains(net, lays, max_m=max_m)
    all_edges = {e for ch in chains.values() for e in ch}
    lengths = {e: float(net.getEdge(e).getLength()) for e in all_edges}
    return chains, lengths


class DownstreamMeter(ec.Meter):
    """eq12_common.Meter subclass that also tracks downstream halting count and length-weighted occupancy."""

    def __init__(self, lays: dict[str, ec.Layout], route_file: Path, h0: float, h1: float,
                 keep_records: bool = True, max_m: float = DOWNSTREAM_M):
        super().__init__(lays, route_file, h0, h1, keep_records=keep_records)
        net = ec._sumo_net()
        self.ds_chains = build_downstream_chains(net, lays, max_m=max_m)
        self._ds_edges = sorted({e for ch in self.ds_chains.values() for e in ch})
        self._ds_edge_len = {e: max(1.0, float(net.getEdge(e).getLength())) for e in self._ds_edges}
        self._ds_subscribed = False
        self._ds_vars = (
            self.tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
            self.tc.LAST_STEP_OCCUPANCY,
            self.tc.LAST_STEP_VEHICLE_NUMBER,
        )
        self.ds_halting: dict[str, int] = dict.fromkeys(self.ds_chains, 0)
        self.ds_occupancy: dict[str, float] = dict.fromkeys(self.ds_chains, 0.0)
        self.ds_vehicles: dict[str, int] = dict.fromkeys(self.ds_chains, 0)

    def tick(self, conn, t: int) -> None:
        super().tick(conn, t)
        raw = getattr(conn, "_conn", conn)
        if not self._ds_subscribed:
            for eid in self._ds_edges:
                raw.edge.subscribe(eid, self._ds_vars)
            self._ds_subscribed = True
        edge_res = raw.edge.getAllSubscriptionResults()
        tc = self.tc
        halting: dict[str, int] = {}
        occ: dict[str, float] = {}
        vehs: dict[str, int] = {}
        for root_e, chain in self.ds_chains.items():
            h_sum = 0
            v_sum = 0
            occ_num = 0.0
            len_den = 0.0
            for eid in chain:
                vals = edge_res.get(eid)
                elen = self._ds_edge_len[eid]
                len_den += elen
                if vals:
                    h_sum += int(vals.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0))
                    v_sum += int(vals.get(tc.LAST_STEP_VEHICLE_NUMBER, 0))
                    # SUMO edge occupancy is in [0, 1] (or sometimes slightly >1 with sub-lane overlap); clamp cleanly
                    occ_num += min(1.0, max(0.0, float(vals.get(tc.LAST_STEP_OCCUPANCY, 0.0)))) * elen
            halting[root_e] = h_sum
            vehs[root_e] = v_sum
            occ[root_e] = occ_num / len_den if len_den > 0 else 0.0
        self.ds_halting = halting
        self.ds_occupancy = occ
        self.ds_vehicles = vehs


@contextlib.contextmanager
def with_downstream_meter(max_m: float = DOWNSTREAM_M):
    """Temporarily replace eq12_common.Meter with DownstreamMeter for run_window."""
    orig = ec.Meter

    class _BoundDownstreamMeter(DownstreamMeter):
        def __init__(self, lays, route_file, h0, h1, keep_records=True):
            super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)

    ec.Meter = _BoundDownstreamMeter
    try:
        yield
    finally:
        ec.Meter = orig
