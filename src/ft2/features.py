"""Permutation-equivariant Phase-Card features (P x 24) and 1-hop Ego-Graph builder.

Key design properties:
- Zero intersection IDs, zero hardcoded phase-index assumptions, zero compass-leg assumptions.
- Permuting the phase ordering of any intersection permutes the output Phase-Card rows identically.
- Works for arbitrary phase counts P >= 2 (e.g., 3-phase T-junctions, 4-phase, 5-phase).
- Incorporates Step 0 findings: normalized downstream 100m occupancy (mean & max) and halting count
  as learnable input features rather than rigid 1:1 Max-Pressure subtraction.
- Uses bounded log1p + relative share normalization to handle 4x volume variation without external scalers.
"""
from __future__ import annotations

import functools
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.graph import EDGE_DIM, MAX_NEIGHBORS, RoadGraph, protected_pairs_by_phase  # noqa: E402

PHASE_DIM = 24
PHASE_FEATURE_NAMES = (
    "prot_total_log",       # 0: log1p(total upstream+pending vehicles on protected 'G' moves) / 3
    "prot_halted_log",      # 1: log1p(halted+pending vehicles on protected 'G' moves) / 3
    "prot_halted_share",    # 2: scale-invariant share of intersection's total halted queue
    "prot_left_halted_log", # 3: log1p(protected left/U-turn halted) / 3
    "prot_thru_halted_log", # 4: log1p(protected straight halted) / 3
    "dist_0_75_log",        # 5: moving vehicles 0..75m from stop line
    "dist_75_150_log",      # 6: moving vehicles 75..150m
    "dist_150_225_log",     # 7: moving vehicles 150..225m
    "dist_225_300_log",     # 8: moving vehicles >=225m
    "pending_log",          # 9: not-yet-inserted vehicles waiting to enter
    "long_wait_log",        # 10: vehicles waiting >= 50% of vehicle_max_wait
    "max_wait_ratio",       # 11: max vehicle wait in phase / vehicle_max_wait (clamped 2.0)
    "lane_cap_norm",        # 12: protected lane count / 4.0 (clamped 2.0)
    "ds_occ_mean",          # 13: mean downstream 100m occupancy [0, 1] across outgoing edges
    "ds_occ_max",           # 14: max downstream 100m occupancy [0, 1] (single-branch spillback)
    "ds_halted_log",        # 15: log1p(downstream 100m halted vehicles) / 3
    "is_current",           # 16: 1.0 if phase == cur else 0.0
    "is_allowed",           # 17: 1.0 if phase in allowed else 0.0
    "time_since_end",       # 18: min(2.0, (t - last_end[p]) / 300) if p != cur else 0.0
    "cur_elapsed_ratio",    # 19: min(2.0, (t - since) / MAX_GREEN_S) if p == cur else 0.0
    "switch_intergreen",    # 20: 0.0 if p == cur else (yellow + all_red(cur->p)) / 10.0
    "ped_urgency",          # 21: max crosswalk urgency among crosswalks opened by phase p
    "tod_sin",              # 22: sin(2*pi * time_of_day / 86400)
    "tod_cos",              # 23: cos(2*pi * time_of_day / 86400)
)
assert len(PHASE_FEATURE_NAMES) == PHASE_DIM


@dataclass(frozen=True)
class PhaseSpec:
    """Precomputed static phase-to-movement, outgoing-edge, and crosswalk mapping for one Layout."""

    n_phases: int
    protected_by_lm: dict[tuple[str, str], tuple[int, ...]]
    out_edges_by_phase: tuple[tuple[str, ...], ...]
    lane_cap_norm: tuple[float, ...]
    crosswalks_by_phase: tuple[tuple[int, ...], ...]


def build_phase_spec(lay: ec.Layout, net=None) -> PhaseSpec:
    served = protected_pairs_by_phase(lay)
    by_lm: dict[tuple[str, str], set[int]] = defaultdict(set)
    for k, pairs in enumerate(served):
        for fr, _to in pairs:
            leg = lay.leg_of_in.get(fr)
            if leg is not None:
                by_lm[(leg, lay.pairs[(fr, _to)]["move"])].add(k)

    out_edges = tuple(tuple(sorted({to_e for _, to_e in pairs})) for pairs in served)

    # Geometric capacity: count unique incoming lanes serving protected 'G' links in phase k
    sumo_net = net if net is not None else ec._sumo_net()
    tls_obj = sumo_net.getTLS(lay.tls)
    link_to_inlane: dict[int, str] = {}
    for in_lane, _out_lane, link_idx in tls_obj.getConnections():
        link_to_inlane[int(link_idx)] = in_lane.getID()

    lane_caps = []
    for k, g in enumerate(lay.greens):
        prot_lanes = {link_to_inlane[idx] for idx, ch in enumerate(g) if ch == "G" and idx in link_to_inlane}
        lane_caps.append(min(2.0, len(prot_lanes) / 4.0))

    cws = tuple(
        tuple(c_idx for c_idx, (phases, _mw, _legs) in enumerate(lay.crosswalks) if k in phases)
        for k in range(lay.n)
    )
    return PhaseSpec(
        n_phases=lay.n,
        protected_by_lm={lm: tuple(sorted(ks)) for lm, ks in by_lm.items()},
        out_edges_by_phase=out_edges,
        lane_cap_norm=tuple(lane_caps),
        crosswalks_by_phase=cws,
    )


@functools.lru_cache(maxsize=64)
def phase_spec_of(tls: str) -> PhaseSpec:
    return build_phase_spec(ec.layout(tls))


def _log_norm(x: float) -> float:
    return math.log1p(max(0.0, x)) / 3.0


def extract_phase_cards(
    lay: ec.Layout,
    meter: ec.Meter,
    sig: ec.Signal,
    t: int,
    tod_s: float,
    allowed: list[int] | tuple[int, ...],
    spec: PhaseSpec | None = None,
) -> np.ndarray:
    """Build permutation-equivariant Phase-Card tensor of shape (P, PHASE_DIM)."""
    sp = spec if spec is not None else phase_spec_of(lay.tls)
    n = lay.n
    mw = float(lay.vehicle_max_wait or 0.0)
    long_wait = mw * ec.LONG_WAIT_FRACTION if mw > 0 else math.inf

    total = [0] * n
    halted = [0] * n
    left_halted = [0] * n
    thru_halted = [0] * n
    dist_bins = [[0, 0, 0, 0] for _ in range(n)]
    pending = [0] * n
    n_long = [0] * n
    max_wait = [0.0] * n

    for leg, move, dist, is_halted, wait, _greens in meter.now_in.get(lay.tls, ()):
        ks = sp.protected_by_lm.get((leg, move), ())
        if not ks:
            continue
        b = 0 if dist <= ec.DIST_BINS_M[0] else (1 if dist <= ec.DIST_BINS_M[1] else (2 if dist <= ec.DIST_BINS_M[2] else 3))
        for k in ks:
            total[k] += 1
            if is_halted:
                halted[k] += 1
                if move == "l":
                    left_halted[k] += 1
                elif move == "s":
                    thru_halted[k] += 1
            else:
                dist_bins[k][b] += 1
            if wait >= long_wait:
                n_long[k] += 1
            if wait > max_wait[k]:
                max_wait[k] = wait

    for _leg, wait, greens in meter.pending.get(lay.tls, ()):
        # Skip permissive all-phase right-turns when assigning pending vehicles to specific phase cards
        if not greens or len(greens) >= n:
            continue
        for k in greens:
            total[k] += 1
            halted[k] += 1
            pending[k] += 1
            if wait >= long_wait:
                n_long[k] += 1
            if wait > max_wait[k]:
                max_wait[k] = wait

    tot_halted_all = float(sum(halted)) + 1.0
    ds_occ_map = getattr(meter, "ds_occupancy", {})
    ds_halt_map = getattr(meter, "ds_halting", {})

    # Handle active green vs mid-transition safely
    cur = int(sig.target) if (sig.switch_at is not None and sig.target is not None) else (int(sig.cur) if sig.cur is not None else 0)
    el = 0.0 if (sig.switch_at is not None or sig.since is None) else float(max(0, t - sig.since))
    allowed_set = set(int(a) for a in allowed)
    served = sig.served_now(t) if sig.served else [float(t)] * len(lay.crosswalks)

    ang = 2.0 * math.pi * (tod_s % 86400.0) / 86400.0
    sin_tod = math.sin(ang)
    cos_tod = math.cos(ang)

    cards = np.zeros((n, PHASE_DIM), dtype=np.float32)
    for k in range(n):
        outs = sp.out_edges_by_phase[k]
        if outs:
            occs = [float(ds_occ_map.get(e, 0.0)) for e in outs]
            ds_occ_mean = sum(occs) / len(occs)
            ds_occ_max = max(occs)
            ds_halt = sum(int(ds_halt_map.get(e, 0)) for e in outs)
        else:
            ds_occ_mean = 0.0
            ds_occ_max = 0.0
            ds_halt = 0

        # Crosswalk urgency: 1 - (max_wait - elapsed) / max_wait = elapsed / max_wait (0 = just served, 1 = deadline!)
        if sp.crosswalks_by_phase[k]:
            urg = max(
                (t - served[c_idx]) / max(1.0, lay.crosswalks[c_idx][1])
                for c_idx in sp.crosswalks_by_phase[k]
            )
            ped_urg = max(0.0, min(2.0, urg))
        else:
            ped_urg = 0.0

        last_end_k = sig.last_end[k] if k < len(sig.last_end) else float(t)
        is_cur = 1.0 if k == cur else 0.0
        cards[k, 0] = _log_norm(total[k])
        cards[k, 1] = _log_norm(halted[k])
        cards[k, 2] = halted[k] / tot_halted_all
        cards[k, 3] = _log_norm(left_halted[k])
        cards[k, 4] = _log_norm(thru_halted[k])
        cards[k, 5] = _log_norm(dist_bins[k][0])
        cards[k, 6] = _log_norm(dist_bins[k][1])
        cards[k, 7] = _log_norm(dist_bins[k][2])
        cards[k, 8] = _log_norm(dist_bins[k][3])
        cards[k, 9] = _log_norm(pending[k])
        cards[k, 10] = _log_norm(n_long[k])
        cards[k, 11] = min(2.0, max_wait[k] / mw) if mw > 0 else 0.0
        cards[k, 12] = sp.lane_cap_norm[k]
        cards[k, 13] = min(1.0, max(0.0, ds_occ_mean))
        cards[k, 14] = min(1.0, max(0.0, ds_occ_max))
        cards[k, 15] = _log_norm(ds_halt)
        cards[k, 16] = is_cur
        cards[k, 17] = 1.0 if k in allowed_set else 0.0
        cards[k, 18] = 0.0 if k == cur else min(2.0, max(0.0, (t - last_end_k) / ec.TIME_SCALE_S))
        cards[k, 19] = min(2.0, el / ec.MAX_GREEN_S) if k == cur else 0.0
        cards[k, 20] = 0.0 if k == cur else float(lay.intergreen(cur, k)) / 10.0
        cards[k, 21] = ped_urg
        cards[k, 22] = sin_tod
        cards[k, 23] = cos_tod
    return cards


def _neighbor_allowed_safe(sig_nb: ec.Signal, t: int) -> list[int]:
    """Read neighbor's currently feasible actions without mutating its logs/state."""
    if sig_nb.cur is None:
        return []
    if sig_nb.switch_at is not None and sig_nb.target is not None:
        return [int(sig_nb.target)]
    log_copy, served_copy = sig_nb.log.copy(), list(sig_nb.served)
    try:
        opts, _ = sig_nb.allowed(t, max(0, t - int(sig_nb.since)))
        return opts
    finally:
        sig_nb.log, sig_nb.served = log_copy, served_copy


def extract_ego_graph(
    tls: str,
    sigs: dict[str, ec.Signal],
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    t: int,
    tod_s: float,
    allowed: list[int] | tuple[int, ...],
    graph: RoadGraph,
    specs: dict[str, PhaseSpec] | None = None,
    max_neighbors: int = MAX_NEIGHBORS,
) -> dict[str, np.ndarray]:
    """Build a self-contained 1-hop ego-graph snapshot for intersection `tls` at second `t`."""
    sp_self = specs[tls] if specs is not None else phase_spec_of(tls)
    self_cards = extract_phase_cards(lays[tls], meter, sigs[tls], t, tod_s, allowed, spec=sp_self)
    n_phases = self_cards.shape[0]

    nbr_cards = np.zeros((max_neighbors, n_phases, PHASE_DIM), dtype=np.float32)
    nbr_mask = np.zeros((max_neighbors,), dtype=bool)
    nbr_edge = graph.edge_feats.get(tls, np.zeros((max_neighbors, EDGE_DIM), dtype=np.float32)).copy()
    phase_to_nbr = graph.phase_to_nbr.get(tls, np.zeros((n_phases, max_neighbors, 2), dtype=np.float32)).copy()

    for k, nb in enumerate(graph.neighbors.get(tls, ())):
        if k >= max_neighbors:
            break
        sig_nb = sigs.get(nb)
        if sig_nb is None or sig_nb.cur is None:
            continue
        nb_allowed = _neighbor_allowed_safe(sig_nb, t)
        sp_nb = specs[nb] if specs is not None else phase_spec_of(nb)
        cards_nb = extract_phase_cards(lays[nb], meter, sig_nb, t, tod_s, nb_allowed, spec=sp_nb)
        # Support neighbor with different phase count gracefully (pad/truncate if ever needed in future cities)
        p_copy = min(n_phases, cards_nb.shape[0])
        nbr_cards[k, :p_copy, :] = cards_nb[:p_copy, :]
        nbr_mask[k] = True

    return {
        "self_cards": self_cards,
        "nbr_cards": nbr_cards,
        "nbr_mask": nbr_mask,
        "nbr_edge": nbr_edge,
        "phase_to_nbr": phase_to_nbr,
    }
