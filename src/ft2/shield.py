"""Dynamic All-Red Clearance Safety Shield for Phase 2 (Step 2+).

Based directly on Step 0 PET & collision audit findings:
- 64.7% of Method 2 non-blocked PET<1 events and its sole PET<0 (-0.18s) concentrated on tight
  clearing transitions (`204920 0>3`, `cluster 3>0`, `204822 0>3`).
- Instead of inflating static all-red globally (which wastes delay on every empty transition),
  this shield checks ONLY the exact internal junction edges belonging to clearing links (`G -> r`)
  at the moment green is scheduled to start (`t == switch_at`).
- If any vehicle is actively moving (`n_veh - n_halting > 0`) inside the clearing box, all-red is
  dynamically extended by +1s (capped at `max_extra_s = 3s` to protect pedestrian/vehicle deadlines).
- Before extending by +1s, `can_extend_all_red_safely()` checks `eq12_common.ped_late(lay, t + 1, cur, target, served) <= 0.0`
  so the shield NEVER makes a pedestrian crosswalk max-wait deadline infeasible (`ped_infeasible == 0` guaranteed).
- Permanently halted/gridlocked vehicles (`n_veh == n_halting`) do NOT trigger extension so spillback
  never deadlocks the intersection.
"""
from __future__ import annotations

import functools
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

CLEARANCE_SHIELD_MAX_EXTRA_S = 3


def build_clearing_internal_edges(
    net_path: Path,
    lays: dict[str, ec.Layout],
) -> dict[str, dict[tuple[int, int], tuple[str, ...]]]:
    """Map tls -> (from_phase, to_phase) -> tuple of internal edge IDs for protected clearing links (G -> r)."""
    root = ET.parse(net_path).getroot()
    internal_next: dict[tuple[str, str], str] = {}
    for c in root.iter("connection"):
        if c.get("from", "").startswith(":") and c.get("via"):
            internal_next[(c.get("from"), c.get("fromLane"))] = c.get("via")

    link_internal: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for c in root.iter("connection"):
        tls = c.get("tl")
        if not tls or tls not in lays:
            continue
        idx = int(c.get("linkIndex"))
        via = c.get("via")
        while via:
            edge_id, lane_idx = via.rsplit("_", 1)
            link_internal[tls][idx].add(edge_id)
            via = internal_next.get((edge_id, lane_idx))

    out: dict[str, dict[tuple[int, int], tuple[str, ...]]] = {}
    for tls, lay in lays.items():
        trans: dict[tuple[int, int], tuple[str, ...]] = {}
        for i in range(lay.n):
            for j in range(lay.n):
                if i == j:
                    continue
                gi, gj = lay.greens[i], lay.greens[j]
                edges: set[str] = set()
                for idx, (a, b) in enumerate(zip(gi, gj)):
                    if a == "G" and b == "r":
                        edges |= link_internal[tls][idx]
                trans[(i, j)] = tuple(sorted(edges))
        out[tls] = trans
    return out


@functools.lru_cache(maxsize=4)
def cached_clearing_edges() -> dict[str, dict[tuple[int, int], tuple[str, ...]]]:
    return build_clearing_internal_edges(ec._network_path(), ec.layouts())


def count_moving_clearing_vehicles(
    conn,
    clearing_edges: tuple[str, ...],
) -> int:
    """Count actively moving (non-halted) vehicles inside the clearing internal junction edges."""
    if not clearing_edges:
        return 0
    raw = getattr(conn, "_conn", conn)
    moving = 0
    for eid in clearing_edges:
        n_veh = int(raw.edge.getLastStepVehicleNumber(eid))
        if n_veh <= 0:
            continue
        n_halt = int(raw.edge.getLastStepHaltingNumber(eid))
        if n_veh > n_halt:
            moving += n_veh - n_halt
    return moving


def can_extend_all_red_safely(
    lay: ec.Layout,
    t: int,
    prev_phase: int,
    target_phase: int,
    served: list[float],
) -> bool:
    """Return True iff delaying `target_phase` green start from `t` to `t + 1` keeps all crosswalks feasible."""
    if not lay.crosswalks or not served:
        return True
    return ec.ped_late(lay, float(t + 1), int(prev_phase), int(target_phase), served) <= 0.0
