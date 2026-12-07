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


class CongestionFallbackGuard:
    """Extreme-congestion / deadlock fallback wrapper for any chooser(sig, t, allowed).

    Monitors local intersection saturation at each decision point:
    - Computes total queued (halted + pending) vehicles across all approaches, mean downstream occupancy,
      and the number of legs carrying a long-waiting vehicle (>= 0.85 * vehicle_max_wait).
    - If severe congestion persists for `persist_ticks` consecutive decisions (default 6 ticks ~= 30s),
      switches that intersection smoothly to deterministic cyclic median-green control (`ec.cycle_chooser`,
      strictly inside `allowed` so all min-green / ped / max-green rules remain enforced).
    - Holds fallback for at least `min_hold_s` (120s, ~1 full cycle) and releases back to the primary
      controller once congestion drops below hysteresis release thresholds.
    """

    def __init__(
        self,
        inner_chooser,
        *,
        trigger_queue: int = 36,
        trigger_ds_occ: float = 0.45,
        trigger_wait_ratio: float = 0.85,
        trigger_wait_legs: int = 2,
        persist_ticks: int = 6,
        min_hold_s: int = 120,
        release_queue: int = 22,
        release_ds_occ: float = 0.30,
    ):
        self.inner = inner_chooser
        self.fallback = ec.cycle_chooser(0)
        self.trigger_queue = int(trigger_queue)
        self.trigger_ds_occ = float(trigger_ds_occ)
        self.trigger_wait_ratio = float(trigger_wait_ratio)
        self.trigger_wait_legs = int(trigger_wait_legs)
        self.persist_ticks = int(persist_ticks)
        self.min_hold_s = int(min_hold_s)
        self.release_queue = int(release_queue)
        self.release_ds_occ = float(release_ds_occ)
        self._severe_streak = 0
        self._active = False
        self._activated_at = -10**9

    def _congestion_state(self, sig: ec.Signal) -> tuple[int, float, int]:
        tls = sig.lay.tls
        meter = sig.meter
        if meter is None:
            return 0, 0.0, 0
        tot_q = int(sum(meter.queue.get(tls, {}).values()))
        ds_occ_map = getattr(meter, "ds_occupancy", None) or {}
        out_edges = {to_e for _, to_e in sig.lay.pairs}
        occ_vals = [float(ds_occ_map[e]) for e in out_edges if e in ds_occ_map]
        mean_occ = (sum(occ_vals) / len(occ_vals)) if occ_vals else 0.0

        mw = sig.lay.vehicle_max_wait or 0.0
        crit_legs: set[str] = set()
        if mw > 0.0:
            thresh = mw * self.trigger_wait_ratio
            for leg, _mv, _dist, _h, wait, _gs in meter.now_in.get(tls, ()):
                if wait >= thresh:
                    crit_legs.add(leg)
            for leg, wait, _gs in meter.pending.get(tls, ()):
                if wait >= thresh:
                    crit_legs.add(leg)
        return tot_q, mean_occ, len(crit_legs)

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        if len(allowed) == 1:
            return int(allowed[0])

        tot_q, mean_occ, crit_legs = self._congestion_state(sig)
        severe = (
            (tot_q >= self.trigger_queue and mean_occ >= self.trigger_ds_occ)
            or (tot_q >= self.trigger_queue + 14)
            or (crit_legs >= self.trigger_wait_legs and tot_q >= self.release_queue)
        )

        if self._active:
            if (t - self._activated_at) >= self.min_hold_s and tot_q <= self.release_queue and mean_occ <= self.release_ds_occ and crit_legs == 0:
                self._active = False
                self._severe_streak = 0
            else:
                sig.log["fallback_decisions"] += 1
                return int(self.fallback(sig, t, allowed))
        else:
            if severe:
                self._severe_streak += 1
                if self._severe_streak >= self.persist_ticks:
                    self._active = True
                    self._activated_at = int(t)
                    sig.log["fallback_triggers"] += 1
                    sig.log["fallback_decisions"] += 1
                    return int(self.fallback(sig, t, allowed))
            else:
                self._severe_streak = 0

        return int(self.inner(sig, t, allowed))
