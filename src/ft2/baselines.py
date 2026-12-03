"""Step 0: 12-intersection non-learning baselines under identical EQ12 safety rules.

All controllers implement `choose(sig: eq12_common.Signal, t: int, allowed: list[int]) -> int`
and strictly select inside `allowed`, guaranteeing 0 min-green and 0 pedestrian max-wait violations:
- QueueFirstChooser: greedy maximum stopped+pending queue among protected-G movements (local info only).
- MaxPressureChooser: Varaiya (2013)-style max pressure = upstream_queue - downstream_halting (uses DownstreamMeter).
- ActuatedChooser: real-world demand-actuated cyclic controller with 75m gap-out extension & empty-phase skip.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
from ft2.downstream import DOWNSTREAM_M, with_downstream_meter  # noqa: E402
from ft2.splits import split_windows  # noqa: E402

ACTUATED_GAP_DIST_M = 75.0  # ~5s passage time at ~15 m/s urban free-flow speed


def protected_pairs_by_phase(lay: ec.Layout) -> list[list[tuple[str, str]]]:
    """Return list of protected-green ('G') (from_edge, to_edge) movements served by each phase k."""
    out: list[list[tuple[str, str]]] = [[] for _ in range(lay.n)]
    for pair, info in lay.pairs.items():
        links = info["links"]
        for k, g in enumerate(lay.greens):
            if any(g[idx] == "G" for idx in links):
                out[k].append(pair)
    return out


class QueueFirstChooser:
    """Greedy local queue baseline (same upstream-only information scope as local RL)."""

    def __init__(self, lay: ec.Layout | None = None):
        self._served: list[list[tuple[str, str]]] | None = protected_pairs_by_phase(lay) if lay else None

    def _pairs(self, sig: ec.Signal) -> list[list[tuple[str, str]]]:
        if self._served is None:
            self._served = protected_pairs_by_phase(sig.lay)
        return self._served

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        if len(allowed) == 1:
            return int(allowed[0])
        served = self._pairs(sig)
        q = sig.meter.queue.get(sig.lay.tls, {})
        cur = int(sig.cur)
        scores = {p: sum(q.get(pair, 0) for pair in served[p]) for p in allowed}
        return int(max(allowed, key=lambda p: (scores[p], p == cur, -p)))


class MaxPressureChooser:
    """Varaiya (2013)-style Max-Pressure controller under identical EQ12 safety constraints.

    For phase p, pressure = sum_{m in G(p)} q_upstream(m) - sum_{to in unique_out(G(p))} q_downstream(to).
    Deduplicating outgoing edges avoids double-penalizing an outgoing link shared by two concurrent movements.
    """

    def __init__(self, lay: ec.Layout | None = None):
        self._served: list[list[tuple[str, str]]] | None = protected_pairs_by_phase(lay) if lay else None

    def _pairs(self, sig: ec.Signal) -> list[list[tuple[str, str]]]:
        if self._served is None:
            self._served = protected_pairs_by_phase(sig.lay)
        return self._served

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        if len(allowed) == 1:
            return int(allowed[0])
        served = self._pairs(sig)
        q = sig.meter.queue.get(sig.lay.tls, {})
        ds = getattr(sig.meter, "ds_halting", None)
        if ds is None:
            raise RuntimeError("MaxPressureChooser requires DownstreamMeter (use with_downstream_meter()).")
        cur = int(sig.cur)
        scores = {}
        for p in allowed:
            up = sum(q.get(pair, 0) for pair in served[p])
            out_edges = {to_e for _, to_e in served[p]}
            down = sum(ds.get(e, 0) for e in out_edges)
            scores[p] = up - down
        return int(max(allowed, key=lambda p: (scores[p], p == cur, -p)))


class ActuatedChooser:
    """Demand-actuated cyclic controller (field standard baseline) under identical EQ12 safety rules.

    - Follows the intersection's actual cyclic phase order (`lay.next_in_order`).
    - Extends the current green phase whenever at least one vehicle served by its protected movements
      is within `gap_dist_m` (75m) of the stop line or pending on an approach (and `cur in allowed`).
    - On gap-out (or when `cur` is forced off by max-green/ped/vehicle rules), advances in cyclic order
      to the first allowed phase with active queue/approaching demand (skipping empty phases).
    """

    def __init__(self, lay: ec.Layout | None = None, gap_dist_m: float = ACTUATED_GAP_DIST_M):
        self.gap_dist_m = float(gap_dist_m)
        self._protected_greens: dict[tuple[str, str], tuple[int, ...]] | None = None
        if lay is not None:
            self._init_lay(lay)

    def _init_lay(self, lay: ec.Layout) -> None:
        # Map (leg, move) -> protected phase indices
        by_lm: dict[tuple[str, str], set[int]] = defaultdict(set)
        for (fr, _to), info in lay.pairs.items():
            leg = lay.leg_of_in.get(fr)
            if leg is None:
                continue
            for k, g in enumerate(lay.greens):
                if any(g[idx] == "G" for idx in info["links"]):
                    by_lm[(leg, info["move"])].add(k)
        self._protected_greens = {lm: tuple(sorted(ks)) for lm, ks in by_lm.items()}

    def _phase_demand(self, sig: ec.Signal) -> tuple[list[int], list[int]]:
        """Return (near_count[k], total_count[k]) for each phase k across protected movements."""
        if self._protected_greens is None:
            self._init_lay(sig.lay)
        n = sig.lay.n
        near = [0] * n
        total = [0] * n
        tls = sig.lay.tls
        for leg, move, dist, halted, _wait, _greens in sig.meter.now_in.get(tls, ()):
            ks = self._protected_greens.get((leg, move), ())
            for k in ks:
                total[k] += 1
                if halted or dist <= self.gap_dist_m:
                    near[k] += 1
        for _leg, _wait, greens in sig.meter.pending.get(tls, ()):
            for k in greens:
                near[k] += 1
                total[k] += 1
        return near, total

    def _cyclic_order_after(self, lay: ec.Layout, start: int) -> list[int]:
        order = []
        cur = start
        seen = {start}
        for _ in range(lay.n - 1):
            nxt = int(lay.next_in_order[cur])
            if nxt in seen:
                break
            order.append(nxt)
            seen.add(nxt)
            cur = nxt
        for k in range(lay.n):
            if k not in seen:
                order.append(k)
        return order

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        if len(allowed) == 1:
            return int(allowed[0])
        cur = int(sig.cur)
        near, total = self._phase_demand(sig)
        # 1. Extend current green if vehicles are still arriving within gap_dist_m
        if cur in allowed and near[cur] > 0:
            return cur
        # 2. Gap-out (or cur not allowed): pick first phase in cyclic order with demand
        order = self._cyclic_order_after(sig.lay, cur)
        for nxt in order:
            if nxt in allowed and total[nxt] > 0:
                return int(nxt)
        # 3. No demand anywhere: stay on current green if allowed (avoid wasted all-red), else next cyclic
        if cur in allowed:
            return cur
        for nxt in order:
            if nxt in allowed:
                return int(nxt)
        return int(allowed[0])


def make_chooser_factory(policy: str):
    """Return `make_chooser(tls) -> chooser` compatible with eq12_run.run_window."""
    if policy == "fixc":
        return None
    if policy == "queue_first":
        return lambda tls: QueueFirstChooser()
    if policy == "max_pressure":
        return lambda tls: MaxPressureChooser()
    if policy == "actuated":
        return lambda tls: ActuatedChooser()
    raise ValueError(f"Unknown Step 0 baseline policy: {policy!r}")


def run_baseline_window(date: str, hour: int, seed: int, policy: str, work_dir: Path,
                        until: int | None = None) -> dict:
    """Execute one 12-intersection window using eq12_run.run_window + DownstreamMeter."""
    import eq12_run as er

    job = {
        "name": f"{date}_{hour:02d}_{policy}_{seed}",
        "date": str(date),
        "hour": int(hour),
        "seed": int(seed),
        "policy": policy,
        "handover": er.handover_of(str(date), int(hour)),
        "work": str(work_dir),
        "until": until,
    }
    factory = make_chooser_factory(policy)
    with with_downstream_meter(DOWNSTREAM_M):
        return er.run_window(job, factory)


# ----------------------------------------------------------------------------- Summary & Statistics
def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (exact table for small df, normal approx for large df)."""
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086,
        30: 2.042, 45: 2.014, 91: 1.986,
    }
    if df in table:
        return table[df]
    if df <= 0:
        return float("nan")
    # Conservative interpolation from nearest smaller key
    lower = max((k for k in table if k < df), default=1)
    return table[lower] if df < 100 else 1.96


def paired_ci95(diffs: list[float]) -> tuple[float, float, float]:
    """Return (mean, lo95, hi95) for paired differences."""
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mu = statistics.fmean(diffs)
    if n == 1:
        return (mu, mu, mu)
    sd = statistics.stdev(diffs)
    half = _t_crit_95(n - 1) * sd / math.sqrt(n)
    return (mu, mu - half, mu + half)


def summarize_policy_runs(runs: list[dict], baseline_runs: list[dict] | None = None) -> dict:
    """Compute vehicle-weighted delay, window-mean delay, worst-10% tail, date-clustered CI, and safety."""
    by_win: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in runs:
        by_win[(str(r["date"]), int(r["hour"]))].append(r)

    win_means = []
    tot_delay = 0.0
    tot_vehs = 0
    by_date_delay: dict[str, list[float]] = defaultdict(list)
    by_date_veh: dict[str, tuple[float, int]] = {}
    in_col = 0
    net_col = 0
    min_g_viol = 0

    for (d, h), group in sorted(by_win.items()):
        net_vals = [g["network"]["mean_delay_s"] for g in group if g.get("network")]
        if net_vals:
            w_delay = statistics.fmean(net_vals)
            win_means.append(w_delay)
            by_date_delay[d].append(w_delay)
        for g in group:
            net = g.get("network") or {}
            v = int(net.get("vehicles", 0))
            tot_vehs += v
            tot_delay += float(net.get("mean_delay_s", 0.0)) * v
            prev_d, prev_v = by_date_veh.get(d, (0.0, 0))
            by_date_veh[d] = (prev_d + float(net.get("mean_delay_s", 0.0)) * v, prev_v + v)
            in_col += sum((g.get("place_collisions") or {}).values())
            net_col += int(g.get("collisions_total") or 0)
            min_g_viol += sum((s.get("min_green_violations", 0) for s in (g.get("signals") or {}).values()))

    k_tail = max(1, math.ceil(len(win_means) * 0.1))
    worst10 = statistics.fmean(sorted(win_means, reverse=True)[:k_tail]) if win_means else 0.0
    out = {
        "runs": len(runs),
        "windows": len(by_win),
        "dates": sorted(by_date_delay),
        "vehicle_weighted_delay_s": round(tot_delay / tot_vehs, 4) if tot_vehs else 0.0,
        "window_mean_delay_s": round(statistics.fmean(win_means), 4) if win_means else 0.0,
        "worst10pct_window_delay_s": round(worst10, 4),
        "vehicles_total": tot_vehs,
        "in_intersection_collisions": in_col,
        "network_collisions": net_col,
        "min_green_violations": min_g_viol,
    }
    if baseline_runs:
        base_by_win: dict[tuple[str, int], list[dict]] = defaultdict(list)
        base_by_date_veh: dict[str, tuple[float, int]] = {}
        for r in baseline_runs:
            key = (str(r["date"]), int(r["hour"]))
            base_by_win[key].append(r)
            net = r.get("network") or {}
            v = int(net.get("vehicles", 0))
            pd, pv = base_by_date_veh.get(key[0], (0.0, 0))
            base_by_date_veh[key[0]] = (pd + float(net.get("mean_delay_s", 0.0)) * v, pv + v)
        common_wins = sorted(set(by_win) & set(base_by_win))
        win_diffs = [
            statistics.fmean(g["network"]["mean_delay_s"] for g in base_by_win[w])
            - statistics.fmean(g["network"]["mean_delay_s"] for g in by_win[w])
            for w in common_wins
        ]
        common_dates = sorted(set(by_date_veh) & set(base_by_date_veh))
        date_diffs = [
            (base_by_date_veh[d][0] / base_by_date_veh[d][1]) - (by_date_veh[d][0] / by_date_veh[d][1])
            for d in common_dates if by_date_veh[d][1] > 0 and base_by_date_veh[d][1] > 0
        ]
        out["paired_window_gain_s"] = [round(x, 4) for x in paired_ci95(win_diffs)]
        out["paired_date_veh_gain_s"] = [round(x, 4) for x in paired_ci95(date_diffs)]
    return out


def _worker_run(task: tuple[str, int, int, str, str, str, int | None]) -> tuple[str, dict]:
    date, hour, seed, policy, out_file_s, work_dir_s, until = task
    out_file = Path(out_file_s)
    if out_file.exists():
        return (out_file.name, json.loads(gzip.decompress(out_file.read_bytes())))
    r = run_baseline_window(date, hour, seed, policy, Path(work_dir_s), until=until)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(r, ensure_ascii=False).encode()))
    os.replace(tmp, out_file)
    return (out_file.name, r)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Step 0 12-intersection non-learning baselines.")
    ap.add_argument("--policy", choices=("fixc", "queue_first", "max_pressure", "actuated"), required=True)
    ap.add_argument("--split", choices=("screen", "dev_eval", "locked_test", "poc_screen"), default="screen")
    ap.add_argument("--allow-locked-test", action="store_true", help="Required flag to run on sealed 4-day test set.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes (e.g., 8 on Colab Pro+).")
    ap.add_argument("--limit", type=int, default=None, help="Optional window limit for quick smoke tests.")
    ap.add_argument("--until", type=int, default=None, help="Optional simulation horizon override (seconds).")
    ap.add_argument("--work", type=Path, default=None, help="Local scratch directory for SUMO XMLs (avoid Drive FUSE).")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    wins = split_windows(args.split, allow_locked_test=args.allow_locked_test)
    if args.limit is not None:
        wins = wins[: args.limit]
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.work or (args.out / "work")
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (d, h, s, args.policy, str(runs_dir / f"{d}_{h:02d}_{args.policy}_{s}.json.gz"), str(work_dir), args.until)
        for d, h in wins
        for s in args.seeds
    ]
    results = []
    if args.workers <= 1:
        for t in tasks:
            name, r = _worker_run(t)
            results.append(r)
            net_d = (r.get("network") or {}).get("mean_delay_s") or 0.0
            print(f"[{args.policy}] {name}: net_delay={net_d:.2f}s col={sum(r['place_collisions'].values())}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker_run, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                name, r = fut.result()
                results.append(r)
                net_d = (r.get("network") or {}).get("mean_delay_s") or 0.0
                if i % 10 == 0 or i == len(tasks):
                    print(f"[{args.policy}] {i}/{len(tasks)} ({name}): net_delay={net_d:.2f}s", flush=True)
    summary = summarize_policy_runs(results)
    (args.out / f"summary_{args.policy}_{args.split}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
