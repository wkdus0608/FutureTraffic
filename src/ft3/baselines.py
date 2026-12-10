"""FT3 Stage 0: Properly Calibrated Non-Learning Baselines, Speed Benchmark, and Screen Tuner.

Fixes the two baseline weaknesses identified in the FT2 audit:
1. `CalibratedActuatedChooser`:
   - Fixes the FT2 `if halted or dist <= gap_dist_m` 300m extension bug (strictly checks vehicles
     physically within `[0, gap_dist_m]`, e.g., 35–45m ~= 2.3–3.0s passage time).
   - Uses per-phase adaptive `max_green` (`min(120, max(phase_min + 5, round(mult * median_green)))`)
     instead of uniform 120s for every phase.
2. `WeightedMaxPressureChooser`:
   - Implements Varaiya (2013) lane-ratio capacity weighting:
     `P(p) = sum_{m in G(p)} q_up(m) - ds_weight * sum_{out in unique_out(G(p))} q_ds(out) * (L_in(p, out) / L_out(out))`
     so a 1-lane left turn feeding a 4-lane arterial is not crushed by full 4-lane downstream queues.
   - Adds switching hysteresis (`switch_margin` vehicles) to prevent 1-car chattering that wastes
     yellow + all-red + startup lost time every 5 seconds.
   - Setting `ds_weight=0.0` yields `HysteresisQueueFirst` cleanly.

All hyperparameter tuning is strictly restricted to `SCREEN_DATES` (`poc_screen` / `screen`).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
from ft2.baselines import (  # noqa: E402
    ActuatedChooser as LegacyActuatedChooser,
    MaxPressureChooser as LegacyMaxPressureChooser,
    QueueFirstChooser,
    paired_ci95,
    protected_pairs_by_phase,
)
from ft2.splits import assert_no_test_leakage, split_windows  # noqa: E402
from ft3.sim_fast import detect_backend, run_window_fast  # noqa: E402


# ----------------------------------------------------------------------------- 1. Calibrated Actuated Controller
class CalibratedActuatedChooser:
    """Field-calibrated demand-actuated cyclic controller under identical 13-day hard safety rules.

    Key fixes over FT2 `ActuatedChooser`:
    - Gap-out checks ONLY vehicles physically within `gap_dist_m` (e.g., 35–45m ~= 2.3–3.0s passage time),
      never extending for vehicles halted 100–300m back.
    - Per-phase max-green cap scaled from observed actual median green (`max_green_mult * median_green[k]`),
      preventing minor left-turn phases from holding up to 120s during peak hours.
    """

    def __init__(
        self,
        lay: ec.Layout | None = None,
        *,
        gap_dist_m: float = 40.0,
        max_green_mult: float = 1.5,
    ):
        self.gap_dist_m = float(gap_dist_m)
        self.max_green_mult = float(max_green_mult)
        self._protected_greens: dict[tuple[str, str], tuple[int, ...]] | None = None
        self._phase_max_green: list[int] | None = None
        if lay is not None:
            self._init_lay(lay)

    def _init_lay(self, lay: ec.Layout) -> None:
        by_lm: dict[tuple[str, str], set[int]] = defaultdict(set)
        for (fr, _to), info in lay.pairs.items():
            leg = lay.leg_of_in.get(fr)
            if leg is None:
                continue
            for k, g in enumerate(lay.greens):
                if any(g[idx] == "G" for idx in info["links"]):
                    by_lm[(leg, info["move"])].add(k)
        self._protected_greens = {lm: tuple(sorted(ks)) for lm, ks in by_lm.items()}
        self._phase_max_green = [
            min(
                int(ec.MAX_GREEN_S),
                max(int(lay.phase_min[k]) + 5, int(round(self.max_green_mult * float(lay.median_green[k])))),
            )
            for k in range(lay.n)
        ]

    def _phase_demand(self, sig: ec.Signal) -> tuple[list[int], list[int]]:
        """Return (gap_zone_count[k], total_demand_count[k]) for protected movements of each phase."""
        if self._protected_greens is None:
            self._init_lay(sig.lay)
        n = sig.lay.n
        in_gap = [0] * n
        total = [0] * n
        tls = sig.lay.tls
        gd = self.gap_dist_m
        for leg, move, dist, _halted, _wait, _greens in sig.meter.now_in.get(tls, ()):
            ks = self._protected_greens.get((leg, move), ())
            if not ks:
                continue
            near_stop = dist <= gd
            for k in ks:
                total[k] += 1
                if near_stop:
                    in_gap[k] += 1
        for _leg, _wait, greens in sig.meter.pending.get(tls, ()):
            if not greens or len(greens) >= n:
                continue
            for k in greens:
                total[k] += 1
        return in_gap, total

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
        if self._phase_max_green is None:
            self._init_lay(sig.lay)
        cur = int(sig.cur)
        el = int(t - sig.since)
        in_gap, total = self._phase_demand(sig)

        # 1. Extend current green ONLY if vehicles are within gap_dist_m AND below per-phase max_green
        if cur in allowed and in_gap[cur] > 0 and el < self._phase_max_green[cur]:
            return cur

        # 2. Gap-out or per-phase max-out: advance in cyclic order to first allowed phase with demand
        order = self._cyclic_order_after(sig.lay, cur)
        for nxt in order:
            if nxt in allowed and total[nxt] > 0:
                return int(nxt)

        # 3. No demand on any other phase: stay on current green if allowed, else next cyclic allowed
        if cur in allowed:
            return cur
        for nxt in order:
            if nxt in allowed:
                return int(nxt)
        return int(allowed[0])


# ----------------------------------------------------------------------------- 2. Capacity-Weighted Max-Pressure + Hysteresis
class WeightedMaxPressureChooser:
    """Varaiya (2013)-style capacity-weighted Max-Pressure with switching hysteresis.

    For each phase p:
      upstream(p)   = sum_{(fr,to) in G(p)} q_up(fr, to)
      downstream(p) = sum_{to in unique_out(G(p))} q_ds(to) * (lanes_in(p, to) / lanes_out(to))
      pressure(p)   = upstream(p) - ds_weight * downstream(p)

    To avoid chattering on 1-vehicle differences (which wastes 6–10s of yellow + all-red + startup loss),
    switching away from `cur` (when `cur in allowed`) requires:
      pressure(best_other) >= pressure(cur) + switch_margin.
    """

    def __init__(
        self,
        lay: ec.Layout | None = None,
        *,
        ds_weight: float = 0.5,
        switch_margin: float = 4.0,
    ):
        self.ds_weight = float(ds_weight)
        self.switch_margin = float(switch_margin)
        self._served: list[list[tuple[str, str]]] | None = None
        self._out_scale: list[list[tuple[str, float]]] | None = None
        if lay is not None:
            self._init_lay(lay)

    def _init_lay(self, lay: ec.Layout) -> None:
        served = protected_pairs_by_phase(lay)
        net = ec._sumo_net()
        tls_obj = net.getTLS(lay.tls)

        # Map linkIndex -> (in_lane_id, out_edge_id)
        link_info: dict[int, tuple[str, str]] = {}
        for in_lane, out_lane, link_idx in tls_obj.getConnections():
            link_info[int(link_idx)] = (in_lane.getID(), out_lane.getEdge().getID())

        out_scale: list[list[tuple[str, float]]] = []
        for k, g in enumerate(lay.greens):
            in_lanes_by_out: dict[str, set[str]] = defaultdict(set)
            for idx, ch in enumerate(g):
                if ch == "G" and idx in link_info:
                    in_l, out_e = link_info[idx]
                    in_lanes_by_out[out_e].add(in_l)
            entries: list[tuple[str, float]] = []
            for out_e, in_lanes in sorted(in_lanes_by_out.items()):
                l_out = max(1, int(net.getEdge(out_e).getLaneNumber()))
                ratio = min(1.5, len(in_lanes) / float(l_out))
                entries.append((out_e, ratio))
            out_scale.append(entries)

        self._served = served
        self._out_scale = out_scale

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        if len(allowed) == 1:
            return int(allowed[0])
        if self._served is None:
            self._init_lay(sig.lay)
        q = sig.meter.queue.get(sig.lay.tls, {})
        ds = getattr(sig.meter, "ds_halting", {})
        cur = int(sig.cur)

        scores: dict[int, float] = {}
        for p in allowed:
            up = float(sum(q.get(pair, 0) for pair in self._served[p]))
            if self.ds_weight > 0.0:
                down = sum(float(ds.get(out_e, 0)) * ratio for out_e, ratio in self._out_scale[p])
                scores[p] = up - self.ds_weight * down
            else:
                scores[p] = up

        best = int(max(allowed, key=lambda p: (scores[p], p == cur, -p)))
        if best != cur and cur in allowed and self.switch_margin > 0.0:
            if scores[best] < scores[cur] + self.switch_margin:
                return cur
        return best


# ----------------------------------------------------------------------------- Factory
def make_ft3_baseline_factory(policy: str, params: dict[str, Any] | None = None):
    p = params or {}
    if policy == "fixc":
        return None
    if policy == "queue_first":
        return lambda tls: QueueFirstChooser()
    if policy == "max_pressure":
        return lambda tls: LegacyMaxPressureChooser()
    if policy == "actuated_legacy":
        return lambda tls: LegacyActuatedChooser()
    if policy == "actuated_cal":
        gap = float(p.get("gap_dist_m", 40.0))
        mult = float(p.get("max_green_mult", 1.5))
        return lambda tls: CalibratedActuatedChooser(gap_dist_m=gap, max_green_mult=mult)
    if policy == "weighted_mp":
        dsw = float(p.get("ds_weight", 0.5))
        margin = float(p.get("switch_margin", 4.0))
        return lambda tls: WeightedMaxPressureChooser(ds_weight=dsw, switch_margin=margin)
    if policy == "hysteresis_qf":
        margin = float(p.get("switch_margin", 4.0))
        return lambda tls: WeightedMaxPressureChooser(ds_weight=0.0, switch_margin=margin)
    raise ValueError(f"Unknown FT3 baseline policy: {policy!r}")


# ----------------------------------------------------------------------------- Parallel Eval & Summary
def _eval_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    out_file = Path(task["out_file"])
    if out_file.exists():
        return out_file.name, json.loads(gzip.decompress(out_file.read_bytes()))

    factory = make_ft3_baseline_factory(task["policy"], task.get("params"))
    r = run_window_fast(
        {
            "name": task["name"],
            "date": task["date"],
            "hour": int(task["hour"]),
            "seed": int(task["seed"]),
            "policy": task["policy_label"],
            "work": str(task["work_dir"]),
            "until": task.get("until"),
        },
        factory,
        backend=task.get("backend", "auto"),
        rules_13d_v2=bool(task.get("rules_13d_v2", True)),
        record_pet=bool(task.get("record_pet", False)),
        record_emissions=bool(task.get("record_emissions", False)),
        handover_cache_dir=Path(task["cache_dir"]) if task.get("cache_dir") else None,
    )
    tmp = out_file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(r, ensure_ascii=False).encode()))
    os.replace(tmp, out_file)
    return out_file.name, r


def summarize_runs(runs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_win: dict[tuple[str, int], list[float]] = defaultdict(list)
    td = 0.0
    tv = 0
    col_in = 0
    col_net = 0
    mg_viol = 0
    ped_inf = 0
    secs = []
    for r in runs:
        net = r.get("network") or {}
        v = int(net.get("vehicles", 0))
        if v > 0:
            d = float(net.get("mean_delay_s", 0.0))
            by_win[(str(r["date"]), int(r["hour"]))].append(d)
            td += d * v
            tv += v
        col_in += sum((r.get("place_collisions") or {}).values())
        col_net += int(r.get("collisions_total") or 0)
        mg_viol += sum(s.get("min_green_violations", 0) for s in (r.get("signals") or {}).values())
        ped_inf += sum(s.get("ped_infeasible", 0) for s in (r.get("signals") or {}).values())
        if r.get("seconds") is not None:
            secs.append(float(r["seconds"]))

    win_means = {w: statistics.fmean(vs) for w, vs in by_win.items()}
    sorted_w = sorted(win_means.values(), reverse=True)
    k_tail = max(1, math.ceil(len(sorted_w) * 0.1)) if sorted_w else 1
    return {
        "label": label,
        "runs": len(runs),
        "windows": len(win_means),
        "vehicles_total": tv,
        "network_vw_s": round(td / tv, 3) if tv else 0.0,
        "network_win_s": round(statistics.fmean(win_means.values()), 3) if win_means else 0.0,
        "worst10_s": round(statistics.fmean(sorted_w[:k_tail]), 3) if sorted_w else 0.0,
        "collisions_in": int(col_in),
        "collisions_total": int(col_net),
        "min_green_violations": int(mg_viol),
        "ped_infeasible": int(ped_inf),
        "mean_seconds_per_run": round(statistics.fmean(secs), 2) if secs else 0.0,
    }


def eval_baseline_split(
    *,
    policy: str,
    label: str,
    split: str,
    seeds: list[int],
    out_dir: Path,
    work_dir: Path,
    workers: int = 8,
    params: dict[str, Any] | None = None,
    backend: str = "auto",
    rules_13d_v2: bool = True,
    record_pet: bool = False,
    record_emissions: bool = False,
    allow_locked_test: bool = False,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    wins = split_windows(split, allow_locked_test=allow_locked_test)
    if limit is not None:
        wins = wins[: int(limit)]
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        {
            "name": f"{d}_{h:02d}_{label}_{s}",
            "date": d,
            "hour": h,
            "seed": int(s),
            "policy": policy,
            "policy_label": label,
            "params": params or {},
            "backend": backend,
            "rules_13d_v2": rules_13d_v2,
            "record_pet": record_pet,
            "record_emissions": record_emissions,
            "out_file": str(runs_dir / f"{d}_{h:02d}_{label}_{s}.json.gz"),
            "work_dir": str(work_dir),
        }
        for d, h in wins
        for s in seeds
    ]

    results: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            _, r = _eval_worker(t)
            results.append(r)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
            futs = [pool.submit(_eval_worker, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                name, r = fut.result()
                results.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[{label}] {i}/{len(tasks)} ({name}) {r['seconds']}s", flush=True)

    summary = summarize_runs(results, label)
    summary["policy"] = policy
    summary["params"] = params or {}
    (out_dir / f"summary_{split}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary, results


# ----------------------------------------------------------------------------- Stage 0 CLI: bench / tune / eval
def cmd_bench(args) -> int:
    """Benchmark legacy `eq12_run` vs `sim_fast` (traci & libsumo) + snapshot restore equivalence."""
    import eq12_run as er

    d, h, s = str(args.date), int(args.hour), int(args.seed)
    until_s = int(args.until_s) if args.until_s else None
    ho = er.handover_of(d, h)
    until = (ho + until_s) if until_s is not None else None
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    print(f"=== FT3 Stage 0 Benchmark ({d} {h:02d}h seed={s} until={until}) ===")
    # 1. Legacy eq12_run (uses 19d/15d rules; so compare with rules_13d_v2=False for exact apples-to-apples parity!)
    t0 = time.perf_counter()
    leg = er.run_window(
        {"name": "bench_legacy_qf", "date": d, "hour": h, "seed": s, "policy": "queue_first",
         "handover": ho, "work": str(work / "leg"), "until": until},
        lambda tls: QueueFirstChooser(),
    )
    leg_s = time.perf_counter() - t0
    print(f"[legacy eq12_run traci] {leg_s:.2f}s | net_vw={leg['network']['mean_delay_s']:.4f}s | vehs={leg['network']['vehicles']} | col={sum(leg['place_collisions'].values())}")

    backends = ["traci"]
    if detect_backend("auto") == "libsumo":
        backends.append("libsumo")

    results = {"legacy_traci": {"wall_s": round(leg_s, 2), "net_mean_s": leg["network"]["mean_delay_s"], "vehicles": leg["network"]["vehicles"]}}
    for be in backends:
        t0 = time.perf_counter()
        fast = run_window_fast(
            {"name": f"bench_fast_{be}", "date": d, "hour": h, "seed": s, "policy": "queue_first",
             "work": str(work / f"fast_{be}"), "until": until},
            lambda tls: QueueFirstChooser(),
            backend=be,
            rules_13d_v2=False,
        )
        fast_s = time.perf_counter() - t0
        diff = abs(fast["network"]["mean_delay_s"] - leg["network"]["mean_delay_s"])
        speedup = leg_s / max(fast_s, 1e-6)
        print(f"[ft3 sim_fast {be:7s}] {fast_s:.2f}s ({speedup:.2f}x) | net_vw={fast['network']['mean_delay_s']:.4f}s (diff={diff:.6f}s) | vehs={fast['network']['vehicles']} | timing={fast['timing_s']}")
        results[f"fast_{be}"] = {
            "wall_s": round(fast_s, 2),
            "speedup_vs_legacy": round(speedup, 2),
            "net_mean_s": fast["network"]["mean_delay_s"],
            "abs_diff_vs_legacy_s": round(diff, 6),
            "vehicles": fast["network"]["vehicles"],
            "timing_s": fast["timing_s"],
        }

    # Snapshot restore test on best available backend
    best_be = backends[-1]
    cache_dir = work / "snap_cache"
    t0 = time.perf_counter()
    # Build snapshot first
    from ft3.sim_fast import build_handover_snapshot
    build_handover_snapshot(d, h, s, cache_dir, backend=best_be, rules_13d_v2=False)
    build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    snap_r = run_window_fast(
        {"name": f"bench_snap_{best_be}", "date": d, "hour": h, "seed": s, "policy": "queue_first",
         "work": str(work / f"snap_{best_be}"), "until": until},
        lambda tls: QueueFirstChooser(),
        backend=best_be,
        rules_13d_v2=False,
        handover_cache_dir=cache_dir,
    )
    snap_s = time.perf_counter() - t0
    diff_snap = abs(snap_r["network"]["mean_delay_s"] - leg["network"]["mean_delay_s"])
    print(f"[ft3 snapshot {best_be:7s}] {snap_s:.2f}s ({leg_s / max(snap_s, 1e-6):.2f}x vs legacy, cache_build={build_s:.2f}s) | net_vw={snap_r['network']['mean_delay_s']:.4f}s (diff={diff_snap:.6f}s) | vehs={snap_r['network']['vehicles']}")
    results[f"snapshot_{best_be}"] = {
        "wall_s": round(snap_s, 2),
        "cache_build_s": round(build_s, 2),
        "speedup_vs_legacy": round(leg_s / max(snap_s, 1e-6), 2),
        "net_mean_s": snap_r["network"]["mean_delay_s"],
        "abs_diff_vs_legacy_s": round(diff_snap, 6),
        "vehicles": snap_r["network"]["vehicles"],
    }

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    return 0


def cmd_tune(args) -> int:
    """Grid-tune CalibratedActuated and WeightedMaxPressure strictly on SCREEN_DATES (poc_screen)."""
    wins = split_windows(args.split)
    assert_no_test_leakage(sorted({d for d, _ in wins}), allow_dev_eval=False)

    out_root = Path(args.out)
    work_root = Path(args.work)
    out_root.mkdir(parents=True, exist_ok=True)

    act_grid = [
        {"gap_dist_m": g, "max_green_mult": m}
        for g in (30.0, 40.0, 50.0)
        for m in (1.2, 1.5, 1.8)
    ]
    mp_grid = [
        {"ds_weight": w, "switch_margin": sm}
        for w in (0.0, 0.25, 0.5, 1.0)
        for sm in (0.0, 3.0, 6.0, 10.0)
    ]

    act_results = []
    for p in act_grid:
        tag = f"act_g{int(p['gap_dist_m'])}_m{int(round(p['max_green_mult'] * 10))}"
        s, _ = eval_baseline_split(
            policy="actuated_cal", label=tag, split=args.split, seeds=args.seeds,
            out_dir=out_root / "tune_act" / tag, work_dir=work_root / tag,
            workers=args.workers, params=p, backend=args.backend, rules_13d_v2=True,
        )
        act_results.append(s)
        print(f"[tune act] {tag}: vw={s['network_vw_s']:.2f}s | w10={s['worst10_s']:.2f}s | col={s['collisions_in']}", flush=True)

    mp_results = []
    for p in mp_grid:
        tag = f"mp_w{int(round(p['ds_weight'] * 100)):03d}_sm{int(p['switch_margin'])}"
        s, _ = eval_baseline_split(
            policy="weighted_mp", label=tag, split=args.split, seeds=args.seeds,
            out_dir=out_root / "tune_mp" / tag, work_dir=work_root / tag,
            workers=args.workers, params=p, backend=args.backend, rules_13d_v2=True,
        )
        mp_results.append(s)
        print(f"[tune mp ] {tag}: vw={s['network_vw_s']:.2f}s | w10={s['worst10_s']:.2f}s | col={s['collisions_in']}", flush=True)

    best_act = min(act_results, key=lambda r: (r["network_vw_s"] + 0.1 * r["worst10_s"], r["network_vw_s"]))
    best_mp = min(
        [r for r in mp_results if r["params"]["ds_weight"] > 0.0],
        key=lambda r: (r["network_vw_s"] + 0.1 * r["worst10_s"], r["network_vw_s"]),
    )
    best_hqf = min(
        [r for r in mp_results if r["params"]["ds_weight"] == 0.0],
        key=lambda r: (r["network_vw_s"] + 0.1 * r["worst10_s"], r["network_vw_s"]),
    )

    rep = {
        "split": args.split,
        "seeds": [int(x) for x in args.seeds],
        "best_actuated_cal": best_act,
        "best_weighted_mp": best_mp,
        "best_hysteresis_qf": best_hqf,
        "all_actuated": act_results,
        "all_weighted_mp": mp_results,
    }
    (out_root / "stage0_tuning.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print("\n=== Stage 0 Tuning Winners (strictly on screen) ===")
    print("Best Calibrated Actuated:", best_act["label"], best_act["params"], f"vw={best_act['network_vw_s']}s")
    print("Best Weighted MP:        ", best_mp["label"], best_mp["params"], f"vw={best_mp['network_vw_s']}s")
    print("Best Hysteresis QF:      ", best_hqf["label"], best_hqf["params"], f"vw={best_hqf['network_vw_s']}s")
    return 0


def cmd_eval_suite(args) -> int:
    """Evaluate Stage 0 non-learning baselines on `screen` or `dev_eval` under strict 13-day rules.

    Supports `--policies <tag ...>` so multiple runtimes can run disjoint policy subsets in parallel
    without file contention. Whenever all 7 policies are present on disk, writes the combined
    `stage0_baselines_{split}.{json,md}` report atomically.
    """
    out_root = Path(args.out)
    work_root = Path(args.work)
    tune_path = Path(args.tuning_json) if args.tuning_json else (out_root / "stage0_tuning.json")
    if tune_path.exists():
        tune = json.loads(tune_path.read_text())
        act_p = tune["best_actuated_cal"]["params"]
        mp_p = tune["best_weighted_mp"]["params"]
        hqf_p = tune["best_hysteresis_qf"]["params"]
    else:
        act_p = {"gap_dist_m": 40.0, "max_green_mult": 1.5}
        mp_p = {"ds_weight": 0.5, "switch_margin": 4.0}
        hqf_p = {"ds_weight": 0.0, "switch_margin": 4.0}

    all_specs = [
        ("fixc", "fixc", {}),
        ("actuated_legacy", "actuated_legacy", {}),
        ("actuated_cal", "actuated_cal", act_p),
        ("queue_first", "queue_first", {}),
        ("max_pressure", "max_pressure_legacy", {}),
        ("hysteresis_qf", "hysteresis_qf", hqf_p),
        ("weighted_mp", "weighted_mp", mp_p),
    ]
    valid_tags = {tag for _pol, tag, _params in all_specs}
    req_tags = list(args.policies) if getattr(args, "policies", None) else None
    if req_tags is not None:
        unknown = [t for t in req_tags if t not in valid_tags]
        if unknown:
            raise ValueError(f"Unknown --policies tags: {unknown}. Valid: {sorted(valid_tags)}")
        run_specs = [spec for spec in all_specs if spec[1] in set(req_tags)]
    else:
        run_specs = list(all_specs)

    summaries: dict[str, dict[str, Any]] = {}
    all_runs: dict[str, list[dict[str, Any]]] = {}
    for pol, tag, params in run_specs:
        s, rs = eval_baseline_split(
            policy=pol, label=tag, split=args.split, seeds=args.seeds,
            out_dir=out_root / f"eval_{args.split}" / tag,
            work_dir=work_root / f"eval_{args.split}_{tag}",
            workers=args.workers, params=params, backend=args.backend,
            rules_13d_v2=True, record_emissions=bool(args.emissions),
            allow_locked_test=bool(args.allow_locked_test),
        )
        summaries[tag] = s
        all_runs[tag] = rs

    # Check whether all 7 policies are complete on disk; if so, build the combined report
    expected_wins = split_windows(args.split, allow_locked_test=bool(args.allow_locked_test))
    expected_n = len(expected_wins) * len(args.seeds)
    missing_tags: list[str] = []
    for _pol, tag, params in all_specs:
        if tag in summaries and len(all_runs.get(tag, [])) >= expected_n:
            continue
        pol_dir = out_root / f"eval_{args.split}" / tag
        sum_p = pol_dir / f"summary_{args.split}.json"
        runs_dir = pol_dir / "runs"
        if not sum_p.exists() or not runs_dir.is_dir():
            missing_tags.append(tag)
            continue
        run_files = [
            runs_dir / f"{d}_{h:02d}_{tag}_{int(s)}.json.gz"
            for d, h in expected_wins
            for s in args.seeds
        ]
        if not all(rf.exists() for rf in run_files):
            missing_tags.append(tag)
            continue
        summaries[tag] = json.loads(sum_p.read_text())
        all_runs[tag] = [json.loads(gzip.decompress(rf.read_bytes())) for rf in run_files]

    if missing_tags:
        done_tags = [tag for _pol, tag, _p in all_specs if tag not in missing_tags]
        print(
            f"[eval-suite {args.split}] Subset complete ({[t for _, t, _ in run_specs]}). "
            f"On disk: {len(done_tags)}/7 done; waiting on {missing_tags} before writing combined table.",
            flush=True,
        )
        return 0

    fixc_vw = summaries["fixc"]["network_vw_s"]
    lines = [
        f"# FT3 Stage 0 — 엄격 13일 규칙 비학습 기준선 종합표 (`{args.split}`, seeds={args.seeds})",
        "",
        "> 모든 정책에 100% 누수 없는 13일 규칙(`config/ft3_rules_13d_v2.json`) 동일 적용.",
        "",
        "| 정책 | 파라미터 | 판수 | 차량가중 지연(초) | 고정 대비 | 조각 평균(초) | 최악 10%(초) | 교차로 충돌 | 보행불가 | 판당 초 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _pol, tag, params in all_specs:
        s = summaries[tag]
        pct = (s["network_vw_s"] - fixc_vw) / fixc_vw * 100.0 if fixc_vw else 0.0
        pstr = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "—"
        lines.append(
            f"| {tag} | {pstr} | {s['runs']} | **{s['network_vw_s']:.2f}** | {pct:+.1f}% | "
            f"{s['network_win_s']:.2f} | {s['worst10_s']:.2f} | {s['collisions_in']} | "
            f"{s['ped_infeasible']} | {s['mean_seconds_per_run']:.1f}s |"
        )

    # Paired window CIs vs naive Queue-First and vs legacy Actuated
    def _wmeans(rs):
        by = defaultdict(list)
        for r in rs:
            by[(str(r["date"]), int(r["hour"]))].append(float(r["network"]["mean_delay_s"]))
        return {w: statistics.fmean(vs) for w, vs in by.items()}

    lines += ["", "## 주요 짝지음 95% 신뢰구간 (조각 평균, 양수 = 앞 정책 우세)", ""]
    pairs_to_check = [
        ("actuated_cal", "actuated_legacy"),
        ("actuated_cal", "fixc"),
        ("weighted_mp", "max_pressure_legacy"),
        ("weighted_mp", "queue_first"),
        ("hysteresis_qf", "queue_first"),
    ]
    paired_out = {}
    for a, b in pairs_to_check:
        wa, wb = _wmeans(all_runs[a]), _wmeans(all_runs[b])
        common = sorted(set(wa) & set(wb))
        diffs = [wb[w] - wa[w] for w in common]
        mu, lo, hi = paired_ci95(diffs)
        paired_out[f"{a}_vs_{b}"] = {"mean_s": round(mu, 3), "ci95": [round(lo, 3), round(hi, 3)], "wins": f"{sum(x > 0 for x in diffs)}/{len(diffs)}"}
        lines.append(f"- `{a}` vs `{b}`: **{mu:+.2f}s** (95% CI `[{lo:+.2f}, {hi:+.2f}]`, 승률 {sum(x > 0 for x in diffs)}/{len(diffs)})")

    md = "\n".join(lines) + "\n"
    rep = {"split": args.split, "seeds": args.seeds, "summaries": summaries, "paired": paired_out}
    j_path = out_root / f"stage0_baselines_{args.split}.json"
    m_path = out_root / f"stage0_baselines_{args.split}.md"
    j_tmp = j_path.with_suffix(".json.tmp")
    m_tmp = m_path.with_suffix(".md.tmp")
    j_tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    m_tmp.write_text(md, encoding="utf-8")
    os.replace(j_tmp, j_path)
    os.replace(m_tmp, m_path)
    print("\n" + md)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="FT3 Stage 0 Benchmark, Calibration, and Baseline Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="Benchmark legacy eq12_run vs ft3 sim_fast (traci/libsumo/snapshot)")
    b.add_argument("--date", default="20220823")
    b.add_argument("--hour", type=int, default=8)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--until-s", type=int, default=None, help="Control seconds (None = full 3600s)")
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--out", type=Path, default=None)

    t = sub.add_parser("tune", help="Grid-tune CalibratedActuated and WeightedMaxPressure on screen split")
    t.add_argument("--split", default="poc_screen", choices=("poc_screen", "screen"))
    t.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--backend", default="auto")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)

    e = sub.add_parser("eval-suite", help="Evaluate all Stage 0 non-learning baselines under strict 13-day rules")
    e.add_argument("--split", default="dev_eval", choices=("screen", "dev_eval", "locked_test", "poc_screen"))
    e.add_argument("--allow-locked-test", action="store_true")
    e.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--backend", default="auto")
    e.add_argument("--emissions", action="store_true")
    e.add_argument("--policies", nargs="+", default=None, help="Optional subset of policy tags to evaluate in parallel")
    e.add_argument("--tuning-json", type=Path, default=None)
    e.add_argument("--work", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "tune":
        return cmd_tune(args)
    if args.cmd == "eval-suite":
        return cmd_eval_suite(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
