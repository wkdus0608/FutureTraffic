"""Step 4 Unified Evaluator — Sealed 4-Day Blind Test & Real-World Stress Suite.

Zero edits to locked `src/eq12_*.py`, `src/network_*.py`, `src/focused_*.py`, `src/explore_*.py`.
Provides composable runtime context managers:
- `use_13d_rules`: applies strict leak-free 13-day rules (`config/ft2_rules_13d_v1.json`) uniformly to all policies.
- `extra_metrics_and_emissions`: enables deterministic SUMO HBEFA emissions (`CO2_abs`, volumetric `fuel_abs`)
  and appends exact vehicle-level `p50/p90/p95/p99_delay_s`, `arrived_vehicles`, `throughput_pct`,
  `co2_kg`, `co2_per_veh_g`, `fuel_l` directly to `r["network"]`.
- `stress_route_perturbation`: applies `demand_plus25` (+25% deterministic surge) or `driver_shift`
  (heterogeneous cautious Krauss driver parameters) cleanly before SUMO/Meter load `routes.rou.xml`.
- `NoisyDownstreamMeter`: applies `sensor_drop20` (20% detector dropout + noise) ONLY to real-time
  controller observations while keeping ground-truth delay/safety records 100% uncorrupted.
- Supports all policies under one roof: `fixc`, `queue_first`, `max_pressure`, `actuated`,
  Phase 1 `m2` (`eq12_ppo.load_mark`), and any Phase 2 FT2 `--mark-dir`, plus `--shield`, `--fallback`,
  and `--record-pet` (including PET recording on `fixc`!).
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
import eq12_ppo as ep_legacy  # noqa: E402
from ft2.baselines import make_chooser_factory  # noqa: E402
from ft2.downstream import DOWNSTREAM_M, DownstreamMeter  # noqa: E402
from ft2.features import phase_spec_of  # noqa: E402
from ft2.graph import MAX_NEIGHBORS, build_road_graph  # noqa: E402
from ft2.ppo import (  # noqa: E402
    GreedyPolicy,
    _run_with_traci_retry,
    _write_json,
    ensure_map_env,
    load_mark,
)
from ft2.shield import (  # noqa: E402
    CongestionFallbackGuard,
    cached_clearing_edges,
    can_extend_all_red_safely,
    count_moving_clearing_vehicles,
)
from ft2.splits import deterministic_seed, split_windows  # noqa: E402

RULES_13D_PATH = PROJECT / "config/ft2_rules_13d_v1.json"
STRESS_CHOICES: tuple[str, ...] = ("none", "demand_plus25", "sensor_drop20", "driver_shift")
POLICY_CHOICES: tuple[str, ...] = ("fixc", "queue_first", "max_pressure", "actuated", "m2", "mark")


# ----------------------------------------------------------------------------- 1. Leak-Free 13-Day Rules Context
def load_13d_min_greens(path: Path = RULES_13D_PATH) -> dict[str, list[int]]:
    cfg = json.loads(Path(path).read_text())
    return {tls: [int(v) for v in info["phase_min_s"]] for tls, info in cfg["tls"].items()}


@contextlib.contextmanager
def use_13d_rules(enabled: bool = True, path: Path = RULES_13D_PATH):
    """Uniformly apply leak-free 13-day min_greens (`config/ft2_rules_13d_v1.json`) without editing eq12_common."""
    if not enabled:
        yield
        return
    mg_13d = load_13d_min_greens(path)
    orig_min_greens = ec.min_greens
    ec.min_greens = lambda: {k: list(v) for k, v in mg_13d.items()}
    ec.layout.cache_clear()
    phase_spec_of.cache_clear()
    cached_clearing_edges.cache_clear()
    try:
        yield
    finally:
        ec.min_greens = orig_min_greens
        ec.layout.cache_clear()
        phase_spec_of.cache_clear()
        cached_clearing_edges.cache_clear()


# ----------------------------------------------------------------------------- 2. Extra Metrics (p95, Throughput, CO2/Fuel)
def parse_tripinfo_extra(route_file: Path, tripinfo: Path, h0: float, h1: float) -> dict:
    """Extract vehicle-level delay percentiles, arrived throughput, and HBEFA CO2/fuel for [h0, h1) cohort."""
    root_r = ET.parse(route_file).getroot()
    cohort: dict[str, float] = {}
    for v in root_r.iter("vehicle"):
        dep = float(v.get("depart", 0.0))
        if h0 <= dep < h1:
            cohort[v.get("id")] = dep

    info: dict[str, tuple[float, bool, float, float, float, float]] = {}
    for t in ET.parse(tripinfo).getroot().iter("tripinfo"):
        vid = t.get("id")
        if vid not in cohort:
            continue
        delay = float(t.get("timeLoss", 0.0)) + float(t.get("departDelay", 0.0))
        arrived = float(t.get("arrival", -1.0)) >= 0.0
        waiting = float(t.get("waitingTime", 0.0))
        duration = float(t.get("duration", 0.0))
        em = t.find("emissions")
        co2_mg = float(em.get("CO2_abs", 0.0)) if em is not None else 0.0
        fuel_ml = float(em.get("fuel_abs", 0.0)) if em is not None else 0.0
        info[vid] = (delay, arrived, waiting, duration, co2_mg, fuel_ml)

    delays: list[float] = []
    arrived_cnt = 0
    inserted_cnt = 0
    wait_sum = 0.0
    dur_sum = 0.0
    co2_mg_sum = 0.0
    fuel_ml_sum = 0.0
    for vid, dep in cohort.items():
        row = info.get(vid)
        if row is not None:
            d, arr, w, dur, co2_mg, fuel_ml = row
            delays.append(max(0.0, d))
            inserted_cnt += 1
            co2_mg_sum += co2_mg
            fuel_ml_sum += fuel_ml
            if arr:
                arrived_cnt += 1
                wait_sum += w
                dur_sum += dur
        else:
            delays.append(max(0.0, h1 - dep))

    n_tot = len(delays)
    if n_tot > 0:
        arr_d = np.asarray(delays, dtype=np.float64)
        p50, p90, p95, p99 = (float(x) for x in np.percentile(arr_d, [50, 90, 95, 99]))
    else:
        p50 = p90 = p95 = p99 = 0.0

    return {
        "p50_delay_s": round(p50, 3),
        "p90_delay_s": round(p90, 3),
        "p95_delay_s": round(p95, 3),
        "p99_delay_s": round(p99, 3),
        "arrived_vehicles": int(arrived_cnt),
        "inserted_vehicles": int(inserted_cnt),
        "throughput_pct": round(100.0 * arrived_cnt / n_tot, 3) if n_tot else 0.0,
        "co2_kg": round(co2_mg_sum / 1e6, 3),
        "co2_per_veh_g": round((co2_mg_sum / inserted_cnt) / 1e3, 3) if inserted_cnt else 0.0,
        "fuel_l": round(fuel_ml_sum / 1e3, 3),
        "mean_waiting_s": round(wait_sum / arrived_cnt, 3) if arrived_cnt else 0.0,
        "mean_duration_s": round(dur_sum / arrived_cnt, 3) if arrived_cnt else 0.0,
    }


@contextlib.contextmanager
def extra_metrics_and_emissions(enabled: bool = True):
    """Enable deterministic SUMO HBEFA emissions and merge extra vehicle-level metrics into `network`."""
    if not enabled:
        yield
        return
    import explore_joint2 as ej
    import focused_sumo

    orig_make = focused_sumo.make_environment
    orig_nm = ej.network_metrics

    em_flags = "--device.emissions.probability 1.0 --device.emissions.deterministic true --emissions.volumetric-fuel true"

    def make_with_emissions(**kwargs):
        cur_cmd = kwargs.get("additional_sumo_cmd")
        kwargs["additional_sumo_cmd"] = " ".join(x for x in (cur_cmd, em_flags) if x)
        return orig_make(**kwargs)

    def network_metrics_with_extra(route_file: Path, tripinfo: Path, h0: float, h1: float) -> dict:
        base = orig_nm(route_file, tripinfo, h0, h1)
        extra = parse_tripinfo_extra(route_file, tripinfo, h0, h1)
        if isinstance(base.get("network"), dict):
            base["network"] = {**base["network"], **extra}
        return base

    focused_sumo.make_environment = make_with_emissions
    ej.network_metrics = network_metrics_with_extra
    try:
        yield
    finally:
        focused_sumo.make_environment = orig_make
        ej.network_metrics = orig_nm


# ----------------------------------------------------------------------------- 3. Stress Perturbations
def apply_demand_surge_xml(
    route_file: Path,
    local: set[str],
    *,
    length_s: float,
    surge_fraction: float,
    rng_seed: int,
) -> tuple[int, set[str]]:
    """Deterministically clone `surge_fraction` (e.g., 0.25) of vehicles in `route_file`, preserving route & vType."""
    tree = ET.parse(route_file)
    root = tree.getroot()
    vtypes = list(root.findall("vType"))
    routes = list(root.findall("route"))
    vehicles = list(root.findall("vehicle"))

    rng = random.Random(int(rng_seed))
    clones = []
    new_local = set(local)
    max_dep = max(0.0, float(length_s) - 0.5)
    for v in vehicles:
        if rng.random() < surge_fraction:
            c = ET.fromstring(ET.tostring(v))
            old_id = v.get("id", "")
            new_id = f"{old_id}_s25"
            c.set("id", new_id)
            dep = min(max_dep, float(v.get("depart", 0.0)) + rng.uniform(0.5, 4.5))
            c.set("depart", f"{dep:.2f}")
            clones.append(c)
            if old_id in local:
                new_local.add(new_id)

    all_vehs = sorted(vehicles + clones, key=lambda el: (float(el.get("depart", 0.0)), el.get("id", "")))
    new_root = ET.Element("routes")
    new_root.extend(vtypes)
    new_root.extend(routes)
    new_root.extend(all_vehs)
    ET.ElementTree(new_root).write(route_file, encoding="utf-8", xml_declaration=True)
    return len(all_vehs), new_local


def apply_driver_shift_xml(route_file: Path) -> None:
    """Perturb Krauss driver parameters in `<vType>` to realistic heterogeneous/cautious urban behavior."""
    tree = ET.parse(route_file)
    root = tree.getroot()
    heavy_classes = {"bus", "truck", "trailer"}
    for vt in root.findall("vType"):
        vclass = (vt.get("vClass") or "passenger").lower()
        vt.set("sigma", "0.5")
        vt.set("tau", "1.25")
        vt.set("minGap", "3.0")
        vt.set("accel", "1.1" if vclass in heavy_classes else "2.1")
        vt.set("speedFactor", "normc(0.95,0.10,0.75,1.15)")
    tree.write(route_file, encoding="utf-8", xml_declaration=True)


@contextlib.contextmanager
def stress_route_perturbation(stress: str, date: str, hour: int, eval_seed: int):
    """Wrap `network_rl.window_routes` to inject demand surge (+25%) or driver shift into the window routes XML."""
    if stress not in ("demand_plus25", "driver_shift"):
        yield
        return
    import network_rl as nr

    orig_window_routes = nr.window_routes

    def perturbed_window_routes(day_routes: Path, origin: int, length: int, out: Path, near=None):
        n_veh, local = orig_window_routes(day_routes, origin, length, out, near)
        if stress == "demand_plus25":
            seed = deterministic_seed("demand_plus25", date, hour, eval_seed)
            n_veh, local = apply_demand_surge_xml(
                out, set(local), length_s=float(length), surge_fraction=0.25, rng_seed=seed
            )
        elif stress == "driver_shift":
            apply_driver_shift_xml(out)
        return n_veh, local

    nr.window_routes = perturbed_window_routes
    try:
        yield
    finally:
        nr.window_routes = orig_window_routes


class NoisyDownstreamMeter(DownstreamMeter):
    """DownstreamMeter with 20% sensor dropout & count noise on controller observations ONLY.

    Ground-truth `self.state` and `self.records` computed in `super().tick()` and `finish()` are untouched.
    """

    def __init__(
        self,
        lays: dict[str, ec.Layout],
        route_file: Path,
        h0: float,
        h1: float,
        keep_records: bool = True,
        max_m: float = DOWNSTREAM_M,
        drop_prob: float = 0.20,
        sensor_seed: int = 42,
    ):
        super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)
        self.drop_prob = float(drop_prob)
        self.sensor_seed = int(sensor_seed)

    def tick(self, conn, t: int) -> None:
        super().tick(conn, t)
        if self.drop_prob <= 0.0:
            return
        p_drop = self.drop_prob
        rng = random.Random(deterministic_seed("sensor_drop20", self.sensor_seed, int(t)))

        noisy_in: dict[str, list[tuple]] = {}
        for x, rows in self.now_in.items():
            kept = []
            for leg, mv, dist, halted, wait, greens in rows:
                if rng.random() < p_drop:
                    continue
                j_dist = max(0.0, float(dist) + rng.uniform(-8.0, 8.0))
                kept.append((leg, mv, j_dist, halted, wait, greens))
            noisy_in[x] = kept
        self.now_in = noisy_in

        noisy_pend: dict[str, list[tuple]] = {}
        for x, rows in self.pending.items():
            noisy_pend[x] = [row for row in rows if rng.random() >= p_drop]
        self.pending = noisy_pend

        noisy_q: dict[str, Counter] = {}
        for x, ctr in self.queue.items():
            nc = Counter()
            for pair, cnt in ctr.items():
                k = sum(1 for _ in range(int(cnt)) if rng.random() >= p_drop)
                if cnt > 0 and rng.random() < 0.05:
                    k += 1
                if k > 0:
                    nc[pair] = k
            noisy_q[x] = nc
        self.queue = noisy_q

        noisy_h: dict[str, int] = {}
        noisy_o: dict[str, float] = {}
        noisy_v: dict[str, int] = {}
        for e in self.ds_chains:
            if rng.random() < p_drop:
                noisy_h[e] = 0
                noisy_o[e] = 0.0
                noisy_v[e] = 0
            else:
                h_val = sum(1 for _ in range(int(self.ds_halting.get(e, 0))) if rng.random() >= p_drop)
                v_val = sum(1 for _ in range(int(self.ds_vehicles.get(e, 0))) if rng.random() >= p_drop)
                o_val = min(1.0, max(0.0, float(self.ds_occupancy.get(e, 0.0)) + rng.uniform(-0.05, 0.05)))
                noisy_h[e] = h_val
                noisy_v[e] = max(h_val, v_val)
                noisy_o[e] = o_val
        self.ds_halting = noisy_h
        self.ds_occupancy = noisy_o
        self.ds_vehicles = noisy_v


# ----------------------------------------------------------------------------- 4. Unified Step 4 Runtime Hooks
@contextlib.contextmanager
def step4_runtime_hooks(
    *,
    sigs_registry: dict[str, ec.Signal],
    has_signals: bool,
    shield_max_extra_s: int = 0,
    pet_recorder=None,
    stress: str = "none",
    date: str = "",
    hour: int = 0,
    eval_seed: int = 42,
    rules_13d: bool = True,
    record_extra: bool = True,
    max_m: float = DOWNSTREAM_M,
):
    """Compose 13-day rules, emissions/extra metrics, route/sensor stress, clearance shield, and PET recording."""
    with use_13d_rules(rules_13d), extra_metrics_and_emissions(record_extra), stress_route_perturbation(stress, date, hour, eval_seed):
        orig_meter = ec.Meter
        orig_signal = ec.Signal
        clear_map = cached_clearing_edges() if shield_max_extra_s > 0 else {}
        last_tls = ec.TLS[-1]
        base_meter_cls = NoisyDownstreamMeter if stress == "sensor_drop20" else DownstreamMeter
        sensor_seed = deterministic_seed("sensor", date, hour, eval_seed)

        class _Step4Meter(base_meter_cls):
            def __init__(self, lays, route_file, h0, h1, keep_records=True):
                if base_meter_cls is NoisyDownstreamMeter:
                    super().__init__(
                        lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m,
                        drop_prob=0.20, sensor_seed=sensor_seed,
                    )
                else:
                    super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)

            def tick(self, conn, t):
                super().tick(conn, t)
                if pet_recorder is not None and not has_signals:
                    pet_recorder.tick(conn, t)

        class _Step4Signal(orig_signal):
            def __init__(self, lay, handover, chooser=None, meter=None, origin_s=0.0):
                super().__init__(lay, handover, chooser=chooser, meter=meter, origin_s=origin_s)
                self._shield_ext = 0
                self._shield_holding = False
                sigs_registry[lay.tls] = self

            def tick(self, conn, t):
                if shield_max_extra_s > 0 and self.switch_at is not None and t >= self.switch_at:
                    edges = clear_map.get(self.lay.tls, {}).get((int(self.cur), int(self.target)), ())
                    can_ext = (
                        self._shield_ext < shield_max_extra_s
                        and count_moving_clearing_vehicles(conn, edges) > 0
                        and can_extend_all_red_safely(self.lay, int(t), int(self.cur), int(self.target), self.served)
                    )
                    if can_ext:
                        conn.trafficlight.setRedYellowGreenState(self.lay.tls, self.phase_state.replace("y", "r"))
                        self._shield_ext += 1
                        self._shield_holding = True
                        self.switch_at = int(t) + 1
                        self.log["shield_ext_s"] += 1
                        if self._shield_ext == 1:
                            self.log["shield_triggers"] += 1
                    elif self._shield_holding:
                        conn.trafficlight.setRedYellowGreenState(self.lay.tls, self.lay.greens[self.target])
                        self.cur, self.since, self.switch_at = self.target, t, None
                        self._shield_ext = 0
                        self._shield_holding = False
                    else:
                        super().tick(conn, t)
                else:
                    super().tick(conn, t)
                if pet_recorder is not None and has_signals and self.lay.tls == last_tls:
                    pet_recorder.tick(conn, t)

        ec.Meter = _Step4Meter
        ec.Signal = _Step4Signal
        try:
            yield
        finally:
            ec.Meter = orig_meter
            ec.Signal = orig_signal


# ----------------------------------------------------------------------------- 5. Worker & Summary
def _build_chooser_factory(task: dict, sigs_registry: dict[str, ec.Signal], lays: dict[str, ec.Layout]):
    policy = task["policy"]
    if policy == "fixc":
        return None

    if policy == "mark":
        actor, man = load_mark(Path(task["mark_dir"]))
        arch = man["arch"]
        specs = {x: phase_spec_of(x) for x in ec.TLS}
        graph = build_road_graph(ec._sumo_net(), lays, active_tls=tuple(ec.TLS), max_neighbors=MAX_NEIGHBORS) if arch == "gnn" else None
        base_factory = GreedyPolicy(arch, actor, sigs_registry, lays, graph, specs).chooser
    elif policy == "m2":
        w = ep_legacy.load_mark(Path(task["m2_dir"]))
        base_factory = lambda x: ep_legacy.Greedy(w)  # noqa: E731
    else:
        base_factory = make_chooser_factory(policy)

    if bool(task.get("fallback", False)) and base_factory is not None:
        return lambda x: CongestionFallbackGuard(base_factory(x))
    return base_factory


def _step4_worker(task: dict) -> tuple[str, dict]:
    import eq12_run as er

    out_file = Path(task["out_file"])
    if out_file.exists():
        return out_file.name, json.loads(gzip.decompress(out_file.read_bytes()))

    torch.set_num_threads(1)
    ensure_map_env("all12")
    rules_13d = bool(task.get("rules_13d", True))
    record_extra = bool(task.get("record_extra", True))
    shield_max = int(task.get("shield_max_extra_s", 0))
    record_pet = bool(task.get("record_pet", False))
    stress = str(task.get("stress", "none"))
    has_signals = task["policy"] != "fixc"

    job = {
        "name": task["name"],
        "date": str(task["date"]),
        "hour": int(task["hour"]),
        "seed": int(task["seed"]),
        "policy": task["policy_label"],
        "handover": er.handover_of(str(task["date"]), int(task["hour"])),
        "work": str(task["work_dir"]),
        "until": task.get("until"),
    }

    def _do_run():
        sigs_registry: dict[str, ec.Signal] = {}
        pet_rec = None
        pet_geos = None
        if record_pet:
            import eq12_pet as ep

            pet_geos, pet_radii = ep.geos()
            pet_rec = ep.Recorder(pet_geos, pet_radii)

        with step4_runtime_hooks(
            sigs_registry=sigs_registry,
            has_signals=has_signals,
            shield_max_extra_s=shield_max,
            pet_recorder=pet_rec,
            stress=stress,
            date=job["date"],
            hour=job["hour"],
            eval_seed=job["seed"],
            rules_13d=rules_13d,
            record_extra=record_extra,
        ):
            lays = ec.layouts()
            chooser_factory = _build_chooser_factory(task, sigs_registry, lays)
            res = er.run_window(job, chooser_factory)

        res["step4_meta"] = {
            "policy": task["policy"],
            "policy_label": task["policy_label"],
            "rules_13d": rules_13d,
            "record_extra": record_extra,
            "shield_max_extra_s": shield_max,
            "fallback": bool(task.get("fallback", False)),
            "stress": stress,
            "mark_dir": task.get("mark_dir"),
            "m2_dir": task.get("m2_dir"),
        }
        if record_pet and pet_rec is not None and pet_geos is not None:
            import eq12_final as ef
            import eq12_pet as ep

            events = {x: ep.analyze(pet_rec, x, job["handover"]) for x in pet_geos}
            p_rows = ef.pet_rows(events)
            res["pet_rows"] = p_rows
            res["pet"] = {x: ef.pet_counts(rows) for x, rows in p_rows.items()}
        return res

    r = _run_with_traci_retry(_do_run, work_dir=Path(task["work_dir"]) / task["name"])
    tmp = out_file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(r, ensure_ascii=False).encode()))
    os.replace(tmp, out_file)
    return out_file.name, r


def summarize_step4_runs(runs: list[dict]) -> dict:
    """Summarize vehicle-weighted delay, p95, throughput, CO2/fuel, safety, shield, fallback, and PET."""
    by_win: dict[tuple[str, int], list[dict]] = {}
    for r in runs:
        by_win.setdefault((str(r["date"]), int(r["hour"])), []).append(r)

    net_td = 0.0
    net_tv = 0
    arrived_tot = 0
    co2_kg_tot = 0.0
    fuel_l_tot = 0.0
    p95_vals: list[float] = []
    win_net: list[float] = []

    for _w, grp in sorted(by_win.items()):
        n_vals = []
        for g in grp:
            net = g.get("network") or {}
            nv = int(net.get("vehicles", 0))
            if nv > 0:
                n_vals.append(float(net.get("mean_delay_s", 0.0)))
                net_tv += nv
                net_td += float(net.get("mean_delay_s", 0.0)) * nv
            if "arrived_vehicles" in net:
                arrived_tot += int(net["arrived_vehicles"])
            if "co2_kg" in net:
                co2_kg_tot += float(net["co2_kg"])
            if "fuel_l" in net:
                fuel_l_tot += float(net["fuel_l"])
            if "p95_delay_s" in net:
                p95_vals.append(float(net["p95_delay_s"]))
        if n_vals:
            win_net.append(statistics.fmean(n_vals))

    k_tail = max(1, math.ceil(len(win_net) * 0.1)) if win_net else 1
    worst10 = statistics.fmean(sorted(win_net, reverse=True)[:k_tail]) if win_net else 0.0

    tls12 = tuple(ec.TLS[:12])
    col_in = sum(r.get("place_collisions", {}).get(x, 0) for r in runs for x in tls12)
    col_net = sum(int(r.get("collisions_total") or 0) for r in runs)
    mg_viol = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in tls12)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in tls12)
    sh_trig = sum((r.get("signals") or {}).get(x, {}).get("shield_triggers", 0) for r in runs for x in tls12)
    sh_ext = sum((r.get("signals") or {}).get(x, {}).get("shield_ext_s", 0) for r in runs for x in tls12)
    fb_trig = sum((r.get("signals") or {}).get(x, {}).get("fallback_triggers", 0) for r in runs for x in tls12)
    fb_dec = sum((r.get("signals") or {}).get(x, {}).get("fallback_decisions", 0) for r in runs for x in tls12)

    out = {
        "runs": len(runs),
        "windows": len(by_win),
        "vehicles_total": int(net_tv),
        "network_vw_delay_s": round(net_td / net_tv, 4) if net_tv else 0.0,
        "network_window_mean_s": round(statistics.fmean(win_net), 4) if win_net else 0.0,
        "network_worst10pct_s": round(worst10, 4),
        "p95_delay_mean_s": round(statistics.fmean(p95_vals), 3) if p95_vals else None,
        "throughput_pct": round(100.0 * arrived_tot / net_tv, 3) if (net_tv and arrived_tot > 0) else None,
        "co2_kg_total": round(co2_kg_tot, 2) if co2_kg_tot > 0 else None,
        "co2_kg_per_run": round(co2_kg_tot / len(runs), 2) if (runs and co2_kg_tot > 0) else None,
        "fuel_l_total": round(fuel_l_tot, 2) if fuel_l_tot > 0 else None,
        "place_collisions": int(col_in),
        "network_collisions": int(col_net),
        "min_green_violations": int(mg_viol),
        "ped_infeasible": int(ped_inf),
        "shield_triggers": int(sh_trig),
        "shield_ext_s": int(sh_ext),
        "fallback_triggers": int(fb_trig),
        "fallback_decisions": int(fb_dec),
    }
    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    if pet_runs:
        p0 = sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in tls12)
        p1 = sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in tls12)
        blk = sum(p.get(x, {}).get("blocked", 0) for p in pet_runs for x in tls12)
        mins = [p[x]["pet_min"] for p in pet_runs for x in tls12 if x in p and p[x].get("pet_min") is not None]
        out["pet"] = {
            "pet_lt_0": int(p0),
            "pet_lt_1": int(p1),
            "blocked": int(blk),
            "pet_min": round(min(mins), 3) if mins else None,
        }
    return out


def run_step4_eval(
    *,
    policy: str,
    split: str,
    seeds: list[int],
    out_dir: Path,
    work_dir: Path,
    workers: int = 8,
    mark_dir: Path | None = None,
    m2_dir: Path | None = None,
    policy_label: str | None = None,
    rules_13d: bool = True,
    record_extra: bool = True,
    shield_max_extra_s: int = 0,
    fallback: bool = False,
    record_pet: bool = False,
    stress: str = "none",
    allow_locked_test: bool = False,
    limit: int | None = None,
    until: int | None = None,
) -> dict:
    if policy == "mark" and mark_dir is None:
        raise ValueError("--mark-dir is required when --policy mark")
    if policy == "m2" and m2_dir is None:
        raise ValueError("--m2-dir is required when --policy m2")

    ensure_map_env("all12")
    wins = split_windows(split, allow_locked_test=allow_locked_test)
    if limit is not None:
        wins = wins[: int(limit)]

    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    tag = policy_label or policy
    if policy_label is None:
        if shield_max_extra_s > 0:
            tag += f"_sh{shield_max_extra_s}"
        if fallback:
            tag += "_fb"
        if stress != "none":
            tag += f"_{stress}"

    tasks = []
    for d, h in wins:
        for s in seeds:
            name = f"{d}_{h:02d}_{tag}_{s}"
            tasks.append({
                "name": name,
                "date": d,
                "hour": h,
                "seed": int(s),
                "policy": policy,
                "policy_label": tag,
                "mark_dir": str(mark_dir) if mark_dir is not None else None,
                "m2_dir": str(m2_dir) if m2_dir is not None else None,
                "rules_13d": bool(rules_13d),
                "record_extra": bool(record_extra),
                "shield_max_extra_s": int(shield_max_extra_s),
                "fallback": bool(fallback),
                "record_pet": bool(record_pet),
                "stress": stress,
                "out_file": str(runs_dir / f"{name}.json.gz"),
                "work_dir": str(work_dir),
                "until": until,
            })

    results = []
    if workers <= 1:
        for t in tasks:
            name, r = _step4_worker(t)
            results.append(r)
            net_d = (r.get("network") or {}).get("mean_delay_s")
            print(f"[step4 {tag}] {name}: delay={net_d}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
            futs = [pool.submit(_step4_worker, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                name, r = fut.result()
                results.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[step4 {tag}] {i}/{len(tasks)} ({name})", flush=True)

    summary = summarize_step4_runs(results)
    summary["config"] = {
        "policy": policy,
        "policy_label": tag,
        "split": split,
        "seeds": [int(s) for s in seeds],
        "rules_13d": bool(rules_13d),
        "record_extra": bool(record_extra),
        "shield_max_extra_s": int(shield_max_extra_s),
        "fallback": bool(fallback),
        "record_pet": bool(record_pet),
        "stress": stress,
    }
    _write_json(out_dir / f"summary_{split}.json", summary)
    return summary


# ----------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="FT2 Step 4 Sealed Blind Test & Stress Evaluator")
    ap.add_argument("--policy", choices=POLICY_CHOICES, required=True)
    ap.add_argument("--mark-dir", type=Path, default=None, help="FT2 mark dir (required for --policy mark)")
    ap.add_argument("--m2-dir", type=Path, default=None, help="Phase 1 M2 mark dir (required for --policy m2)")
    ap.add_argument("--label", default=None, help="Optional policy filename tag")
    ap.add_argument("--split", default="locked_test")
    ap.add_argument("--allow-locked-test", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rules-13d", action="store_true", default=True, help="Apply leak-free 13-day rules (default: on)")
    ap.add_argument("--no-rules-13d", dest="rules_13d", action="store_false")
    ap.add_argument("--record-extra", action="store_true", default=True, help="Record p95, throughput, CO2/fuel (default: on)")
    ap.add_argument("--no-record-extra", dest="record_extra", action="store_false")
    ap.add_argument("--shield", type=int, default=0, help="Pedestrian-safe dynamic clearance shield max extra s")
    ap.add_argument("--fallback", action="store_true", help="Enable CongestionFallbackGuard")
    ap.add_argument("--record-pet", action="store_true", help="Record per-transition PET counts")
    ap.add_argument("--stress", choices=STRESS_CHOICES, default="none")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--until", type=int, default=None)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s = run_step4_eval(
        policy=args.policy,
        split=args.split,
        seeds=args.seeds,
        out_dir=args.out,
        work_dir=args.work,
        workers=args.workers,
        mark_dir=args.mark_dir,
        m2_dir=args.m2_dir,
        policy_label=args.label,
        rules_13d=args.rules_13d,
        record_extra=args.record_extra,
        shield_max_extra_s=args.shield,
        fallback=args.fallback,
        record_pet=args.record_pet,
        stress=args.stress,
        allow_locked_test=args.allow_locked_test,
        limit=args.limit,
        until=args.until,
    )
    print(json.dumps(s, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
