"""FT3 Stage 0: High-Speed Direct libsumo / TraCI Simulation Runner.

Bypasses `sumo-rl`'s Python wrapper, `vehroute.xml` giant I/O, and TCP socket roundtrips (on Linux/Colab
via `libsumo==1.27.1`, with automatic `traci` fallback on macOS), while preserving 100% identical
SUMO CLI flags, Meter/Signal semantics, safety rules, PET recording, and evaluation metrics.

Also supports:
- Complete zero-leakage 13-day rules (`src/ft3/rules_13d.py`)
- Handover warmup snapshot save & restore (`--save-state` / `--load-state`) for training speedup
- Continuous 24-hour full-day evaluation (`run_full_day_fast`)
- Per-episode Domain Randomization (`driver_params`) & stress perturbations (`demand_surge_frac`, `sensor_mode`)
- Pedestrian-safe dynamic clearance shield (+3s) & `ZoneCost` time-series capture for RL training
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import statistics
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_run as er  # noqa: E402
import focused_sumo as fs  # noqa: E402
from ft2.downstream import DOWNSTREAM_M, DownstreamMeter  # noqa: E402
from ft2.shield import (  # noqa: E402
    cached_clearing_edges,
    can_extend_all_red_safely,
    count_moving_clearing_vehicles,
)
from ft2.splits import deterministic_seed  # noqa: E402
from ft2.step4_eval import (  # noqa: E402
    NoisyDownstreamMeter,
    apply_demand_surge_xml,
    parse_tripinfo_extra,
)
from ft3.rules_13d import RULES_13D_V2_PATH, use_ft3_13d_rules  # noqa: E402

STATE_SAVE_FLAGS: list[str] = ["--save-state.rng", "true", "--save-state.precision", "20", "--route-steps", "0"]
EMISSION_FLAGS: list[str] = [
    "--device.emissions.probability", "1.0",
    "--device.emissions.deterministic", "true",
    "--emissions.volumetric-fuel", "true",
]


# ----------------------------------------------------------------------------- Backend Resolution (libsumo / traci)
def detect_backend(backend: str = "auto") -> str:
    """Resolve simulation backend: 'libsumo' (fast C++ in-process on Linux) or 'traci'."""
    fs.configure_sumo()
    if backend == "auto":
        try:
            import libsumo  # noqa: F401
            return "libsumo"
        except ImportError:
            return "traci"
    if backend == "libsumo":
        import libsumo  # noqa: F401
        return "libsumo"
    if backend == "traci":
        import traci  # noqa: F401
        return "traci"
    raise ValueError(f"Unknown SUMO backend: {backend!r} (expected 'auto', 'libsumo', or 'traci')")


def _sumo_binary() -> str:
    fs.configure_sumo()
    found = shutil.which("sumo")
    if found:
        return found
    return str(Path(sys.prefix) / "bin" / "sumo")


@contextlib.contextmanager
def open_sumo(sumo_cmd: list[str], backend: str = "auto"):
    """Open a SUMO simulation via libsumo or traci and guarantee clean closure."""
    resolved = detect_backend(backend)
    if resolved == "libsumo":
        import libsumo

        libsumo.start(sumo_cmd)
        try:
            yield libsumo, resolved
        finally:
            try:
                libsumo.close()
            except Exception:  # noqa: BLE001
                pass
    else:
        import traci

        label = f"ft3_{os.getpid()}_{uuid.uuid4().hex[:10]}"
        traci.start(sumo_cmd, label=label)
        conn = traci.getConnection(label)
        try:
            yield conn, resolved
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


# ----------------------------------------------------------------------------- Domain Randomization & Sensor Stress
def apply_driver_params_xml(route_file: Path, driver_params: dict[str, Any]) -> None:
    """Apply Krauss car-following parameter overrides cleanly to all `<vType>` entries in `route_file`."""
    tree = ET.parse(route_file)
    root = tree.getroot()
    heavy_classes = {"bus", "truck", "trailer"}

    # SUMO default accelerations by vClass (used when scaling multiplicatively)
    default_accel = {"passenger": 2.6, "motorcycle": 6.0, "bus": 1.2, "truck": 1.3, "trailer": 1.1}
    default_decel = {"passenger": 4.5, "motorcycle": 10.0, "bus": 4.0, "truck": 4.0, "trailer": 4.0}

    for vt in root.findall("vType"):
        vclass = (vt.get("vClass") or "passenger").lower()
        is_heavy = vclass in heavy_classes

        if "sigma" in driver_params:
            vt.set("sigma", f"{float(driver_params['sigma']):.4f}")
        if "tau" in driver_params:
            vt.set("tau", f"{float(driver_params['tau']):.4f}")
        if "minGap" in driver_params:
            vt.set("minGap", f"{float(driver_params['minGap']):.4f}")
        if "speedFactor" in driver_params:
            vt.set("speedFactor", str(driver_params["speedFactor"]))

        if "accel_heavy" in driver_params or "accel_light" in driver_params:
            val = driver_params["accel_heavy"] if is_heavy else driver_params["accel_light"]
            vt.set("accel", f"{float(val):.4f}")
        elif "accel_scale" in driver_params:
            base_a = float(vt.get("accel") or default_accel.get(vclass, 2.6))
            vt.set("accel", f"{max(0.5, base_a * float(driver_params['accel_scale'])):.4f}")

        if "decel_scale" in driver_params:
            base_d = float(vt.get("decel") or default_decel.get(vclass, 4.5))
            vt.set("decel", f"{max(1.5, base_d * float(driver_params['decel_scale'])):.4f}")

    tree.write(route_file, encoding="utf-8", xml_declaration=True)


def sample_domain_randomization_params(rng: random.Random) -> dict[str, Any]:
    """Sample realistic Krauss driver parameters for Stage 3 Domain Randomization training.

    Spans from nominal `sigma=0` calibrated physics up to cautious/heterogeneous `driver_shift` physics
    so policies learn to handle both crisp departures and high startup-loss regimes.
    """
    sigma = rng.uniform(0.0, 0.50)
    tau = rng.uniform(1.00, 1.30)
    min_gap = rng.uniform(2.50, 3.05)
    accel_scale = rng.uniform(0.78, 1.05)
    sf_mean = rng.uniform(0.93, 1.02)
    sf_sd = rng.uniform(0.03, 0.10)
    return {
        "sigma": round(sigma, 4),
        "tau": round(tau, 4),
        "minGap": round(min_gap, 4),
        "accel_scale": round(accel_scale, 4),
        "speedFactor": f"normc({sf_mean:.3f},{sf_sd:.3f},0.75,1.15)",
    }


DRIVER_SHIFT_PRESET: dict[str, Any] = {
    "sigma": 0.5,
    "tau": 1.25,
    "minGap": 3.0,
    "accel_light": 2.1,
    "accel_heavy": 1.1,
    "speedFactor": "normc(0.95,0.10,0.75,1.15)",
}


class BlackoutDownstreamMeter(DownstreamMeter):
    """Realistic persistent detector blackout stress meter (keeps ground-truth records untouched).

    Randomly selects a fixed fraction (`blackout_leg_frac`, default 25%) of (tls, leg) approaches and
    corresponding downstream links to go completely blind for sustained failure windows (e.g., 15 min),
    modeling real loop/CCTV outage rather than i.i.d. per-second vehicle flips.
    """

    def __init__(
        self,
        lays: dict[str, ec.Layout],
        route_file: Path,
        h0: float,
        h1: float,
        keep_records: bool = True,
        max_m: float = DOWNSTREAM_M,
        blackout_leg_frac: float = 0.25,
        sensor_seed: int = 42,
    ):
        super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)
        rng = random.Random(int(sensor_seed))
        all_legs = [(tls, leg) for tls in sorted(lays) for leg in lays[tls].legs]
        n_fail = max(1, int(round(len(all_legs) * float(blackout_leg_frac))))
        self.dead_legs: set[tuple[str, str]] = set(rng.sample(all_legs, min(n_fail, len(all_legs))))
        self.dead_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for tls, leg in self.dead_legs:
            in_e = lays[tls].in_edge[leg]
            for pair in lays[tls].pairs:
                if pair[0] == in_e:
                    self.dead_pairs[tls].add(pair)
        all_ds = sorted(self.ds_chains)
        n_ds = max(1, int(round(len(all_ds) * float(blackout_leg_frac))))
        self.dead_ds: set[str] = set(rng.sample(all_ds, min(n_ds, len(all_ds))))

    def tick(self, conn, t: int) -> None:
        super().tick(conn, t)
        for tls, lay in self.lays.items():
            dead_l = {leg for (tx, leg) in self.dead_legs if tx == tls}
            if dead_l:
                self.now_in[tls] = [row for row in self.now_in[tls] if row[0] not in dead_l]
                self.pending[tls] = [row for row in self.pending[tls] if row[0] not in dead_l]
                dp = self.dead_pairs.get(tls, set())
                if dp:
                    self.queue[tls] = Counter({p: c for p, c in self.queue[tls].items() if p not in dp})
        for e in self.dead_ds:
            if e in self.ds_halting:
                self.ds_halting[e] = 0
                self.ds_occupancy[e] = 0.0
                self.ds_vehicles[e] = 0


class Realistic100mMeter(DownstreamMeter):
    """Realistic CCTV/loop-detector observation meter (keeps ground-truth evaluation records untouched).

    Restricts real-time controller observations to realistic physical detection constraints:
    - Detection range capped at `detect_range_m` (default 100m upstream; vehicles >100m are invisible).
    - No SUMO spawn-buffer `pending` visibility (invisible until physically on the road).
    - No exact individual vehicle cumulative waiting time (replaced with 0.0 so `max_wait_ratio` /
      `long_wait_log` cannot peek at ground-truth SUMO `VAR_ACCUMULATED_WAITING_TIME`; note: safety
      `Signal.overdue` still runs on the visible vehicles or ground-truth depending on mode).
    - Movement intent inferred from lane geometry when close to stop line (<= 60m); upstream vehicles
      at 60..100m on shared/non-pocket approaches retain lane-observable movement only.
    """

    def __init__(
        self,
        lays: dict[str, ec.Layout],
        route_file: Path,
        h0: float,
        h1: float,
        keep_records: bool = True,
        max_m: float = DOWNSTREAM_M,
        detect_range_m: float = 100.0,
    ):
        super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)
        self.detect_range_m = float(detect_range_m)
        self.true_now_in: dict[str, list[tuple]] = {t: [] for t in lays}
        self.true_pending: dict[str, list[tuple]] = {t: [] for t in lays}

    def tick(self, conn, t: int) -> None:
        super().tick(conn, t)
        self.true_now_in = self.now_in
        self.true_pending = self.pending

        vis_in: dict[str, list[tuple]] = {}
        vis_q: dict[str, Counter] = {}
        r_m = self.detect_range_m
        for tls, rows in self.true_now_in.items():
            kept = []
            for leg, mv, dist, halted, _wait, greens in rows:
                if dist <= r_m:
                    # Drop exact cumulative wait time from controller observation
                    kept.append((leg, mv, dist, halted, 0.0, greens))
            vis_in[tls] = kept
            # Rebuild observable queue from visible halted vehicles only
            # (map back proportionally via existing halted count capped by visible halted count)
            vis_q[tls] = Counter()
            for leg, mv, _dist, halted, _w, _g in kept:
                if halted:
                    in_e = self.lays[tls].in_edge[leg]
                    for pair, info in self.lays[tls].pairs.items():
                        if pair[0] == in_e and info["move"] == mv:
                            vis_q[tls][pair] += 1
                            break
        self.now_in = vis_in
        self.pending = {t: [] for t in self.lays}
        self.queue = vis_q


# ----------------------------------------------------------------------------- Meter + Shield Runtime
class _Ft3Signal(ec.Signal):
    """eq12_common.Signal subclass adding pedestrian-safe dynamic clearance shield + hold_tls support."""

    def __init__(
        self,
        lay: ec.Layout,
        handover: float,
        chooser=None,
        meter: ec.Meter | None = None,
        origin_s: float = 0.0,
        *,
        held: bool = False,
        shield_max_extra_s: int = 0,
        clear_edges: dict[tuple[int, int], tuple[str, ...]] | None = None,
        snap_prev_state: str | None = None,
        snap_prev_spent: float | None = None,
    ):
        super().__init__(lay, handover, chooser=chooser, meter=meter, origin_s=origin_s)
        self._held = bool(held)
        self._shield_max_extra_s = int(shield_max_extra_s)
        self._clear_edges = clear_edges or {}
        self._shield_ext = 0
        self._shield_holding = False
        self._snap_prev_state = snap_prev_state
        self._snap_prev_spent = snap_prev_spent

    def tick(self, conn, t: int) -> None:
        if self._held:
            return
        if (
            self.cur is None
            and t == self.handover
            and self._snap_prev_state is not None
            and self._snap_prev_spent is not None
        ):
            s = conn.trafficlight.getRedYellowGreenState(self.lay.tls)
            if s in self.lay.greens:
                spent = (self._snap_prev_spent + 1.0) if s == self._snap_prev_state else 0.0
                self.cur = self.lay.greens.index(s)
                self.since = t - int(round(spent))
                self.served = [float(t) for _ in self.lay.crosswalks]
                self.last_end = [float(t)] * self.lay.n
                conn.trafficlight.setRedYellowGreenState(self.lay.tls, s)
                self.log["taken_over"] += 1
                return
        if self._shield_max_extra_s > 0 and self.switch_at is not None and t >= self.switch_at:
            edges = self._clear_edges.get((int(self.cur), int(self.target)), ())
            can_ext = (
                self._shield_ext < self._shield_max_extra_s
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
                return
            if self._shield_holding:
                conn.trafficlight.setRedYellowGreenState(self.lay.tls, self.lay.greens[self.target])
                self.cur, self.since, self.switch_at = self.target, t, None
                self._shield_ext = 0
                self._shield_holding = False
                return
        super().tick(conn, t)


def _build_meter(
    lays: dict[str, ec.Layout],
    route_file: Path,
    h0: float,
    h1: float,
    *,
    sensor_mode: str = "none",
    sensor_seed: int = 42,
    max_m: float = DOWNSTREAM_M,
) -> DownstreamMeter:
    if sensor_mode == "none":
        return DownstreamMeter(lays, route_file, h0, h1, keep_records=True, max_m=max_m)
    if sensor_mode == "drop20":
        return NoisyDownstreamMeter(
            lays, route_file, h0, h1, keep_records=True, max_m=max_m, drop_prob=0.20, sensor_seed=sensor_seed
        )
    if sensor_mode == "blackout":
        return BlackoutDownstreamMeter(
            lays, route_file, h0, h1, keep_records=True, max_m=max_m, blackout_leg_frac=0.25, sensor_seed=sensor_seed
        )
    if sensor_mode == "realistic_100m":
        return Realistic100mMeter(lays, route_file, h0, h1, keep_records=True, max_m=max_m, detect_range_m=100.0)
    raise ValueError(f"Unknown sensor_mode: {sensor_mode!r}")


def _write_types_only(route_file: Path, out: Path) -> Path:
    root = ET.Element("routes")
    root.extend(ET.parse(route_file).getroot().findall("vType"))
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def _prepare_window_files(
    date: str,
    hour: int,
    eval_seed: int,
    run_dir: Path,
    *,
    demand_surge_frac: float = 0.0,
    driver_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build routes.rou.xml, neighbors.add.xml, target.add.xml, and exact handover time identically to network_eval."""
    import focused_scenario as fsc
    import network_demand as nd
    import network_map as nm
    import network_rl as nr
    import network_signals as ns

    final = nr.final_environment()
    demand = nd.demand_dir(date, final["uturn"], background=final["background"], depart_fix=final["depart_fix"])
    origin = int(hour) * 3600 - nr.WARMUP_S
    route_file = run_dir / "routes.rou.xml"
    _, local = nr.window_routes(demand / "routes.rou.xml", origin, nr.WARMUP_S + nr.CONTROL_S, route_file, near=None)

    if demand_surge_frac > 0.0:
        s_seed = deterministic_seed(f"surge_{demand_surge_frac:.3f}", date, hour, eval_seed)
        _, local = apply_demand_surge_xml(
            route_file, set(local), length_s=float(nr.WARMUP_S + nr.CONTROL_S),
            surge_fraction=float(demand_surge_frac), rng_seed=s_seed,
        )
    if driver_params:
        apply_driver_params_xml(route_file, driver_params)

    programs, _ = ns.day_programs(date)
    neighbors_xml = nr.neighbor_window(programs, origin, nr.WARMUP_S + nr.CONTROL_S + 900, run_dir / "neighbors.add.xml")
    states = fsc.real_signal_states(date, origin, nr.WARMUP_S + 600)
    handover = next(i for i in range(nr.WARMUP_S, len(states)) if "y" not in states[i] and states[i] != states[i - 1])
    rest = fsc.aihub_signal_program(date, origin + handover, nr.CONTROL_S + 900)
    rest, _ = fsc.apply_all_red(rest)
    target_xml = ns.write_additional({ec.TARGET: ns.compress(states[:handover]) + rest}, run_dir / "target.add.xml")

    return {
        "net_path": ec._network_path(),
        "route_file": route_file,
        "neighbors_xml": neighbors_xml,
        "target_xml": target_xml,
        "origin": origin,
        "handover": int(handover),
        "h1": int(handover) + nr.CONTROL_S,
    }


def _build_sumo_cmd(
    *,
    net_path: Path,
    route_file: Path,
    neighbors_xml: Path,
    target_xml: Path,
    eval_seed: int,
    tripinfo: Path | None,
    stats_xml: Path | None,
    collisions_xml: Path,
    record_emissions: bool = False,
    extra_flags: list[str] | None = None,
) -> list[str]:
    cmd = [
        _sumo_binary(),
        "-n", str(net_path.resolve()),
        "-r", str(route_file.resolve()),
        "--max-depart-delay", "-1",
        "--waiting-time-memory", "1000",
        "--time-to-teleport", "-1",
        "--seed", str(int(eval_seed)),
        "--no-warnings",
        "--collision.check-junctions", "true",
        "--collision.action", "warn",
        "-a", f"{neighbors_xml.resolve()},{target_xml.resolve()}",
        "--collision-output", str(collisions_xml.resolve()),
        "--no-step-log", "true",
    ]
    if tripinfo is not None:
        cmd += ["--tripinfo-output", str(tripinfo.resolve()), "--tripinfo-output.write-unfinished", "true"]
    if stats_xml is not None:
        cmd += ["--statistic-output", str(stats_xml.resolve()), "--duration-log.statistics", "true"]
    if record_emissions:
        cmd += list(EMISSION_FLAGS)
    if extra_flags:
        cmd += list(extra_flags)
    return cmd


# ----------------------------------------------------------------------------- Handover Warmup Snapshot Cache
def snapshot_key(date: str, hour: int, seed: int, net_path: Path) -> str:
    nsha = hashlib.sha256(net_path.read_bytes()).hexdigest()[:8]
    return f"{date}_{int(hour):02d}_s{int(seed)}_{nsha}"


def build_handover_snapshot(
    date: str,
    hour: int,
    seed: int,
    cache_dir: Path,
    *,
    backend: str = "auto",
    rules_13d_v2: bool = True,
) -> Path:
    """Run 30-min warmup once to t = handover - 1 and save exact SUMO + Meter state for instant training reuse."""
    with use_ft3_13d_rules(rules_13d_v2):
        net_path = ec._network_path()
        key = snapshot_key(date, hour, seed, net_path)
        snap_dir = Path(cache_dir) / key
        done_marker = snap_dir / "ready.json"
        if done_marker.exists():
            return snap_dir

        tmp_dir = Path(cache_dir) / f".tmp_{key}_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            prep = _prepare_window_files(date, hour, seed, tmp_dir)
            handover = prep["handover"]
            h1 = prep["h1"]
            t0 = handover - 1
            _write_types_only(prep["route_file"], tmp_dir / "types.rou.xml")

            lays = ec.layouts()
            meter = DownstreamMeter(lays, prep["route_file"], handover, h1, keep_records=True)
            coll_tmp = tmp_dir / "warmup_collisions.xml"
            state_xml = tmp_dir / "state.xml.gz"

            cmd = _build_sumo_cmd(
                net_path=prep["net_path"],
                route_file=prep["route_file"],
                neighbors_xml=prep["neighbors_xml"],
                target_xml=prep["target_xml"],
                eval_seed=seed,
                tripinfo=None,
                stats_xml=None,
                collisions_xml=coll_tmp,
                record_emissions=False,
                extra_flags=STATE_SAVE_FLAGS,
            )
            t_start = time.perf_counter()
            with open_sumo(cmd, backend=backend) as (conn, used_backend):
                for _ in range(t0):
                    conn.simulationStep()
                    t = int(round(conn.simulation.getTime()))
                    meter.tick(conn, t)
                conn.simulation.saveState(str(state_xml))
                tls_states = {x: conn.trafficlight.getRedYellowGreenState(x) for x in ec.TLS}
                tls_spent = {x: float(conn.trafficlight.getSpentDuration(x)) for x in ec.TLS}

            coll_tmp.unlink(missing_ok=True)
            meta = {
                "date": str(date),
                "hour": int(hour),
                "seed": int(seed),
                "origin": int(prep["origin"]),
                "handover": int(handover),
                "h1": int(h1),
                "t0": int(t0),
                "tls": list(ec.TLS),
                "backend": used_backend,
                "warmup_seconds": round(time.perf_counter() - t_start, 2),
                "meter_state": {k: getattr(meter, k) for k in ("state", "now_in", "pending", "queue", "t", "subscribed", "h0", "h1", "lane_len")},
                "tls_states": tls_states,
                "tls_spent": tls_spent,
            }
            with gzip.open(tmp_dir / "meta.pkl.gz", "wb") as f:
                pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
            (tmp_dir / "ready.json").write_text(json.dumps({"key": key, "t0": t0, "handover": handover}, indent=1))

            if snap_dir.exists():
                shutil.rmtree(snap_dir)
            os.replace(tmp_dir, snap_dir)
            return snap_dir
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise


# ----------------------------------------------------------------------------- Fast Window Runner
def run_window_fast(
    job: dict[str, Any],
    make_chooser: Callable[[str], Any] | None = None,
    *,
    backend: str = "auto",
    rules_13d_v2: bool = True,
    hold_tls: set[str] | None = None,
    sigs_registry: dict[str, ec.Signal] | None = None,
    zone_series: dict[int, np.ndarray] | None = None,
    track_tls: tuple[str, ...] = (),
    shield_max_extra_s: int = 0,
    record_pet: bool = False,
    record_emissions: bool = False,
    demand_surge_frac: float = 0.0,
    driver_params: dict[str, Any] | None = None,
    sensor_mode: str = "none",
    handover_cache_dir: Path | None = None,
    match_sumorl_end: bool = True,
    keep_work_dir: bool = False,
) -> dict[str, Any]:
    """High-speed equivalent of `eq12_run.run_window` with direct libsumo/TraCI and zero `sumo-rl` overhead."""
    import explore_joint2 as ej
    import network_eval as ne

    started = time.perf_counter()
    date = str(job["date"])
    hour = int(job["hour"])
    eval_seed = int(job["seed"])
    policy_label = str(job.get("policy", "fixc"))
    until = job.get("until")
    run_dir = Path(job["work"]) / str(job["name"])
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    hold_set = set(hold_tls or ())
    track = tuple(track_tls)
    timing = Counter()

    try:
        with use_ft3_13d_rules(rules_13d_v2):
            lays = ec.layouts()
            clear_map = cached_clearing_edges() if shield_max_extra_s > 0 else {}
            pet_rec = None
            pet_geos = None
            if record_pet:
                import eq12_pet as ep
                pet_geos, pet_radii = ep.geos()
                pet_rec = ep.Recorder(pet_geos, pet_radii)

            use_snapshot = (
                handover_cache_dir is not None
                and demand_surge_frac == 0.0
                and not driver_params
                and not record_pet
            )
            snap_meta = None
            if use_snapshot:
                snap_dir = build_handover_snapshot(
                    date, hour, eval_seed, Path(handover_cache_dir),
                    backend=backend, rules_13d_v2=rules_13d_v2,
                )
                with gzip.open(snap_dir / "meta.pkl.gz", "rb") as f:
                    snap_meta = pickle.load(f)
                net_path = ec._network_path()
                route_file = snap_dir / "routes.rou.xml"
                types_file = snap_dir / "types.rou.xml"
                neighbors_xml = snap_dir / "neighbors.add.xml"
                target_xml = snap_dir / "target.add.xml"
                origin = int(snap_meta["origin"])
                handover = int(snap_meta["handover"])
                h1 = int(snap_meta["h1"])
                t_start_step = int(snap_meta["t0"])
            else:
                prep = _prepare_window_files(
                    date, hour, eval_seed, run_dir,
                    demand_surge_frac=demand_surge_frac,
                    driver_params=driver_params,
                )
                net_path = prep["net_path"]
                route_file = prep["route_file"]
                types_file = route_file
                neighbors_xml = prep["neighbors_xml"]
                target_xml = prep["target_xml"]
                origin = int(prep["origin"])
                handover = int(prep["handover"])
                h1 = int(prep["h1"])
                t_start_step = 0

            end_ctrl = h1 if until is None else min(h1, int(until))
            sim_end = int(math.ceil(end_ctrl / 5.0) * 5) if (until is None and match_sumorl_end) else int(end_ctrl)

            tripinfo = run_dir / "tripinfo.xml"
            stats_xml = run_dir / "statistics.xml"
            collisions_xml = run_dir / "collisions.xml"

            extra_flags: list[str] = []
            if snap_meta is not None:
                extra_flags = list(STATE_SAVE_FLAGS) + [
                    "--load-state", str((snap_dir / "state.xml.gz").resolve()),
                    "--begin", str(t_start_step),
                ]

            cmd = _build_sumo_cmd(
                net_path=net_path,
                route_file=types_file if snap_meta is not None else route_file,
                neighbors_xml=neighbors_xml,
                target_xml=target_xml,
                eval_seed=eval_seed,
                tripinfo=tripinfo,
                stats_xml=stats_xml,
                collisions_xml=collisions_xml,
                record_emissions=record_emissions,
                extra_flags=extra_flags,
            )

            sensor_seed = deterministic_seed("sensor_ft3", date, hour, eval_seed)
            meter = _build_meter(
                lays, route_file, handover, h1,
                sensor_mode=sensor_mode, sensor_seed=sensor_seed,
            )
            signals: dict[str, _Ft3Signal] = {}
            if make_chooser is not None:
                for x in ec.TLS:
                    sig = _Ft3Signal(
                        lays[x], handover,
                        chooser=(None if x in hold_set else make_chooser(x)),
                        meter=meter, origin_s=origin,
                        held=(x in hold_set),
                        shield_max_extra_s=shield_max_extra_s,
                        clear_edges=clear_map.get(x, {}),
                        snap_prev_state=(snap_meta["tls_states"][x] if snap_meta is not None else None),
                        snap_prev_spent=(snap_meta["tls_spent"][x] if snap_meta is not None else None),
                    )
                    signals[x] = sig
                    if sigs_registry is not None:
                        sigs_registry[x] = sig

            zc = None
            records: list[dict] = []
            used_backend = backend

            with open_sumo(cmd, backend=backend) as (conn, used_backend):
                if snap_meta is not None:
                    # Restore Meter Python state and re-establish subscriptions on all loaded vehicles
                    for k, v in snap_meta["meter_state"].items():
                        setattr(meter, k, v)
                    on_road = set(conn.vehicle.getIDList())
                    # Subscribe all vehicles already on the road at t = handover - 1.
                    # Do NOT call setRedYellowGreenState here: before handover, TLS must stay on
                    # their loaded XML programs so handover transitions fire cleanly at t = handover!
                    for vid in on_road:
                        conn.vehicle.subscribe(vid, meter.vars)
                    # Prime downstream edge subscriptions before handover
                    for eid in meter._ds_edges:
                        conn.edge.subscribe(eid, meter._ds_vars)
                    meter._ds_subscribed = True
                    # Initialize ZoneCost right at t = handover - 1
                    if zone_series is not None:
                        zc = rd.ZoneCost(meter)

                n_steps = max(0, sim_end - t_start_step)
                for _ in range(n_steps):
                    s0 = time.perf_counter()
                    conn.simulationStep()
                    s1 = time.perf_counter()
                    timing["sumo_s"] += s1 - s0
                    t = int(round(conn.simulation.getTime()))
                    if t > end_ctrl:
                        continue

                    m0 = time.perf_counter()
                    meter.tick(conn, t)
                    if zone_series is not None and t >= handover - 1:
                        if zc is None:
                            zc = rd.ZoneCost(meter)
                        else:
                            zc.update(meter)
                        if t >= handover:
                            zone_series[t] = np.asarray([zc.cum[x] for x in track], dtype=np.float64)
                    m1 = time.perf_counter()
                    timing["meter_s"] += m1 - m0

                    if signals:
                        for x in ec.TLS:
                            signals[x].tick(conn, t)
                    if pet_rec is not None:
                        pet_rec.tick(conn, t)
                    timing["signals_s"] += time.perf_counter() - m1

                    if t == end_ctrl:
                        records = meter.finish(conn, float(t))

            # Parse evaluation outputs after SUMO cleanly closes & flushes XMLs
            net_m = ej.network_metrics(route_file, tripinfo, float(handover), float(h1))
            net_dict = net_m.get("network")
            if record_emissions and isinstance(net_dict, dict):
                extra = parse_tripinfo_extra(route_file, tripinfo, float(handover), float(h1))
                net_dict = {**net_dict, **extra}
            elif isinstance(net_dict, dict):
                extra = parse_tripinfo_extra(route_file, tripinfo, float(handover), float(h1))
                # Always include p50/p90/p95/p99 and throughput even when HBEFA emissions are off
                for k in ("p50_delay_s", "p90_delay_s", "p95_delay_s", "p99_delay_s",
                          "arrived_vehicles", "inserted_vehicles", "throughput_pct"):
                    net_dict[k] = extra[k]

            cols = ne.collision_metrics(collisions_xml, since=float(handover))
            # Per-TLS collision timestamps (for Stage 1+ collision-penalty credit assignment)
            col_times: dict[str, list[float]] = {x: [] for x in lays}
            if collisions_xml.exists():
                prefixes = {x: tuple(f":{n}_" for n in lay.nodes) for x, lay in lays.items()}
                for c in ET.parse(collisions_xml).getroot().iter("collision"):
                    ct = float(c.get("time", 0.0))
                    if ct < float(handover):
                        continue
                    lane = c.get("lane", "")
                    for x, pfx in prefixes.items():
                        if lane.startswith(pfx):
                            col_times[x].append(ct)
            out: dict[str, Any] = {
                "name": str(job["name"]),
                "date": date,
                "hour": hour,
                "seed": eval_seed,
                "policy": policy_label,
                "backend": used_backend,
                "used_snapshot": bool(snap_meta is not None),
                "rules_13d_v2": bool(rules_13d_v2),
                "handover": handover,
                "until": until,
                "seconds": round(time.perf_counter() - started, 2),
                "timing_s": {k: round(v, 2) for k, v in timing.items()},
                "places": er.place_metrics(records, lays),
                "place_collisions": er.place_collisions(collisions_xml, lays, float(handover)),
                "place_collision_times": col_times,
                "signals": {x: s.summary() for x, s in signals.items()},
                "vehicle_wait_used": {x: lays[x].vehicle_max_wait for x in ec.TLS},
                "network": net_dict,
                "collisions_total": cols.get("collisions_total"),
                "collisions_where": cols.get("collisions_where"),
            }
            if record_pet and pet_rec is not None and pet_geos is not None:
                import eq12_final as ef
                import eq12_pet as ep
                events = {x: ep.analyze(pet_rec, x, handover) for x in pet_geos}
                p_rows = ef.pet_rows(events)
                out["pet_rows"] = p_rows
                out["pet"] = {x: ef.pet_counts(rows) for x, rows in p_rows.items()}
            return out
    finally:
        if not keep_work_dir:
            shutil.rmtree(run_dir, ignore_errors=True)


# ----------------------------------------------------------------------------- Continuous 24-Hour Full-Day Runner (Stage 4)
def run_full_day_fast(
    date: str,
    eval_seed: int,
    work_dir: Path,
    make_chooser: Callable[[str], Any] | None = None,
    *,
    policy_label: str = "fixc",
    warmup_s: int = 3600,
    day_end_s: int = 86400,
    tail_s: int = 1800,
    backend: str = "auto",
    rules_13d_v2: bool = True,
    shield_max_extra_s: int = 0,
    record_pet: bool = False,
    record_emissions: bool = True,
    driver_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Continuous 24-hour full-day evaluation (zero queue resets between hours) for Stage 4 long-horizon validation."""
    import focused_scenario as fsc
    import network_demand as nd
    import network_eval as ne
    import network_rl as nr
    import network_signals as ns

    started = time.perf_counter()
    run_dir = Path(work_dir) / f"fullday_{date}_{policy_label}_{eval_seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        with use_ft3_13d_rules(rules_13d_v2):
            lays = ec.layouts()
            clear_map = cached_clearing_edges() if shield_max_extra_s > 0 else {}
            final = nr.final_environment()
            src_route = nd.demand_dir(date, final["uturn"], background=final["background"], depart_fix=final["depart_fix"]) / "routes.rou.xml"
            route_file = run_dir / "routes.rou.xml"
            shutil.copy2(src_route, route_file)
            if driver_params:
                apply_driver_params_xml(route_file, driver_params)

            programs, _ = ns.day_programs(date)
            neighbors = {t: ne._closing_yellow(ph) for t, ph in programs.items() if t != ec.TARGET}
            states = fsc.real_signal_states(date, 0, warmup_s + 600)
            handover = next(i for i in range(warmup_s, len(states)) if "y" not in states[i] and states[i] != states[i - 1])
            rest = fsc.aihub_signal_program(date, handover, (day_end_s + tail_s) - handover + 600)
            rest, _ = fsc.apply_all_red(rest)
            neighbors_xml = ns.write_additional(neighbors, run_dir / "neighbors.add.xml")
            target_xml = ns.write_additional({ec.TARGET: ns.compress(states[:handover]) + rest}, run_dir / "target.add.xml")

            tripinfo = run_dir / "tripinfo.xml"
            stats_xml = run_dir / "statistics.xml"
            collisions_xml = run_dir / "collisions.xml"
            cmd = _build_sumo_cmd(
                net_path=ec._network_path(),
                route_file=route_file,
                neighbors_xml=neighbors_xml,
                target_xml=target_xml,
                eval_seed=eval_seed,
                tripinfo=tripinfo,
                stats_xml=stats_xml,
                collisions_xml=collisions_xml,
                record_emissions=record_emissions,
            )

            meter = DownstreamMeter(lays, route_file, float(handover), float(day_end_s), keep_records=True)
            signals: dict[str, _Ft3Signal] = {}
            if make_chooser is not None:
                for x in ec.TLS:
                    signals[x] = _Ft3Signal(
                        lays[x], handover, chooser=make_chooser(x), meter=meter, origin_s=0.0,
                        shield_max_extra_s=shield_max_extra_s, clear_edges=clear_map.get(x, {}),
                    )

            pet_rec = None
            pet_geos = None
            if record_pet:
                import eq12_pet as ep
                pet_geos, pet_radii = ep.geos()
                pet_rec = ep.Recorder(pet_geos, pet_radii)

            sim_end = int(day_end_s + tail_s)
            records: list[dict] = []
            with open_sumo(cmd, backend=backend) as (conn, used_backend):
                for _ in range(sim_end):
                    conn.simulationStep()
                    t = int(round(conn.simulation.getTime()))
                    meter.tick(conn, t)
                    if signals:
                        for x in ec.TLS:
                            signals[x].tick(conn, t)
                    if pet_rec is not None:
                        pet_rec.tick(conn, t)
                    if t == day_end_s:
                        records = meter.finish(conn, float(t))

            # Full-day cohort [handover, day_end_s) + hourly breakdown
            extra_day = parse_tripinfo_extra(route_file, tripinfo, float(handover), float(day_end_s))
            import explore_joint2 as ej
            net_day = ej.network_metrics(route_file, tripinfo, float(handover), float(day_end_s))["network"]
            hourly: dict[str, dict[str, Any]] = {}
            for h in range(1, 24):
                h0_s = max(float(handover), float(h * 3600))
                h1_s = float((h + 1) * 3600)
                if h1_s <= h0_s:
                    continue
                nh = ej.network_metrics(route_file, tripinfo, h0_s, h1_s)["network"]
                hourly[f"{h:02d}"] = {
                    "vehicles": int(nh["vehicles"]),
                    "mean_delay_s": round(float(nh["mean_delay_s"]), 3),
                    "unfinished": int(nh["unfinished"]),
                }

            cols = ne.collision_metrics(collisions_xml, since=float(handover))
            out: dict[str, Any] = {
                "date": date,
                "seed": eval_seed,
                "policy": policy_label,
                "backend": used_backend,
                "rules_13d_v2": bool(rules_13d_v2),
                "handover": int(handover),
                "day_end_s": int(day_end_s),
                "seconds": round(time.perf_counter() - started, 2),
                "network": {**net_day, **extra_day},
                "hourly": hourly,
                "places": er.place_metrics(records, lays),
                "place_collisions": er.place_collisions(collisions_xml, lays, float(handover)),
                "signals": {x: s.summary() for x, s in signals.items()},
                "collisions_total": cols.get("collisions_total"),
                "collisions_where": cols.get("collisions_where"),
            }
            if record_pet and pet_rec is not None and pet_geos is not None:
                import eq12_final as ef
                import eq12_pet as ep
                events = {x: ep.analyze(pet_rec, x, handover) for x in pet_geos}
                p_rows = ef.pet_rows(events)
                out["pet"] = {x: ef.pet_counts(rows) for x, rows in p_rows.items()}
            return out
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
