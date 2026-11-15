"""[추가 탐색] NETR1 부품 — 12개 지도에서 상태를 저장하고 되살려 후보 녹색을 굴린다(사전 등록 results/explore/netr1_20261110/사전등록.md).

이 파일은 SUMO와 맞닿는 부품만 둔다(실험 순서·판정은 explore_netr1.py).
- 수집 자리(CollectorSeat): NN3MAP·NET12A와 같이 12개 지도 평가(network_eval.run_window)의 '단순 제어' 자리에 앉아 R3W로 운전한다.
  표본 판단에서는 SUMO 상태(--save-state.rng, 자릿수 20, --route-steps 0)와 파이썬 쪽 기록(신호 객체 값, 운영 규칙, SUMO-RL 차량 기록,
  LocalView 기록, 진입 대기 목록, TM4 기록)을 저장하고 굴림을 작업자에게 맡긴다.
- 굴림(rollout_worker): 새 SUMO가 저장 상태를 읽고 시작한다. 이웃 11곳은 같은 실제 신호 파일, 석천사거리는 첫 5초 후보 녹색 → 그 판을 운전한
  정책(R3W, 계획기 없음). 12개 지도는 운전자 무작위성이 꺼져 있어(sigma 0) 미래는 실제 미래 하나다(같은 상태·같은 행동이면 같은 궤적).
- 도로망 계량(NetMeter): 표시 지점마다 모든 차의 지연 증가(시간 손실 + 진입 대기, 판정의 도로망 지연과 같은 정의)와 멈춘 차.
  석천사거리를 지나는 차(thru)·서→동 직진(we)도 따로 센다.
잠긴 파일·이전 실험 코드는 고치지 않고 가져다 쓴다. 실행 때 계획기를 부르면 멈춘다.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import os
import pickle
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_bprime as bp  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_m4probe_pending as pend  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_rollout as er  # noqa: E402
import explore_weight as w  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import TARGET_TLS  # noqa: E402

STATE_OPTS = er.STATE_OPTS               # --save-state.rng true --save-state.precision 20 --route-steps 0
VIEW_FIELDS = ("_baseline", "_seen", "_queued", "_feeder_wait", "_bound", "_now")
GROUPS = ("net", "thru", "we")           # 모든 차 / 석천사거리를 지나는 차 / 길주로 서→동 직진
ROUTE_NAME, NEIGHBOR_NAME = "train_routes.rou.xml", "neighbors.add.xml"   # WarmStart12Env가 조각 폴더에 쓰는 이름


# ----------------------------------------------------------------------------- 표본 규칙(순수 계산)
def sampled(salt: str, sid: str, elapsed_s: float, fraction: float) -> bool:
    """판단 표본(결과와 무관한 해시 규칙): 같은 조각·같은 경과 초는 언제나 같은 답."""
    value = int(hashlib.sha256(f"{salt}|{sid}|{int(round(elapsed_s))}".encode()).hexdigest()[:8], 16) % 10000
    return value < round(float(fraction) * 10000)


# ----------------------------------------------------------------------------- 수집 본 판의 SUMO 옵션
@contextlib.contextmanager
def state_options():
    """network_eval.run_window이 만드는 SUMO 명령에 상태 저장 옵션을 더한다(같은 프로세스 안, 끝나면 되돌림)."""
    import focused_sumo as fsumo
    original = fsumo.sumo_output_options

    def patched(run_dir):
        command, trip, stats = original(run_dir)
        return f"{command} {STATE_OPTS}", trip, stats
    fsumo.sumo_output_options = patched
    try:
        yield
    finally:
        fsumo.sumo_output_options = original


def raw_of(env):
    """LocalView가 감싼 SUMO 연결의 안쪽(원래 traci 연결)."""
    return getattr(env.sumo, "_conn", env.sumo)


# ----------------------------------------------------------------------------- 저장
def snapshot(env, stem: Path, core, extra: dict) -> dict:
    """판단 직전(운영 규칙을 씌우기 전) 상태를 stem.xml(SUMO) + stem.pkl(파이썬 기록)로 저장한다."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    raw = raw_of(env)
    view = env.sumo
    ts = env.traffic_signals[TARGET_TLS]
    t0 = float(env.sim_step)
    xml = stem.with_suffix(".xml")
    raw.simulation.saveState(str(xml))
    patched = er.neutralize_idle_program(xml, TARGET_TLS)
    snap = {"t0": t0, "idle_program_patched": patched, "signal": er.signal_values(ts), "constraints": copy.deepcopy(env.signal_constraints.__dict__),
            "env_vehicles": copy.deepcopy(env.vehicles), "tls": raw.trafficlight.getRedYellowGreenState(TARGET_TLS), "pending_snapshot": pend.capture_pending(raw),
            "view": {k: copy.deepcopy(getattr(view, k)) for k in VIEW_FIELDS}, "keep": sorted(view._keep), "tm4_state": core.export_state(), **extra}
    stem.with_suffix(".pkl").write_bytes(pickle.dumps(snap))
    return snap


# ----------------------------------------------------------------------------- 되살리기
def restore(job: dict, horizon: int, trip: Path | None, collisions: Path | None):
    """새 SUMO가 저장 상태를 읽고 t0에서 시작한다(12개 지도, 이웃 실제 신호 파일 그대로). (환경, 운영 규칙, 신호, 연결, 기록)."""
    from focused_rl import VEHICLE_MAX_WAIT_S, SignalConstraints, ZoneObservation, zone_queue_reward
    from focused_scenario import AIHUB_YELLOW_S
    from focused_sumo import make_environment
    stem = Path(job["stem"])
    snap = pickle.loads(stem.with_suffix(".pkl").read_bytes())
    t0 = float(snap["t0"])
    run_dir = Path(job["run_dir"])
    types = er.types_only_file(run_dir / ROUTE_NAME)
    extra = f"-a {(run_dir / NEIGHBOR_NAME).resolve()} {STATE_OPTS} --load-state {stem.with_suffix('.xml').resolve()} --begin {int(t0)}"
    if trip is not None:
        extra += f" --tripinfo-output {trip}"
    if collisions is not None:
        extra += f" --collision-output {collisions}"
    for p in extra.split():
        if p.endswith(".xml") and " " in p:
            raise ValueError(f"SUMO에 넘기는 경로에 공백이 있으면 안 됩니다: {p}")
    env = make_environment(seed=int(job["eval_seed"]), net_file=nr.template_network_12(), route_file=types, simulation_duration_sec=int(t0) + int(horizon) + 10,
                           observation_class=ZoneObservation, reward_fn=zone_queue_reward, additional_sumo_cmd=extra, min_green=15, max_green=120, yellow_time=AIHUB_YELLOW_S)
    start = env._start_simulation

    def start_at_t0():                      # SUMO-RL은 시작 시각을 '-b t' 한 덩어리로 넘기므로 --begin을 쓰고 신호 객체의 첫 판단 시각만 t0로 둔다(explore_rollout.restore와 같음)
        env.begin_time = 0
        start()
        env.begin_time = int(t0)
    env._start_simulation = start_at_t0
    chain, feeder = _view_edges()
    nr.use_local_view(env, set(snap["keep"]), list(chain), list(feeder))
    cons = SignalConstraints(max_wait=VEHICLE_MAX_WAIT_S).bind(env)
    try:
        env.reset(seed=int(job["eval_seed"]))
        ts = env.traffic_signals[TARGET_TLS]
        for k, v in snap["signal"].items():
            setattr(ts, k, copy.deepcopy(v))
        cons.__dict__.update(copy.deepcopy(snap["constraints"]))
        env.vehicles = copy.deepcopy(snap["env_vehicles"])
        raw = raw_of(env)
        raw.trafficlight.setRedYellowGreenState(TARGET_TLS, snap["tls"])
        view = env.sumo
        for k, v in snap["view"].items():
            setattr(view, k, copy.deepcopy(v))
        snap["pending_fix_check"] = pend.install_initial_pending(SimpleNamespace(sumo=raw), snap)
        if abs(float(env.sim_step) - t0) > 1e-9:
            raise ValueError(f"복원 시각 {env.sim_step}이 저장 시각 {t0}과 다릅니다.")
        return env, cons, ts, raw, snap
    except BaseException:
        env.close()
        raise


@functools.lru_cache(maxsize=1)
def _view_edges() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """LocalView가 보는 도로(작업자마다 한 번만 지도를 읽는다). WarmStart12Env와 같은 함수다."""
    return tuple(nr.approach_chain_edges()), tuple(nr.approach_feeder_edges())


@functools.lru_cache(maxsize=4)
def _plan(route_file: str, mtime: float) -> tuple[dict, dict]:
    """차량 파일 → (차 → 출발 예정, 차 → 석천사거리 이동 또는 None)."""
    from focused_eval import QueueFirst
    root = ET.parse(route_file).getroot()
    desired = {v.get("id"): float(v.get("depart")) for v in root.iter("vehicle")}
    return desired, QueueFirst.movements(Path(route_file))


def plan_of(run_dir: Path) -> tuple[dict, dict]:
    path = Path(run_dir) / ROUTE_NAME
    return _plan(str(path), path.stat().st_mtime)


def groups_of(movement_of: dict) -> dict[str, set]:
    thru = {v for v, m in movement_of.items() if m is not None}
    we = {v for v, m in movement_of.items() if m == ej.WEST_TO_EAST}
    return {"thru": thru, "we": we}


# ----------------------------------------------------------------------------- 도로망 계량
class NetMeter:
    """표시 지점(t0 + h)마다 그때까지 쌓인 지연(판정의 도로망 지연과 같은 정의: 시간 손실 + 진입 대기)과 멈춘 차.

    explore_rollout.DelayMeter와 같은 셈을 도로망 전체로 한다(매초 구독 대신 표시 지점에서만 묻는다).
      - 시간 손실: 표시 시점에 도로 위인 차는 (그때 값 − t0 값), 그 전에 도착한 차는 (도착 때 최종 값 − t0 값). t0에 도로 위가 아니던 차의 t0 값은 0.
      - 진입 대기: t0 뒤 들어온 차는 (실제 진입 − max(출발 예정, t0)), 아직 못 들어온 차는 (표시 시점 − max(출발 예정, t0)).
      - 남은 정체(residual): 표시 시점에 멈춘(0.1 m/s 미만) 차 + 못 들어온 차."""

    def __init__(self, raw, t0: float, desired: dict, groups: dict[str, set], marks):
        self.raw, self.t0, self.desired, self.groups, self.marks = raw, float(t0), desired, groups, set(int(m) for m in marks)
        self.tl0 = {v: float(raw.vehicle.getTimeLoss(v)) for v in raw.vehicle.getIDList()}
        self.departed: dict[str, float] = {}
        self._marked: dict[int, dict] = {}
        self.at: dict[int, dict] = {}

    def step(self) -> None:
        raw = self.raw
        for v in raw.simulation.getDepartedIDList():
            self.departed[v] = float(raw.vehicle.getDeparture(v))
        h = int(round(float(raw.simulation.getTime()) - self.t0))
        if h in self.marks and h not in self._marked:
            ids = list(raw.vehicle.getIDList())
            self._marked[h] = {"tl": {v: float(raw.vehicle.getTimeLoss(v)) for v in ids}, "halting": {v for v in ids if float(raw.vehicle.getSpeed(v)) < 0.1},
                               "pending": list(raw.simulation.getPendingVehicles()), "departed": dict(self.departed)}

    def finish(self, tripinfo: Path | None) -> dict:
        arrived = read_arrivals(tripinfo)
        for h, m in sorted(self._marked.items()):
            self.at[h] = mark_costs(self.t0, self.t0 + h, self.tl0, m["tl"], m["halting"], m["pending"], m["departed"], {v: (a[1], a[2]) for v, a in arrived.items()}, self.desired, self.groups)
        return self.at


def read_arrivals(tripinfo: Path | None) -> dict[str, tuple[float, float, float]]:
    """tripinfo → 차 → (실제 출발, 도착(못 끝낸 차는 −1), 시간 손실)."""
    if tripinfo is None or not Path(tripinfo).exists() or Path(tripinfo).stat().st_size == 0:
        return {}
    return {t.get("id"): (float(t.get("depart")), float(t.get("arrival", -1)), float(t.get("timeLoss"))) for t in ET.parse(tripinfo).getroot().iter("tripinfo")}


def mark_costs(t0: float, M: float, tl0: dict, on_road_tl: dict, halting, pending, departed: dict, arrived: dict, desired: dict, groups: dict[str, set]) -> dict:
    """NetMeter 셈(순수 계산). arrived = 차 → (도착, 최종 시간 손실), departed = t0 뒤 진입한 차 → 실제 진입 시각."""
    per: dict[str, float] = {}
    done = {v for v, (arr, _) in arrived.items() if 0 <= arr <= M}
    for v, tl in on_road_tl.items():
        if v not in done:
            per[v] = per.get(v, 0.0) + tl - tl0.get(v, 0.0)
    for v in done:
        per[v] = per.get(v, 0.0) + arrived[v][1] - tl0.get(v, 0.0)
    for v, dep in departed.items():                       # 넘기는 쪽이 t0 뒤에 진입한 차만 넣는다
        if dep <= M + 1e-9:
            per[v] = per.get(v, 0.0) + dep - max(desired.get(v, t0), t0)
    for v in pending:
        per[v] = per.get(v, 0.0) + M - max(desired.get(v, t0), t0)
    stuck = set(halting) | set(pending)
    cell = {"net": {"delay": round(sum(per.values()), 3), "residual": len(stuck)}}
    for name, members in groups.items():
        cell[name] = {"delay": round(sum(d for v, d in per.items() if v in members), 3), "residual": len(stuck & members)}
    cell["vehicles"] = len(per)
    return cell


def table_gap(a: dict, b: dict, tol: float) -> dict:
    """차·신호 표 두 개의 차이(복원 확인 보고용): 같은가, 한쪽에만 있는 차, 위치·속도가 다른 차, 가장 큰 위치 차."""
    va, vb = {v[0]: v for v in a["vehicles"]}, {v[0]: v for v in b["vehicles"]}
    both = set(va) & set(vb)
    differ = [v for v in both if va[v][1] != vb[v][1] or abs(va[v][2] - vb[v][2]) > tol or abs(va[v][3] - vb[v][3]) > tol]
    pos = max((abs(va[v][2] - vb[v][2]) for v in both if va[v][1] == vb[v][1]), default=0.0)
    return {"same": bool(bp.same_table(a, b, tol)), "time_same": a["time"] == b["time"], "tls_same": a["tls"] == b["tls"], "pending_same": a["pending"] == b["pending"],
            "only_a": len(set(va) - set(vb)), "only_b": len(set(vb) - set(va)), "differ": len(differ), "lane_differ": sum(va[v][1] != vb[v][1] for v in both), "max_pos_m": round(float(pos), 6)}


# ----------------------------------------------------------------------------- 굴림 작업자
def _follow(net, stack, feature, core):
    def follow(e, permitted):
        core.observe(e)
        permitted = [int(a) for a in permitted]
        if len(permitted) == 1:
            return permitted[0]
        x = np.asarray([*feature.sensed(e), *nn.east_cells(core, e)], np.float32)
        return n3.choose(net, stack, x, permitted)[0]
    return follow


def rollout_worker(job: dict) -> dict:
    """저장 상태에서 실제 미래로 horizon초: 첫 5초 후보 녹색, 이후 그 판을 운전한 정책(계획기 없음). trace_at 초에는 차·신호 표를 남긴다."""
    import network_eval as ne
    started = time.monotonic()
    env = None
    fd, trip_name = tempfile.mkstemp(prefix="nr1_trip_", suffix=".xml")
    os.close(fd)
    fd, coll_name = tempfile.mkstemp(prefix="nr1_coll_", suffix=".xml")
    os.close(fd)
    trip, coll = Path(trip_name), Path(coll_name)
    try:
        w.configure()
        torch.set_num_threads(1)
        horizon = int(job["horizon_s"])
        net, stack = n3._cached_policy(job["policy_spec"])
        with nn.planner_free(None):
            env, cons, ts, raw, snap = restore(job, horizon, trip, coll)
            t0 = float(snap["t0"])
            desired, movement_of = plan_of(Path(job["run_dir"]))
            greens = [p.state for p in ts.green_phases]
            feature = nn.FeaturePlanner(SimpleNamespace(env=env, movement_of=movement_of, ts=ts), float("inf"))
            core = pt.TM4Core().build(movement_of, greens, job["date"], float(job["origin_s"]), env, movements=feature.p0.movements)
            core.import_state(snap["tm4_state"])
            allowed = [int(a) for a in cons.allowed(env)]
            if allowed != [int(a) for a in job["allowed"]]:
                raise ValueError(f"복원 뒤 허용 녹색 {allowed}이 저장 순간 {job['allowed']}과 다릅니다.")
            x0 = np.asarray([*feature.sensed(env), *nn.east_cells(core, env)], np.float32)
            gap = float(np.max(np.abs(x0 - np.asarray(job["x"], np.float32))))
            if gap > 1e-5:
                raise ValueError(f"복원 뒤 입력 120칸이 저장 순간과 다릅니다(최대 차이 {gap:.3g}).")
            if int(job["candidate"]) not in allowed:
                raise ValueError("후보가 허용 녹색이 아닙니다.")
            meter = NetMeter(raw, t0, desired, groups_of(movement_of), job["marks"])
            want = {int(h) for h in job.get("trace_at", [])}
            traces: dict[str, dict] = {}
            if 0 in want:
                traces["0"] = bp.trace_table(raw)               # 불러온 순간 = 저장한 순간이어야 한다
            follow = _follow(net, stack, feature, core)

            def follow_traced(e, permitted):
                # 본 판은 판단 시각(신호 객체 갱신 뒤)에 표를 남기므로 굴림도 판단 시각에 남긴다
                h = int(round(float(e.sim_step) - t0))
                if h in want and str(h) not in traces:
                    traces[str(h)] = bp.trace_table(raw)
                return follow(e, permitted)
            _, changed = er.drive(env, cons, follow_traced, int(job["candidate"]), t0, horizon, meter.step)
            if horizon in want:
                traces[str(horizon)] = bp.trace_table(raw)
        env.close()
        env = None
        meter.finish(trip)
        missing = [h for h in job["marks"] if int(h) not in meter.at]
        if missing:
            raise ValueError(f"표시 지점 값이 없습니다: {missing}")
        col = ne.collision_metrics(coll, since=t0)
        return {"ok": True, "candidate": int(job["candidate"]), "changed_by_rules": int(changed), "collisions_total": int(col["collisions_total"]), "collisions_in_204820": int(col["collisions_in_204820"]),
                "x_gap": gap, "seconds": time.monotonic() - started, "marks": {str(h): meter.at[int(h)] for h in job["marks"]}, "traces": traces}
    except BaseException as error:
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        trip.unlink(missing_ok=True)
        coll.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- 수집 자리
class Collector:
    """한 조각의 표본 판단을 모은다. 행동은 언제나 운전 정책(R3W) 그대로이고, 굴림은 기다리지 않는다.
    limit(점검용) = 굴릴 최대 지점 수, trace_main = 본 판에서 남길 차·신호 표의 경과 초(저장 뒤)."""

    def __init__(self, pool, cfg: dict, window: dict, state_dir: Path, spec: str, *, limit: int | None = None):
        self.pool, self.cfg, self.window, self.state_dir, self.spec, self.limit = pool, cfg, window, Path(state_dir), spec, limit
        r = cfg["rollout"]
        self.trace_main = tuple(int(h) for h in r["trace_main"])
        self.check_mark, self.gap_mark = int(r["check_mark"]), int(r["gap_mark"])     # 복원 확인(불러온 순간), 갈라짐·비용 차이를 재는 시각
        if self.check_mark not in self.trace_main or self.gap_mark not in self.trace_main or int(r["last_start_s"]) + max(self.trace_main) > 3600 - 5:
            raise ValueError("복원 확인·갈라짐 시각이 본 판의 남길 표에 없거나, 마지막 표본 뒤 그 시각이 제어 60분을 넘습니다.")
        self.state_bytes_max = 0
        self.main_meter: dict[int, dict] = {}            # 본 판의 같은 300초 비용(복원 차이를 차량·초로 재기 위함)
        self.arrivals: dict | None = None
        self.sid = window["sid"]
        self.handover: float | None = None
        self.points: list[dict] = []
        self.jobs: list[tuple[int, int, object]] = []
        self.main_traces: dict[tuple[int, int], dict] = {}
        self.counts = {"decisions": 0, "choices": 0, "hash_sampled": 0, "late_skipped": 0}

    def on_decision(self, env) -> None:
        """본 판 판단 시각: 이번 초에 남기기로 한 표를 남긴다(굴림의 같은 초 표와 견줄 것)."""
        now = float(env.sim_step)
        if self.handover is None:
            self.handover = now
        self.counts["decisions"] += 1
        raw = raw_of(env)
        for k, p in enumerate(self.points):
            for h in self.trace_main:
                if h > 0 and abs(now - (p["t0"] + h)) < 1e-9 and (k, h) not in self.main_traces:
                    self.main_traces[(k, h)] = bp.trace_table(raw)
            mm = self.main_meter.get(k)
            if mm is not None and mm["at"] is None and abs(now - (p["t0"] + self.gap_mark)) < 1e-9:
                ids = list(raw.vehicle.getIDList())
                mm["at"] = {"tl": {v: float(raw.vehicle.getTimeLoss(v)) for v in ids}, "halting": {v for v in ids if float(raw.vehicle.getSpeed(v)) < 0.1},
                            "pending": list(raw.simulation.getPendingVehicles()), "dep": {v: float(raw.vehicle.getDeparture(v)) for v in ids if v not in mm["tl0"]}}

    def maybe_sample(self, env, core, x: np.ndarray, allowed: list[int], action: int) -> None:
        r = self.cfg["rollout"]
        self.counts["choices"] += 1
        elapsed = float(env.sim_step) - float(self.handover)
        if not sampled(r["salt"], self.sid, elapsed, r["fraction"]):
            return
        self.counts["hash_sampled"] += 1
        if elapsed > float(r["last_start_s"]):
            self.counts["late_skipped"] += 1
            return
        if self.limit is not None and len(self.points) >= self.limit:
            return
        k = len(self.points)
        state_id = f"{self.sid}_p{k:03d}"
        stem = self.state_dir / state_id
        snap = snapshot(env, stem, core, {"date": self.window["date"], "hour": int(self.window["hour"]), "sid": self.sid})
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        er.types_only_file(Path(self.window["run_dir"]) / ROUTE_NAME)      # 작업자들이 동시에 만들다 부딪히지 않게 본 판에서 먼저 만든다
        horizon = int(r["horizon_s"])
        base = {"stem": str(stem), "run_dir": str(self.window["run_dir"]), "eval_seed": int(self.window["eval_seed"]), "allowed": [int(a) for a in allowed], "horizon_s": horizon,
                "marks": [int(m) for m in r["marks"]], "x": x.tolist(), "date": str(self.window["date"]), "origin_s": float(self.window["origin_s"]), "policy_spec": self.spec}
        self.points.append({"state": state_id, "t0": float(snap["t0"]), "elapsed_s": elapsed, "allowed": base["allowed"], "executed": int(action), "x": x.tolist()})
        raw = raw_of(env)
        if 0 in self.trace_main:
            self.main_traces[(k, 0)] = bp.trace_table(raw)            # 저장한 순간의 표(굴림이 불러온 순간과 견준다)
        self.main_meter[k] = {"t0": float(snap["t0"]), "tl0": {v: float(raw.vehicle.getTimeLoss(v)) for v in raw.vehicle.getIDList()}, "at": None}
        for a in allowed:
            trace_at = list(self.trace_main) if int(a) == int(action) else []
            self.jobs.append((k, int(a), self.pool.submit(rollout_worker, {**base, "candidate": int(a), "trace_at": trace_at})))

    def outstanding(self) -> int:
        return sum(not f.done() for *_, f in self.jobs)

    def futures_list(self) -> list:
        return [f for *_, f in self.jobs]

    def spent(self) -> float:
        done = [f for f in self.futures_list() if f.done() and not f.cancelled() and f.exception() is None]
        return sum(float(f.result().get("seconds") or 0.0) for f in done)

    def finish(self) -> dict:
        """굴림 결과를 지점에 붙이고 복원 확인(실행 녹색 굴림의 표 = 본 판 표)을 한다. 실패가 많으면 멈춘다."""
        r = self.cfg["rollout"]
        tol = float(r["restore_check"]["tolerance"])
        cpu, failures, errors = 0.0, [], []
        for p in self.points:
            p["rollouts"] = {str(a): None for a in p["allowed"]}
        checked = mismatched = 0
        for k, a, future in self.jobs:
            got = future.result()
            cpu += float(got.get("seconds") or 0.0)
            point = self.points[k]
            if not got["ok"]:
                failures.append(f"{point['state']} 녹색 {a}: {got['error']}")
                continue
            if got["changed_by_rules"]:
                errors.append(f"{point['state']} 녹색 {a}: 굴림 중 운영 규칙이 선택을 바꿈")
                continue
            point["rollouts"][str(a)] = {key: got[key] for key in ("collisions_total", "collisions_in_204820", "seconds", "marks", "x_gap")}
            if a == point["executed"]:
                by, gaps = {}, {}
                for h in self.trace_main:
                    main = self.main_traces.get((k, h))
                    mine = got["traces"].get(str(h))
                    by[str(h)] = bool(main is not None and mine is not None and bp.same_table(mine, main, tol))
                    if main is not None and mine is not None:
                        gaps[str(h)] = table_gap(mine, main, tol)
                point["restore_check"] = {"by": by, "gaps": gaps, "ok": bool(by.get(str(self.check_mark), False))}
                main_cost = self.main_cost(k)
                if main_cost is not None:
                    roll = got["marks"][str(self.gap_mark)]
                    point["main_cost"] = main_cost
                    point["restore_check"]["cost_gap"] = {g: {"delay": round(roll[g]["delay"] - main_cost[g]["delay"], 3), "residual": roll[g]["residual"] - main_cost[g]["residual"]} for g in GROUPS}
        mismatched_by = {str(h): 0 for h in self.trace_main}
        for p in self.points:
            if "restore_check" not in p:
                p["restore_check"] = {"by": {}, "ok": False, "error": "실행 녹색 굴림이 없음"}
            checked += 1
            mismatched += not p["restore_check"]["ok"]
            for h in mismatched_by:
                mismatched_by[h] += not p["restore_check"]["by"].get(h, False)
        allowed_failures = max(3, int(float(r["max_failed_rollout_fraction"]) * len(self.jobs)))
        if len(failures) > allowed_failures:
            errors.insert(0, f"굴림 실패 {len(failures)}/{len(self.jobs)}개(허용 {allowed_failures}), 첫 번째: {failures[0]}")
        self.cleanup()
        if errors:
            raise RuntimeError(f"수집 판 실패({len(errors)}건): {errors[0]}")
        gaps = [abs(p["restore_check"]["cost_gap"]["net"]["delay"]) for p in self.points if "cost_gap" in p["restore_check"]]
        drift = [p["restore_check"]["gaps"][str(self.gap_mark)]["differ"] for p in self.points if str(self.gap_mark) in p["restore_check"].get("gaps", {})]
        divergence = {"cost_gap_points": len(gaps), "net_delay_gap_abs_mean": float(np.mean(gaps)) if gaps else None, "net_delay_gap_abs_max": float(np.max(gaps)) if gaps else None,
                      "vehicles_differ_mean": float(np.mean(drift)) if drift else None}
        return {"checked": checked, "mismatched": mismatched, "mismatched_by": mismatched_by, "divergence": divergence, "rollout_cpu_seconds": cpu, "rollout_failures": len(failures), "first_failure": failures[0] if failures else None,
                "rollouts": len(self.jobs), "counts": dict(self.counts), "state_bytes_max": self.state_bytes_max}

    def main_cost(self, k: int) -> dict | None:
        """본 판의 [t0, t0 + 확인 시각] 비용(굴림과 같은 셈). 본 판 기록이 없으면 None."""
        mm = self.main_meter.get(k)
        if mm is None or mm["at"] is None or self.arrivals is None:
            return None
        t0, M = mm["t0"], mm["t0"] + self.gap_mark
        desired, movement_of = plan_of(Path(self.window["run_dir"]))
        arrived = {v: (a[1], a[2]) for v, a in self.arrivals.items() if t0 < a[1] <= M}       # 굴림의 tripinfo처럼 t0 뒤 도착한 차만
        departed = {v: d for v, d in mm["at"]["dep"].items() if d > t0}
        departed.update({v: a[0] for v, a in self.arrivals.items() if t0 < a[1] <= M and a[0] > t0 and v not in mm["tl0"]})
        return mark_costs(t0, M, mm["tl0"], mm["at"]["tl"], mm["at"]["halting"], mm["at"]["pending"], departed, arrived, desired, groups_of(movement_of))

    def cleanup(self) -> None:
        for p in self.points:
            stem = self.state_dir / p["state"]
            stem.with_suffix(".xml").unlink(missing_ok=True)
            stem.with_suffix(".pkl").unlink(missing_ok=True)


class CollectorSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(R3W). 판단은 StackPolicy.act와 같은 순서이고, 표본 판단에서만 Collector가 상태를 저장한다."""
    collector: Collector | None = None

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        self.compare_timetable(env)
        c = self.collector
        c.on_decision(env)
        policy = self.policy
        core = policy.core
        core.observe(env)
        allowed = [int(a) for a in allowed]
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            return allowed[0]
        x = policy.features(env, self.feature.sensed(env), core)
        action = policy.pick(x, allowed)
        c.maybe_sample(env, core, x, allowed, action)
        return action


def collect_window(job: dict, collector: Collector, labels: dict, run_dir: Path) -> dict:
    """수집 본 판 하나(12개 지도 평가의 run_window 그대로 + 상태 저장 옵션). metrics.json은 run_dir에 생긴다."""
    import network_eval as ne
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record = Counter()
    net, manifest = nn.load_model(Path(job["model_dir"]))
    if nn.model_identity(Path(job["model_dir"])) != job["n5_identity"] or manifest["world"] != n3.WORLD:
        raise ValueError("석천사거리 모델이 설정에 고정한 것과 다릅니다.")
    policy = n3.StackPolicy(net, "R3W", [(nn.load_model(Path(d))[0], float(t_)) for d, t_ in job["stack"]])
    with n12.seated(n12.seat_class(CollectorSeat, {**job, "name": "N5"}, labels, record, policy=policy, collector=collector)), nn.planner_free(None), state_options(), capture_arrivals(collector):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}}


@contextlib.contextmanager
def capture_arrivals(collector: Collector):
    """본 판이 끝날 때 tripinfo(지우기 전)에서 차별 출발·도착·시간 손실을 읽어 둔다(복원 차이를 재는 본 판 비용용)."""
    import network_eval as ne
    original = ne.window_metrics

    def wrapped(route_file, tripinfo, *args, **kwargs):
        collector.arrivals = read_arrivals(tripinfo)
        return original(route_file, tripinfo, *args, **kwargs)
    ne.window_metrics = wrapped
    try:
        yield
    finally:
        ne.window_metrics = original
