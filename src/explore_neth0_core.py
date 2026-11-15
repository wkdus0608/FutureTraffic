"""[추가 탐색] NETH0 부품 — 12개 지도 이웃 10곳의 여지 재기(사전 등록 results/explore/neth0_20261112/사전등록.md).

이 파일은 SUMO와 맞닿는 부품만 둔다(실험 순서·점수는 explore_neth0.py).
- 녹색 길이 조정(TlsShift): NETR2 ShiftControl과 같은 규칙을 이웃 X 하나에 쓴다(−10·−5·0·+5·+10초, 다음 녹색이 돌려받아 주기 유지).
  X ≠ 204822라서 석천사거리 정책의 이웃 시간표(TM4, 204822만 읽음)는 바꾸지 않는다.
- X 입력(LocalSensorX): NETR2 LocalSensor와 같은 27칸을 X의 연결·접근로·감지 구간(tls_layout)으로 센다.
- 수집 자리(MultiSeat + Collector): NN3MAP·NETR1·NETR2와 같이 12개 지도 평가의 '단순 제어' 자리에 앉아 NR1로 운전하고,
  대상 10곳의 고를 수 있는 판단 지점 중 해시로 뽑은 지점에서 상태를 저장해 X의 허용 조정을 모두 300초 굴린다. 본 판에서는 아무 곳도 바꾸지 않는다.
- 굴림(rollout_worker): 저장 상태에서 첫 판단에 X 후보 조정 → 석천사거리는 NR1, X는 받는 녹색까지 맞춘 뒤 실제 신호, 다른 이웃은 실제 신호.
NETR1·NETR2 부품을 가져다 쓰고, 잠긴 파일·이전 실험 코드는 고치지 않는다. 실행 때 계획기를 부르면 멈춘다.
"""
from __future__ import annotations

import copy
import functools
import os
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
import explore_net12 as a12  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_rollout as er  # noqa: E402
import explore_weight as w  # noqa: E402
import network_rl as nr  # noqa: E402

REFERENCE = ej.NEIGHBOR                  # "204822": NETR2 자료를 같은 규칙으로 뽑아 쓴다(새로 굴리지 않음)
SHIFTS, BASE, K = c2.SHIFTS, c2.BASE, c2.K
WINDOW_S, LOOKAHEAD, MIN_ABSORB_S, SETTLE_S, EPS = c2.WINDOW_S, c2.LOOKAHEAD, c2.MIN_ABSORB_S, c2.SETTLE_S, c2.EPS
LOCAL = c2.LOCAL                         # X 입력 27칸(NETR2와 같은 정의)
INPUT_SIZE = c2.INPUT_SIZE               # 석천사거리 120칸 + X 27칸
ZONE_M = ej.ZONE_M


def neighbor_ids(date: str) -> list[str]:
    import network_signals as ns
    return a12.neighbor_ids(ns.day_programs(str(date))[0])


def targets_of(date: str) -> list[str]:
    """대상 10곳: 이웃 11곳 중 204822를 뺀 나머지(이름순)."""
    return [t for t in neighbor_ids(date) if t != REFERENCE]


# ----------------------------------------------------------------------------- 신호 X의 지도(읽기만)
@functools.lru_cache(maxsize=1)
def _net():
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    return sumolib.net.readNet(str(nr.template_network_12()))


@functools.lru_cache(maxsize=16)
def tls_layout(tls: str) -> dict:
    """신호 X의 연결(번호 → 들어오는 차로·도로, 나가는 도로), 접근로, 감지 구간(정지선에서 거슬러 300 m, 다른 신호 교차로에서 멈춤), 노드, 연결 도로 쌍.
    감지 구간 셈은 explore_joint2.neighbor_layout과 같다(204822에서 같은 값인지 시험한다)."""
    net = _net()
    t = net.getTLS(str(tls))
    links = {}
    for inl, out, idx in t.getConnections():
        links[int(idx)] = (inl.getID(), inl.getEdge().getID(), out.getEdge().getID())
    incoming = sorted({f for _, f, _ in links.values()})
    zone: dict[str, tuple[str, float]] = {}
    for a in incoming:
        frontier = [(a, 0.0)]
        while frontier:
            eid, off = frontier.pop()
            if eid in zone and zone[eid][1] <= off:
                continue
            zone[eid] = (a, off)
            e = net.getEdge(eid)
            if e.getFromNode().getType() == "traffic_light" or off + e.getLength() >= ZONE_M:
                continue
            frontier += [(p.getID(), off + e.getLength()) for p in e.getIncoming() if p.getFunction() != "internal"]
    approaches = tuple(incoming)
    if len(approaches) != 4:
        raise ValueError(f"{tls} 접근로가 4개가 아닙니다: {approaches}")
    return {"links": links, "approaches": approaches, "zone": zone, "zone_of": {a: tuple(sorted(e for e, (x, _) in zone.items() if x == a)) for a in approaches},
            "nodes": sorted({inl.getEdge().getToNode().getID() for inl, _, _ in t.getConnections()}), "edge_pairs": sorted({(f, to) for _, f, to in links.values()})}


# ----------------------------------------------------------------------------- 녹색 길이 조정(SUMO에 붙음)
class TlsShift:
    """신호 X를 실제 신호 프로그램으로 두고, 판단 지점에서만 녹색 길이를 조정한다(NETR2 ShiftControl과 같은 규칙, 시간표 쓰기 없음)."""

    def __init__(self, tls: str, b: dict):
        if str(tls) == REFERENCE:
            raise ValueError("204822는 석천사거리 시간표를 바꿔야 하므로 NETR2 ShiftControl을 쓴다.")
        self.tls, self.b = str(tls), b
        self.durations: list[float] | None = None
        self.states: list[str] | None = None
        self.green_of: list[int | None] | None = None
        self.decided: set[int] = set()
        self.pending: dict | None = None               # {"phase": 받는 녹색 위치, "end": 원래 끝 시각, "shift": 초}
        self.phase_start: dict[int, float] = {}         # 저장 상태를 읽은 SUMO는 지금 현시가 지난 시간을 0으로 보여 준다(NETR2 맥 점검). 굴림은 저장한 시작 시각을 쓴다
        self.log = Counter()
        self.applied: list[dict] = []

    @classmethod
    def for_date(cls, tls: str, date: str) -> "TlsShift":
        import network_signals as ns
        return cls(tls, a12.bounds(ns.day_programs(str(date))[0][str(tls)]))

    def setup(self, conn) -> None:
        pid = conn.trafficlight.getProgram(self.tls)
        logic = next(lg for lg in conn.trafficlight.getAllProgramLogics(self.tls) if lg.programID == pid)
        self.durations = [float(p.duration) for p in logic.phases]
        self.states = [p.state for p in logic.phases]
        self.green_of = [self.b["greens"].index(s) if s in self.b["greens"] else None for s in self.states]

    def export_state(self) -> dict:
        return {"decided": sorted(self.decided), "pending": copy.deepcopy(self.pending)}

    def import_state(self, state: dict) -> None:
        self.decided = set(int(i) for i in state["decided"])
        self.pending = copy.deepcopy(state["pending"])

    def view(self, conn) -> dict:
        return {"phase": int(conn.trafficlight.getPhase(self.tls)), "next": round(float(conn.trafficlight.getNextSwitch(self.tls)), 6), "state": conn.trafficlight.getRedYellowGreenState(self.tls)}

    def tick(self, conn, now: float) -> c2.Decision | None:
        """받는 녹색에 들어왔으면 끝을 원래대로 맞추고, 판단 지점이면 Decision을 돌려준다(조정은 apply가 한다). NETR2 ShiftControl.tick과 같은 순서."""
        if self.durations is None:
            self.setup(conn)
        idx = int(conn.trafficlight.getPhase(self.tls))
        if self.pending is not None:
            if idx == self.pending["phase"]:
                rest = float(self.pending["end"]) - float(now)
                if rest < 1.0 - EPS:
                    raise RuntimeError(f"{self.tls} 받는 녹색의 끝을 맞출 시간이 없습니다: 남은 {rest}초")
                conn.trafficlight.setPhaseDuration(self.tls, rest)
                self.log["absorbed"] += 1
                self.pending = None
            elif idx > self.pending["phase"]:
                raise RuntimeError(f"{self.tls} 받는 녹색을 지나쳤습니다.")
            else:
                return None
        g = self.green_of[idx]
        if g is None or idx in self.decided:
            return None
        nxt = float(conn.trafficlight.getNextSwitch(self.tls))
        r = round(nxt - float(now), 6)
        if not WINDOW_S[0] < r <= WINDOW_S[1] + EPS:
            return None
        self.decided.add(idx)
        spent = float(now) - self.phase_start[idx] if idx in self.phase_start else float(conn.trafficlight.getSpentDuration(self.tls))
        length = round(spent + r, 6)
        ahead, positions = [], []
        k, until = idx + 1, r
        while len(ahead) < LOOKAHEAD and k + 1 < len(self.states):
            if self.green_of[k] is not None or self.green_of[k + 1] is None:
                self.log["irregular"] += 1
                break
            until += self.durations[k] + self.durations[k + 1]
            ahead.append((self.green_of[k + 1], self.durations[k + 1], round(until, 6)))
            positions.append(k + 1)
            k += 2
        opts = c2.shift_options(self.b, g, length, r, ahead)
        self.log["decision_points"] += 1
        self.log["choices"] += int(len(opts) >= 2)
        return c2.Decision(idx=idx, g=g, r=r, length=length, end=float(now) + r, now=float(now), ahead=ahead, positions=positions, options=opts)

    def apply(self, conn, now: float, d: c2.Decision, s: int) -> None:
        if s == 0:
            self.log["kept"] += 1
            return
        if s not in d.options:
            raise ValueError(f"{self.tls} 허용되지 않은 조정입니다: {s}")
        target = d.positions[d.options[s]]
        target_end = d.end + sum(self.durations[k] for k in range(d.idx + 1, target + 1))
        conn.trafficlight.setPhaseDuration(self.tls, d.r + s)
        self.pending = {"phase": int(target), "end": float(target_end), "shift": int(s)}
        self.log["shifted"] += 1
        self.log[f"shift_{s:+d}"] += 1
        self.log[f"green{d.g}_shifted"] += 1
        self.applied.append({"t": float(now), "g": int(d.g), "shift": int(s), "length": d.length, "target_green": int(self.green_of[target]), "target_length": self.durations[target] - s})

    def summary(self) -> dict:
        return {**self.log, "pending_at_end": self.pending is not None}


# ----------------------------------------------------------------------------- X 입력(SUMO 읽기만)
class LocalSensorX:
    """X 입력 27칸(NETR2 LocalSensor와 같은 정의): 녹색별 들어오는 차로의 멈춘 차·차(÷10) 8, 지금 녹색 4, 시간 6, 접근로별 차·멈춘 차(÷20) 8, 하루 중 시각 1."""

    def __init__(self, tls: str, control: TlsShift, origin_s: float):
        self.tls, self.control, self.origin_s = str(tls), control, float(origin_s)
        self.lanes: list[list[str]] | None = None

    def _setup(self, conn) -> None:
        links = conn.trafficlight.getControlledLinks(self.tls)
        self.lanes = [sorted({link[0][0] for i, link in enumerate(links) if link and g[i] in "Gg"}) for g in self.control.b["greens"]]

    def __call__(self, conn, now: float, d: c2.Decision) -> np.ndarray:
        if self.lanes is None:
            self._setup(conn)
        b = self.control.b
        halting = [sum(conn.lane.getLastStepHaltingNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        vehicles = [sum(conn.lane.getLastStepVehicleNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        onehot = [1.0 if k == d.g else 0.0 for k in range(a12.GREENS)]
        lo, hi = c2.band(b, d.g, d.length)
        nxt = d.ahead[0][1] if d.ahead else 0.0
        timing = [(d.length - d.r) / 100.0, d.r / 100.0, d.length / 100.0, lo / 100.0, hi / 100.0, nxt / 100.0]
        lay = tls_layout(self.tls)
        per = []
        for a in lay["approaches"]:
            per += [sum(conn.edge.getLastStepVehicleNumber(e) for e in lay["zone_of"][a]) / 20.0, sum(conn.edge.getLastStepHaltingNumber(e) for e in lay["zone_of"][a]) / 20.0]
        clock = [((self.origin_s + float(now)) % 86400.0) / 86400.0]
        x = np.asarray([*halting, *vehicles, *onehot, *timing, *per, *clock], np.float32)
        if x.shape != (LOCAL,):
            raise ValueError(f"{self.tls} 입력 칸 수가 다릅니다.")
        return x


# ----------------------------------------------------------------------------- 자리(본 판)
class MultiSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(NR1). 판단마다 ① 204822 시간표 대조(NetSeat) ② 수집기 판단 시각 ③ TM4 관측
    ④ 대상 10곳의 판단 지점(본 판은 언제나 0초, 점검용 chooser만 바꿈) ⑤ 석천사거리 선택 ⑥ 고를 수 있는 지점마다 수집기에 알림.
    아무 곳도 바꾸지 않으면 판단·입력은 NetSeat(StackPolicy.act)와 같다."""
    collector = None
    targets: tuple = ()
    chooser = None                                   # 점검용: (X, z, 판단 지점) → 조정
    controls: dict | None = None
    sensors: dict | None = None

    def _setup(self, env) -> None:
        super()._setup(env)
        type(self).controls = {t: TlsShift.for_date(t, self.date) for t in self.targets}
        type(self).sensors = {t: LocalSensorX(t, c, self.origin_s) for t, c in self.controls.items()}

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        self.compare_timetable(env)
        c = self.collector
        if c is not None:
            c.on_decision(env)
        policy = self.policy
        core = policy.core
        core.observe(env)
        allowed = [int(a) for a in allowed]
        x = None
        seen = []
        for t in self.targets:
            ctl = self.controls[t]
            d = ctl.tick(raw, now)
            if d is None or len(d.options) < 2:
                continue
            if x is None:
                x = policy.features(env, self.feature.sensed(env), core)
            z = np.concatenate([x, self.sensors[t](raw, now, d)]).astype(np.float32)
            s = int(self.chooser(t, z, d)) if self.chooser is not None else 0
            ctl.apply(raw, now, d, s)
            seen.append((t, z, d))
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            action = allowed[0]
        else:
            if x is None:
                x = policy.features(env, self.feature.sensed(env), core)
            action = policy.pick(x, allowed)
        if c is not None:
            for t, z, d in seen:
                c.maybe_sample(env, core, t, self.controls[t], z, d, allowed, action)
        return action


class RandomShifts:
    """점검용 무작위 조정: 확률 p로 0초가 아닌 허용 조정 중 하나(곳마다 같은 난수열)."""

    def __init__(self, seed: int, p: float):
        import random
        self.rng, self.p = random.Random(int(seed)), float(p)

    def __call__(self, tls, z, d) -> int:
        others = [s for s in d.options if s != 0]
        return self.rng.choice(others) if others and self.rng.random() < self.p else 0


def driver_policy(job: dict) -> n3.StackPolicy:
    return c2.driver_policy(job)


# ----------------------------------------------------------------------------- 도로망 계량 무리
@functools.lru_cache(maxsize=4)
def _via_all(route_file: str, mtime: float, tls_list: tuple) -> dict[str, frozenset]:
    """차량 파일 → 신호마다 그 신호를 지나는 차(경로에 그 신호 연결 도로 쌍이 있음, explore_joint2 via_204822와 같은 정의). 파일은 한 번만 읽는다."""
    pairs = {t: set(map(tuple, tls_layout(t)["edge_pairs"])) for t in tls_list}
    root = ET.parse(route_file).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route") if r.get("id")}
    out = {t: set() for t in tls_list}
    for v in root.iter("vehicle"):
        edges = routes[v.get("route")] if v.get("route") in routes else v.find("route").get("edges").split()
        steps = set(zip(edges, edges[1:]))
        for t in tls_list:
            if steps & pairs[t]:
                out[t].add(v.get("id"))
    return {t: frozenset(s) for t, s in out.items()}


def _via(route_file: str, mtime: float, tls: str) -> frozenset:
    return _via_all(route_file, mtime, tuple(sorted({*neighbor_ids_cached(), str(tls)})))[str(tls)]


@functools.lru_cache(maxsize=1)
def neighbor_ids_cached() -> tuple:
    """12개 지도의 이웃 11곳(날짜와 무관한 신호 이름, 지도에서 읽음)."""
    from focused_data import TARGET_TLS
    return tuple(sorted(t.getID() for t in _net().getTrafficLights() if t.getID() != TARGET_TLS))


def groups_of(run_dir: Path, movement_of: dict, tls: str) -> dict[str, set]:
    path = Path(run_dir) / c1.ROUTE_NAME
    return {"via": set(_via(str(path), path.stat().st_mtime, str(tls))), "thru": {v for v, m in movement_of.items() if m is not None}}


def collision_events(path: Path, since: float, tls: str, limit: int = 5) -> list[dict]:
    """X 교차로 안 충돌 기록(진단용, 처음 몇 개)."""
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return []
    nodes = tls_layout(tls)["nodes"]
    out = []
    for c in ET.parse(path).getroot().iter("collision"):
        if float(c.get("time", 0)) >= since and any(c.get("lane", "").startswith(f":{n}_") for n in nodes):
            out.append({k: c.get(k) for k in ("time", "type", "lane", "collider", "victim", "colliderSpeed", "victimSpeed")})
            if len(out) >= limit:
                break
    return out


# ----------------------------------------------------------------------------- 굴림 작업자
def rollout_worker(job: dict) -> dict:
    """저장 상태에서 실제 미래로 horizon초: 첫 판단에 X 후보 조정 → 석천사거리 NR1, X는 받는 녹색까지 맞춘 뒤 실제 신호, 다른 이웃은 실제 신호.
    204822는 실제 신호이므로 석천사거리가 보는 시간표와 판단마다 같아야 한다."""
    import network_eval as ne
    started = time.monotonic()
    env = None
    fd, trip_name = tempfile.mkstemp(prefix="nh0_trip_", suffix=".xml")
    os.close(fd)
    fd, coll_name = tempfile.mkstemp(prefix="nh0_coll_", suffix=".xml")
    os.close(fd)
    trip, coll = Path(trip_name), Path(coll_name)
    tls = str(job["tls"])
    try:
        w.configure()
        torch.set_num_threads(1)
        horizon = int(job["horizon_s"])
        net, stack = n3._cached_policy(job["policy_spec"])
        table = _timetable(str(job["date"]))
        labels = job["labels"]
        with nn.planner_free(None):
            env, cons, ts, raw, snap = c1.restore(job, horizon, trip, coll)
            t0 = float(snap["t0"])
            ctl = TlsShift.for_date(tls, job["date"])
            if snap.get("target") != tls or snap["tls"] != job["tls_204820"]:
                raise ValueError(f"저장 상태의 대상·석천사거리 신호가 작업과 다릅니다: {snap.get('target')}, {snap['tls']}")
            if ctl.view(raw) != snap["tls_view"]:
                raise ValueError(f"복원 뒤 {tls} 신호 {ctl.view(raw)}가 저장 순간 {snap['tls_view']}과 다릅니다.")
            desired, movement_of = c1.plan_of(Path(job["run_dir"]))
            greens = [p.state for p in ts.green_phases]
            feature = nn.FeaturePlanner(SimpleNamespace(env=env, movement_of=movement_of, ts=ts), float("inf"))
            core = pt.TM4Core().build(movement_of, greens, job["date"], float(job["origin_s"]), env, movements=feature.p0.movements)
            core.import_state(snap["tm4_state"])
            ctl.import_state(snap["shift_state"])
            ctl.setup(raw)
            sensor = LocalSensorX(tls, ctl, float(job["origin_s"]))
            idx = int(snap["decision"]["idx"])
            ctl.decided.discard(idx)                       # 저장 순간의 판단 지점을 다시 만든다
            ctl.phase_start[idx] = t0 - (float(snap["decision"]["length"]) - float(snap["decision"]["r"]))
            d = ctl.tick(raw, t0)
            if d is None or d.idx != idx or {str(k): v for k, v in d.options.items()} != snap["decision"]["options"]:
                mine = None if d is None else {"idx": d.idx, "r": d.r, "length": d.length, "options": {str(k): v for k, v in d.options.items()}}
                raise ValueError(f"복원 뒤 {tls} 판단 지점·허용 조정이 저장 순간과 다릅니다: 복원 {mine}, 저장 {snap['decision']}")
            allowed = [int(a) for a in cons.allowed(env)]
            if allowed != [int(a) for a in job["allowed"]]:
                raise ValueError(f"복원 뒤 허용 녹색 {allowed}이 저장 순간 {job['allowed']}과 다릅니다.")
            x0 = np.asarray([*feature.sensed(env), *nn.east_cells(core, env)], np.float32)
            z0 = np.concatenate([x0, sensor(raw, t0, d)])
            gap = float(np.max(np.abs(z0 - np.asarray(job["z"], np.float32))))
            if gap > 1e-5:
                raise ValueError(f"복원 뒤 입력 {INPUT_SIZE}칸이 저장 순간과 다릅니다(최대 차이 {gap:.3g}).")
            s = int(job["candidate"])
            ctl.apply(raw, t0, d, s)
            if len(allowed) == 1:
                first = allowed[0]
            else:
                first = n3.choose(net, stack, x0, allowed)[0]
            if s == 0 and first != int(job["executed"]):
                raise ValueError(f"0초 굴림의 석천사거리 첫 녹색 {first}이 본 판 {job['executed']}과 다릅니다.")
            meter = c1.NetMeter(raw, t0, desired, groups_of(Path(job["run_dir"]), movement_of, tls), job["marks"])
            want = {int(h) for h in job.get("trace_at", [])}
            traces: dict[str, dict] = {}
            if 0 in want:
                traces["0"] = bp.trace_table(raw)
            record = Counter()
            follow = c1._follow(net, stack, feature, core)

            def follow_traced(e, permitted):
                now = float(e.sim_step)
                h = int(round(now - t0))
                if h in want and str(h) not in traces:
                    traces[str(h)] = bp.trace_table(raw)
                compare_204822(raw, table, labels, float(job["origin_s"]), now, record)
                if ctl.tick(raw, now) is not None:          # 받는 녹색 뒤 판단 지점은 언제나 0초(실제 신호)
                    ctl.log["kept"] += 1
                return follow(e, permitted)
            _, changed = er.drive(env, cons, follow_traced, int(first), t0, horizon, meter.step)
            if horizon in want:
                traces[str(horizon)] = bp.trace_table(raw)
            absorbed = ctl.pending is None
        env.close()
        env = None
        meter.finish(trip)
        missing = [h for h in job["marks"] if int(h) not in meter.at]
        if missing:
            raise ValueError(f"표시 지점 값이 없습니다: {missing}")
        col = ne.collision_metrics(coll, since=t0)
        return {"ok": True, "candidate": s, "first_green": int(first), "changed_by_rules": int(changed), "collisions_total": int(col["collisions_total"]), "collisions_in_204820": int(col["collisions_in_204820"]),
                "collisions_tls": ej.junction_collisions(coll, tls_layout(tls)["nodes"], t0) if coll.exists() else 0, "absorbed": bool(absorbed), "collision_events_tls": collision_events(coll, t0, tls),
                "timetable": {"checked": record["timetable_checked"], "mismatch": record["timetable_mismatch"]}, "z_gap": gap, "seconds": time.monotonic() - started,
                "marks": {str(h): meter.at[int(h)] for h in job["marks"]}, "traces": traces}
    except BaseException as error:
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        trip.unlink(missing_ok=True)
        coll.unlink(missing_ok=True)


@functools.lru_cache(maxsize=4)
def _timetable(date: str) -> tuple:
    import explore_platoon0 as p0
    return tuple(p0.timetable(str(date)))


def compare_204822(conn, table, labels: dict, origin_s: float, now: float, record: Counter) -> None:
    """204822 실제 신호와 석천사거리가 보는 시간표가 같은지(NN12 compare_timetable과 같은 칸)."""
    second = int(origin_s + float(now)) - n12.TABLE_READ_LAG_S
    if second >= len(table):
        record["timetable_past_midnight"] += 1
        return
    state = conn.trafficlight.getRedYellowGreenState(REFERENCE)
    record["timetable_checked"] += 1
    record["timetable_mismatch"] += int(labels.get(state) != table[second])


# ----------------------------------------------------------------------------- 수집
class Collector(c1.Collector):
    """NETR1·NETR2 Collector와 같은 복원 확인·본 판 비용 셈. 표본은 대상 X마다 해시로 뽑은 고를 수 있는 판단 지점, 굴림은 그 X의 허용 조정 모두."""

    def __init__(self, *args, labels: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels = dict(labels)
        self.by_tls: dict[str, Counter] = {}

    def maybe_sample(self, env, core, tls: str, ctl: TlsShift, z: np.ndarray, d: c2.Decision, allowed: list[int], action: int) -> None:
        r = self.cfg["rollout"]
        cnt = self.by_tls.setdefault(tls, Counter())
        cnt["choices"] += 1
        self.counts["choices"] += 1
        elapsed = float(env.sim_step) - float(self.handover)
        if not c1.sampled(f"{r['salt']}|{tls}", self.sid, elapsed, r["fraction"]):
            return
        cnt["hash_sampled"] += 1
        self.counts["hash_sampled"] += 1
        if elapsed > float(r["last_start_s"]):
            cnt["late_skipped"] += 1
            self.counts["late_skipped"] += 1
            return
        if self.limit is not None and len(self.points) >= self.limit:
            return
        k = len(self.points)
        state_id = f"{self.sid}_p{k:04d}"
        stem = self.state_dir / state_id
        raw = c1.raw_of(env)
        shift_state = ctl.export_state()
        shift_state["decided"] = [i for i in shift_state["decided"] if i != d.idx]
        options = {str(s): v for s, v in d.options.items()}
        # c1.snapshot의 "tls" 칸은 석천사거리 신호 상태다. 대상 이름은 "target"에 둔다(맥 점검에서 덮어써 복원이 모두 어긋났다).
        snap = c1.snapshot(env, stem, core, {"date": self.window["date"], "hour": int(self.window["hour"]), "sid": self.sid, "target": tls, "tls_view": ctl.view(raw),
                                             "shift_state": shift_state, "decision": {"idx": int(d.idx), "options": options, "r": d.r, "length": d.length}})
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        er.types_only_file(Path(self.window["run_dir"]) / c1.ROUTE_NAME)
        horizon = int(r["horizon_s"])
        base = {"stem": str(stem), "run_dir": str(self.window["run_dir"]), "eval_seed": int(self.window["eval_seed"]), "allowed": [int(a) for a in allowed], "horizon_s": horizon,
                "marks": [int(m) for m in r["marks"]], "z": z.tolist(), "date": str(self.window["date"]), "origin_s": float(self.window["origin_s"]), "policy_spec": self.spec,
                "labels": self.labels, "executed": int(action), "tls": tls, "tls_204820": snap["tls"]}
        self.points.append({"state": state_id, "tls": tls, "t0": float(snap["t0"]), "elapsed_s": elapsed, "g": int(d.g), "r": d.r, "length": d.length, "options": options, "executed": 0,
                            "green_executed": int(action), "z": z.tolist()})
        cnt["points"] += 1
        if 0 in self.trace_main:
            self.main_traces[(k, 0)] = bp.trace_table(raw)
        self.main_meter[k] = {"t0": float(snap["t0"]), "tl0": {v: float(raw.vehicle.getTimeLoss(v)) for v in raw.vehicle.getIDList()}, "at": None}
        for s in d.options:
            trace_at = list(self.trace_main) if int(s) == 0 else []
            self.jobs.append((k, int(s), self.pool.submit(rollout_worker, {**base, "candidate": int(s), "trace_at": trace_at})))

    def finish(self) -> dict:
        """굴림 결과를 지점에 붙이고 복원 확인(0초 굴림의 표 = 본 판 표). NETR2 Collector.finish와 같되 X별이다."""
        r = self.cfg["rollout"]
        tol = float(r["restore_check"]["tolerance"])
        cpu, failures, errors = 0.0, [], []
        for p in self.points:
            p["rollouts"] = {s: None for s in p["options"]}
        for k, s, future in self.jobs:
            got = future.result()
            cpu += float(got.get("seconds") or 0.0)
            point = self.points[k]
            if not got["ok"]:
                failures.append(f"{point['state']}({point['tls']}) 조정 {s}: {got['error']}")
                continue
            if got["changed_by_rules"]:
                errors.append(f"{point['state']}({point['tls']}) 조정 {s}: 굴림 중 운영 규칙이 선택을 바꿈")
                continue
            if got["timetable"]["mismatch"]:
                errors.append(f"{point['state']}({point['tls']}) 조정 {s}: 204822 시간표 어긋남 {got['timetable']['mismatch']}")
                continue
            point["rollouts"][str(s)] = {key: got[key] for key in ("collisions_total", "collisions_in_204820", "collisions_tls", "collision_events_tls", "seconds", "marks", "z_gap", "absorbed", "first_green")}
            if s == 0:
                by, gaps = {}, {}
                for h in self.trace_main:
                    main = self.main_traces.get((k, h))
                    mine = got["traces"].get(str(h))
                    by[str(h)] = bool(main is not None and mine is not None and bp.same_table(mine, main, tol))
                    if main is not None and mine is not None:
                        gaps[str(h)] = c1.table_gap(mine, main, tol)
                point["restore_check"] = {"by": by, "gaps": gaps, "ok": bool(by.get(str(self.check_mark), False))}
                main_cost = self.main_cost(k)
                if main_cost is not None:
                    roll = got["marks"][str(self.gap_mark)]
                    point["main_cost"] = main_cost
                    point["restore_check"]["cost_gap"] = {g: {"delay": round(roll[g]["delay"] - main_cost[g]["delay"], 3), "residual": roll[g]["residual"] - main_cost[g]["residual"]} for g in ("net",)}
        checked = mismatched = 0
        mismatched_by = {str(h): 0 for h in self.trace_main}
        for p in self.points:
            if "restore_check" not in p:
                p["restore_check"] = {"by": {}, "ok": False, "error": "0초 굴림이 없음"}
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
                "rollouts": len(self.jobs), "counts": dict(self.counts), "by_tls": {t: dict(c) for t, c in sorted(self.by_tls.items())}, "state_bytes_max": self.state_bytes_max}

    def main_cost(self, k: int) -> dict | None:
        mm = self.main_meter.get(k)
        if mm is None or mm["at"] is None or self.arrivals is None:
            return None
        t0, M = mm["t0"], mm["t0"] + self.gap_mark
        desired, movement_of = c1.plan_of(Path(self.window["run_dir"]))
        arrived = {v: (a[1], a[2]) for v, a in self.arrivals.items() if t0 < a[1] <= M}
        departed = {v: d for v, d in mm["at"]["dep"].items() if d > t0}
        departed.update({v: a[0] for v, a in self.arrivals.items() if t0 < a[1] <= M and a[0] > t0 and v not in mm["tl0"]})
        return c1.mark_costs(t0, M, mm["tl0"], mm["at"]["tl"], mm["at"]["halting"], mm["at"]["pending"], departed, arrived, desired, groups_of(Path(self.window["run_dir"]), movement_of, self.points[k]["tls"]))


def collect_window(job: dict, collector: Collector | None, labels: dict, run_dir: Path, targets: list[str], chooser=None) -> dict:
    """수집 본 판 하나(12개 지도 평가의 run_window 그대로 + 상태 저장 옵션). 본 판은 아무 곳도 바꾸지 않는다(점검용 chooser만 예외)."""
    import network_eval as ne
    import contextlib
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record = Counter()
    policy = driver_policy(job)
    cls = n12.seat_class(MultiSeat, {**job, "name": "N5"}, labels, record, policy=policy, collector=collector, targets=tuple(targets), chooser=chooser)
    states = c1.state_options() if collector is not None else contextlib.nullcontext()
    arrivals = c1.capture_arrivals(collector) if collector is not None else contextlib.nullcontext()
    with n12.seated(cls), nn.planner_free(None), states, arrivals:
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "shift": {t: c.summary() for t, c in (cls.controls or {}).items()}, "applied": {t: c.applied for t, c in (cls.controls or {}).items()}}
