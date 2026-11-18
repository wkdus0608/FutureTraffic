"""EQ12 공통 부품(3단계) — 12곳(석천사거리 포함)이 같은 정의로 쓰는 감지 구간·입력·운영 규칙·신호 실행·곳별 측정.

사전 등록 results/explore/eq12_20261118/사전등록.md 2·3·4·7절. 12곳 모두 이 파일 하나를 쓰고 곳마다 다른 분기는 없다
(값만 곳마다 다르다: 녹색 4개·최소 녹색·횡단보도·전환 전적색·차량 최대 누적 대기·감지 구간). 석천도 이 코드로 돈다.

부품:
- Layout(곳): rules.json(2단계 규칙)·all_red.json(2단계 전적색, 339절 A)·12개 지도에서 다리 4개, 연결(진입 도로 → 진출 도로)별
  이동(좌·직·우, 유턴은 좌)과 그 연결에 녹색을 주는 녹색 번호, 감지 구간(정지선에서 거슬러 300 m, 다른 신호 교차로에서 멈춤,
  explore_neth0_core.tls_layout과 같은 셈).
- Meter: 1초마다 12곳 감지 구간의 차를 본다(SUMO 구독, 차의 움직임은 바꾸지 않음). 차는 경로상 다음에 지날 신호의 구간에만 속한다.
  - 지금 상태(입력·규칙용): 곳마다 구간 안 차(다리·이동·정지선까지 거리·멈춤·자기 구간 누적 대기·녹색을 주는 번호)와 진입 대기 차.
  - 자기 구간 누적 대기 = 그 곳 구간에 들어온 뒤 쌓인 대기(SUMO 누적 대기 − 들어올 때 값) + 그 구간에서 출발한 차의 출발 대기.
    다른 교차로에서 기다린 시간은 넣지 않는다(자기 정보만, 석천 LocalView의 '구간에 처음 보인 때 값을 뺌'과 같은 생각).
  - 기록(심판·규칙 기준값용): 구간을 지난 차마다 곳 지연 = 구간 안 시간 손실(SUMO timeLoss 증가분, 실제 시간 − 빈 도로 시간) +
    구간에서 출발한 차의 출발 대기, 자기 구간 누적 대기. 구간 끝 = 그 곳의 나가는 도로에 올라선 때(교차로 안에서 선 시간 포함).
    조각이 끝날 때 구간 안 차는 그때까지 값(하한), 못 들어온 차는 끝 − 출발 예정(하한)으로 넣는다(271절 '0으로 세는 오류'를 피함).
- Signal(곳): '다음 신호 고르기' 실행. 녹색이 켜진 뒤 최소 녹색이 지나면 5초마다 판단, 바꾸면 황색 4초 + 그 전환의 전적색.
  운영 규칙(석천 v6 focused_rl.SignalConstraints와 같은 네 가지): 최소 녹색, 보행 최대 대기(미리 계산해 지킬 수 있는 선택만),
  최대 녹색 120초, 차량 최대 누적 대기(그 기준 이상 기다린 차가 있으면 그 차의 녹색으로, 보행 규칙을 지킬 때만).
  allowed = 규칙이 바꾸지 않고 그대로 실행할 선택. 고르는 쪽(chooser)은 그 안에서만 고른다.
- observation(): 12곳 같은 항목·같은 칸 수(68칸, 4절). 방법 2는 곳 구분 12칸을 뒤에 더한다(one_hot).
"""
from __future__ import annotations

import functools
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

RULES = PROJECT / "results/explore/eq12_20261118/safety/rules.json"
ALL_RED = PROJECT / "results/explore/eq12_20261118/pet/all_red.json"
MIN_GREEN = PROJECT / "config/eq12_min_green_v1.json"      # 최소 녹색 = min(규칙 값, 실제 운영 1% 값), src/eq12_min_green.py
VEHICLE_WAIT = PROJECT / "config/eq12_vehicle_wait_v1.json"   # 3-2 측정값(341절, src/eq12_fixc.py vehicle-wait)
TARGET = "204820"
TLS = ["201292", "201293", "201300", "201301", "201305", "201306", "201329", "201330", "204820", "204822", "204920",
       "cluster_204796_205202"]
ZONE_M = 300.0
YELLOW_S = 4
DECISION_S = 5
MAX_GREEN_S = 120
HALT_MPS = 0.1                     # SUMO 대기 정의(이 속도 미만이면 멈춤)
DIST_BINS_M = (75.0, 150.0, 225.0)  # 움직이는 차의 정지선까지 거리 칸 4개: 0~75·75~150·150~225·225 m 이상
LONG_WAIT_FRACTION = 0.5           # '오래 기다린 차' = 자기 구간 누적 대기가 그 곳 차량 최대 누적 대기의 절반 이상
COUNT_SCALE = 10.0
TIME_SCALE_S = 300.0
MOVES = ("l", "s", "r")
MOVE_OF_DIR = {"l": "l", "L": "l", "t": "l", "s": "s", "r": "r", "R": "r"}
OBS_SIZE = 4 * (2 * len(MOVES) + len(DIST_BINS_M) + 1 + 1 + 1) + 4 * 3 + 2 + 4 + 2   # 68
OBS_SIZE_SHARED = OBS_SIZE + len(TLS)                                                # 방법 2(곳 구분 12칸)


# ----------------------------------------------------------------------------- 값 읽기
@functools.lru_cache(maxsize=1)
def rules_all() -> dict:
    return json.loads(RULES.read_text())["tls"]


@functools.lru_cache(maxsize=1)
def all_red_all() -> dict:
    a = json.loads(ALL_RED.read_text())
    if not isinstance(a.get("seokcheon"), dict):
        raise SystemExit("all_red.json에 석천 값이 없습니다(339절 A가 반영되지 않음).")
    return {TARGET: a["seokcheon"], **a["neighbors"]}


@functools.lru_cache(maxsize=1)
def min_greens() -> dict:
    """곳 → 최소 녹색 4개(초). 규칙 값이 실제 운영보다 길면 실제 운영 1% 값으로 줄인 값(사전 등록 6절 2번). rules.json과 짝이 맞아야 한다."""
    import hashlib
    m = json.loads(MIN_GREEN.read_text())
    if m["rules_sha256"] != hashlib.sha256(RULES.read_bytes()).hexdigest():
        raise ValueError("eq12_min_green_v1.json이 지금 rules.json으로 만든 것이 아닙니다")
    return {x: [int(v) for v in r["phase_min_s"]] for x, r in m["tls"].items()}


@functools.lru_cache(maxsize=1)
def vehicle_waits() -> dict:
    """곳 → 차량 최대 누적 대기(초), 12곳 모두 EQ12FIXC 측정값(341절). 파일이 없으면 멈춘다(규칙이 몰래 꺼지지 않게)."""
    return {k: float(v) for k, v in json.loads(VEHICLE_WAIT.read_text())["max_cumulative_wait_s"].items()}


@functools.lru_cache(maxsize=1)
def _network_path() -> Path:
    import network_map as nm
    return nm.network_12()


@functools.lru_cache(maxsize=1)
def _sumo_net():
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    return sumolib.net.readNet(str(_network_path()))


@functools.lru_cache(maxsize=1)
def _tl_links() -> dict:
    """곳 → 연결 번호 → (진입 도로, 진출 도로, 방향)."""
    out = defaultdict(dict)
    for c in ET.parse(_network_path()).getroot().iter("connection"):
        if c.get("tl"):
            out[c.get("tl")][int(c.get("linkIndex"))] = (c.get("from"), c.get("to"), c.get("dir"))
    return dict(out)


# ----------------------------------------------------------------------------- 곳의 모양
class Layout:
    def __init__(self, tls: str, vehicle_max_wait: float | None = None):
        r = rules_all()[tls]
        self.tls = tls
        self.greens: list[str] = r["greens"]
        self.n = len(self.greens)
        if self.n != 4:
            raise ValueError(f"{tls}: 녹색이 4개가 아닙니다")
        self.phase_min_rule: list[int] = [int(x) for x in r["phase_min_s"]]     # 규칙 정의 값(석천 = 잠근 값)
        self.phase_min: list[int] = min_greens()[tls]                           # 실제로 쓰는 값(실제 운영보다 길면 줄임)
        if any(a > b for a, b in zip(self.phase_min, self.phase_min_rule)):
            raise ValueError(f"{tls}: 최소 녹색이 규칙 값보다 깁니다")
        self.legs: list[str] = sorted(r["legs"])
        if len(self.legs) != 4 or any(len(r["legs"][g]["in"]) != 1 for g in self.legs):
            raise ValueError(f"{tls}: 다리 4개·진입 도로 1개씩이 아닙니다")
        self.in_edge = {g: r["legs"][g]["in"][0] for g in self.legs}
        self.leg_of_in = {e: g for g, e in self.in_edge.items()}
        self.crosswalks = [(frozenset(int(p) for p in c["phases"]), float(c["max_wait_s"]), tuple(c["legs"])) for c in r["crosswalks"].values()]
        self.cw_of_leg = {g: k for k, (_, _, legs) in enumerate(self.crosswalks) for g in legs}
        if set(self.cw_of_leg) != set(self.legs):
            raise ValueError(f"{tls}: 횡단보도가 없는 다리가 있습니다")
        ar = all_red_all()[tls]
        self.all_red = {(int(k[0]), int(k[2])): int(v["pet1"]) for k, v in ar.items()}
        self.median_green = [float(a["median_s"]) for a in r["actual_green_s"]]
        self.next_in_order = [max((j for j in range(self.n) if j != k), key=lambda j: r["actual_transitions"].get(f"{k}>{j}", 0))
                              for k in range(self.n)]
        # 연결(진입 도로, 진출 도로) → 이동, 녹색 번호
        pairs: dict[tuple[str, str], dict] = {}
        for idx, (fr, to, d) in _tl_links()[tls].items():
            p = pairs.setdefault((fr, to), {"move": MOVE_OF_DIR.get(d, "s"), "links": []})
            p["links"].append(idx)
        for p in pairs.values():
            p["greens"] = tuple(k for k, g in enumerate(self.greens) if any(g[i] in "Gg" for i in p["links"]))
        self.pairs = pairs
        self.zone = self._zone()
        self.nodes = sorted({inl.getEdge().getToNode().getID() for inl, _, _ in _sumo_net().getTLS(tls).getConnections()})
        self.vehicle_max_wait = vehicle_waits().get(tls) if vehicle_max_wait is None else vehicle_max_wait

    def _zone(self) -> dict[str, tuple[str, float]]:
        """감지 구간: 도로 → (다리, 그 도로 끝에서 정지선까지 거리). 정지선에서 거슬러 300 m, 다른 신호 교차로에서 멈춤."""
        net = _sumo_net()
        zone: dict[str, tuple[str, float]] = {}
        for g in self.legs:
            frontier = [(self.in_edge[g], 0.0)]
            while frontier:
                eid, off = frontier.pop()
                if eid in zone and zone[eid][1] <= off:
                    continue
                zone[eid] = (g, off)
                e = net.getEdge(eid)
                if e.getFromNode().getType() == "traffic_light" or off + e.getLength() >= ZONE_M:
                    continue
                frontier += [(p.getID(), off + e.getLength()) for p in e.getIncoming() if p.getFunction() != "internal"]
        return zone

    def intergreen(self, i: int, j: int) -> int:
        return YELLOW_S + self.all_red.get((i, j), 0)


@functools.lru_cache(maxsize=None)
def layout(tls: str) -> Layout:
    return Layout(tls)


def layouts() -> dict[str, Layout]:
    return {t: layout(t) for t in TLS}


# ----------------------------------------------------------------------------- 1초마다 보기
class Meter:
    """12곳 감지 구간의 지금 상태와 구간을 지난 차의 기록(위 설명). conn은 run_window의 연결(LocalView면 안쪽 연결을 쓴다)."""

    def __init__(self, lays: dict[str, Layout], route_file: Path, h0: float, h1: float, keep_records: bool = True):
        import traci.constants as tc
        self.tc = tc
        self.vars = (tc.VAR_ROAD_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_ACCUMULATED_WAITING_TIME, tc.VAR_TIMELOSS,
                     tc.VAR_LANE_ID)
        self.lays, self.h0, self.h1, self.keep = lays, float(h0), float(h1), keep_records
        root = ET.parse(route_file).getroot()
        routes = {r.get("id"): r.get("edges").split() for r in root.iter("route") if r.get("id")}
        self.plan: dict[str, tuple[list[str], float]] = {}
        for v in root.iter("vehicle"):
            r = v.find("route")
            edges = r.get("edges").split() if r is not None else routes[v.get("route")]
            self.plan[v.get("id")] = (edges, float(v.get("depart")))
        self.in_of = {lay.in_edge[g]: t for t, lay in lays.items() for g in lay.legs}
        self.lane_len: dict[str, float] = {}
        self.stops: dict[str, list[tuple[int, str, tuple[str, str]]]] = {}
        self.state: dict[str, dict] = {}      # 차 → idx, tl, awt, cur(지금 속한 곳 기록), dd(출발 대기, 첫 곳에만)
        self.now_in: dict[str, list[tuple]] = {t: [] for t in lays}       # 곳 → [(다리, 이동, 거리, 멈춤, 자기 대기, 녹색들)]
        self.pending: dict[str, list[tuple]] = {t: [] for t in lays}      # 곳 → [(다리, 자기 대기, 녹색들)]
        self.queue: dict[str, Counter] = {t: Counter() for t in lays}     # 곳 → 연결(진입, 진출)별 멈춘 차 + 진입 대기 차(선생님 줄)
        self.records: list[dict] = []
        self.t = None
        self.subscribed = 0

    # 경로상 지날 신호(진입 도로 번호, 곳, 연결)
    def _stops(self, vid: str) -> list[tuple[int, str, tuple[str, str]]]:
        s = self.stops.get(vid)
        if s is None:
            edges = self.plan.get(vid, ([], 0.0))[0]
            s = []
            for k, (a, b) in enumerate(zip(edges, edges[1:])):
                t = self.in_of.get(a)
                if t is not None and (a, b) in self.lays[t].pairs:
                    s.append((k, t, (a, b)))
            self.stops[vid] = s
        return s

    def _where(self, vid: str, road: str, st: dict) -> tuple[str, tuple[str, str]] | None:
        """차가 지금 도로에서 속한 곳(경로상 다음 신호의 구간이면)."""
        edges = self.plan.get(vid, ([], 0.0))[0]
        i = st["idx"]
        if i >= len(edges) or edges[i] != road:
            if i + 1 < len(edges) and edges[i + 1] == road:
                i += 1
            else:
                try:
                    i = edges.index(road, i)
                except ValueError:
                    try:
                        i = edges.index(road)
                    except ValueError:
                        return None
            st["idx"] = i
        for k, t, pair in self._stops(vid):
            if k >= i:
                return (t, pair) if road in self.lays[t].zone else None
        return None

    def _close(self, vid: str, st: dict, tl: float, awt: float, finished: bool) -> None:
        cur = st.pop("cur", None)
        if cur is None or not self.keep:
            return
        if self.h0 <= cur["start"] < self.h1:
            self.records.append({"tls": cur["tls"], "leg": cur["leg"], "move": cur["move"], "start": cur["start"],
                                 "delay": max(0.0, tl - cur["tl0"]) + cur["dd"], "wait": max(0.0, awt - cur["awt0"]) + cur["dd"],
                                 "finished": finished})

    def tick(self, conn, t: int) -> None:
        raw = getattr(conn, "_conn", conn)
        tc = self.tc
        self.t = t
        for vid in raw.simulation.getDepartedIDList():
            raw.vehicle.subscribe(vid, self.vars)
            self.subscribed += 1
            self.state[vid] = {"idx": 0, "tl": 0.0, "awt": 0.0, "new": True,
                               "dd": max(0.0, float(raw.vehicle.getDepartDelay(vid)))}
        res = raw.vehicle.getAllSubscriptionResults()
        gone = [v for v in self.state if v not in res]
        for vid in gone:                                  # 도착(또는 순간이동으로 빠짐)
            st = self.state.pop(vid)
            self._close(vid, st, st["tl"], st["awt"], True)
        now_in = {x: [] for x in self.lays}
        queue = {x: Counter() for x in self.lays}
        for vid, vals in res.items():
            st = self.state.get(vid)
            if st is None:
                continue
            road, tl, awt = vals[tc.VAR_ROAD_ID], float(vals[tc.VAR_TIMELOSS]), float(vals[tc.VAR_ACCUMULATED_WAITING_TIME])
            if road.startswith(":"):
                # 교차로 안: 지금 곳 기록을 이어 간다(그 곳 교차로 안이면 정지선은 지났지만 나가는 도로에 오를 때까지 구간).
                st["tl"], st["awt"] = tl, awt
                st.pop("new", None)
                continue
            where = self._where(vid, road, st)
            cur = st.get("cur")
            if cur is not None and (where is None or where[0] != cur["tls"]):
                self._close(vid, st, tl, awt, True)
                cur = None
            if where is not None:
                x, pair = where
                lay = self.lays[x]
                if cur is None:
                    new = st.pop("new", False)
                    first = new and self.plan.get(vid, ([None], 0))[0][:1] == [road]
                    dd = st["dd"] if first else 0.0
                    start = (self.plan[vid][1] if first else float(t))
                    cur = st["cur"] = {"tls": x, "leg": lay.zone[road][0], "move": lay.pairs[pair]["move"], "start": start,
                                       "tl0": 0.0 if new else st["tl"], "awt0": 0.0 if new else st["awt"], "dd": dd,
                                       "greens": lay.pairs[pair]["greens"]}
                lane = vals[tc.VAR_LANE_ID]
                length = self.lane_len.get(lane)
                if length is None:
                    length = self.lane_len[lane] = float(raw.lane.getLength(lane))
                dist = lay.zone[road][1] + max(0.0, length - float(vals[tc.VAR_LANEPOSITION]))
                halted = float(vals[tc.VAR_SPEED]) < HALT_MPS
                wait = max(0.0, awt - cur["awt0"]) + cur["dd"]
                now_in[x].append((lay.zone[road][0], cur["move"], dist, halted, wait, cur["greens"]))
                if halted:
                    queue[x][pair] += 1
            st.pop("new", None)
            st["tl"], st["awt"] = tl, awt
        self.now_in = now_in
        pend = {x: [] for x in self.lays}
        for vid in raw.simulation.getPendingVehicles():
            first = self._first_stop(vid)
            if first is not None:
                x, pair, road, dep = first
                lay = self.lays[x]
                pend[x].append((lay.zone[road][0], max(0.0, t - dep), lay.pairs[pair]["greens"]))
                queue[x][pair] += 1
        self.pending = pend
        self.queue = queue

    def _first_stop(self, vid: str):
        plan = self.plan.get(vid)
        if not plan or not plan[0]:
            return None
        road = plan[0][0]
        s = self._stops(vid)
        if s and road in self.lays[s[0][1]].zone:
            return s[0][1], s[0][2], road, plan[1]
        return None

    def finish(self, conn, t_end: float) -> list[dict]:
        """조각 끝: 구간 안 차는 그때까지 값(하한), 못 들어온 차(출발 예정이 조각 안)는 끝 − 출발 예정."""
        for vid, st in list(self.state.items()):
            self._close(vid, st, st["tl"], st["awt"], False)
        raw = getattr(conn, "_conn", conn)
        for vid in raw.simulation.getPendingVehicles():
            first = self._first_stop(vid)
            if first is not None and self.keep:
                x, pair, road, dep = first
                if self.h0 <= dep < self.h1:
                    w = max(0.0, t_end - dep)
                    self.records.append({"tls": x, "leg": self.lays[x].zone[road][0], "move": self.lays[x].pairs[pair]["move"],
                                         "start": dep, "delay": w, "wait": w, "finished": False, "not_inserted": True})
        return self.records


# ----------------------------------------------------------------------------- 입력(68칸)
def observation(lay: Layout, meter: Meter, sig: "Signal", t: int, tod_s: float, allowed: list[int]) -> np.ndarray:
    legs = {g: k for k, g in enumerate(lay.legs)}
    long_wait = (lay.vehicle_max_wait or math.inf) * LONG_WAIT_FRACTION
    per_leg = np.zeros((4, 2 * len(MOVES) + len(DIST_BINS_M) + 1 + 1 + 1))
    for leg, move, dist, halted, wait, _ in meter.now_in.get(lay.tls, []):
        row = per_leg[legs[leg]]
        m = MOVES.index(move)
        row[2 * m] += 1
        if halted:
            row[2 * m + 1] += 1
        else:
            row[2 * len(MOVES) + int(np.searchsorted(DIST_BINS_M, dist, side="right"))] += 1
        if wait >= long_wait:
            row[-1] += 1
    for leg, wait, _ in meter.pending.get(lay.tls, []):
        row = per_leg[legs[leg]]
        row[-2] += 1
        if wait >= long_wait:
            row[-1] += 1
    per_leg /= COUNT_SCALE
    greens = np.zeros((4, 3))
    for k in range(4):
        greens[k, 0] = float(k == sig.cur)
        greens[k, 1] = float(k in allowed)
        greens[k, 2] = 0.0 if k == sig.cur else min(2.0, (t - sig.last_end[k]) / TIME_SCALE_S)
    el = t - sig.since
    head = [min(2.0, el / MAX_GREEN_S), float(el >= lay.phase_min[sig.cur])]
    served = sig.served_now(t)
    ped = [max(-1.0, min(1.0, (lay.crosswalks[lay.cw_of_leg[g]][1] - (t - served[lay.cw_of_leg[g]])) / lay.crosswalks[lay.cw_of_leg[g]][1]))
           for g in lay.legs]
    ang = 2 * math.pi * (tod_s % 86400) / 86400
    out = np.concatenate([per_leg.ravel(), greens.ravel(), head, ped, [math.sin(ang), math.cos(ang)]]).astype(np.float32)
    assert out.shape == (OBS_SIZE,)
    return out


def one_hot(tls: str) -> np.ndarray:
    v = np.zeros(len(TLS), dtype=np.float32)
    v[TLS.index(tls)] = 1.0
    return v


# ----------------------------------------------------------------------------- 신호 실행과 운영 규칙
def yellow_state(gi: str, gj: str) -> str:
    """i → j 황색: i에서 G·g이고 j에서 G·g가 아닌 연결만 y, 나머지는 i 그대로(석천 SUMO-RL 황색과 같은 규칙)."""
    return "".join("y" if a in "Gg" and b not in "Gg" else a for a, b in zip(gi, gj))


# ----------------------------------------------------------------------------- 보행 계산(신호 실행과 선생님 계획이 함께 씀)
def ped_late(lay: Layout, start: float, prev: int, phase: int, served) -> float:
    """prev → phase로 바꿔 phase가 start에 켜진 뒤, 남은 횡단보도를 가장 빠른 순서로 열 때 가장 늦는 초(0 이하면 모두 제때)."""
    cw = lay.crosswalks
    n = len(cw)
    deadline = [served[k] + cw[k][1] for k in range(n)]
    late0 = max([start - deadline[k] for k in range(n) if phase in cw[k][0]], default=-math.inf)
    rest = [k for k in range(n) if phase not in cw[k][0]]
    if not rest:
        return late0
    best = math.inf
    for order in itertools.permutations(rest):
        for picks in itertools.product(*[sorted(cw[k][0]) for k in order]):
            time_, late, opened, cur = start + lay.phase_min[phase], late0, set(), phase
            for k, ph in zip(order, picks):
                if k in opened:
                    continue
                t_open = time_ + lay.intergreen(cur, ph)
                for k2 in rest:
                    if k2 not in opened and ph in cw[k2][0]:
                        late = max(late, t_open - deadline[k2])
                        opened.add(k2)
                time_, cur = t_open + lay.phase_min[ph], ph
            best = min(best, late)
    return best


def ped_lateness(lay: Layout, cur: int, t: float, el: float, served) -> dict[int, float]:
    """녹색 cur가 el초 켜져 있는 시각 t의 선택지마다 보행 지각 초(served = 횡단보도별 마지막 보행 녹색 시각, 지금 녹색 포함).
    지금 유지는 다음 판단(5초 뒤)에 바꿀 수 있는 가장 좋은 경우로 본다. 최대 녹색에 닿았으면 유지는 없다."""
    out = {}
    if el < MAX_GREEN_S:
        keep = [t + DECISION_S if cur in ph else s for (ph, _, _), s in zip(lay.crosswalks, served)]
        out[cur] = min(ped_late(lay, t + DECISION_S + lay.intergreen(cur, j), cur, j, keep) for j in range(lay.n) if j != cur)
    for j in range(lay.n):
        if j != cur:
            out[j] = ped_late(lay, t + lay.intergreen(cur, j), cur, j, served)
    return out


class Signal:
    """곳 하나의 '다음 신호 고르기'. tick(conn, t)를 1초마다 부른다. chooser(sig, t, allowed) → 녹색 번호(allowed 안)."""

    def __init__(self, lay: Layout, handover: float, chooser=None, meter: Meter | None = None, origin_s: float = 0.0):
        self.lay, self.handover, self.chooser, self.meter, self.origin = lay, float(handover), chooser, meter, float(origin_s)
        self.cur = self.since = self.target = self.switch_at = None
        self.phase_state = None
        self.served: list[float] = []
        self.last_end = [0.0] * lay.n
        self.log = Counter()
        self.green_runs: list[tuple[int, int]] = []

    # 보행 계산(석천 규칙 2와 같은 생각, 전환마다 황색 + 전적색)
    def served_now(self, t: float) -> list[float]:
        if self.switch_at is None and self.cur is not None:
            return [float(t) if self.cur in ph else s for (ph, _, _), s in zip(self.lay.crosswalks, self.served)]
        return list(self.served)

    def _late(self, start: float, prev: int, phase: int, served: list[float]) -> float:
        return ped_late(self.lay, start, prev, phase, served)

    def lateness(self, t: int, el: int) -> dict[int, float]:
        """선택지마다 보행 지각 초. 지금 유지는 다음 판단(5초 뒤)에 바꿀 수 있는 가장 좋은 경우로 본다."""
        return ped_lateness(self.lay, self.cur, t, el, self.served_now(t))

    def overdue(self) -> list[float]:
        """녹색마다, 지금 녹색이 신호를 주지 않으면서 자기 구간 누적 대기가 기준 이상인 차들의 대기 합(석천 규칙 4)."""
        out = [0.0] * self.lay.n
        mw = self.lay.vehicle_max_wait
        if not mw or self.meter is None:
            return out
        rows = [(w, g) for *_, w, g in self.meter.now_in.get(self.lay.tls, [])] + [(w, g) for _, w, g in self.meter.pending.get(self.lay.tls, [])]
        for w, gs in rows:
            if w >= mw and gs and self.cur not in gs:
                for k in gs:
                    out[k] += w
        return out

    def allowed(self, t: int, el: int) -> tuple[list[int], str]:
        """규칙이 바꾸지 않고 그대로 실행할 선택과, 하나만 남았으면 그 이유."""
        late = self.lateness(t, el)
        feasible = sorted(k for k, v in late.items() if v <= 0)
        if not feasible:
            self.log["ped_infeasible"] += 1
            return [min(late, key=lambda k: late[k])], "ped"
        over = self.overdue()
        if max(over) > 0:
            target = max(range(self.lay.n), key=lambda k: over[k])
            if target in feasible:
                return [target], "vehicle"
        if len(feasible) == 1:
            return feasible, ("max_green" if el >= MAX_GREEN_S and self.cur not in late else "ped")
        return feasible, ""

    def tick(self, conn, t: int) -> None:
        if t < self.handover:
            return
        tl = conn.trafficlight
        lay = self.lay
        if self.cur is None:
            s = tl.getRedYellowGreenState(lay.tls)
            if s not in lay.greens:
                return                                   # 황색 중이면 다음 녹색에서 넘겨받는다
            self.cur = lay.greens.index(s)
            self.since = t - int(round(tl.getSpentDuration(lay.tls)))
            self.served = [float(t) for _ in lay.crosswalks]
            self.last_end = [float(t)] * lay.n
            tl.setRedYellowGreenState(lay.tls, s)
            self.log["taken_over"] += 1
            return
        if self.switch_at is not None:
            ar = lay.all_red.get((self.cur, self.target), 0)
            if ar > 0 and t == self.switch_at - ar:
                tl.setRedYellowGreenState(lay.tls, self.phase_state.replace("y", "r"))
                self.log["all_red_s"] += ar
            if t >= self.switch_at:
                tl.setRedYellowGreenState(lay.tls, lay.greens[self.target])
                self.cur, self.since, self.switch_at = self.target, t, None
            return
        for k, (ph, _, _) in enumerate(lay.crosswalks):
            if self.cur in ph:
                self.served[k] = float(t)
        el = t - self.since
        if el < lay.phase_min[self.cur] or (el - lay.phase_min[self.cur]) % DECISION_S:
            return
        self.log["decisions"] += 1
        options, why = self.allowed(t, el)
        if len(options) == 1:
            self.log[f"rule_{why or 'single'}"] += 1
            choice = options[0]
        else:
            choice = int(self.chooser(self, t, options)) if self.chooser else options[0]
            if choice not in options:
                raise ValueError(f"{lay.tls}: 고른 녹색 {choice}가 허용 {options} 밖입니다")
        if choice == self.cur:
            return
        self.log[f"{self.cur}>{choice}"] += 1
        self.green_runs.append((self.cur, el))
        self.last_end[self.cur] = float(t)
        self.phase_state = yellow_state(lay.greens[self.cur], lay.greens[choice])
        tl.setRedYellowGreenState(lay.tls, self.phase_state)
        self.target, self.switch_at = choice, t + lay.intergreen(self.cur, choice)

    def obs(self, t: int, allowed: list[int]) -> np.ndarray:
        return observation(self.lay, self.meter, self, t, self.origin + t, allowed)

    def summary(self) -> dict:
        by = defaultdict(list)
        for k, el in self.green_runs:
            by[k].append(el)
        return {**self.log, "min_green_violations": sum(el < self.lay.phase_min[k] for k, el in self.green_runs),
                "green_s_median": {str(k): (sorted(v)[len(v) // 2] if (v := by.get(k)) else None) for k in range(self.lay.n)}}


# ----------------------------------------------------------------------------- 점검용 고르기(학습 없음)
def cycle_chooser(seed: int):
    """맥 점검용: 실제 운영 중앙값만큼 켜고 실제 순서 다음으로(허용 안에서). 학습 정책이 아니다."""
    def choose(sig: Signal, t: int, allowed: list[int]) -> int:
        el = t - sig.since
        if sig.cur in allowed and el < sig.lay.median_green[sig.cur]:
            return sig.cur
        nxt = sig.lay.next_in_order[sig.cur]
        return nxt if nxt in allowed else next((k for k in allowed if k != sig.cur), allowed[0])
    return choose
