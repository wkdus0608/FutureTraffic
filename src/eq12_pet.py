"""EQ12 이웃 11곳 전환 전적색 정하기 — 석천사거리와 같은 방법(판에서 잰 통과 후 간격 PET, 진행 기록 333·334절).

(337절) 설정 `config/eq12_pets_v1.json`(--config)이면 석천사거리도 같은 제어기로 돌려 12곳을 모두 같은 방법으로 잰다.

석천(v6 pet1)은 전적색 없이 순서를 바꾸는 판을 돌려 전환 종류마다 가장 작은 PET을 재고, 전적색 = ceil(기준 − 가장 작은 PET)
(기준 1초 = pet1, 1.5초 = pet1_5)으로 정했다(`focused_conflicts.py`, config/transition_rules.json). 이 파일은 같은 일을 12개 지도의
이웃 11곳에 한다.

판 하나 = 12개 지도 조각(준비 30분은 모두 실제 신호, 넘겨받은 뒤 60분). 석천사거리는 보정 고정신호(fixedc, 저장 FIXC 판과 같은 길).
넘겨받은 뒤 이웃 11곳은 이 파일의 제어기(Driver)가 '다음 신호 고르기'를 한다:
- 녹색 4개·최소 녹색·보행 최대 대기는 `src/eq12_rules.py` 결과(rules.json), 최대 녹색 120초, 황색 4초, **전적색 0초**(재는 판이므로).
- 판단: 녹색이 켜진 뒤 최소 녹색이 지나면 5초마다. 방식 두 가지(도로망이 실제 운영처럼 돌게 — 11/18 맥 점검에서 무작위·탐욕 제어는
  도로망 지연 206·255초로 크게 막혀 교차로 안에 갇힌 차가 PET를 −600초로 만들었다, 334절):
  cycle = 녹색 길이는 그 현시 실제 운영 중앙값 ± 5초(최소 녹색~최대 녹색), 다음 녹색은 실제 순서 다음을 절반, 나머지 둘을 1/4씩(전환 12종).
  actuated = 최소 녹색 뒤 지금 녹색 차로의 멈춘 차가 ACTUATED_QUEUE대 이하가 되면 멈춘 차가 가장 많은 다른 녹색으로(감응식).
  맥 점검(0811 8시)에서 actuated는 큰길 녹색을 최소 녹색으로 줄여 도로망 지연 400초·충돌 7건으로 무너져 본 측정에서 뺐다.
  본 측정 = cycle × 난수 2개(42·43).
- 최대 녹색이면 반드시 바꾸고, 닫힌 지 오래된 횡단보도가 있으면 그것을 여는 녹색으로 바꾼다(보행 최대 대기 지키기).
- 막힘: 끝나는 녹색 차가 겹치는 구역 안에 BLOCKED_S초 이상 머문 사건(하류가 막혀 교차로 안에 섬)은 전적색으로 풀 수 없으므로
  따로 세고 전적색 계산에서 뺀다(334절에서 모양 확인: 정지선을 11~13 m/s로 지난 뒤 구역 안에 39~615초).
기록: 1초마다 곳마다 교차로 안·정지선 앞 25 m·나가는 도로 30 m의 차(차로·위치)와 신호 상태. 판이 끝나면 바로 PET를 계산해 전환
사건만 남긴다(석천 `focused_conflicts.event_pet`와 같은 계산, 겹치는 구역 정의도 같음). 차의 움직임은 기록 때문에 바뀌지 않는다.

사용:
  python src/eq12_pet.py check --out <dir> --work <dir>                     # 맥 작은 점검(한 판, 짧게 가능 --until)
  python src/eq12_pet.py run --out <Drive>/eq12_pet --work <dir> --shard 0 --shards 4 --workers 8
  python src/eq12_pet.py summary --root <Drive>/eq12_pet --out <dir>
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

CONFIG = PROJECT / "config/eq12_pet_v1.json"                 # 이웃 11곳만 제어(334~336절)
CONFIG_SEOK = PROJECT / "config/eq12_pets_v1.json"           # 석천 포함 12곳 제어(337절, 석천을 같은 방법으로 다시 잼)
RULES = PROJECT / "results/explore/eq12_20261118/safety/rules.json"
EXPERIMENT = "EQ12PET_V1"
TARGET = "204820"
UPSTREAM_M, DOWNSTREAM_M = 25.0, 30.0
PET_THRESHOLDS = (1.0, 1.5)
YELLOW_S = 4
DECISION_S = 5
MAX_GREEN_S = 120
CYCLE_JITTER_S = 5
CYCLE_IN_ORDER_P = 0.5
ACTUATED_QUEUE = 1
BLOCKED_S = 10.0
PED_MARGIN_S = 10          # 횡단보도가 닫힌 시간 + 황색 + 이 여유가 최대 대기에 닿으면 그 횡단보도를 여는 녹색으로


# ----------------------------------------------------------------------------- 설정
def make_config(seok: bool = False) -> dict:
    """seok=True: 석천사거리도 같은 cycle 제어기로 돌려(전적색 0초) 12곳 모두 같은 방법으로 잰다(337절)."""
    import network_windows as nw
    dates = ["20220811", "20220812", "20220813", "20220814", "20220819", "20220820", "20220822", "20220823", "20220906",
             "20220907", "20220909", "20220911", "20220926", "20220928", "20221030"]   # 석천 규칙과 같은 학습·검증 15일
    windows = nw.evaluation_windows(dates)
    rules = json.loads(RULES.read_text())
    neighbors = [t for t in rules["tls"] if t != TARGET]
    return {"experiment": "EQ12PETS_V1" if seok else EXPERIMENT, "driven": ([TARGET] if seok else []) + neighbors, "dates": dates, "windows": [[d, int(h)] for d, h in windows], "modes": ["cycle"], "seeds": [42, 43], "cycle_jitter_s": CYCLE_JITTER_S, "cycle_in_order_p": CYCLE_IN_ORDER_P, "actuated_queue": ACTUATED_QUEUE, "blocked_s": BLOCKED_S, "yellow_s": YELLOW_S, "all_red_s": 0, "decision_s": DECISION_S, "max_green_s": MAX_GREEN_S,
            "ped_margin_s": PED_MARGIN_S, "pet_thresholds": list(PET_THRESHOLDS), "rules_sha256": _sha(RULES),
            "neighbors": [t for t in rules["tls"] if t != TARGET], "network": rules["network"]}


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config(path: Path | None = None) -> dict:
    path = Path(path or CONFIG)
    cfg = json.loads(path.read_text())
    cfg.setdefault("driven", cfg["neighbors"])          # v1(이웃만)에는 'driven'이 없다
    if cfg["rules_sha256"] != _sha(RULES):
        raise SystemExit("rules.json이 설정을 만든 뒤 바뀌었습니다.")
    return cfg


# ----------------------------------------------------------------------------- 지도(석천 focused_intergreen.link_paths의 곳 일반화)
def link_paths(network: Path, tls: str) -> dict[int, dict]:
    from focused_intergreen import parse_shape, polyline_length
    root = ET.parse(network).getroot()
    lanes = {lane.get("id"): lane for edge in root.iter("edge") for lane in edge.iter("lane")}
    internal = {}
    for c in root.iter("connection"):
        if c.get("from", "").startswith(":") and c.get("via"):
            internal[(c.get("from"), c.get("fromLane"))] = c.get("via")
    paths = {}
    for c in root.iter("connection"):
        if c.get("tl") != tls:
            continue
        chain, via = [], c.get("via")
        while via:
            chain.append(via)
            edge, lane = via.rsplit("_", 1)
            via = internal.get((edge, lane))
        shape, offsets = [], []
        for lane_id in chain:
            pts = parse_shape(lanes[lane_id].get("shape"))
            offsets.append((lane_id, polyline_length(shape), polyline_length(pts) / float(lanes[lane_id].get("length"))))
            shape += pts if not shape else pts[1:]
        from_lane, to_lane = f"{c.get('from')}_{c.get('fromLane')}", f"{c.get('to')}_{c.get('toLane')}"
        paths[int(c.get("linkIndex"))] = {"from": c.get("from"), "to": c.get("to"), "dir": c.get("dir"), "internal_lanes": chain, "shape": shape,
                                          "length": polyline_length(shape), "from_lane": from_lane, "to_lane": to_lane,
                                          "from_lane_length": float(lanes[from_lane].get("length")), "lane_offsets": offsets}
    return paths


class Geo:
    """focused_conflicts.Geometry와 같은 모양(event_pet가 쓰는 greens·paths·zone·changing_links), 곳마다."""

    def __init__(self, network: Path, tls: str, greens: list[str]):
        self.tls, self.greens = tls, greens
        self.paths = link_paths(network, tls)
        self.lane_link = {lane: (k, off, scale) for k, p in self.paths.items() for lane, off, scale in p["lane_offsets"]}
        self._zones = {}
        self.watch = {}
        for p in self.paths.values():
            self.watch[p["from_lane"]] = ("in", p["from_lane_length"])
            self.watch[p["to_lane"]] = ("out", 0.0)
            for lane_id, _, _ in p["lane_offsets"]:
                self.watch[lane_id] = ("internal", 0.0)

    def zone(self, e: int, s: int, ce: str, cs: str):
        from focused_intergreen import VEHICLES, conflict
        key = (e, s, ce, cs)
        if key not in self._zones:
            pe, ps = self.paths[e], self.paths[s]
            if pe["to_lane"] == ps["to_lane"]:
                self._zones[key] = (pe["length"], pe["length"], ps["length"], ps["length"])
            else:
                self._zones[key] = conflict(pe, ps, (VEHICLES[ce]["width"] + VEHICLES[cs]["width"]) / 2)
        return self._zones[key]

    def changing_links(self, i: int, j: int) -> tuple[list[int], list[int]]:
        g = self.greens
        ending = [k for k in self.paths if g[i][k] in "Gg" and g[j][k] == "r"]
        starting = [k for k in self.paths if g[j][k] in "Gg" and g[i][k] == "r"]
        return ending, starting

    def radius(self, network: Path) -> float:
        from focused_intergreen import parse_shape, resample
        root = ET.parse(network).getroot()
        j = root.find(f"junction[@id='{self.tls}']")
        center = (float(j.get("x")), float(j.get("y")))
        lanes = {lane.get("id"): lane for edge in root.iter("edge") for lane in edge.iter("lane")}
        far = 0.0
        for lane_id, (kind, length) in self.watch.items():
            pts = resample(parse_shape(lanes[lane_id].get("shape")), 1.0)
            scale = float(lanes[lane_id].get("length")) / max(pts[-1][2], 1e-9)
            for x, y, d in pts:
                pos = d * scale
                if (kind == "in" and pos < length - UPSTREAM_M - 1) or (kind == "out" and pos > DOWNSTREAM_M + 1):
                    continue
                far = max(far, math.dist(center, (x, y)))
        return far + 5.0


# ----------------------------------------------------------------------------- 제어기
def yellow_state(gi: str, gj: str) -> str:
    """i → j 황색: i에서 G·g이고 j에서 G·g가 아닌 연결만 y(석천 SUMO-RL 황색과 같은 규칙), 나머지는 i 그대로."""
    return "".join("y" if a in "Gg" and b not in "Gg" else a for a, b in zip(gi, gj))


class Driver:
    def __init__(self, tls: str, rule: dict, mode: str, seed: int, handover: float, cfg: dict):
        self.tls, self.mode, self.handover = tls, mode, float(handover)
        self.greens = rule["greens"]
        self.min = rule["phase_min_s"]
        self.cw = [(set(c["phases"]), float(c["max_wait_s"])) for c in rule["crosswalks"].values()]
        self.rng = random.Random(f"{seed}:{tls}:{mode}")
        self.yellow, self.all_red = int(cfg["yellow_s"]), int(cfg["all_red_s"])
        self.jitter, self.in_order_p, self.queue = float(cfg["cycle_jitter_s"]), float(cfg["cycle_in_order_p"]), int(cfg["actuated_queue"])
        self.median = [float(a["median_s"]) for a in rule["actual_green_s"]]
        n = len(self.greens)
        self.next_of = [max((j for j in range(n) if j != k), key=lambda j: rule["actual_transitions"].get(f"{k}>{j}", 0)) for k in range(n)]
        self.duration = None
        self.max_green, self.margin = float(cfg["max_green_s"]), float(cfg["ped_margin_s"])
        self.cur = self.since = self.target = self.switch_at = None
        self.served: list[float] = []
        self.lanes_of: list[list[str]] | None = None
        self.log = Counter()
        self.greens_len: list[list[int]] = [[] for _ in self.greens]

    def _lanes(self, conn) -> None:
        links = conn.trafficlight.getControlledLinks(self.tls)
        self.lanes_of = [sorted({link[0][0] for i, link in enumerate(links) if link and g[i] == "G"}) for g in self.greens]

    def tick(self, conn, t: int) -> None:
        if t < self.handover:
            return
        if self.cur is None:
            s = conn.trafficlight.getRedYellowGreenState(self.tls)
            if s not in self.greens:
                return
            self.cur = self.greens.index(s)
            self.since = t - int(round(conn.trafficlight.getSpentDuration(self.tls)))
            self.served = [float(t) for _ in self.cw]
            self._lanes(conn)
            conn.trafficlight.setRedYellowGreenState(self.tls, s)
            self.log["taken_over"] += 1
            return
        if self.switch_at is not None:
            if t == self.switch_at - self.all_red and self.all_red > 0:
                conn.trafficlight.setRedYellowGreenState(self.tls, self.yellow_now.replace("y", "r"))
            if t >= self.switch_at:
                conn.trafficlight.setRedYellowGreenState(self.tls, self.greens[self.target])
                self.cur, self.since, self.switch_at = self.target, t, None
                self.duration = None
            return
        for k, (ph, _) in enumerate(self.cw):
            if self.cur in ph:
                self.served[k] = float(t)
        el = t - self.since
        if self.mode == "cycle" and self.duration is None:
            lo, hi = self.min[self.cur], self.max_green
            self.duration = min(hi, max(lo, self.median[self.cur] + self.rng.uniform(-self.jitter, self.jitter)))
        if el < self.min[self.cur] or (el - self.min[self.cur]) % DECISION_S:
            return
        self.log["decisions"] += 1
        choice, why = self._choose(conn, t, el)
        if choice == self.cur:
            return
        self.log[why] += 1
        self.log[f"{self.cur}>{choice}"] += 1
        self.greens_len[self.cur].append(el)
        self.yellow_now = yellow_state(self.greens[self.cur], self.greens[choice])
        conn.trafficlight.setRedYellowGreenState(self.tls, self.yellow_now)
        self.target, self.switch_at = choice, t + self.yellow + self.all_red

    def _late(self, start: float, phase: int, served: list[float]) -> float:
        """녹색 phase가 start에 켜진 뒤, 남은 횡단보도를 가장 빠른 순서로 열 때 가장 늦는 초(0 이하면 모두 제때).
        석천 SignalConstraints 규칙 2와 같은 생각(최소 녹색·황색을 넣어 미리 계산)."""
        from itertools import permutations, product
        n = len(self.cw)
        deadline = [served[k] + self.cw[k][1] for k in range(n)]
        late0 = max([start - deadline[k] for k in range(n) if phase in self.cw[k][0]], default=-math.inf)
        rest = [k for k in range(n) if phase not in self.cw[k][0]]
        if not rest:
            return late0
        best = math.inf
        for order in permutations(rest):
            for picks in product(*[sorted(self.cw[k][0]) for k in order]):
                time_, late, opened = start + self.min[phase], late0, set()
                for k, ph in zip(order, picks):
                    if k in opened:
                        continue
                    t_open = time_ + self.yellow + self.all_red
                    for k2 in rest:
                        if k2 not in opened and ph in self.cw[k2][0]:
                            late = max(late, t_open - deadline[k2])
                            opened.add(k2)
                    time_ = t_open + self.min[ph]
                best = min(best, late)
        return best

    def _options(self, t: int, el: int) -> dict[int, float]:
        """선택지(지금 유지 포함)마다 보행 지각 초."""
        n = len(self.greens)
        out = {}
        served_now = list(self.served)
        if el < self.max_green:
            keep_served = [t + DECISION_S if self.cur in ph else s for (ph, _), s in zip(self.cw, served_now)]
            out[self.cur] = min(self._late(t + DECISION_S + self.yellow + self.all_red, j, keep_served) for j in range(n) if j != self.cur)
        for j in range(n):
            if j != self.cur:
                out[j] = self._late(t + self.yellow + self.all_red, j, served_now)
        return out

    def _choose(self, conn, t: int, el: int) -> tuple[int, str]:
        n = len(self.greens)
        others = [k for k in range(n) if k != self.cur]
        forced = el >= self.max_green
        late = self._options(t, el)
        if self.mode == "cycle":
            if not forced and el < self.duration:
                want, why = self.cur, "keep"
            else:
                nxt = self.next_of[self.cur]
                if self.rng.random() < self.in_order_p:
                    want, why = nxt, ("max_green" if forced else "in_order")
                else:
                    want, why = self.rng.choice([k for k in others if k != nxt]), ("max_green" if forced else "out_of_order")
        else:
            halt = [sum(conn.lane.getLastStepHaltingNumber(l) for l in ls) for ls in self.lanes_of]
            best = max(others, key=lambda k: (halt[k], -((k - self.cur) % n)))
            if forced or (halt[self.cur] <= self.queue and halt[best] > 0):
                want, why = best, ("max_green" if forced else "switch")
            else:
                want, why = self.cur, "keep"
        if late.get(want, math.inf) <= 0:
            return want, why
        feasible = [k for k, v in late.items() if v <= 0]
        if feasible:
            # 보행 대기 때문에 바꿈: 지금 유지가 되면 유지, 아니면 가장 여유가 적은 횡단보도를 여는 쪽
            if self.cur in feasible:
                return self.cur, "ped_hold"
            return min(feasible, key=lambda k: late[k]), "ped"
        self.log["ped_infeasible"] += 1
        return min(late, key=lambda k: late[k]), "ped"

    def summary(self) -> dict:
        return {**self.log, "green_s": {str(k): (sorted(v)[len(v) // 2] if v else None) for k, v in enumerate(self.greens_len)},
                "min_green_violations": sum(x < self.min[k] for k, v in enumerate(self.greens_len) for x in v)}


# ----------------------------------------------------------------------------- 기록과 PET
class Recorder:
    def __init__(self, geos: dict[str, Geo], radii: dict[str, float]):
        self.geos, self.radii = geos, radii
        self.subscribed = False
        self.rows = {t: defaultdict(list) for t in geos}      # 곳 → 차 → [(시각, 차로, 위치)]
        self.info: dict[str, list] = {}
        self.signal = {t: [] for t in geos}

    def tick(self, conn, t: int) -> None:
        import traci.constants as tc
        if not self.subscribed:
            for tls, r in self.radii.items():
                conn.junction.subscribeContext(tls, tc.CMD_GET_VEHICLE_VARIABLE, r, [tc.VAR_LANE_ID, tc.VAR_LANEPOSITION])
            self.subscribed = True
            return
        for tls, geo in self.geos.items():
            s = conn.trafficlight.getRedYellowGreenState(tls)
            if not self.signal[tls] or self.signal[tls][-1][1] != s:
                self.signal[tls].append((t, s))
            for v, var in (conn.junction.getContextSubscriptionResults(tls) or {}).items():
                lane = var[tc.VAR_LANE_ID]
                w = geo.watch.get(lane)
                if w is None:
                    continue
                kind, length = w
                pos = var[tc.VAR_LANEPOSITION]
                if (kind == "in" and pos < length - UPSTREAM_M) or (kind == "out" and pos > DOWNSTREAM_M):
                    continue
                if v not in self.info:
                    self.info[v] = [conn.vehicle.getTypeID(v), conn.vehicle.getLength(v)]
                self.rows[tls][v].append((t, lane, pos))

    def tracks(self, tls: str) -> list:
        from focused_conflicts import Track, vehicle_class
        geo = self.geos[tls]
        out = []
        for v, rs in self.rows[tls].items():
            link = next((geo.lane_link[lane][0] for _, lane, _ in rs if lane in geo.lane_link), None)
            if link is None:
                continue
            p = geo.paths[link]
            tr = Track(link, vehicle_class(self.info[v][0]), self.info[v][1])
            for t, lane, pos in sorted(rs):
                if lane in geo.lane_link:
                    _, off, scale = geo.lane_link[lane]
                    d = off + pos * scale
                elif lane == p["from_lane"]:
                    d = pos - p["from_lane_length"]
                elif lane == p["to_lane"]:
                    d = p["length"] + pos
                else:
                    continue
                tr.t.append(t)
                tr.d.append(d)
            if tr.t:
                out.append(tr)
        return out

    def transitions(self, tls: str) -> list[dict]:
        """focused_conflicts.find_transitions와 같은 규칙(녹색 i → 황색 → 녹색 j)."""
        index = {g: k for k, g in enumerate(self.geos[tls].greens)}
        events, prev, ystart = [], None, None
        for t, s in self.signal[tls]:
            if s in index:
                g = index[s]
                if prev is not None and g != prev:
                    events.append({"from": prev, "to": g, "yellow_start": ystart, "green_start": t})
                prev, ystart = g, None
            elif "y" in s and ystart is None:
                ystart = t
        return events


def analyze(rec: Recorder, tls: str, since: float) -> list[dict]:
    from focused_conflicts import event_pet
    geo = rec.geos[tls]
    by_link = defaultdict(list)
    for tr in rec.tracks(tls):
        if tr.cross(0.0) is not None:
            by_link[tr.link].append(tr)
    line_times = {}
    for k in geo.paths:
        by_link[k].sort(key=lambda tr: tr.cross(0.0))
        line_times[k] = [tr.cross(0.0) for tr in by_link[k]]
    out = []
    for ev in rec.transitions(tls):
        if ev["green_start"] < since:
            continue
        out.append({**ev, "pet": event_pet(ev, geo, by_link, line_times)})
    return out


# ----------------------------------------------------------------------------- 한 판
_GEOS: dict | None = None


def geos() -> tuple[dict, dict]:
    global _GEOS
    if _GEOS is None:
        import network_map as nm
        rules = json.loads(RULES.read_text())
        net = nm.network_12()
        g = {t: Geo(net, t, r["greens"]) for t, r in rules["tls"].items()}
        _GEOS = (g, {t: x.radius(net) for t, x in g.items()})
    return _GEOS


def run_job(job: dict) -> dict:
    import explore_joint2 as ej
    import focused_sumo
    import network_eval as ne
    from explore_nn12 import EVALUATION_FP
    cfg = job["cfg"]
    rules = json.loads(RULES.read_text())["tls"]
    run_dir = Path(job["work"]) / job["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    g, radii = geos()
    rec = Recorder(g, radii)
    state = {"drivers": None, "handover": None}
    original = focused_sumo.make_environment
    until = job.get("until")

    class Stop(Exception):
        pass

    def env_with_drivers(**kwargs):
        env = original(**kwargs)
        step = env._sumo_step

        def stepped():
            step()
            conn = env.sumo
            t = int(env.sim_step)
            if state["drivers"] is None:
                # 넘겨받는 시각: run_window가 정한 것을 알 수 없으므로 같은 규칙으로 다시 계산(석천 실제 신호의 첫 녹색 바뀜, 준비 30분 뒤)
                state["handover"] = job["handover"]
                state["drivers"] = {t2: Driver(t2, rules[t2], job["mode"], job["seed"], job["handover"], cfg) for t2 in cfg.get("driven", cfg["neighbors"])}
            for d in state["drivers"].values():
                d.tick(conn, t)
            rec.tick(conn, t)
            if until is not None and t >= until:
                raise Stop

        env._sumo_step = stepped
        return env

    window = {"date": job["date"], "hour": job["hour"], "policy": "fixedc", "eval_seed": job["seed"], "run_dir": str(run_dir), "fingerprint": EVALUATION_FP}
    ej.install_metrics()
    focused_sumo.make_environment = env_with_drivers
    started = time.time()
    metrics = None
    try:
        metrics = ne.run_window(window)
    except Stop:
        pass
    finally:
        focused_sumo.make_environment = original
    events = {t: analyze(rec, t, job["handover"]) for t in g}
    out = {"name": job["name"], "date": job["date"], "hour": job["hour"], "mode": job["mode"], "seed": job["seed"], "handover": job["handover"], "until": until,
           "seconds": round(time.time() - started, 1), "drivers": {t: d.summary() for t, d in (state["drivers"] or {}).items()},
           "network_mean_delay_s": (metrics or {}).get("network", {}).get("mean_delay_s"),
           "collisions_total": (metrics or {}).get("collisions_total"), "collisions_where": (metrics or {}).get("collisions_where"),
           "events": events}
    dest = Path(job["out"]) / "runs" / f"{job['name']}.json.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(out, f, ensure_ascii=False)
    tmp.replace(dest)
    shutil.rmtree(run_dir, ignore_errors=True)
    return {k: v for k, v in out.items() if k != "events"}


def handover_of(date: str, hour: int) -> int:
    """network_eval.run_window(fixedc)과 같은 넘겨받는 시각(준비 30분 뒤 석천 실제 신호의 첫 녹색 바뀜)."""
    import network_rl as nr
    from focused_scenario import real_signal_states
    origin = hour * 3600 - nr.WARMUP_S
    states = real_signal_states(date, origin, nr.WARMUP_S + 600)
    return next(i for i in range(nr.WARMUP_S, len(states)) if "y" not in states[i] and states[i] != states[i - 1])


def jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    rows = []
    for d, h in cfg["windows"]:
        ho = handover_of(d, h)
        for m in cfg["modes"]:
            for s in cfg["seeds"]:
                rows.append({"name": f"{d}_{h:02d}_{m}_{s}", "date": d, "hour": h, "mode": m, "seed": s, "handover": ho, "cfg": cfg, "out": str(out), "work": str(work)})
    return rows


def run(out: Path, work: Path, shard: int, shards: int, workers: int, cfg_path: Path | None = None) -> int:
    cfg = config(cfg_path)
    todo = [j for k, j in enumerate(jobs(cfg, out, work)) if k % shards == shard and not (out / "runs" / f"{j['name']}.json.gz").exists()]
    status = out / "status" / f"shard{shard}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    print(f"조각 {shard}: 남은 판 {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"실패 {futs[f]['name']}: {e!r}", flush=True)
            status.write_text(json.dumps({"jobs": len(todo), "finished": done, "failed": failed, "done": done + failed == len(todo)}))
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def is_blocked(q: dict, cfg: dict) -> bool:
    """끝나는 녹색 차가 겹치는 구역 안에 blocked_s초 이상 머묾(하류 막힘으로 교차로 안에 섬, 전적색으로 못 품)."""
    return (q["clearing_in_out"][1] - q["clearing_in_out"][0]) >= float(cfg["blocked_s"])


def summary(root: Path, out: Path, cfg_path: Path | None = None) -> dict:
    cfg = config(cfg_path)
    files = sorted((root / "runs").glob("*.json.gz"))
    by = defaultdict(list)
    drivers = defaultdict(Counter)
    runs = 0
    for p in files:
        with gzip.open(p, "rt") as f:
            r = json.load(f)
        runs += 1
        for tls, evs in r["events"].items():
            for e in evs:
                by[(tls, e["from"], e["to"])].append((e, r["mode"], r["name"]))
        for tls, s in r["drivers"].items():
            for k, v in s.items():
                if isinstance(v, (int, float)):
                    drivers[tls][k] += v
    rules = json.loads(RULES.read_text())["tls"]
    table = {}
    for tls in rules:
        rows = {}
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                evs = by.get((tls, i, j), [])
                cf = [(e, m, n) for e, m, n in evs if e["pet"]["clearing_first"]]
                blocked = [x for x in cf if is_blocked(x[0]["pet"]["clearing_first"], cfg)]
                kept = [x for x in cf if not is_blocked(x[0]["pet"]["clearing_first"], cfg)]
                pets = sorted(e["pet"]["clearing_first"]["pet"] for e, _, _ in kept)
                worst = min(kept, key=lambda x: x[0]["pet"]["clearing_first"]["pet"], default=None)
                row = {"transitions": len(evs), "with_conflict": len(pets), "blocked": len(blocked), "blocked_pet_lt_1": sum(x[0]["pet"]["clearing_first"]["pet"] < 1.0 for x in blocked),
                       "pet_min": pets[0] if pets else None,
                       "pet_p1": pets[max(0, math.ceil(0.01 * len(pets)) - 1)] if pets else None,
                       "pet_lt_0": sum(x < 0 for x in pets), "pet_lt_1": sum(x < 1.0 for x in pets),
                       "by_mode": {m: sum(1 for _, mm, _ in evs if mm == m) for m in cfg["modes"]},
                       "worst": None if worst is None else {"run": worst[2], "green_start": worst[0]["green_start"], **worst[0]["pet"]["clearing_first"]},
                       "real_order": rules[tls]["actual_transitions"].get(f"{i}>{j}", 0) > 100}
                for th in PET_THRESHOLDS:
                    row[f"all_red_pet_{th}"] = max(0, math.ceil(th - pets[0])) if pets else None
                rows[f"{i}>{j}"] = row
        table[tls] = rows
    rep = {"experiment": cfg["experiment"], "driven": cfg["driven"], "runs": runs, "expected_runs": len(cfg["windows"]) * len(cfg["modes"]) * len(cfg["seeds"]), "table": table, "drivers": {t: dict(c) for t, c in drivers.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pet_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    lines = [f"# {cfg['experiment']} 전환 PET(판 {runs}/{rep['expected_runs']}, 제어한 곳 {len(cfg['driven'])}곳)", "", f"막힘(끝나는 녹색 차가 구역 안 {cfg['blocked_s']}초 이상)은 따로 세고 전적색 계산에서 뺀다.", ""]
    for tls, rows in table.items():
        lines += [f"## {tls}", "", "| 전환 | 실제 순서 | 전환 수 | 겹침 | 막힘(PET<1) | 가장 작은 PET | 1% | PET<0 | PET<1 | 전적색 1초 | 전적색 1.5초 |", "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        f = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
        for k, r in rows.items():
            lines.append(f"| {k} | {'○' if r['real_order'] else ''} | {r['transitions']} | {r['with_conflict']} | {r['blocked']}({r['blocked_pet_lt_1']}) | {f(r['pet_min'])} | {f(r['pet_p1'])} | {r['pet_lt_0']} | {r['pet_lt_1']} | "
                         f"{'—' if r['all_red_pet_1.0'] is None else r['all_red_pet_1.0']} | {'—' if r['all_red_pet_1.5'] is None else r['all_red_pet_1.5']} |")
        lines.append("")
    (out / "pet_summary.md").write_text("\n".join(lines))
    return rep


# ----------------------------------------------------------------------------- 맥 점검
def check(out: Path, work: Path, window: tuple[str, int], until: int | None, modes: list[str] | None = None, cfg_path: Path | None = None) -> dict:
    cfg = config(cfg_path)
    d, h = window
    ho = handover_of(d, h)
    res = {}
    for mode in modes or cfg["modes"]:
        j = {"name": f"check_{d}_{h:02d}_{mode}", "date": d, "hour": h, "mode": mode, "seed": cfg["seeds"][0], "handover": ho, "cfg": cfg, "out": str(out), "work": str(work), "until": until}
        r = run_job(j)
        with gzip.open(out / "runs" / f"{j['name']}.json.gz", "rt") as f:
            full = json.load(f)
        types = {t: Counter(f"{e['from']}>{e['to']}" for e in evs) for t, evs in full["events"].items()}
        pets = {t: [e["pet"]["clearing_first"]["pet"] for e in evs if e["pet"]["clearing_first"] and not is_blocked(e["pet"]["clearing_first"], cfg)] for t, evs in full["events"].items()}
        blocked = {t: sum(1 for e in evs if e["pet"]["clearing_first"] and is_blocked(e["pet"]["clearing_first"], cfg)) for t, evs in full["events"].items()}
        res[mode] = {"seconds": r["seconds"], "network": r["network_mean_delay_s"], "collisions": r["collisions_total"],
                     "drivers": r["drivers"], "transition_types": {t: dict(c) for t, c in types.items()},
                     "pet_min": {t: (min(v) if v else None) for t, v in pets.items()}, "pet_n": {t: len(v) for t, v in pets.items()}, "blocked": blocked}
    ok = all(all(s.get("min_green_violations", 0) == 0 and s.get("taken_over", 0) == 1 for s in r["drivers"].values()) for r in res.values())
    rep = {"window": [d, h], "handover": ho, "until": until, "modes": res, "ok": ok}
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mc = sub.add_parser("make-config")
    mc.add_argument("--seok", action="store_true", help="석천 포함 12곳 제어 설정(config/eq12_pets_v1.json)")
    c = sub.add_parser("check")
    c.add_argument("--config", type=Path, default=None)
    c.add_argument("--out", required=True)
    c.add_argument("--work", required=True)
    c.add_argument("--date", default="20220811")
    c.add_argument("--hour", type=int, default=8)
    c.add_argument("--until", type=int, default=None)
    c.add_argument("--modes", nargs="*", default=None)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("summary")
    s.add_argument("--config", type=Path, default=None)
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "make-config":
        path = CONFIG_SEOK if a.seok else CONFIG
        path.write_text(json.dumps(make_config(a.seok), ensure_ascii=False, indent=1) + "\n")
        print(path)
        return 0
    if a.cmd == "check":
        rep = check(Path(a.out), Path(a.work), (a.date, a.hour), a.until, a.modes, a.config)
        print(json.dumps({k: v for k, v in rep.items() if k != "modes"}, ensure_ascii=False))
        for m, x in rep["modes"].items():
            print(m, x["seconds"], "초 | 도로망", x["network"], "| 충돌", x["collisions"])
            for t in x["transition_types"]:
                dr = x['drivers'].get(t, {})
                why = {k: v for k, v in dr.items() if k in ('in_order', 'out_of_order', 'switch', 'ped', 'max_green')}
                print(f"   {t}: 전환 {sum(x['transition_types'][t].values())} 종류 {len(x['transition_types'][t])} | PET 최소 {x['pet_min'][t]} (n={x['pet_n'][t]}, 막힘 {x['blocked'][t]}) | 녹색 중앙 {dr.get('green_s')} 이유 {why}")
        return 0 if rep["ok"] else 1
    if a.cmd == "run":
        return run(Path(a.out), Path(a.work), a.shard, a.shards, a.workers, a.config)
    rep = summary(Path(a.root), Path(a.out), a.config)
    print(f"판 {rep['runs']}/{rep['expected_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
