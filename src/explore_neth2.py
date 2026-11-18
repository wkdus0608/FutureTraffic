"""[추가 탐색] NETH2 — 축 선생님(이웃끼리 정보를 주고받는 예측 제어)의 여지 재기(사전 등록 results/explore/neth2_20261117/사전등록.md).

석천사거리는 NR1(학습 없음). 이웃 11곳에 선생님을 붙이되, 12곳이 모두 자기 구간을 세어 서로 나눈다.
  ZERO   선생님 없음(= NR1)            ALL10  서로 모르는 선생님(NETH1 ALL10 코드)
  D10    하류 정보: 내보낸 차가 다음 신호에서 기다릴 시간을 비용에 더함(±10초)
  C10    축 선생님: 하류 + 상류(위 신호가 보내 줄 차) + 위 신호까지 구간 늘리기(±10초)
  C20    축 선생님 ±20초 주기 유지          CF20   축 선생님 ±20초 돌려받기 없음
모든 변형이 12곳 각자의 300 m 구간 멈춘 차·초(5초 표본)를 남긴다. 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_neth2.py make-config
  python src/explore_neth2.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --neth1 <Drive>/explore_neth1 --out <dir> --work <dir> [--stored] --workers 8
  python src/explore_neth2.py run --n3 <…> --netr1 <…> --out <Drive>/explore_neth2 --work /content/nh2 --shard 0 --shards 4 --workers 8
  python src/explore_neth2.py judge --root <…> --netr1 <…> --neth1 <…> --out <…/judge>
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, deque
from concurrent.futures import as_completed
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_neth1 as nh1  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_pred as ep  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETH2_V1"
CONFIG = ROOT / "config/explore_neth2_v1.json"
PREREG = ROOT / "results/explore/neth2_20261117/사전등록.md"
SOURCES = ("src/explore_neth2.py", "config/explore_neth2_v1.json", "results/explore/neth2_20261117/사전등록.md", *nh1.SOURCES)
REFERENCE = h0.REFERENCE                     # "204822"
CENTER = "204820"                            # 석천사거리(NR1이 운전, 계획은 녹색 비율로만 봄)
H = m1.HORIZON_S                             # 240초
TERMINAL_S = m1.TERMINAL_S
TICK_S = 5.0                                 # 석천사거리 판단 간격(판마다 720번)
LINK_MAX_M = 800.0                           # 이웃 사이 길(다른 신호를 지나지 않음) 최대 길이
WINDOW_S = ep.ENTRY_WINDOW_S                 # 비율을 재는 최근 300초
SHIFTS10, SHIFTS20 = nh1.SHIFTS10, nh1.SHIFTS20
RULE10 = {"shifts": SHIFTS10, "extra_s": 10.0, "window_s": (10.0, 15.0), "free": False}
RULE20 = {"shifts": SHIFTS20, "extra_s": 20.0, "window_s": (20.0, 25.0), "free": False}
VARIANTS = {
    "ZERO": {"control": "none"},
    "ALL10": {"control": "independent"},
    "D10": {"control": "corridor", **RULE10, "down": 1.0, "up": False},
    "C10": {"control": "corridor", **RULE10, "down": 1.0, "up": True},
    "C20": {"control": "corridor", **RULE20, "down": 1.0, "up": True},
    "CF20": {"control": "corridor", **RULE20, "free": True, "down": 1.0, "up": True},
    "D10_W0": {"control": "corridor", **RULE10, "down": 0.0, "up": False},     # 점검에서만: 하류 무게 0 = ALL10이어야 함
}
FINAL_NAMES = ("ZERO", "ALL10", "D10", "C10", "C20", "CF20")
INFO_NAMES = ("D10", "C10", "C20", "CF20")
AXES = {"C10-D10": ("C10", "D10"), "C20-C10": ("C20", "C10"), "CF20-C20": ("CF20", "C20"), "ALL10-ZERO": ("ALL10", "ZERO")}
RULES = {"info_s": 0.5}
FIXED_NETWORK_S = nh1.FIXED_NETWORK_S
UNSTABLE = nh1.UNSTABLE
CHECK = {"window": ["20220928", 8], "seed": 42}
EARLIER: tuple[str, ...] = ()


# ----------------------------------------------------------------------------- 지도(읽기만)
@functools.lru_cache(maxsize=1)
def node_tls() -> dict[str, str]:
    """신호 노드 → 신호 id(12곳). 클러스터는 노드가 여럿이다."""
    out = {}
    for t in h0._net().getTrafficLights():
        for inl, _, _ in t.getConnections():
            out[inl.getEdge().getToNode().getID()] = t.getID()
    return out


@functools.lru_cache(maxsize=1)
def all_tls() -> tuple[str, ...]:
    return tuple(sorted(set(node_tls().values())))


@functools.lru_cache(maxsize=64)
def downstream_of(edge: str) -> dict[str, float]:
    """도로 edge(어느 신호를 막 나온 도로)에서 다른 신호를 지나지 않고 처음 닿는 신호 → 정지선까지 이동 시간(초, 길이 ÷ 허용 속도). 800 m 안만."""
    net, nt = h0._net(), node_tls()
    best: dict[str, float] = {}
    front = [(net.getEdge(edge), 0.0, 0.0)]
    seen: dict[str, float] = {}
    while front:
        e, dist, tt = front.pop()
        d2, t2 = dist + e.getLength(), tt + e.getLength() / max(1.0, e.getSpeed())
        if d2 > LINK_MAX_M + 1e-9 or seen.get(e.getID(), 1e18) <= d2:
            continue
        seen[e.getID()] = d2
        node = e.getToNode().getID()
        if node in nt:
            best[nt[node]] = min(best.get(nt[node], 1e18), t2)
            continue
        front += [(x, d2, t2) for x in e.getOutgoing() if x.getFunction() != "internal"]
    return best


@functools.lru_cache(maxsize=16)
def extended_zone(tls: str) -> dict[str, tuple[str, float]]:
    """h0.tls_layout의 감지 구간과 같되, 300 m가 아니라 위 신호 노드까지(800 m 안) 거슬러 올라간다."""
    lay = h0.tls_layout(tls)
    net = h0._net()
    zone: dict[str, tuple[str, float]] = {}
    for a in lay["approaches"]:
        frontier = [(a, 0.0)]
        while frontier:
            eid, off = frontier.pop()
            if eid in zone and zone[eid][1] <= off:
                continue
            zone[eid] = (a, off)
            e = net.getEdge(eid)
            if e.getFromNode().getType() == "traffic_light" or off + e.getLength() >= LINK_MAX_M:
                continue
            frontier += [(p.getID(), off + e.getLength()) for p in e.getIncoming() if p.getFunction() != "internal"]
    return zone


@functools.lru_cache(maxsize=16)
def corridor_layout(tls: str, extend: bool) -> dict:
    """m1.teacher_layout(이동 무리·연결·포화 교통류·진입 이동 시간)에 구간(늘림 여부)과 무리별 내보내는 도로를 더한다."""
    lay = dict(m1.teacher_layout(tls))
    if extend:
        lay["zone"] = extended_zone(tls)
    lay["to_edge"] = [to for _, to in lay["groups"]]
    return lay


@functools.lru_cache(maxsize=1)
def measure_owner() -> dict[str, str]:
    """곳별 측정 구간의 도로 → 곳. 표준 300 m 감지 구간이 갈림길에서 두 곳에 겹치면 정지선에 더 가까운 곳에 준다."""
    best: dict[str, tuple[float, str]] = {}
    for t in all_tls():
        for e, (_, off) in h0.tls_layout(t)["zone"].items():
            if e not in best or (off, t) < best[e]:
                best[e] = (off, t)
    return {e: t for e, (_, t) in best.items()}


@functools.lru_cache(maxsize=16)
def measure_edges(tls: str) -> tuple[str, ...]:
    """곳별 측정 구간: 그 곳의 표준 300 m 감지 구간 중 그 곳에 준 도로(12곳끼리 겹치지 않음)."""
    return tuple(sorted(e for e, t in measure_owner().items() if t == tls))


# ----------------------------------------------------------------------------- 순수 계산
def fifo_waits(q0: float, arrivals: list[float], cap: list[float]) -> tuple[list[float], list[float]]:
    """한 이동의 점 대기 줄(먼저 온 차가 먼저 감). 돌려줌: (초마다 빠진 차, t초에 한 대 더 온 차가 빠질 때까지 기다리는 초 W[t]).
    줄 q0는 0초 전에 와 있던 차. 더 온 차는 t초까지 온 차가 모두 빠진 뒤, 남는 통과 능력이 있는 첫 초에 빠진다.
    240초 안에 못 빠지면 W = (240 − t) + TERMINAL_S."""
    n = len(cap)
    dep, q = [], float(q0)
    for i in range(n):
        out = min(q + arrivals[i], cap[i])
        dep.append(out)
        q = q + arrivals[i] - out
    cum_dep, acc = [], 0.0
    for x in dep:
        acc += x
        cum_dep.append(acc)
    spare_at = [n] * (n + 1)                   # s초 이후 처음으로 통과 능력이 남는 초
    for s in range(n - 1, -1, -1):
        spare_at[s] = s if cap[s] - dep[s] > 1e-9 else spare_at[s + 1]
    waits, cum_arr, j = [], float(q0), 0
    for t in range(n):
        cum_arr += arrivals[t]
        need = cum_arr - 1e-9
        j = max(j, t)
        while j < n and cum_dep[j] < need:
            j += 1
        k = spare_at[j] if j < n else n
        waits.append(float(k - t) if k < n else float(n - t) + TERMINAL_S)
    return dep, waits


def plan_trace(q0: list[float], arrivals: list[list[float]], line: list[tuple[str, float]], now: float, rates_of) -> tuple[float, list[list[float]]]:
    """m1.plan_cost와 같은 비용 + 초마다 무리별 내보낸 차 수."""
    q, cost, released = tuple(q0), 0.0, []
    for i, (state, start) in enumerate(line):
        rate, eff = m1.service(state, start, now + i, rates_of)
        q2 = ep.step_queue(q, arrivals[i], rate, eff)
        cost += (sum(q) + sum(q2)) / 2.0
        released.append([x + y - z for x, y, z in zip(q, arrivals[i], q2)])
        q = q2
    return cost + TERMINAL_S * sum(q), released


def now_line(ctl, conn, tls: str, now: float, horizon: int) -> list[tuple[str, float]]:
    """이웃의 지금 계획(SUMO 프로그램 + 이미 정한 받는 녹색의 끝)을 앞으로 horizon초 펼친다. (그 초의 상태, 그 상태가 시작된 시각)."""
    idx = int(conn.trafficlight.getPhase(tls))
    nxt = float(conn.trafficlight.getNextSwitch(tls))
    spent = float(conn.trafficlight.getSpentDuration(tls))
    segs = [(now - spent, nxt, idx)]
    t, k = nxt, idx + 1
    pend = ctl.pending
    while t < now + horizon and k < len(ctl.states):
        end = float(pend["end"]) if pend is not None and k == int(pend["phase"]) else t + ctl.durations[k]
        segs.append((t, end, k))
        t, k = end, k + 1
    out, j = [], 0
    for i in range(horizon):
        tau = now + i
        while j + 1 < len(segs) and tau >= segs[j][1] - 1e-9:
            j += 1
        a, _, kk = segs[j]
        out.append((ctl.states[kk], a))
    return out


def shares(entries, group: int, now: float) -> dict[tuple[str, int], float]:
    """최근 300초 동안 무리 group으로 들어온 차 중 (다음 신호, 그 신호의 무리) 비율. 다음 신호가 없거나 멀면 셈하지 않는다(나눗수에는 넣음)."""
    tot, cnt = 0, Counter()
    for t, _, m, info in entries:
        if m == group and t >= now - WINDOW_S:
            tot += 1
            if info and info.get("next") is not None:
                cnt[tuple(info["next"])] += 1
    return {k: v / tot for k, v in cnt.items()} if tot else {}


# ----------------------------------------------------------------------------- 한 곳의 기록(12곳 모두, SUMO 읽기만)
class Scanner(m1.ShiftTeacher):
    """m1.ShiftTeacher의 셈(구간 차·멈춘 차·진입 대기·최근 진입 비율)을 그대로 쓰고, 새로 들어온 차마다 (위 신호에서 왔나, 다음 신호·무리)를 남긴다.
    extend면 구간이 위 신호 노드까지다."""

    def __init__(self, tls: str, route_file: Path | None, extend: bool, board: dict):
        super().__init__(tls, route_file)
        self.lay = corridor_layout(self.tls, extend)
        self.extend = extend
        self.board = board                     # 12곳 기록 공유판 {tls: Scanner}
        self.q0: list[float] | None = None
        self.seen_arr: list[list[float]] | None = None
        self.green_samples: deque = deque()    # 석천사거리만: (시각, 상태)
        self._ups: frozenset | None = None

    def upstreams(self) -> frozenset:
        """이 곳으로 다른 신호를 지나지 않고 800 m 안에 차를 보내는 위 신호들(기록판의 곳 중)."""
        if self._ups is None:
            self._ups = frozenset(u for u, s in self.board.items() if u != self.tls and any(self.tls in downstream_of(to) for to in s.lay["to_edge"]))
        return self._ups

    def _next_of(self, hits, j: int):
        for x in hits[j + 1:]:
            if x[0] != self.tls:
                other = self.board.get(x[0])
                if other is None:
                    return None
                g = other.lay["group_of_link"].get(int(x[1]))
                return None if g is None else (x[0], int(g))
        return None

    def scan(self, conn, now: float) -> None:
        """ShiftTeacher._scan(count=True)와 같은 줄·도착(구간 안 차) + 진입 기록에 위·다음 정보. 진입 대기 차는 choose 때처럼 q0에 더한다."""
        lay, n = self.lay, len(self.lay["groups"])
        q0, arrivals = [0.0] * n, [[0.0] * n for _ in range(H)]
        fresh = self._first is None
        if fresh:
            self._first = now
        for e, (approach, _) in lay["zone"].items():
            for v in conn.edge.getLastStepVehicleIDs(e):
                hits = conn.vehicle.getNextTLS(v)
                j = next((i for i, x in enumerate(hits) if x[0] == self.tls), None)
                if j is None:
                    continue
                hit = hits[j]
                m = lay["group_of_link"].get(int(hit[1]))
                if m is None:
                    continue
                if v not in self._seen:
                    self._seen.add(v)
                    if not fresh:
                        source = next((u for u in self.upstreams() if v in self.board[u]._seen), None) if self.extend else None
                        self._entries.append((now, approach, m, {"from": source, "next": self._next_of(hits, j)}))
                if conn.vehicle.getSpeed(v) < 0.1:
                    q0[m] += 1
                else:
                    k = int(max(0.0, float(hit[2])) / max(1.0, conn.vehicle.getAllowedSpeed(v)))
                    if k < H:
                        arrivals[k][m] += 1
        cut = now - ep.ENTRY_WINDOW_S
        self._entries = [x for x in self._entries if x[0] >= cut]
        if self.route_file is not None:
            edges = m1.route_edges(str(self.route_file), Path(self.route_file).stat().st_mtime)
            pairs = {(f, t): lay["group_of_link"][i] for i, (_, f, t) in lay["links"].items()}
            for v in conn.simulation.getPendingVehicles():
                route = edges.get(v)
                if not route or route[0] not in lay["zone"]:
                    continue
                m = next((pairs[(a, b)] for a, b in zip(route, route[1:]) if (a, b) in pairs), None)
                if m is not None:
                    q0[m] += 1
        self.q0, self.seen_arr, self.scan_t = q0, arrivals, now
        if self.tls == CENTER:
            self.green_samples.append((now, conn.trafficlight.getRedYellowGreenState(self.tls)))
            while self.green_samples and self.green_samples[0][0] < now - WINDOW_S:
                self.green_samples.popleft()

    def rate_arrivals(self, side_only: bool) -> list[list[float]]:
        """구간 밖에서 올 차: 최근 진입 비율(그 접근로 이동 시간 뒤부터). side_only면 다른 곳 구간을 지나온 차(위 신호에서 온 차)는 뺀다."""
        lay, n = self.lay, len(self.lay["groups"])
        out = [row[:] for row in self.seen_arr]
        entries = [x for x in self._entries if not (side_only and x[3] and x[3].get("from"))]
        travel = m1.teacher_layout(self.tls)["travel"]
        for (approach, m), r in ep.entry_rates(entries, self.scan_t, self._first).items():
            for k in range(math.ceil(travel[approach]), H):
                out[k][m] += r
        return out

    def caps(self, conn, ctl, now: float) -> list[dict[int, float]]:
        """앞으로 H초 동안 초마다 무리별 통과 능력(대/초). 이웃은 지금 계획, 석천사거리는 최근 300초 녹색 비율 × 포화 교통류."""
        if self.tls == CENTER:
            n = len(self.lay["groups"])
            on = Counter()
            total = max(1, len(self.green_samples))
            for _, state in self.green_samples:
                for i, (_, f, to) in self.lay["links"].items():
                    if i < len(state) and state[i] in "Gg":
                        on[(self.lay["group_of_link"][i], i)] += 1
            rate: dict[int, float] = {}
            for (g, i), c in on.items():
                _, f, to = self.lay["links"][i]
                rate[g] = max(rate.get(g, 0.0), m1.ej.saturation(f, to) * c / total)
            return [dict(rate) for _ in range(H)] if n else []
        line = now_line(ctl, conn, self.tls, now, H)
        out = []
        for i, (state, start) in enumerate(line):
            rate, eff = m1.service(state, start, now + i, self.rates_of)
            out.append({g: r * eff for g, r in rate.items()})
        return out


# ----------------------------------------------------------------------------- 축 선생님(이웃 11곳)
class CorridorPlaces:
    """이웃 11곳 조정기 + 12곳 기록. 판단마다 ① 11곳 tick ② 12곳 기록 ③ 판단 지점이 있는 곳마다 비용(자기 + 하류) 최소 조정."""

    def __init__(self, variant: str, date: str, origin_s: float, labels: dict):
        self.variant, self.var = variant, VARIANTS[variant]
        rule = {k: self.var[k] for k in ("shifts", "extra_s", "window_s", "free")}
        self.targets = tuple(h0.neighbor_ids(date))
        self.controls = {}
        for tls in self.targets:
            if tls == REFERENCE:
                self.controls[tls] = nh1.WideShift204822(date, origin_s, labels, rule)
            else:
                self.controls[tls] = nh1.WideShiftX(tls, h0.TlsShift.for_date(tls, date).b, rule, origin_s)
        self.board: dict[str, Scanner] = {}
        self.log = Counter()

    def attach(self, core, route_file: Path | None) -> None:
        if REFERENCE in self.controls:
            self.controls[REFERENCE].attach(core)
        for tls in (*self.targets, CENTER):
            self.board[tls] = Scanner(tls, route_file, bool(self.var["up"]), self.board)

    # 이웃 정보(한 판단 안에서 캐시)
    def _caps(self, conn, tls: str, now: float):
        key = ("caps", tls)
        if key not in self._cache:
            self._cache[key] = self.board[tls].caps(conn, self.controls.get(tls), now)
        return self._cache[key]

    def _base(self, tls: str) -> list[list[float]]:
        key = ("arr", tls)
        if key not in self._cache:
            self._cache[key] = self.board[tls].rate_arrivals(side_only=False)
        return self._cache[key]

    def _waits(self, conn, tls: str, g: int, now: float) -> list[float]:
        key = ("wait", tls, g)
        if key not in self._cache:
            s = self.board[tls]
            arr = self._base(tls)
            cap = self._caps(conn, tls, now)
            _, waits = fifo_waits(s.q0[g], [row[g] for row in arr], [c.get(g, 0.0) for c in cap])
            self._cache[key] = waits
        return self._cache[key]

    def _departures(self, conn, tls: str, g: int, now: float) -> list[float]:
        key = ("dep", tls, g)
        if key not in self._cache:
            s = self.board[tls]
            arr = self._base(tls)
            cap = self._caps(conn, tls, now)
            dep, _ = fifo_waits(s.q0[g], [row[g] for row in arr], [c.get(g, 0.0) for c in cap])
            self._cache[key] = dep
        return self._cache[key]

    def own_arrivals(self, conn, tls: str, now: float) -> list[list[float]]:
        """자기 도착. up이 아니면 ShiftTeacher와 같다(구간 안 차 + 최근 진입 비율). up이면 위 신호에서 올 몫을 그 신호의 줄 굴림으로 바꾼다."""
        s = self.board[tls]
        if not self.var["up"]:
            return [row[:] for row in self._base(tls)]
        arr = s.rate_arrivals(side_only=True)
        added = 0.0
        for u in sorted(s.upstreams()):
            su = self.board[u]
            for g, to in enumerate(su.lay["to_edge"]):
                tau = downstream_of(to).get(tls)
                if tau is None:
                    continue
                frac = {h: p for (d, h), p in shares(su._entries, g, now).items() if d == tls}
                if not frac:
                    continue
                dep = self._departures(conn, u, g, now)
                k0 = int(round(tau))
                for i in range(max(0, H - k0)):
                    if dep[i] <= 0.0:
                        continue
                    for h, p in frac.items():
                        arr[i + k0][h] += dep[i] * p
                        added += dep[i] * p
        self.log["up_vehicles"] += added
        return arr

    def down_cost(self, conn, tls: str, released: list[list[float]], now: float) -> float:
        """내보낸 차 한 대마다 다음 신호에서 기다릴 초(먼저 온 차가 먼저 감). 240초 밖 도착은 0."""
        s = self.board[tls]
        total = 0.0
        for g, to in enumerate(s.lay["to_edge"]):
            reach = downstream_of(to)
            fr = [(d, h, p, reach[d]) for (d, h), p in shares(s._entries, g, now).items() if d in reach and d in self.board and d != tls]
            if not fr:
                continue
            for d, h, p, tau in fr:
                waits = self._waits(conn, d, h, now)
                k0 = int(round(tau))
                for i in range(max(0, H - k0)):
                    x = released[i][g]
                    if x > 0.0:
                        total += x * p * waits[i + k0]
        return total

    def choose(self, conn, tls: str, d, now: float) -> tuple[int, dict]:
        started = time.perf_counter()
        ctl, s = self.controls[tls], self.board[tls]
        arr = self.own_arrivals(conn, tls, now)
        costs, downs = {}, {}
        for sh in d.options:
            line = nh1.line_x(d, int(sh), ctl.durations, ctl.states, H)
            own, released = plan_trace(s.q0, arr, line, now, s.rates_of)
            down = self.down_cost(conn, tls, released, now) if self.var["down"] else 0.0
            costs[int(sh)] = own + float(self.var["down"]) * down
            downs[int(sh)] = down
        pick = m1.best_shift(costs)
        took = time.perf_counter() - started
        s.log["decisions"] += 1
        s.log["seconds"] += took
        s.log["max_ms"] = max(s.log["max_ms"], int(took * 1000))
        s.log["down_used"] += int(any(v > 0 for v in downs.values()))
        own_pick = m1.best_shift({k: costs[k] - float(self.var["down"]) * downs[k] for k in costs})
        s.log["changed_by_info"] += int(own_pick != pick)
        return pick, costs

    def act(self, conn, now: float, x) -> bool:
        self._cache: dict = {}
        decisions = {}
        for tls in self.targets:
            ctl = self.controls[tls]
            d = ctl.tick(conn, now)
            m1.drop_short_targets(ctl, d)
            if d is not None and len(d.options) >= 2:
                decisions[tls] = d
        for s in self.board.values():
            s.scan(conn, now)
        changed = False
        for tls in self.targets:
            d = decisions.get(tls)
            if d is None:
                continue
            sh, _ = self.choose(conn, tls, d, now)
            self.controls[tls].apply(conn, now, d, sh)
            self._cache = {k: v for k, v in self._cache.items() if k[1] != tls}     # 바꾼 곳의 계획은 다시 펼친다
            changed |= bool(sh != 0 and tls == REFERENCE)
            self.log["decisions"] += 1
            self.log["shifted"] += int(sh != 0)
        return changed

    def summary(self) -> dict:
        out = {tls: ctl.summary() for tls, ctl in self.controls.items()}
        for tls in out:
            out[tls]["teacher"] = dict(self.board[tls].log)
        return {"variant": self.variant, "per_target": out, "log": dict(self.log)}


class EmptyPlaces:
    """ZERO: 이웃 조정 없음(M1Seat는 기존 NN12 시간표 대조를 쓴다)."""
    controls: dict = {}

    def __init__(self):
        self.controls = {}

    def attach(self, core, route_file) -> None:
        return None

    def act(self, conn, now: float, x) -> bool:
        return False

    def summary(self) -> dict:
        return {"variant": "ZERO", "per_target": {}, "log": {}}


class Measured:
    """곳별 멈춘 차·초(12곳 각자의 표준 300 m 구간, 5초마다 멈춘 차 × 5초). 시뮬레이션은 읽기만 한다."""

    def __init__(self, inner):
        self.inner = inner
        self.stopped = Counter()
        self.ticks = 0

    @property
    def controls(self):
        return self.inner.controls

    def attach(self, core, route_file) -> None:
        self.inner.attach(core, route_file)

    def act(self, conn, now: float, x) -> bool:
        changed = self.inner.act(conn, now, x)
        self.ticks += 1
        for tls in all_tls():
            self.stopped[tls] += TICK_S * sum(conn.edge.getLastStepHaltingNumber(e) for e in measure_edges(tls))
        return changed

    def summary(self) -> dict:
        return {**self.inner.summary(), "measure": {"ticks": self.ticks, "stopped_veh_s": dict(self.stopped)}}


def places_of(name: str, date: str, origin_s: float, labels: dict):
    kind = VARIANTS[name]["control"]
    if kind == "none":
        return Measured(EmptyPlaces())
    if kind == "independent":
        return Measured(nh1.TeacherPlaces("ALL10", date, origin_s, labels))
    return Measured(CorridorPlaces(name, date, origin_s, labels))


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def make_config() -> dict:
    nn12cfg = n12.config()
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 321~324절, results/explore/neth2_20261117/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "netm1_config_sha256": w.file_hash(m1.CONFIG), "neth1_config_sha256": w.file_hash(nh1.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "nr1": x2.NR1,
           "variants": VARIANTS, "final_names": list(FINAL_NAMES), "info_names": list(INFO_NAMES),
           "teacher": {"horizon_s": H, "terminal_s": TERMINAL_S, "startup_s": m1.STARTUP_S, "entry_window_s": ep.ENTRY_WINDOW_S, "zone_m": h0.ZONE_M, "link_max_m": LINK_MAX_M, "tick_s": TICK_S},
           "rules": RULES, "fixed_network_s": FIXED_NETWORK_S, "unstable_window": UNSTABLE, "check": CHECK,
           "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1, 이웃 11곳은 선생님(예측 제어), 값은 선생님 기준 여지다."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG)}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETH2 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG), ("netm1_config_sha256", m1.CONFIG), ("neth1_config_sha256", nh1.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETH2 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


# ----------------------------------------------------------------------------- 판
def job_worker(job: dict) -> dict:
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        places = places_of(job["name"], job["date"], float(int(job["hour"]) * 3600 - nr.WARMUP_S), job["labels"])
        extra = m1.run_one(job, work, places, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": False, "stats": extra["stats"]}
        metrics["neth2"] = extra["places"]
        target.mkdir(parents=True, exist_ok=True)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def eval_jobs(name: str, models: dict, stacks: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    if name not in VARIANTS:
        raise ValueError(f"모르는 변형: {name}")
    return x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels)


def final_jobs(cfg: dict, models: dict, stacks: dict, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    ev = cfg["evaluation"]
    per = [eval_jobs(name, models, stacks, ev["windows"], ev["seeds"], Path(out) / "final", Path(work) / "final", code, labels) for name in cfg["final_names"]]
    return [j for group in zip(*per) for j in group]


def run_jobs(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    todo = [j for j in mine if not n12.finished(j, j["code"], EARLIER)]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    failed = []
    if todo:
        n12.prepare_caches()
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(job_worker, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                if not r["ok"]:
                    failed.append(r)
                    w.write(Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json"), r)
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
                    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=False, finished=k + len(mine) - len(todo), failed=len(failed))
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판(첫 오류: {failed[0].get('error')}). 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=True, finished=len(mine), failed=0)
    return True


def run_all(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    out, work = Path(out), Path(work)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문(조각 0 점검 뒤)", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    if not run_jobs("final", final_jobs(cfg, models, stacks, out, work, code_fingerprint(), labels), out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임 끝. 네 조각이 모두 끝나면 판정 노트북을 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def word_of(pair: dict, rules: dict) -> str:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if low > 0 and gain >= float(rules["info_s"]):
        return "정보 몫 있음"
    if low > 0:
        return "작은 몫"
    if high < 0:
        return "나빠짐"
    return "구분 안 됨"


def overall_of(words: dict, pairs: dict) -> dict:
    big = [k for k, v in words.items() if v == "정보 몫 있음"]
    small = [k for k, v in words.items() if v == "작은 몫"]
    if big:
        best = max(big, key=lambda k: pairs[f"{k}-ALL10"]["network"]["mean"])
        return {"word": "정보 몫 있음", "best": best, "next": f"{best}를 1단계(함께 쓰는 학생 + DAgger)의 선생님으로 쓸지 사용자와 정한다."}
    if small:
        best = max(small, key=lambda k: pairs[f"{k}-ALL10"]["network"]["mean"])
        return {"word": "작은 몫", "best": best, "next": "정보 몫이 작다. 1단계 선생님을 ALL10과 이 변형 중 무엇으로 할지 사용자와 정한다."}
    return {"word": "정보 몫 확인 못 함(이 선생님 셈)", "best": None, "next": "1단계 선생님은 ALL10으로 하고, 학생 입력의 이웃 정보는 따로 본다."}


def place_stats(rows: dict) -> dict:
    """곳별 판당 평균: 멈춘 차·초(측정), 판단·바꿈·정보로 바뀐 판단·하류 항 쓴 판단·선생님 시간."""
    stop, ctl = Counter(), {}
    for m in rows.values():
        for t, v in m["neth2"]["measure"]["stopped_veh_s"].items():
            stop[t] += v
        for t, s in m["neth2"]["per_target"].items():
            c = ctl.setdefault(t, Counter())
            for k in ("decision_points", "shifted", "absorbed", "drift_s"):
                c[k] += s.get(k, 0)
            for k, v in (s.get("teacher") or {}).items():
                c[f"teacher_{k}"] += v
    n = max(1, len(rows))
    return {"stopped_veh_s": {t: v / n for t, v in sorted(stop.items())}, "control": {t: {k: v / n for k, v in sorted(c.items())} for t, c in sorted(ctl.items())}}


def collect_report(root: Path, netr1_root: Path, neth1_root: Path, cfg: dict) -> dict:
    root = Path(root)
    fc = n12.config()
    report = {"experiment": EXPERIMENT, "variants": {k: VARIANTS[k] for k in cfg["final_names"]}}
    rows = {name: n12.read_many(n12.policy_paths(name, fc, root / "final")) for name in cfg["final_names"]}
    stored = {"NR1": n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config())), "ALL10_NETH1": n12.read_many(n12.policy_paths("ALL10", fc, Path(neth1_root) / "final"))}
    expected = len(fc["windows"]) * len(fc["seeds"])
    missing = {k: expected - len(v) for k, v in {**rows, **stored}.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    for name in cfg["final_names"]:
        for key, m in rows[name].items():
            if m["nn12"]["model_seed"] != stored["NR1"][key]["nn12"]["model_seed"]:
                raise ValueError(f"{name} {key} 운전 모델이 저장 NR1 판과 다릅니다.")
    report["same_as_stored"] = {"ZERO=NR1": sum(nm.same_values(rows["ZERO"][k], stored["NR1"][k]) for k in rows["ZERO"]),
                                "ALL10=NETH1": sum(abs(n12.network(rows["ALL10"][k]) - n12.network(stored["ALL10_NETH1"][k])) < 1e-9 for k in rows["ALL10"]), "of": expected}
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    seg = {k: n12.per_window(v, n12.segment) for k, v in rows.items()}
    via = {k: n12.per_window(v, lambda m: m["via_204822"]["mean_delay_s"]) for k, v in rows.items()}
    fixed = float(cfg["fixed_network_s"])
    report["table"] = {k: {"network_s": statistics.fmean(n12.network(m) for m in v.values()), "vs_fixed_pct": 100.0 * (statistics.fmean(n12.network(m) for m in v.values()) - fixed) / fixed,
                           "segment_s": statistics.fmean(n12.segment(m) for m in v.values()), "via_204822_s": statistics.fmean(m["via_204822"]["mean_delay_s"] for m in v.values()),
                           "collisions": {"204820": sum(m.get("collisions_in_204820", 0) for m in v.values()), "204822": sum(m.get("collisions_204822", 0) for m in v.values()), "total": sum(m.get("collisions_total", 0) for m in v.values())},
                           "rules_changed": sum(sum(m.get("guard", {}).get("changed_by_rules", {}).values()) for m in v.values()),
                           "timetable_mismatch": sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in v.values()),
                           "seconds_per_run": statistics.fmean(m["nn12"]["job_seconds"] for m in v.values())}
                       for k, v in rows.items()}
    pairs = {}
    for name in cfg["info_names"]:
        pairs[f"{name}-ALL10"] = {"network": n12.paired(net[name], net["ALL10"]), "network_drop_unstable": n12.paired(net[name], net["ALL10"], drop=UNSTABLE),
                                  "segment": n12.paired(seg[name], seg["ALL10"]), "via_204822": n12.paired(via[name], via["ALL10"])}
    for name in cfg["final_names"]:
        if name != "ZERO":
            pairs[f"{name}-ZERO"] = {"network": n12.paired(net[name], net["ZERO"]), "network_drop_unstable": n12.paired(net[name], net["ZERO"], drop=UNSTABLE)}
    for label, (a, b) in AXES.items():
        pairs[label] = {"network": n12.paired(net[a], net[b]), "network_drop_unstable": n12.paired(net[a], net[b], drop=UNSTABLE)}
    report["pairs"] = pairs
    report["unstable"] = {k: net[k][UNSTABLE] for k in net}
    report["bands"] = {label: {k: statistics.fmean(net["ALL10"][x] - net[k][x] for x in net["ALL10"] if int(x.split("_")[1]) in hours) for k in cfg["info_names"]} for label, hours in n12.BANDS.items()}
    report["per_model"] = {k: {str(s): statistics.fmean(n12.network(m) for m in v.values() if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in v.values()})} for k, v in rows.items()}
    report["places"] = {k: place_stats(v) for k, v in rows.items()}
    z = report["places"]["ZERO"]["stopped_veh_s"]
    a = report["places"]["ALL10"]["stopped_veh_s"]
    report["stopped_change"] = {"ALL10-ZERO": {t: a[t] - z[t] for t in z}, **{f"{k}-ALL10": {t: report["places"][k]["stopped_veh_s"][t] - a[t] for t in a} for k in cfg["info_names"]}}
    words = {name: word_of(pairs[f"{name}-ALL10"]["network"], cfg["rules"]) for name in cfg["info_names"]}
    report["reading"] = {"per_variant": words, **overall_of(words, pairs)}
    return {**report, "status": "done", "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETH2 — 아직 끝나지 않았습니다\n\n남은 판: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    t = report["table"]
    lines = ["# NETH2 — 축 선생님(정보 주고받기)의 여지 재기", "", "검증 2일 46조각 × seed 5, 도로망 지연(초). 정보 몫 = 변형 − ALL10, +면 변형이 짧음.", "",
             "| 정책 | 도로망 | 고정신호 대비 | − ALL10 [t95] | 앞선 조각 | − ZERO | 읽기 |", "|---|---:|---:|---|---:|---:|---|"]
    for k in report["variants"]:
        row = t[k]
        if k in report["reading"]["per_variant"]:
            p, q = report["pairs"][f"{k}-ALL10"]["network"], report["pairs"][f"{k}-ZERO"]["network"]
            cells = f"{f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}] | {p['positive']}/{p['n']} | {f(q['mean'])} | {report['reading']['per_variant'][k]}"
        elif k == "ALL10":
            cells = f"기준 | | {f(report['pairs']['ALL10-ZERO']['network']['mean'])} | "
        else:
            cells = " | | | "
        lines.append(f"| {k} | {row['network_s']:.2f} | {row['vs_fixed_pct']:+.1f}% | {cells} |")
    lines += ["", "축별(참고): " + ", ".join(f"{k.replace('-', ' − ')} {f(report['pairs'][k]['network']['mean'])} [{f(report['pairs'][k]['network']['t95'][0])}, {f(report['pairs'][k]['network']['t95'][1])}]" for k in AXES),
              f"저장 판과 같음: ZERO = NR1 {report['same_as_stored']['ZERO=NR1']}/{report['same_as_stored']['of']}, ALL10 = NETH1 {report['same_as_stored']['ALL10=NETH1']}/{report['same_as_stored']['of']}",
              "", "곳별 멈춘 차·초(판당, 5초 표본), ALL10 − ZERO: " + ", ".join(f"{k} {v:+.0f}" for k, v in sorted(report["stopped_change"]["ALL10-ZERO"].items(), key=lambda kv: kv[1])),
              "", f"**읽기: {report['reading']['word']}" + (f" (가장 큰 변형 {report['reading']['best']})" if report["reading"]["best"] else "") + f".** {report['reading']['next']}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- 실행 전 점검
def check(n3_root: Path, netr1_root: Path, neth1_root: Path | None, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """사전 등록 5절의 점검."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    full = (n12.config()["windows"], n12.config()["seeds"])
    pick = functools.partial(m1.check_job, c["window"], c["seed"])
    base = pick(x2.eval_jobs("NR1", models, stacks, None, *full, work / "runs", work / "work", "CHECK", labels))
    jobs = {"nm": (nm.run_job, {**base, "target": str(work / "runs" / "nm"), "work": str(work / "work" / "nm")}),
            "ALL10_old": (nh1.job_worker, pick(nh1.eval_jobs("ALL10", models, stacks, *full, work / "runs_old", work / "work_old", "CHECK", labels)))}   # 새 ALL10과 이름이 같아 폴더를 따로
    for name in ("ZERO", "ALL10", "D10_W0", *cfg["info_names"]):
        jobs[name] = (job_worker, pick(eval_jobs(name, models, stacks, *full, work / "runs", work / "work", "CHECK", labels)))
    with n12.pool_of(max(1, min(workers, len(jobs)))) as pool:
        futures = {k: pool.submit(fn, j) for k, (fn, j) in jobs.items()}
        got = {k: f.result() for k, f in futures.items()}
    m = {k: w.read(Path(jobs[k][1]["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    report: dict = {"ok_runs": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "seconds": {k: v["seconds"] for k, v in got.items()},
                    "network": {k: v["network"]["mean_delay_s"] for k, v in m.items()}}
    choices = lambda mm: {t: {k: v for k, v in s.items() if k != "teacher"} for t, s in mm["neth2"]["per_target"].items()}  # noqa: E731
    report["zero_equals_nm"] = bool("nm" in m and "ZERO" in m and nm.same_values(m["nm"], m["ZERO"]))
    report["all10_equals_neth1"] = bool("ALL10_old" in m and "ALL10" in m and nm.same_values(m["ALL10_old"], m["ALL10"])
                                        and {t: {k: v for k, v in s.items() if k != "teacher"} for t, s in m["ALL10_old"]["neth1"]["per_target"].items()} == choices(m["ALL10"]))
    report["w0_equals_all10"] = bool("D10_W0" in m and "ALL10" in m and nm.same_values(m["D10_W0"], m["ALL10"]) and choices(m["D10_W0"]) == choices(m["ALL10"]))
    if stored:
        key = (f"{c['window'][0]}_{int(c['window'][1]):02d}", int(c["seed"]))
        s_nr1 = w.read(x2.baseline_paths(netr1_root, "final", x2.config())[key])
        s_all = w.read(n12.policy_paths("ALL10", n12.config(), Path(neth1_root) / "final")[key])
        report["zero_equals_stored"] = bool("ZERO" in m and nm.same_values(m["ZERO"], s_nr1))
        report["all10_equals_stored"] = bool("ALL10" in m and nm.same_values(m["ALL10"], s_all) and m["ALL10"]["nn12"]["model_identity"] == s_all["nn12"]["model_identity"])
        report["stored_network"] = {"NR1": s_nr1["network"]["mean_delay_s"], "ALL10": s_all["network"]["mean_delay_s"]}
    variants, ok_variants = {}, True
    for name in cfg["info_names"]:
        if name not in m:
            ok_variants = False
            continue
        mm = m[name]
        per = mm["neth2"]["per_target"]
        free = VARIANTS[name]["free"]
        unabsorbed = {t: (0 if free else p.get("shifted", 0) - p.get("absorbed", 0)) for t, p in per.items()}
        info = {"targets": len(per), "shifted": sum(p.get("shifted", 0) for p in per.values()), "decisions": sum(p.get("teacher", {}).get("decisions", 0) for p in per.values()),
                "down_used": sum(p.get("teacher", {}).get("down_used", 0) for p in per.values()), "changed_by_info": sum(p.get("teacher", {}).get("changed_by_info", 0) for p in per.values()),
                "up_vehicles": mm["neth2"]["log"].get("up_vehicles", 0.0), "unabsorbed_max": max(unabsorbed.values()) if unabsorbed else 0,
                "timetable": {k: mm["nn12"]["stats"].get(k) for k in ("timetable_checked", "timetable_mismatch")}, "rules_changed": sum(mm.get("guard", {}).get("changed_by_rules", {}).values()),
                "teacher_ms_mean": 1000.0 * sum(p["teacher"].get("seconds", 0.0) for p in per.values()) / max(1, sum(p["teacher"].get("decisions", 0) for p in per.values())),
                "teacher_ms_max": max(p["teacher"].get("max_ms", 0) for p in per.values()), "measure_ticks": mm["neth2"]["measure"]["ticks"]}
        info["ok"] = bool(info["targets"] == 11 and (info["timetable"]["timetable_mismatch"] or 0) == 0 and (info["timetable"]["timetable_checked"] or 0) > 0 and info["rules_changed"] == 0
                          and info["unabsorbed_max"] <= 1 and info["shifted"] > 0 and info["down_used"] > 0 and (not VARIANTS[name]["up"] or info["up_vehicles"] > 0))
        ok_variants &= info["ok"]
        variants[name] = info
    report["variants"] = variants
    report["measure"] = {k: m[k]["neth2"]["measure"]["stopped_veh_s"] for k in ("ZERO", "ALL10") if k in m}
    ok = all(report["ok_runs"].values()) and report["zero_equals_nm"] and report["all10_equals_neth1"] and report["w0_equals_all10"] and ok_variants
    if stored:
        ok = ok and report["zero_equals_stored"] and report["all10_equals_stored"]
    report["ok"] = bool(ok)
    s2e._write(out / "check.json", w.plain(report))
    shutil.rmtree(work, ignore_errors=True)
    return report


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    p = sub.add_parser("check")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--neth1")
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("run")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "neth1", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        if args.stored and not args.neth1:
            parser.error("--stored에는 --neth1이 필요합니다.")
        report = check(Path(args.n3), Path(args.netr1), Path(args.neth1) if args.neth1 else None, Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "run":
        return run_all(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr1), Path(args.neth1), cfg)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
