"""EQ12 선생님(4단계) — 12곳 모두 석천 P0와 같은 예측 제어로 '다음 신호 고르기'를 한다. 곳마다 자기 구간 정보만 쓴다.

사전 등록 5절(방법 1 선생님: 예측 제어, 그 곳 감지 구간 + 진입 대기, 같은 규칙). 계획 계산은 석천 P0(explore_pred.plan, 98절)를
그대로 부르고, 규칙 계산만 12곳 공통 부품(eq12_common)으로 바꾼다. 상수도 explore_pred 값을 그대로 쓴다(12곳 같음):
- 5초 단위로 앞으로 120초(HORIZON_S)의 녹색 계획을 운영 규칙 안에서 모두 따져(합치기는 결과가 같음을 시험한 P0 방식),
  점수 = 계획 기간 Σ(기다리는 차 수) × 5초 + 끝에 남은 차 × 75초(TERMINAL_S)가 가장 작은 계획의 첫 녹색을 고른다.
- 줄: 연결(진입 도로 → 진출 도로)마다 하나. 처음 줄 = 그 곳 감지 구간의 멈춘 차(0.1 m/s 미만) + 그 구간에서 출발할 진입 대기 차
  (eq12_common.Meter.queue). 새로 오는 차는 없다고 본다(P0).
- 통과: 보호 녹색(G)일 때만, 그 녹색에서 그 연결의 G 연결이 있는 진입 차로 수 ÷ 2.0초(SAT_HEADWAY_S)에 한 대.
  녹색이 켜진 뒤 2초(STARTUP_LOST_S)와 황색·전적색 동안은 통과가 없다. G가 한 번도 없는 연결은 점수에서 뺀다(P0와 같음).
- 규칙: 최소 녹색(줄인 값, 342절)·최대 녹색 120초·보행 최대 대기(eq12_common.ped_lateness, 신호 실행과 같은 계산)·
  전환마다 황색 4초 + 그 전환의 전적색. 차량 최대 누적 대기는 계획 안에서 계산하지 않고, 첫 녹색은 늘 신호 실행이 준 허용 목록
  안에서 고른다(P0와 같음).
- 동점: 지금 녹색 유지, 그다음 첫 녹색 번호가 작은 쪽(P0와 같음).
"""
from __future__ import annotations

import functools
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import explore_pred as ep  # noqa: E402

HORIZON_S = ep.HORIZON_S
STEP_S = float(ec.DECISION_S)
PARAMS = {"horizon_s": ep.HORIZON_S, "step_s": ec.DECISION_S, "sat_headway_s": ep.SAT_HEADWAY_S, "startup_lost_s": ep.STARTUP_LOST_S,
          "terminal_s": ep.TERMINAL_S, "arrivals": "none (P0)"}


@functools.lru_cache(maxsize=None)
def tl_lanes(tls: str) -> dict[int, str]:
    """신호 연결 번호 → 진입 차로."""
    out = {}
    for c in ET.parse(ec._network_path()).getroot().iter("connection"):
        if c.get("tl") == tls:
            out[int(c.get("linkIndex"))] = f"{c.get('from')}_{c.get('fromLane')}"
    return out


class Model:
    """explore_pred.plan이 부르는 자리(step, terminal_s, _rates, actions, advance)를 12곳 공통 규칙으로 채운다."""

    def __init__(self, lay: ec.Layout):
        self.lay = lay
        self.step = STEP_S
        self.terminal_s = ep.TERMINAL_S
        self.startup_s = ep.STARTUP_LOST_S
        lanes = tl_lanes(lay.tls)
        self.pairs = sorted(p for p, v in lay.pairs.items() if any(g[i] == "G" for g in lay.greens for i in v["links"]))
        self.index = {p: i for i, p in enumerate(self.pairs)}
        self._rates = [{i: len({lanes[l] for l in lay.pairs[p]["links"] if g[l] == "G"}) / ep.SAT_HEADWAY_S
                        for p, i in self.index.items() if any(g[l] == "G" for l in lay.pairs[p]["links"])} for g in lay.greens]
        self.serving = [ph for ph, _, _ in lay.crosswalks]

    def is_transition(self, st: ep.SignalState, t: float) -> bool:
        return t - st.switch_time < st.intergreen

    def actions(self, st: ep.SignalState, t: float) -> list[int]:
        """신호 실행(eq12_common.Signal.allowed)과 같은 규칙(차량 누적 대기는 뺌)으로 그대로 실행될 녹색."""
        tau = t - st.switch_time
        lay = self.lay
        if tau < st.intergreen + lay.phase_min[st.phase]:
            return [st.phase]
        late = ec.ped_lateness(lay, st.phase, t, tau - st.intergreen, st.served)
        feasible = sorted(k for k, v in late.items() if v <= 0)
        return feasible or [min(late, key=lambda k: late[k])]

    def advance(self, st: ep.SignalState, t: float, action: int) -> tuple[ep.SignalState, float]:
        """[t, t + 5) 동안 action을 실행한 다음 상태와, 그동안 action 녹색이 차를 통과시킨 초(P0 SignalModel.advance와 같음)."""
        if action != st.phase:
            st = ep.SignalState(action, t, float(self.lay.intergreen(st.phase, action)), st.served)
        start = st.switch_time + st.intergreen + self.startup_s
        effective = max(0.0, t + self.step - max(t, start))
        t2 = t + self.step
        if not self.is_transition(st, t2):
            st = ep.SignalState(st.phase, st.switch_time, st.intergreen,
                                tuple(t2 if st.phase in ph else s for ph, s in zip(self.serving, st.served)))
        return st, effective


def state_of(sig: ec.Signal, t: int) -> ep.SignalState:
    """판단 시각의 신호 상태. 녹색이 sig.since에 켜졌다(전환 시각 = since − 황색, 전환 길이 = 황색으로 두면 경과가 같다)."""
    return ep.SignalState(int(sig.cur), float(sig.since - ec.YELLOW_S), float(ec.YELLOW_S), tuple(float(x) for x in sig.served_now(t)))


class Teacher:
    """chooser(sig, t, allowed) 자리. record가 있으면 판단마다 (시각, 입력 68칸, 허용, 지금 녹색, 선택, 점수)를 쌓는다."""

    def __init__(self, record: list | None = None):
        self.model: Model | None = None
        self.steps = int(round(HORIZON_S / STEP_S))
        self.record = record
        self.stats = Counter()
        self.max_seconds = 0.0

    def plan(self, sig: ec.Signal, t: int, allowed: list[int]) -> tuple[int, dict]:
        if self.model is None:
            self.model = Model(sig.lay)
        m = self.model
        q0 = [0.0] * len(m.pairs)
        for p, c in sig.meter.queue.get(sig.lay.tls, {}).items():
            i = m.index.get(p)
            if i is not None:
                q0[i] += c
        arrivals = [[0.0] * len(m.pairs) for _ in range(self.steps)]
        return ep.plan(m, state_of(sig, t), float(t), q0, arrivals, sorted(allowed))

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        started = time.perf_counter()
        action, info = self.plan(sig, t, allowed)
        took = time.perf_counter() - started
        self.stats["planned"] += 1
        self.stats["nodes"] += info["nodes"]
        self.stats["seconds_x1000"] += int(round(took * 1000))
        self.max_seconds = max(self.max_seconds, took)
        if action not in allowed:
            raise ValueError(f"{sig.lay.tls}: 선생님 선택 {action}가 허용 {allowed} 밖")
        if self.record is not None:
            self.record.append((int(t), sig.obs(t, allowed), tuple(allowed), int(sig.cur), int(action), float(info["cost"])))
        return action

    def summary(self) -> dict:
        n = max(1, self.stats["planned"])
        return {"planned": self.stats["planned"], "nodes_mean": self.stats["nodes"] / n,
                "seconds_mean": self.stats["seconds_x1000"] / 1000 / n, "seconds_max": round(self.max_seconds, 3)}
