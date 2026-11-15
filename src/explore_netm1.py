"""[추가 탐색] NETM1A — 방법 1 앞부분: 3곳마다 선생님(±10초 예측 제어) → 흉내 학습(사전 등록 results/explore/netm1_20261113/사전등록.md).

석천사거리는 NR1(학습 없음). 대상 3곳(NETH0 선택)의 녹색 길이를 NETR2와 같은 규칙(−10~+10초, 다음 녹색이 돌려받아 주기 유지)으로
(1) 선생님: 조정마다 앞으로 240초 신호를 펼쳐 그 곳 접근로 대기 줄을 굴리는 예측 제어(JOINT2 이웃 예측 제어의 줄·도착 셈) — 가장 싼 조정
(2) 흉내: 선생님이 운전한 253판의 판단 지점으로 곳마다 신경망(입력 147칸 → 조정 5칸)을 배우고, 실행 때는 신경망만 쓴다.
단계: 점검 → 선생님 거르기(곳별·세 곳) → 흉내 자료 → 학생 → 흉내 거르기 → 확인(TEACH·IM) → 판정. 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netm1.py make-config
  python src/explore_netm1.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --out <dir> --work <dir> [--stored] --workers 8
  python src/explore_netm1.py run --n3 <…> --netr1 <…> --out <Drive>/explore_netm1 --work /content/nm1 --shard 0 --shards 1 --workers 8
  python src/explore_netm1.py judge --root <…> --netr1 <…> --out <…/judge>
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import multiprocessing
import os
import shutil
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn as tnn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_pred as ep  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETM1A_V1"
CONFIG = ROOT / "config/explore_netm1_v1.json"
PREREG = ROOT / "results/explore/netm1_20261113/사전등록.md"
SOURCES = ("src/explore_netm1.py", "config/explore_netm1_v1.json", "results/explore/netm1_20261113/사전등록.md", "src/explore_neth0_core.py", "src/explore_joint2.py", "src/explore_pred.py", *x2.SOURCES)
TARGETS = ("204822", "cluster_204796_205202", "201300")
SHORT = {"204822": "204822", "cluster_204796_205202": "cluster", "201300": "201300"}
HORIZON_S = 240
TERMINAL_S = ep.TERMINAL_S
STARTUP_S = ep.STARTUP_LOST_S
K = c2.K
KIND_IM = "netm1-imitation-v1"
TRAINING = {"seeds": [42, 43, 44], "network": [64, 64], "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": 30, "grad_clip": 10.0}
RULES = {"adopt_gain_s": 0.2}
CHECK = {"same_window": ["20220928", 8], "data_window": "20220811_08", "seed": 42}
# 정정 1(사전 등록 8절) 전 코드. 그 코드로 끝난 판이 있으면 그대로 쓴다(짧은 받는 녹색은 고를 수 있는 지점의 0~0.07%).
EARLIER = ("a94cf3c4cdb420f97aa0e2f2ebc0de2688d553e87e9b67cf12016baf759861ce",)


# ----------------------------------------------------------------------------- 지도(읽기만)
@functools.lru_cache(maxsize=8)
def teacher_layout(tls: str) -> dict:
    """선생님용 지도: tls_layout + 이동 무리(들어오는 차로, 나가는 도로)·연결 → 무리·접근로 이동 시간(explore_joint2.neighbor_layout과 같은 셈)."""
    lay = h0.tls_layout(tls)
    net = h0._net()
    groups = sorted({(lane, to) for lane, _, to in lay["links"].values()})
    travel: dict[str, float] = {}
    for eid, (a, off) in lay["zone"].items():
        e = net.getEdge(eid)
        travel[a] = max(travel.get(a, 0.0), (off + e.getLength()) / max(1.0, e.getSpeed()))
    return {**lay, "groups": groups, "group_of_link": {i: groups.index((lane, to)) for i, (lane, _, to) in lay["links"].items()}, "travel": travel}


@functools.lru_cache(maxsize=4)
def route_edges(route_file: str, mtime: float) -> dict[str, list[str]]:
    root = ET.parse(route_file).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route") if r.get("id")}
    out = {}
    for v in root.iter("vehicle"):
        out[v.get("id")] = routes[v.get("route")] if v.get("route") in routes else v.find("route").get("edges").split()
    return out


# ----------------------------------------------------------------------------- 선생님(순수 계산 부분)
def timeline(d: c2.Decision, s: int, durations: list[float], states: list[str], horizon: int) -> list[tuple[str, float]]:
    """조정 s 뒤 앞으로 horizon초의 (그 초의 신호 상태, 그 상태가 시작된 시각). 지금 녹색은 end + s까지, 받는 녹색은 원래 끝까지, 그 뒤는 프로그램 그대로."""
    now = d.now
    target = None if s == 0 else d.positions[d.options[s]]
    segs = [(now - (d.length - d.r), d.end + s, d.idx)]
    t, k = d.end + s, d.idx + 1
    while t < now + horizon and k < len(states):
        if target is not None and k == target:
            end = d.end + sum(durations[j] for j in range(d.idx + 1, target + 1))
        else:
            end = t + durations[k]
        segs.append((t, end, k))
        t, k = end, k + 1
    out, j = [], 0
    for i in range(horizon):
        tau = now + i
        while j + 1 < len(segs) and tau >= segs[j][1] - 1e-9:
            j += 1
        a, _, k = segs[j]
        out.append((states[k], a))
    return out


def service(state: str, start: float, tau: float, rates_of) -> tuple[dict[int, float], float]:
    """그 초의 통과 능력(무리 → 대/초)과 쓸 수 있는 길이(녹색 시작 뒤 2초 손실)."""
    rate = rates_of(state)
    if not rate:
        return {}, 0.0
    return rate, max(0.0, min(1.0, tau + 1.0 - max(tau, start + STARTUP_S)))


def plan_cost(q0: list[float], arrivals: list[list[float]], line: list[tuple[str, float]], now: float, rates_of) -> float:
    """점 대기 줄을 1초씩 굴린 비용 = Σ(줄 평균) × 1초 + TERMINAL_S × 끝 줄(석천사거리 예측 제어와 같은 꼴)."""
    q, cost = tuple(q0), 0.0
    for i, (state, start) in enumerate(line):
        rate, eff = service(state, start, now + i, rates_of)
        q2 = ep.step_queue(q, arrivals[i], rate, eff)
        cost += (sum(q) + sum(q2)) / 2.0
        q = q2
    return cost + TERMINAL_S * sum(q)


def best_shift(costs: dict[int, float]) -> int:
    return min(costs, key=lambda s: (round(costs[s], 6), abs(s), s))


class ShiftTeacher:
    """곳 X의 ±10초 예측 제어. observe를 판단마다 불러 진입 기록을 쌓고, choose가 판단 지점에서 조정을 고른다."""

    def __init__(self, tls: str, route_file: Path | None):
        self.tls = str(tls)
        self.lay = teacher_layout(self.tls)
        self.route_file = route_file
        self._rates: dict[str, dict[int, float]] = {}
        self._seen: set[str] = set()
        self._entries: list = []
        self._first: float | None = None
        self.log = Counter()

    def rates_of(self, state: str) -> dict[int, float]:
        r = self._rates.get(state)
        if r is None:
            r = {}
            for i, (lane, f, to) in self.lay["links"].items():
                if i < len(state) and state[i] == "G":
                    r[self.lay["group_of_link"][i]] = ej.saturation(f, to)
            self._rates[state] = r
        return r

    def _scan(self, conn, now: float, count: bool):
        lay, n = self.lay, len(self.lay["groups"])
        q0, arrivals = [0.0] * n, [[0.0] * n for _ in range(HORIZON_S)]
        fresh = self._first is None
        if fresh:
            self._first = now
        for e, (approach, _) in lay["zone"].items():
            for v in conn.edge.getLastStepVehicleIDs(e):
                hit = next((x for x in conn.vehicle.getNextTLS(v) if x[0] == self.tls), None)
                if hit is None:
                    continue
                m = lay["group_of_link"].get(int(hit[1]))
                if m is None:
                    continue
                if v not in self._seen:
                    self._seen.add(v)
                    if not fresh:
                        self._entries.append((now, approach, m, None))
                if not count:
                    continue
                if conn.vehicle.getSpeed(v) < 0.1:
                    q0[m] += 1
                else:
                    k = int(max(0.0, float(hit[2])) / max(1.0, conn.vehicle.getAllowedSpeed(v)))
                    if k < HORIZON_S:
                        arrivals[k][m] += 1
        cut = now - ep.ENTRY_WINDOW_S
        self._entries = [x for x in self._entries if x[0] >= cut]
        return q0, arrivals

    def observe(self, conn, now: float) -> None:
        self._scan(conn, now, count=False)

    def choose(self, conn, now: float, d: c2.Decision, durations: list[float], states: list[str]) -> tuple[int, dict[int, float]]:
        started = time.perf_counter()
        lay = self.lay
        q0, arrivals = self._scan(conn, now, count=True)
        if self.route_file is not None:
            edges = route_edges(str(self.route_file), Path(self.route_file).stat().st_mtime)
            pairs = {(f, t): lay["group_of_link"][i] for i, (_, f, t) in lay["links"].items()}
            for v in conn.simulation.getPendingVehicles():
                route = edges.get(v)
                if not route or route[0] not in lay["zone"]:
                    continue
                m = next((pairs[(a, b)] for a, b in zip(route, route[1:]) if (a, b) in pairs), None)
                if m is not None:
                    q0[m] += 1
        for (approach, m), r in ep.entry_rates(self._entries, now, self._first).items():
            for k in range(math.ceil(lay["travel"][approach]), HORIZON_S):
                arrivals[k][m] += r
        costs = {int(s): plan_cost(q0, arrivals, timeline(d, int(s), durations, states, HORIZON_S), now, self.rates_of) for s in d.options}
        s = best_shift(costs)
        took = time.perf_counter() - started
        self.log["decisions"] += 1
        self.log["seconds"] += took
        self.log["max_ms"] = max(self.log["max_ms"], int(took * 1000))
        return s, costs


# ----------------------------------------------------------------------------- 흉내 학생
class ImitNet(tnn.Module):
    """입력(저장된 평균·표준편차) → 64-64 → 조정 5칸 점수."""

    def __init__(self, size: int, mean=None, std=None, hidden=(64, 64)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(size) if std is None else torch.as_tensor(std, dtype=torch.float32))
        self.net = tnn.Sequential(tnn.Linear(size, hidden[0]), tnn.ReLU(), tnn.Linear(hidden[0], hidden[1]), tnn.ReLU(), tnn.Linear(hidden[1], K))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def fit_imitation(x: np.ndarray, y: np.ndarray, mask: np.ndarray, seed: int, st: dict) -> ImitNet:
    torch.manual_seed(int(seed))
    mean, std = nn.scale_of(x)
    net = ImitNet(x.shape[1], mean, std, tuple(st["network"]))
    opt = torch.optim.Adam(net.parameters(), lr=float(st["learning_rate"]), weight_decay=float(st["weight_decay"]))
    rng = np.random.default_rng(int(seed))
    X, Y, M = torch.from_numpy(np.asarray(x, np.float32)), torch.from_numpy(np.asarray(y, np.int64)), torch.from_numpy(np.asarray(mask, bool))
    net.train()
    for _ in range(int(st["epochs"])):
        order = rng.permutation(len(X))
        for k in range(0, len(order), int(st["batch_size"])):
            i = order[k:k + int(st["batch_size"])]
            logits = net(X[i]).masked_fill(~M[i], -1e9)
            loss = F.cross_entropy(logits, Y[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(st["grad_clip"]))
            opt.step()
    return net.eval()


def imit_choice(net: ImitNet, z: np.ndarray, mask: np.ndarray) -> int:
    """허용 칸 중 점수가 가장 큰 칸(같으면 0초에 가까운 쪽). 칸 번호를 돌려준다."""
    with torch.no_grad():
        score = net(torch.from_numpy(np.asarray(z, np.float32)).view(1, -1))[0].double().numpy()
    if not np.all(np.isfinite(score)):
        raise ValueError("흉내 점수가 유한하지 않습니다.")
    valid = [int(k) for k in np.flatnonzero(mask)]
    return max(valid, key=lambda k: (round(float(score[k]), 9), -abs(c2.SHIFTS[k])))


def load_imit(folder: Path) -> tuple[ImitNet, dict]:
    manifest = w.read(Path(folder) / "manifest.json")
    if manifest.get("kind") != KIND_IM or w.file_hash(Path(folder) / "model.pt") != manifest["model_sha256"]:
        raise ValueError(f"NETM1A 흉내 학생이 아니거나 파일 해시가 다릅니다: {folder}")
    state = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=False)["state"]
    net = ImitNet(int(manifest["input_size"]), state["mean"], state["std"], tuple(manifest["network"]))
    net.load_state_dict(state)
    return net.eval(), manifest



def drop_short_targets(ctl, d) -> int:
    """정정 1(2026-11-14): 받는 녹색의 프로그램 길이가 MIN_ABSORB_S(10초) 미만인 조정을 허용 칸에서 뺀다. 뺀 수를 돌려준다.
    실제 신호 기록에 짧은 녹색 잔조각(예: cluster 0906 10시, 148초 녹색 다음 2초 녹색)이 있어, 그것이 받는 녹색이 되면
    SUMO가 5초 판단 사이에 지나쳐 '받는 녹색을 지나쳤습니다'로 판이 멈췄다(맥 재현). 하루 신호표로 이웃 11곳·15일 고를 수 있는 지점의 0~0.07%."""
    if d is None:
        return 0
    bad = [s for s, k in d.options.items() if k is not None and float(ctl.durations[d.positions[k]]) < c2.MIN_ABSORB_S - c2.EPS]
    for s in bad:
        del d.options[s]
    if bad:
        ctl.log["short_target_dropped"] += len(bad)
    return len(bad)

# ----------------------------------------------------------------------------- 대상 곳들(SUMO에 붙음)
class Places:
    """곳마다 조정기·입력과 고르는 방식. modes[tls] = zero | teacher | student. record면 판단 지점(입력·허용·선생님 선택·비용)을 남긴다."""

    def __init__(self, modes: dict[str, str], date: str, origin_s: float, labels: dict, students: dict[str, ImitNet] | None = None, record: bool = False):
        self.modes, self.students, self.recording = dict(modes), students or {}, record
        self.controls, self.sensors, self.teachers = {}, {}, {}
        self.date, self.origin_s, self.labels = str(date), float(origin_s), labels
        for tls in self.modes:
            ctl = c2.ShiftControl(date, origin_s, labels) if tls == h0.REFERENCE else h0.TlsShift.for_date(tls, date)
            self.controls[tls] = ctl
            self.sensors[tls] = c2.LocalSensor(ctl) if tls == h0.REFERENCE else h0.LocalSensorX(tls, ctl, origin_s)
        self.points: list[dict] = []
        self.log = Counter()
        self.route_file: Path | None = None

    def attach(self, core, route_file: Path | None) -> None:
        self.route_file = route_file
        if h0.REFERENCE in self.controls:
            self.controls[h0.REFERENCE].attach(core)
        for tls, mode in self.modes.items():
            if mode == "teacher":
                self.teachers[tls] = ShiftTeacher(tls, route_file)

    def act(self, conn, now: float, x: np.ndarray) -> bool:
        changed = False
        for tls, mode in self.modes.items():
            teacher = self.teachers.get(tls)
            ctl = self.controls[tls]
            d = ctl.tick(conn, now)
            drop_short_targets(ctl, d)
            if d is None or len(d.options) < 2:
                if teacher is not None:
                    teacher.observe(conn, now)
                continue
            mask = c2.option_mask(d.options)
            z = np.concatenate([x, self.sensors[tls](conn, now, d)]).astype(np.float32)
            costs = None
            if mode == "teacher":
                s, costs = teacher.choose(conn, now, d, ctl.durations, ctl.states)
            elif mode == "student":
                s = int(c2.SHIFTS[imit_choice(self.students[tls], z, mask)])
            else:
                s = 0
            ctl.apply(conn, now, d, s)
            changed |= bool(s != 0 and tls == h0.REFERENCE)
            self.log[f"{SHORT[tls]}_decisions"] += 1
            self.log[f"{SHORT[tls]}_shift_{s:+d}"] += 1
            if self.recording:
                self.points.append({"tls": tls, "t": float(now), "g": int(d.g), "z": z.tolist(), "options": sorted(int(k) for k in d.options), "choice": int(s),
                                    "costs": {str(k): round(float(v), 4) for k, v in (costs or {}).items()}})
        return changed

    def summary(self) -> dict:
        out = {tls: ctl.summary() for tls, ctl in self.controls.items()}
        for tls, t_ in self.teachers.items():
            out[tls]["teacher"] = dict(t_.log)
        return {"per_target": out, "log": dict(self.log)}


class M1Seat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(NR1). 판단마다 ① 204822 시간표 대조 ② TM4 관측 ③ 대상 곳 판단 ④ 석천사거리 선택(204822를 바꿨으면 다시 봄)."""
    places: Places | None = None
    holder: dict | None = None

    @classmethod
    def movements(cls, route_file):
        cls.holder["route_file"] = Path(route_file)
        return n12.ORIGINAL_SEAT.movements(route_file)

    def _setup(self, env) -> None:
        super()._setup(env)
        self.places.attach(self.policy.core, self.holder.get("route_file"))

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        if h0.REFERENCE in self.places.controls:
            self.places.controls[h0.REFERENCE].compare(raw, now, self.record)
        else:
            self.compare_timetable(env)
        policy = self.policy
        core = policy.core
        core.observe(env)
        x = policy.features(env, self.feature.sensed(env), core)
        if self.places.act(raw, now, x):
            x = policy.features(env, self.feature.sensed(env), core)
        allowed = [int(a) for a in allowed]
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            return allowed[0]
        return policy.pick(x, allowed)


def run_one(job: dict, run_dir: Path, places: Places, labels: dict) -> dict:
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record: Counter = Counter()
    policy = c2.driver_policy(job)
    with n12.seated(n12.seat_class(M1Seat, {**job, "name": "N5"}, labels, record, policy=policy, places=places, holder={})), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "places": places.summary()}


# ----------------------------------------------------------------------------- 정책 이름 → 곳별 방식
def modes_of(name: str) -> dict[str, str]:
    if name == "TEACH":
        return {t: "teacher" for t in TARGETS}
    if name == "IM":
        return {t: "student" for t in TARGETS}
    if name.startswith("T_"):
        tls = {v: k for k, v in SHORT.items()}[name[2:]]
        return {t: ("teacher" if t == tls else "zero") for t in TARGETS}
    if name == "ZERO":
        return {t: "zero" for t in TARGETS}
    raise ValueError(f"모르는 정책 이름: {name}")


SCREEN_NAMES = ("T_204822", "T_cluster", "T_201300", "TEACH")
FINAL_NAMES = ("TEACH", "IM")


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def make_config() -> dict:
    rows = x2.data_windows()
    nn12cfg = n12.config()
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 306·307절, results/explore/netm1_20261113/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "targets": list(TARGETS), "nr1": x2.NR1,
           "teacher": {"horizon_s": HORIZON_S, "terminal_s": TERMINAL_S, "startup_s": STARTUP_S, "entry_window_s": ep.ENTRY_WINDOW_S, "zone_m": h0.ZONE_M},
           "data_windows": rows, "screen_windows": r1.screen_windows(), "screen_seed": r1.SCREEN_SEED, "training": TRAINING, "rules": RULES, "check": CHECK,
           "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1, 대상 3곳은 선생님(±10초 예측 제어) 또는 그 흉내 신경망, 나머지 이웃은 실제 신호."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows)}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETM1A 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETM1A 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


# ----------------------------------------------------------------------------- 판(평가·자료)
def job_worker(job: dict) -> dict:
    """한 판: 곳별 방식(job['name'])으로 NR1과 함께 돈다. 자료 판(role=data)은 판단 지점을 points.jsonl.gz에 남긴다."""
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        students = {tls: load_imit(Path(folder))[0] for tls, folder in (job.get("students") or {}).items()}
        places = Places(modes_of(job["name"]), job["date"], float(int(job["hour"]) * 3600 - nr.WARMUP_S), job["labels"], students, record=job.get("role") == "data")
        extra = run_one(job, work, places, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": job["name"] in ("IM", "ZERO"), "stats": extra["stats"]}
        metrics["netm1"] = extra["places"]
        target.mkdir(parents=True, exist_ok=True)
        if job.get("role") == "data":
            metrics["points_sha256"] = pt.write_points(target, places.points)
            metrics["netm1"]["points"] = len(places.points)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def eval_jobs(name: str, models: dict, stacks: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict, students: Path | None = None) -> list[dict]:
    jobs = x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels)
    for job in jobs:
        if name == "IM":
            seed = int(job["model_seed"])
            folders = {tls: str(Path(students) / SHORT[tls] / f"seed_{seed}") for tls in TARGETS}
            job["students"] = folders
            job["model_identity"] = "|".join([job["model_identity"], *(w.read(Path(f) / "manifest.json")["model_sha256"] for f in folders.values())])
    return jobs


def data_jobs(cfg: dict, models: dict, stacks: dict, out: Path, work: Path, code: str, labels: dict, rows: list[dict] | None = None) -> list[dict]:
    jobs = []
    for row in rows if rows is not None else cfg["data_windows"]:
        seed = int(row["driver_seed"])
        jobs.append({"name": "TEACH", "role": "data", "tag": row["sid"], "date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]), "model_seed": seed,
                     "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t)] for d, t in stacks[seed]],
                     "model_identity": x2.data_identity(models, stacks, seed), "labels": labels, "code": code, "work": str(Path(work) / row["sid"]), "target": str(Path(out) / "runs" / row["sid"])})
    return jobs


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
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판(첫 오류: {failed[0].get('error')}). 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=True)
    return True


# ----------------------------------------------------------------------------- 흉내 학생 학습
def load_data(data: Path, cfg: dict, rows: list[dict] | None = None) -> dict:
    code = code_fingerprint()
    acc = {tls: {"x": [], "y": [], "mask": [], "dates": [], "changed": 0} for tls in TARGETS}
    for row in rows if rows is not None else cfg["data_windows"]:
        target = Path(data) / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        if m.get("nn12", {}).get("code") not in (code, *EARLIER):
            raise ValueError(f"자료의 코드가 지금과 다릅니다: {row['sid']}")
        for p in pt.read_points(target):
            a = acc[p["tls"]]
            a["x"].append(p["z"])
            a["y"].append(c2.SHIFTS.index(int(p["choice"])))
            a["mask"].append(c2.option_mask({int(k): None for k in p["options"]}))
            a["dates"].append(row["date"])
            a["changed"] += int(p["choice"] != 0)
    out = {}
    for tls, a in acc.items():
        if not a["x"]:
            out[tls] = None
            continue
        out[tls] = {"x": np.asarray(a["x"], np.float32), "y": np.asarray(a["y"], np.int64), "mask": np.stack(a["mask"]), "dates": np.asarray(a["dates"]), "changed": a["changed"]}
    return out


def _student_task(args: tuple) -> dict:
    tls, seed, d, st, folder, heldout = args
    torch.set_num_threads(1)
    started = time.monotonic()
    x, y, mask, dates = d["x"], d["y"], d["mask"], d["dates"]
    info = {"tls": tls, "seed": int(seed), "points": int(len(x)), "teacher_changed_share": float(np.mean(y != c2.BASE))}
    if heldout and len(set(dates.tolist())) >= 2:
        pred = np.zeros(len(x), np.int64)
        for date in sorted(set(dates.tolist())):
            held = dates == date
            net = fit_imitation(x[~held], y[~held], mask[~held], seed, st)
            pred[held] = [imit_choice(net, z, mk) for z, mk in zip(x[held], mask[held])]
        info.update(heldout_agree=float(np.mean(pred == y)), heldout_agree_changed=float(np.mean(pred[y != c2.BASE] == y[y != c2.BASE])) if (y != c2.BASE).any() else None,
                    heldout_student_changed_share=float(np.mean(pred != c2.BASE)))
    net = fit_imitation(x, y, mask, seed, st)
    meta = {"kind": KIND_IM, "tls": tls, "seed": int(seed), "input_size": int(x.shape[1]), "network": list(st["network"]), "shifts": list(c2.SHIFTS), "training": {**info, "seconds": time.monotonic() - started}}
    sha = nn.save_model(Path(folder), net, meta)
    return {**info, "model_sha256": sha}


def learn(data: Path, out: Path, cfg: dict, workers: int, *, rows: list[dict] | None = None, heldout: bool = True, st: dict | None = None) -> dict:
    sets = load_data(data, cfg, rows)
    st = st or cfg["training"]
    tasks = [(tls, int(seed), d, st, str(Path(out) / SHORT[tls] / f"seed_{seed}"), heldout) for tls, d in sets.items() if d is not None for seed in st["seeds"]]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=multiprocessing.get_context("spawn"), initializer=ref._worker_init) as pool:
        done = list(pool.map(_student_task, tasks))
    summary = {"students": sorted(done, key=lambda r: (r["tls"], r["seed"])), "points": {tls: (0 if d is None else int(len(d["x"]))) for tls, d in sets.items()}}
    s2e._write(Path(out) / "done.json", summary)
    return summary


# ----------------------------------------------------------------------------- 단계 실행
def run_all(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    out, work = Path(out), Path(work)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    code = code_fingerprint()
    screen = (cfg["screen_windows"], [cfg["screen_seed"]])
    jobs = [j for name in SCREEN_NAMES for j in eval_jobs(name, models, stacks, *screen, out / "screen", work / "screen", code, labels)]
    if not run_jobs("teacher_screen", jobs, out, shard, shards, workers):
        return 1
    if not run_jobs("data", data_jobs(cfg, models, stacks, out / "data", work / "data", code, labels), out, shard, shards, workers):
        return 1
    r1.wait_for([r1.stage_status(out, s, k) for s in ("teacher_screen", "data") for k in range(shards)], "선생님 거르기·자료", every_s)
    students = out / "students"
    if shard == 0 and not (students / "done.json").exists():
        got = learn(out / "data", students, cfg, workers)
        ref.stamp(f"흉내 학생 끝: 지점 {got['points']}")
    r1.wait_for([students / "done.json"], "흉내 학생", every_s)
    if not run_jobs("im_screen", eval_jobs("IM", models, stacks, *screen, out / "screen", work / "screen", code, labels, students), out, shard, shards, workers):
        return 1
    ev = cfg["evaluation"]
    jobs = eval_jobs("TEACH", models, stacks, ev["windows"], ev["seeds"], out / "final", work / "final", code, labels) + eval_jobs("IM", models, stacks, ev["windows"], ev["seeds"], out / "final", work / "final", code, labels, students)
    if not run_jobs("final", jobs, out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임 끝. 모든 런타임이 끝나면 판정 칸을 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def _rows(name: str, root: Path, cfg_windows: dict) -> dict:
    return n12.read_many(n12.policy_paths(name, cfg_windows, root))


def place_stats(rows: dict) -> dict:
    tot = Counter()
    for m in rows.values():
        for tls, s in m["netm1"]["per_target"].items():
            for k, v in s.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tot[f"{SHORT[tls]}_{k}"] += v
            for k, v in (s.get("teacher") or {}).items():
                tot[f"{SHORT[tls]}_teacher_{k}"] += v
    n = max(1, len(rows))
    return {k: v / n for k, v in sorted(tot.items())}


def collect_report(root: Path, netr1_root: Path, cfg: dict) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT, "targets": list(TARGETS)}
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    fc = n12.config()
    screen = {name: _rows(name, root / "screen", sc) for name in (*SCREEN_NAMES, "IM")}
    screen["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "screen", x2.config()))
    final = {name: _rows(name, root / "final", fc) for name in FINAL_NAMES}
    final["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config()))
    need = {**{f"screen/{k}": len(cfg["screen_windows"]) - len(v) for k, v in screen.items()}, **{f"final/{k}": len(fc["windows"]) * len(fc["seeds"]) - len(v) for k, v in final.items()}}
    missing = {k: v for k, v in need.items() if v}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    done = w.read(root / "students" / "done.json")
    net_s = {k: n12.per_window(v, n12.network) for k, v in screen.items()}
    net_f = {k: n12.per_window(v, n12.network) for k, v in final.items()}
    seg_f = {k: n12.per_window(v, n12.segment) for k, v in final.items()}
    report["screen"] = {k: {"network_s": statistics.fmean(n12.network(m) for m in v.values()), "vs_nr1": None if k == "NR1" else n12.paired(net_s[k], net_s["NR1"]), "places": None if k == "NR1" else place_stats(v)} for k, v in screen.items()}
    report["final"] = {k: {"network_s": statistics.fmean(n12.network(m) for m in v.values()), "places": None if k == "NR1" else place_stats(v),
                           "collisions": {"204820": sum(m.get("collisions_in_204820", 0) for m in v.values()), "204822": sum(m.get("collisions_204822", 0) for m in v.values()), "total": sum(m.get("collisions_total", 0) for m in v.values())}}
                       for k, v in final.items()}
    pairs = {"TEACH-NR1": (net_f["TEACH"], net_f["NR1"]), "IM-NR1": (net_f["IM"], net_f["NR1"]), "IM-TEACH": (net_f["IM"], net_f["TEACH"])}
    report["pairs"] = {k: {"network": n12.paired(a, b)} for k, (a, b) in pairs.items()}
    report["pairs"]["IM-NR1"]["segment"] = n12.paired(seg_f["IM"], seg_f["NR1"])
    report["bands"] = {label: {k: statistics.fmean(net_f["NR1"][x] - net_f[k][x] for x in net_f["NR1"] if int(x.split("_")[1]) in hours) for k in FINAL_NAMES} for label, hours in n12.BANDS.items()}
    report["students"] = done
    report["reading"] = {"IM": x2.reading_of(report["pairs"]["IM-NR1"]["network"], cfg["rules"])["word"], "TEACH": x2.reading_of(report["pairs"]["TEACH-NR1"]["network"], cfg["rules"])["word"]}
    return {**report, "status": "done", "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETM1A — 아직 끝나지 않았습니다\n\n남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    lines = ["# NETM1A — 방법 1 앞부분(선생님 → 흉내), 대상 " + ", ".join(report["targets"]), "", "거르기(0820·0823 46조각 × seed 42, +면 NR1보다 짧음)", "",
             "| 정책 | 도로망 | − NR1 [t95] | 앞선 조각 |", "|---|---:|---|---:|"]
    for k, v in report["screen"].items():
        p = v["vs_nr1"]
        lines.append(f"| {k} | {v['network_s']:.2f} | " + ("" if p is None else f"{f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}] | {p['positive']}/{p['n']}") + " |")
    lines += ["", "확인(검증 2일 46조각 × seed 5)", "", "| 비교 | 도로망 [t95] | 앞선 조각 |", "|---|---|---:|"]
    for k, v in report["pairs"].items():
        p = v["network"]
        lines.append(f"| {k.replace('-', ' − ')} | {f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}] | {p['positive']}/{p['n']} |")
    lines += ["", "도로망 평균: " + ", ".join(f"{k} {v['network_s']:.2f}" for k, v in report["final"].items()),
              "흉내 일치율(날짜 보류): " + ", ".join(f"{s['tls']}/{s['seed']} {s.get('heldout_agree', float('nan')):.2f}" for s in report["students"]["students"]),
              "", f"**읽기: IM {report['reading']['IM']}, TEACH {report['reading']['TEACH']}.**"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- 실행 전 점검
def check_job(window, seed, jobs: list[dict]) -> dict:
    """정정 2(2026-11-14): 점검 판을 NN12 전체 조각·seed 목록으로 만든 판들에서 고른다. 운전 모델 돌려 쓰기가 목록 순서로 정해져,
    조각 하나만으로 만들면 0928 8시 seed 42가 모델 42를 받지만 저장 NR1 판(확인)은 모델 43이었다(Colab 점검의 '저장 NR1과 다름'). 본 실행 판은 원래 전체 목록으로 만든다."""
    got = [j for j in jobs if j["date"] == window[0] and int(j["hour"]) == int(window[1]) and int(j["eval_seed"]) == int(seed)]
    if len(got) != 1:
        raise ValueError(f"점검 조각을 하나로 고르지 못했습니다: {window} seed {seed} → {len(got)}판")
    return got[0]


def check(n3_root: Path, netr1_root: Path, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """(1) 지문 (2) 세 곳 모두 0초 = NN3MAP 경로 (3) TEACH 한 판: 받기 = 바꿈·204822 시간표 어긋남 0·규칙 변경 0·선생님 판단 시간
    (4) 자료 한 판 → 작은 학생 → IM 한 판. stored(Colab)면 (2)의 NN3MAP 경로 값이 NETR1 저장 NR1과 같은지도 본다."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    report = {}
    full = (n12.config()["windows"], n12.config()["seeds"])
    pick = functools.partial(check_job, c["same_window"], c["seed"])
    base = pick(x2.eval_jobs("NR1", models, stacks, None, *full, work / "same", work / "same_work", "CHECK", labels))
    jobs = {"nm": (nm.run_job, {**base, "target": str(work / "same" / "nm"), "work": str(work / "same_work" / "nm")})}
    for name in ("ZERO", "TEACH"):
        jobs[name] = (job_worker, pick(eval_jobs(name, models, stacks, *full, work / "same", work / "same_work", "CHECK", labels)))
    with n12.pool_of(3) as pool:
        futures = {k: pool.submit(fn, j) for k, (fn, j) in jobs.items()}
        got = {k: f.result() for k, f in futures.items()}
    m = {k: w.read(Path(jobs[k][1]["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    same = "nm" in m and "ZERO" in m and nm.same_values(m["nm"], m["ZERO"]) and m["nm"]["nn12"]["stats"].get("student_changed") == m["ZERO"]["nn12"]["stats"].get("student_changed")
    teach = m.get("TEACH", {})
    places = (teach.get("netm1") or {}).get("per_target", {})
    report["same_path"] = {"ok": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "zero_equals_nm": bool(same),
                           "network": {k: v["network"]["mean_delay_s"] for k, v in m.items()}, "teach_places": places, "teach_timetable": {k: teach.get("nn12", {}).get("stats", {}).get(k) for k in ("timetable_checked", "timetable_mismatch")},
                           "teach_rules_changed": sum(teach.get("guard", {}).get("changed_by_rules", {}).values()) if teach else None, "seconds": {k: v["seconds"] for k, v in got.items()}}
    if stored:
        saved = w.read(x2.baseline_paths(netr1_root, "final", x2.config())[(f"{c['same_window'][0]}_{int(c['same_window'][1]):02d}", int(c["seed"]))])
        report["same_path"]["nm_equals_stored"] = bool("nm" in m and nm.same_values(m["nm"], saved) and m["nm"]["nn12"].get("model_identity") == saved["nn12"].get("model_identity"))
        report["same_path"]["stored"] = {"network": saved["network"]["mean_delay_s"], "model_seed": saved["nn12"].get("model_seed"), "check_model_seed": base["model_seed"]}
    # (4) 자료 한 판 → 작은 학생 → IM 한 판
    row = next(r for r in cfg["data_windows"] if r["sid"] == c["data_window"])
    code = code_fingerprint()
    dj = data_jobs(cfg, models, stacks, work / "data", work / "data_work", code, labels, [row])
    ok_data = run_jobs("check_data", dj, work / "status_only", 0, 1, 1)
    report["data"] = {"ok": ok_data}
    if ok_data:
        dm = w.read(Path(dj[0]["target"]) / "metrics.json")
        points = pt.read_points(Path(dj[0]["target"]))
        report["data"].update(points=len(points), by_tls=Counter(p["tls"] for p in points), changed=Counter(f"{SHORT[p['tls']]}:{p['choice']:+d}" for p in points), places=dm["netm1"]["per_target"],
                              timetable_mismatch=dm["nn12"]["stats"].get("timetable_mismatch"), network=dm["network"]["mean_delay_s"])
        tiny = {**cfg["training"], "epochs": 2, "seeds": [42, 43, 44]}
        done = learn(work / "data", work / "students", cfg, workers, rows=[row], heldout=False, st=tiny)
        report["students"] = done["points"]
        ij = pick(eval_jobs("IM", models, stacks, *full, work / "im", work / "im_work", "CHECK", labels, work / "students"))
        r = job_worker(ij)
        mi = w.read(Path(ij["target"]) / "metrics.json") if r["ok"] else {}
        report["im_run"] = {"ok": r["ok"], "error": r.get("error"), "network": mi.get("network", {}).get("mean_delay_s"), "places": (mi.get("netm1") or {}).get("log"),
                            "timetable_mismatch": mi.get("nn12", {}).get("stats", {}).get("timetable_mismatch"), "seconds": r["seconds"]}
    sp = report["same_path"]
    unabsorbed = {t: p.get("shifted", 0) - p.get("absorbed", 0) for t, p in sp["teach_places"].items()}
    report["teach_unabsorbed"] = unabsorbed
    ok = (sp["zero_equals_nm"] and all(sp["ok"].values()) and (sp["teach_timetable"].get("timetable_mismatch") or 0) == 0 and (sp["teach_rules_changed"] or 0) == 0
          and all(v <= 1 for v in unabsorbed.values()) and sum(p.get("shifted", 0) for p in sp["teach_places"].values()) > 0
          and report["data"]["ok"] and report["data"].get("points", 0) > 0 and (report["data"].get("timetable_mismatch") or 0) == 0
          and report.get("im_run", {}).get("ok") and (report["im_run"].get("timetable_mismatch") or 0) == 0)
    if stored:
        ok = ok and sp.get("nm_equals_stored", False)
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
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("run")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "run":
        return run_all(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr1), cfg)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
