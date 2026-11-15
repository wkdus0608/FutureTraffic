"""[추가 탐색] NETR2 부품 — 12개 지도 204822 라운드(사전 등록 results/explore/netr2_20261111/사전등록.md).

이 파일은 SUMO와 맞닿는 부품만 둔다(실험 순서·판정은 explore_netr2.py).
- 녹색 길이 조정(ShiftControl): 204822는 언제나 그날 실제 신호 프로그램으로 돈다. 녹색마다 한 번(끝나기 10초 초과~15초 이하 남은
  석천사거리 판단 시각), 그 녹색을 −10·−5·0·+5·+10초 바꿀 수 있다. 바꾼 만큼은 한 주기 안 다음 녹색들 가운데 처음으로 받을 수 있는
  녹색이 거꾸로 받아, 그 녹색의 끝(= 그 뒤 모든 신호 시각)은 실제 신호와 같다. 길이는 그날 실제 길이 5~95% 분위 안(원래 길이가
  밖이면 원래 길이까지)이고 황색 4초·녹색 순서는 그대로다. 석천사거리 정책(TM4 시간표 입력)은 바뀐 계획을 본다.
- 수집 자리(ShiftSeat + Collector): NN3MAP·NETR1과 같이 12개 지도 평가의 '단순 제어' 자리에 앉아 NR1(R3W + NETR1 학생)로 운전하고,
  204822 판단 지점마다 상태를 저장해 허용 조정을 모두 300초 굴린다(실제 미래 하나). 본 판의 204822는 언제나 0초(실제 신호)다.
- 굴림(rollout_worker): 저장 상태에서 첫 판단에 후보 조정 → 석천사거리는 NR1, 204822는 받는 녹색까지 맞춘 뒤 실제 신호.
NETR1 부품(explore_netr1_core)을 가져다 쓰고, 잠긴 파일·이전 실험 코드는 고치지 않는다. 실행 때 계획기를 부르면 멈춘다.
"""
from __future__ import annotations

import contextlib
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
import torch.nn.functional as F
from torch import nn as tnn

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_bprime as bp  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_net12 as a12  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_platoon0 as p0  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_rollout as er  # noqa: E402
import explore_weight as w  # noqa: E402
from focused_data import TARGET_TLS  # noqa: E402

NEIGHBOR = ej.NEIGHBOR                   # "204822"
SHIFTS = (-10, -5, 0, 5, 10)             # 녹색 길이 조정(초). 출력 칸 순서이고 0초(실제 신호)가 기준이다
BASE = SHIFTS.index(0)
K = len(SHIFTS)
WINDOW_S = (10.0, 15.0)                  # 그 녹색이 끝나기까지 남은 초가 10 초과·15 이하인 판단에서 한 번(5초 판단이라 녹색마다 한 번)
LOOKAHEAD = 4                            # 바꾼 만큼을 받는 녹색은 다음 녹색 4개(한 주기) 안에서 찾는다
MIN_ABSORB_S = 10.0                      # 받는 녹색은 받은 뒤에도 10초 이상(5초 판단이 그 녹색 안에서 늦지 않게 끝을 맞춘다)
SETTLE_S = 295.0                         # 받는 녹색의 원래 끝이 판단 뒤 295초 안(라벨 300초 안에 바꾼 몫을 다 돌려받는다)
BAND_EXTRA_S = 10.0                      # 녹색 길이 위쪽 한도 = 그날 95% 분위 + 10초(아래쪽은 그날 5% 분위 그대로)
SEGMENT_INDEX_LAG_S = 0                  # 구간 [시작, 끝)은 SUMO 전환 시각이다. SUMO는 t에 전환하는 신호를 (시작, 끝] 초에 보이고 표는 t − 1칸에 두므로 표 칸은 [시작, 끝) 그대로다
EPS = 1e-6
GROUPS = ("net", "via", "thru")          # 모든 차 / 204822를 지나는 차 / 석천사거리를 지나는 차
LOCAL = 8 + 4 + 6 + 8 + 1                # 204822 입력 27칸
INPUT_SIZE = n3.INPUT_SIZE + LOCAL       # 석천사거리 정책 입력 120칸 + 204822 27칸


# ----------------------------------------------------------------------------- 조정 규칙(순수 계산)
def band(b: dict, g: int, original: float) -> tuple[float, float]:
    """녹색 g가 가질 수 있는 길이: 아래는 그날 5% 분위(실제 신호가 쓰는 가장 짧은 길이 수준), 위는 95% 분위 + 10초.
    원래 길이가 그 밖이면 원래 길이까지 넓힌다(더 벗어나지는 않는다). 204822는 시간대 계획(주기 160·180·200초)이라 밤에는 모든 녹색이
    아래 한도, 첨두에는 주 녹색이 95% 분위에 있다. 주기는 받는 녹색이 지켜 다른 녹색은 아래 한도 밑으로 줄지 않는다."""
    return min(float(b["min"][g]), float(original)), max(float(b["max"][g]) + BAND_EXTRA_S, float(original))


def shift_options(b: dict, g: int, length: float, remaining: float, ahead: list[tuple[int, float, float]]) -> dict[int, int | None]:
    """조정(초) → 받는 녹색의 위치(ahead 안 번호). 0초는 언제나 허용(None).
    ahead = 다음 녹색들 [(녹색 번호, 프로그램 길이, 지금부터 그 녹색의 원래 끝까지 초)]. 받는 녹색은 순서대로 처음으로 받을 수 있는 것이다."""
    out: dict[int, int | None] = {0: None}
    lo, hi = band(b, g, length)
    for s in SHIFTS:
        if s == 0 or remaining + s < 1.0 or not lo - EPS <= length + s <= hi + EPS:
            continue
        for k, (gk, lk, end) in enumerate(ahead[:LOOKAHEAD]):
            lo2, hi2 = band(b, gk, lk)
            if lo2 - EPS <= lk - s <= hi2 + EPS and lk - s >= MIN_ABSORB_S - EPS:
                if end <= SETTLE_S + EPS:
                    out[s] = k
                break
    return dict(sorted(out.items()))


def shifted_segments(now: float, end: float, s: float, durations: list[float], states: list[str], idx: int, target: int, target_end: float) -> list[tuple[float, float, str]]:
    """조정 뒤 SUMO 시각별 상태 구간 [(시작, 끝, 상태)]: 지금 녹색은 end + s까지, 그 뒤 프로그램 길이 그대로, 받는 녹색은 원래 끝(target_end)까지."""
    segs = [(float(now), float(end + s), states[idx])]
    t = float(end + s)
    for k in range(idx + 1, target):
        segs.append((t, t + float(durations[k]), states[k]))
        t += float(durations[k])
    segs.append((t, float(target_end), states[target]))
    if any(b_ < a_ - EPS for a_, b_, _ in segs):
        raise ValueError("조정 뒤 구간 길이가 음수입니다.")
    return segs


def write_segments(tt: list, origin_s: float, segs: list[tuple[float, float, str]], labels: dict, lag_s: int) -> dict[int, str]:
    """시간표(TM4가 보는 원본 이름, 하루 86,400칸)에 조정 뒤 상태를 쓴다. 구간 [시작, 끝)의 표 칸은 origin + 초 − lag이다. 바꾼 칸을 돌려준다."""
    changed = {}
    for a_, b_, state in segs:
        name = labels[state]
        for tau in range(int(round(a_)), int(round(b_))):
            i = int(origin_s) + tau - int(lag_s)
            if 0 <= i < len(tt) and tt[i] != name:
                tt[i] = name
                changed[i] = name
    return changed


# ----------------------------------------------------------------------------- 204822 조정기(SUMO에 붙음)
class Decision(SimpleNamespace):
    """판단 지점 하나: 프로그램 위치 idx, 녹색 g, 남은 초 r, 지금 길이, 끝 시각, 다음 녹색들, 허용 조정 → 받는 녹색."""


class ShiftControl:
    """204822를 실제 신호 프로그램으로 두고, 판단 지점에서만 녹색 길이를 조정한다(받는 녹색이 끝을 원래대로 맞춘다)."""

    def __init__(self, date: str, origin_s: float, labels: dict):
        import network_signals as ns
        self.b = a12.bounds(ns.day_programs(str(date))[0][NEIGHBOR])
        self.origin_s, self.labels = float(origin_s), dict(labels)
        self.tt = list(p0.timetable(str(date)))        # TM4가 보는 204822 시간표(바꾸면 석천사거리 정책도 바뀐 계획을 본다)
        self.durations: list[float] | None = None
        self.states: list[str] | None = None
        self.green_of: list[int | None] | None = None
        self.decided: set[int] = set()
        self.pending: dict | None = None               # {"phase": 받는 녹색 위치, "end": 원래 끝 시각, "shift": 초}
        self.tt_changes: dict[int, str] = {}
        self.phase_start: dict[int, float] = {}         # 저장 상태를 읽은 SUMO는 지금 현시가 지난 시간을 0으로 보여 준다(맥 점검). 굴림은 저장한 시작 시각을 쓴다
        self.log = Counter()
        self.applied: list[dict] = []

    # 프로그램
    def setup(self, conn) -> None:
        pid = conn.trafficlight.getProgram(NEIGHBOR)
        logic = next(lg for lg in conn.trafficlight.getAllProgramLogics(NEIGHBOR) if lg.programID == pid)
        self.durations = [float(p.duration) for p in logic.phases]
        self.states = [p.state for p in logic.phases]
        self.green_of = [self.b["greens"].index(s) if s in self.b["greens"] else None for s in self.states]
        # 이름표(NN12 neighbor_labels)에 없는 상태: 20220823 18시에 한 번 나오는 상태 1개(그날만 12개 지도 상태와 시간표가 일대일이 아님).
        # 그 상태가 걸리는 판단 지점은 조정을 내지 않는다(정정 기록 1, 사전 등록 11절). 다른 날짜·시간은 영향이 없다.
        self.unlabeled = sorted({s for s in self.states if s not in self.labels})
        if self.unlabeled:
            self.log["unlabeled_states"] = len(self.unlabeled)

    def attach(self, core) -> None:
        """석천사거리 정책의 TM4 시간표를 이 조정기의 시간표로 바꾼다(값은 처음에 원본과 같다)."""
        if list(core.ctl._tt) != self.tt:
            raise ValueError("TM4 시간표가 204822 원본 시간표와 다릅니다.")
        core.ctl._tt = self.tt

    # 저장·되살리기
    def export_state(self) -> dict:
        return {"decided": sorted(self.decided), "pending": copy.deepcopy(self.pending), "tt_changes": dict(self.tt_changes)}

    def import_state(self, state: dict) -> None:
        self.decided = set(int(i) for i in state["decided"])
        self.pending = copy.deepcopy(state["pending"])
        self.tt_changes = {int(k): v for k, v in state["tt_changes"].items()}
        for i, name in self.tt_changes.items():
            self.tt[i] = name

    # 판단마다
    def compare(self, conn, now: float, record: Counter) -> None:
        """SUMO의 204822 상태와 시간표(바뀐 계획 포함)가 같은 시각표인지(NN12 compare_timetable과 같은 칸)."""
        second = int(self.origin_s + float(now)) - n12.TABLE_READ_LAG_S
        if second >= len(self.tt):
            record["timetable_past_midnight"] += 1
            return
        state = conn.trafficlight.getRedYellowGreenState(NEIGHBOR)
        record["timetable_checked"] += 1
        record["timetable_mismatch"] += int(self.labels.get(state) != self.tt[second])

    def tick(self, conn, now: float) -> Decision | None:
        """받는 녹색에 들어왔으면 끝을 원래대로 맞추고, 판단 지점이면 Decision을 돌려준다(조정은 apply가 한다)."""
        if self.durations is None:
            self.setup(conn)
        idx = int(conn.trafficlight.getPhase(NEIGHBOR))
        if self.pending is not None:
            if idx == self.pending["phase"]:
                rest = float(self.pending["end"]) - float(now)
                if rest < 1.0 - EPS:
                    raise RuntimeError(f"받는 녹색의 끝을 맞출 시간이 없습니다: 남은 {rest}초")
                conn.trafficlight.setPhaseDuration(NEIGHBOR, rest)
                self.log["absorbed"] += 1
                self.pending = None
            elif idx > self.pending["phase"]:
                raise RuntimeError("받는 녹색을 지나쳤습니다.")
            else:
                return None
        g = self.green_of[idx]
        if g is None or idx in self.decided:
            return None
        nxt = float(conn.trafficlight.getNextSwitch(NEIGHBOR))
        r = round(nxt - float(now), 6)
        if not WINDOW_S[0] < r <= WINDOW_S[1] + EPS:
            return None
        self.decided.add(idx)
        spent = float(now) - self.phase_start[idx] if idx in self.phase_start else float(conn.trafficlight.getSpentDuration(NEIGHBOR))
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
        opts = shift_options(self.b, g, length, r, ahead)
        last = positions[-1] if positions else idx
        if any(self.states[k] not in self.labels for k in range(idx, last + 1)):
            opts = {0: None}
            self.log["unlabeled_skipped"] += 1
        self.log["decision_points"] += 1
        self.log["choices"] += int(len(opts) >= 2)
        return Decision(idx=idx, g=g, r=r, length=length, end=float(now) + r, now=float(now), ahead=ahead, positions=positions, options=opts)

    def apply(self, conn, now: float, d: Decision, s: int) -> None:
        if s == 0:
            self.log["kept"] += 1
            return
        if s not in d.options:
            raise ValueError(f"허용되지 않은 조정입니다: {s}")
        target = d.positions[d.options[s]]
        target_end = d.end + sum(self.durations[k] for k in range(d.idx + 1, target + 1))
        conn.trafficlight.setPhaseDuration(NEIGHBOR, d.r + s)
        self.pending = {"phase": int(target), "end": float(target_end), "shift": int(s)}
        segs = shifted_segments(now, d.end, s, self.durations, self.states, d.idx, target, target_end)
        self.tt_changes.update(write_segments(self.tt, self.origin_s, segs, self.labels, SEGMENT_INDEX_LAG_S))
        self.log["shifted"] += 1
        self.log[f"shift_{s:+d}"] += 1
        self.log[f"green{d.g}_shifted"] += 1
        self.applied.append({"t": float(now), "g": int(d.g), "shift": int(s), "length": d.length, "target_green": int(self.green_of[target]), "target_length": self.durations[target] - s})

    def summary(self) -> dict:
        return {**self.log, "pending_at_end": self.pending is not None}


# ----------------------------------------------------------------------------- 204822 입력(SUMO 읽기만)
@functools.lru_cache(maxsize=1)
def _layout() -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    lay = ej.neighbor_layout()
    approaches = tuple(sorted({a for a, _ in lay["zone"].values()}))
    zone = {a: tuple(sorted(e for e, (x, _) in lay["zone"].items() if x == a)) for a in approaches}
    if len(approaches) != 4:
        raise ValueError(f"204822 접근로가 4개가 아닙니다: {approaches}")
    return approaches, zone


class LocalSensor:
    """204822 입력 27칸: 녹색별 들어오는 차로의 멈춘 차·차(÷10) 8, 지금 녹색 4, 시간 6, 접근로별 차·멈춘 차(÷20) 8, 하루 중 시각 1."""

    def __init__(self, control: ShiftControl):
        self.control = control
        self.lanes: list[list[str]] | None = None

    def _setup(self, conn) -> None:
        links = conn.trafficlight.getControlledLinks(NEIGHBOR)
        self.lanes = [sorted({link[0][0] for i, link in enumerate(links) if link and g[i] in "Gg"}) for g in self.control.b["greens"]]

    def __call__(self, conn, now: float, d: Decision) -> np.ndarray:
        if self.lanes is None:
            self._setup(conn)
        b = self.control.b
        halting = [sum(conn.lane.getLastStepHaltingNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        vehicles = [sum(conn.lane.getLastStepVehicleNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        onehot = [1.0 if k == d.g else 0.0 for k in range(a12.GREENS)]
        lo, hi = band(b, d.g, d.length)
        nxt = d.ahead[0][1] if d.ahead else 0.0           # 다음 녹색의 프로그램 길이
        timing = [(d.length - d.r) / 100.0, d.r / 100.0, d.length / 100.0, lo / 100.0, hi / 100.0, nxt / 100.0]
        approaches, zone = _layout()
        per = []
        for a in approaches:
            per += [sum(conn.edge.getLastStepVehicleNumber(e) for e in zone[a]) / 20.0, sum(conn.edge.getLastStepHaltingNumber(e) for e in zone[a]) / 20.0]
        clock = [((self.control.origin_s + float(now)) % 86400.0) / 86400.0]
        x = np.asarray([*halting, *vehicles, *onehot, *timing, *per, *clock], np.float32)
        if x.shape != (LOCAL,):
            raise ValueError("204822 입력 칸 수가 다릅니다.")
        return x


def option_mask(options: dict) -> np.ndarray:
    mask = np.zeros(K, bool)
    for s in options:
        mask[SHIFTS.index(int(s))] = True
    return mask


# ----------------------------------------------------------------------------- 학생(조정 5칸)
class ShiftGainNet(tnn.Module):
    """explore_nn1.GainNet과 같은 꼴(입력 표준화 + 기준 표시 → 64-64 → 기준 대비 이득)이되 출력이 조정 5칸이다. 학습 전에는 바꾸지 않는다."""

    def __init__(self, size: int, mean=None, std=None, hidden=(64, 64)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(size) if std is None else torch.as_tensor(std, dtype=torch.float32))
        self.trunk = tnn.Sequential(tnn.Linear(size + K, hidden[0]), tnn.ReLU(), tnn.Linear(hidden[0], hidden[1]), tnn.ReLU())
        self.advantage = tnn.Linear(hidden[1], K)
        tnn.init.zeros_(self.advantage.weight)
        tnn.init.zeros_(self.advantage.bias)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) / self.std
        adv = self.advantage(self.trunk(torch.cat([z, F.one_hot(base, K).to(z.dtype)], dim=1)))
        return adv - adv.gather(1, base[:, None])


KIND = "netr2-shift-gain-v1"


def fit_shift(x: np.ndarray, base: np.ndarray, gains: np.ndarray, se: np.ndarray, allowed: np.ndarray, seed: int, epochs: int, st: dict) -> ShiftGainNet:
    """explore_nn1.fit_gain과 같은 학습(신뢰 가중 Huber, Adam, 배치·기울기 자르기)을 조정 5칸 신경망으로."""
    torch.manual_seed(int(seed))
    mean, std = nn.scale_of(x)
    net = ShiftGainNet(x.shape[1], mean, std, tuple(st["network"]))
    opt = torch.optim.Adam(net.parameters(), lr=float(st["learning_rate"]), weight_decay=float(st["weight_decay"]))
    rng = np.random.default_rng(int(seed))
    X, B = torch.from_numpy(np.asarray(x, np.float32)), torch.from_numpy(np.asarray(base, np.int64))
    G, S, M = torch.from_numpy(np.asarray(gains, np.float32)), torch.from_numpy(np.asarray(se, np.float32)), torch.from_numpy(np.asarray(allowed, bool))
    net.train()
    for _ in range(int(epochs)):
        order = rng.permutation(len(X))
        for k in range(0, len(order), int(st["batch_size"])):
            i = order[k:k + int(st["batch_size"])]
            loss = nn.gain_loss(net, X[i], B[i], G[i], S[i], M[i], st)
            if not bool(torch.isfinite(loss)):
                raise ValueError("학생 손실이 유한하지 않습니다.")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(st["grad_clip"]))
            opt.step()
    return net.eval()


def load_shift(folder: Path) -> tuple[ShiftGainNet, dict]:
    folder = Path(folder)
    manifest = w.read(folder / "manifest.json")
    if manifest.get("kind") != KIND or w.file_hash(folder / "model.pt") != manifest["model_sha256"]:
        raise ValueError(f"NETR2 학생이 아니거나 파일 해시가 다릅니다: {folder}")
    payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    state = payload["state"]
    net = ShiftGainNet(int(manifest["input_size"]), state["mean"], state["std"], tuple(manifest["network"]))
    net.load_state_dict(state)
    return net.eval(), manifest


def student_shift(net: ShiftGainNet, z: np.ndarray, options: dict, tau: float) -> tuple[int, float]:
    """0초가 아닌 허용 조정 중 예측 이득이 가장 큰 것을, 그 이득이 문턱 이상일 때만 고른다. (조정, 가장 큰 예측 이득)."""
    mask = option_mask(options)
    if not mask[BASE] or mask.sum() < 2:
        raise ValueError("0초가 허용 밖이거나 고를 조정이 없습니다.")
    with torch.no_grad():
        rel = net(torch.from_numpy(np.asarray(z, np.float32)).view(1, -1), torch.tensor([BASE]))[0].numpy().astype(np.float64)
    if not np.all(np.isfinite(rel)):
        raise ValueError("학생 예측이 유한하지 않습니다.")
    rel = np.where(mask, rel, -np.inf)
    rel[BASE] = -np.inf
    k = int(rel.argmax())
    return (SHIFTS[k] if rel[k] >= float(tau) else 0), float(rel[k])


# ----------------------------------------------------------------------------- 자리(본 판·평가)
class ShiftSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(NR1). 판단마다 ① 204822 시간표 대조 ② TM4 관측 ③ 204822 조정(학생 또는 0초) ④ 석천사거리 선택.
    204822를 바꾸지 않으면 판단·입력은 NetSeat(StackPolicy.act)와 같다. collector가 있으면 판단 지점마다 상태를 저장한다."""
    collector = None
    student: ShiftGainNet | None = None
    tau: float | None = None
    chooser = None                                   # 점검용: (z, 판단 지점) → 조정
    control: ShiftControl | None = None
    sensor: LocalSensor | None = None

    def _setup(self, env) -> None:
        super()._setup(env)
        type(self).control = ShiftControl(self.date, self.origin_s, self.labels)
        type(self).sensor = LocalSensor(self.control)
        self.control.attach(self.policy.core)

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        ctl = self.control
        ctl.compare(raw, now, self.record)
        c = self.collector
        if c is not None:
            c.on_decision(env)
        policy = self.policy
        core = policy.core
        core.observe(env)
        d = ctl.tick(raw, now)
        allowed = [int(a) for a in allowed]
        x, z = None, None
        if d is not None and len(d.options) >= 2:
            x = policy.features(env, self.feature.sensed(env), core)
            z = np.concatenate([x, self.sensor(raw, now, d)]).astype(np.float32)
            s = 0
            if self.student is not None:
                s, best = student_shift(self.student, z, d.options, float(self.tau))
                self.record["student_best_sum"] += best
            elif self.chooser is not None:
                s = int(self.chooser(z, d))
            ctl.apply(raw, now, d, s)
            if s != 0:
                x = None                                    # 석천사거리는 바뀐 계획으로 다시 본다
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            action = allowed[0]
        else:
            if x is None:
                x = policy.features(env, self.feature.sensed(env), core)
            action = policy.pick(x, allowed)
        if c is not None and z is not None:
            c.maybe_sample(env, core, ctl, z, d, allowed, action)
        return action


class RandomShift:
    """점검용 무작위 조정: 확률 p로 0초가 아닌 허용 조정 중 하나."""

    def __init__(self, seed: int, p: float):
        import random
        self.rng, self.p = random.Random(int(seed)), float(p)

    def __call__(self, z, d) -> int:
        others = [s for s in d.options if s != 0]
        return self.rng.choice(others) if others and self.rng.random() < self.p else 0


def driver_policy(job: dict) -> n3.StackPolicy:
    net, manifest = nn.load_model(Path(job["model_dir"]))
    if nn.model_identity(Path(job["model_dir"])) != job["n5_identity"] or manifest["world"] != n3.WORLD:
        raise ValueError("석천사거리 모델이 설정에 고정한 것과 다릅니다.")
    return n3.StackPolicy(net, "NR1", [(nn.load_model(Path(d))[0], float(t_)) for d, t_ in job["stack"]])


def execute(job: dict, run_dir: Path, labels: dict) -> dict:
    """평가 한 판: NR1 + (있으면) 204822 학생. nm.execute와 같은 자리·같은 기록에 204822 기록을 더한다."""
    import network_eval as ne
    window = {"date": job["date"], "hour": job["hour"], "policy": "greedy", "eval_seed": job["eval_seed"], "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    n12.ej.install_metrics()
    record: Counter = Counter()
    policy = driver_policy(job)
    more = {"policy": policy}
    if job.get("shift_student"):
        net, manifest = load_shift(Path(job["shift_student"][0]))
        more.update(student=net, tau=float(job["shift_student"][1]))
    elif job.get("shift_random") is not None:
        more.update(chooser=RandomShift(int(job["shift_random"]), float(job.get("shift_random_p", 0.5))))
    cls = n12.seat_class(ShiftSeat, {**job, "name": "N5"}, labels, record, **more)
    with n12.seated(cls), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, "shift": cls.control.summary() if cls.control else None,
            "shift_applied": cls.control.applied if cls.control else []}


def run_job(job: dict) -> dict:
    """nm.run_job과 같은 틀(작업 폴더 → 끝나면 결과만 대상 폴더, metrics.json이 마지막)."""
    import focused_eval
    import shutil
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        extra = execute(job, work, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, **{k: v for k, v in extra.items() if k not in ("shift", "shift_applied")}}
        metrics["netr2"] = {"shift": extra["shift"], "applied": extra["shift_applied"], "student": job.get("shift_student")}
        target.mkdir(parents=True, exist_ok=True)
        if (work / "vehicles.csv.gz").exists():
            shutil.copyfile(work / "vehicles.csv.gz", target / "vehicles.csv.gz")
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


# ----------------------------------------------------------------------------- 도로망 계량 무리
@functools.lru_cache(maxsize=4)
def _via(route_file: str, mtime: float) -> frozenset:
    """차량 파일 → 204822를 지나는 차(ej.network_metrics의 via_204822와 같은 정의: 경로에 204822 연결 도로 쌍이 있음)."""
    pairs = set(map(tuple, ej.neighbor_layout()["edge_pairs"]))
    root = ET.parse(route_file).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route") if r.get("id")}
    out = set()
    for v in root.iter("vehicle"):
        edges = routes[v.get("route")] if v.get("route") in routes else v.find("route").get("edges").split()
        if any((a_, b_) in pairs for a_, b_ in zip(edges, edges[1:])):
            out.add(v.get("id"))
    return frozenset(out)


def groups_of(run_dir: Path, movement_of: dict) -> dict[str, set]:
    path = Path(run_dir) / c1.ROUTE_NAME
    return {"via": set(_via(str(path), path.stat().st_mtime)), "thru": {v for v, m in movement_of.items() if m is not None}}


# ----------------------------------------------------------------------------- 굴림 작업자
def collision_events(path: Path, since: float, limit: int = 5) -> list[dict]:
    """204822 교차로 안 충돌 기록(진단용, 처음 몇 개)."""
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return []
    out = []
    for c in ET.parse(path).getroot().iter("collision"):
        if float(c.get("time", 0)) >= since and c.get("lane", "").startswith(f":{NEIGHBOR}_"):
            out.append({k: c.get(k) for k in ("time", "type", "lane", "collider", "victim", "colliderSpeed", "victimSpeed")})
            if len(out) >= limit:
                break
    return out

def tls_view(conn) -> dict:
    return {"phase": int(conn.trafficlight.getPhase(NEIGHBOR)), "next": round(float(conn.trafficlight.getNextSwitch(NEIGHBOR)), 6), "state": conn.trafficlight.getRedYellowGreenState(NEIGHBOR)}


def rollout_worker(job: dict) -> dict:
    """저장 상태에서 실제 미래로 horizon초: 첫 판단에 후보 조정 → 석천사거리 NR1(바뀐 계획을 봄), 204822는 받는 녹색까지 맞춘 뒤 실제 신호."""
    import network_eval as ne
    started = time.monotonic()
    env = None
    fd, trip_name = tempfile.mkstemp(prefix="nr2_trip_", suffix=".xml")
    os.close(fd)
    fd, coll_name = tempfile.mkstemp(prefix="nr2_coll_", suffix=".xml")
    os.close(fd)
    trip, coll = Path(trip_name), Path(coll_name)
    try:
        w.configure()
        torch.set_num_threads(1)
        horizon = int(job["horizon_s"])
        net, stack = n3._cached_policy(job["policy_spec"])
        with nn.planner_free(None):
            env, cons, ts, raw, snap = c1.restore(job, horizon, trip, coll)
            t0 = float(snap["t0"])
            if tls_view(raw) != snap["tls_204822"]:
                raise ValueError(f"복원 뒤 204822 신호 {tls_view(raw)}가 저장 순간 {snap['tls_204822']}과 다릅니다.")
            desired, movement_of = c1.plan_of(Path(job["run_dir"]))
            greens = [p.state for p in ts.green_phases]
            feature = nn.FeaturePlanner(SimpleNamespace(env=env, movement_of=movement_of, ts=ts), float("inf"))
            core = pt.TM4Core().build(movement_of, greens, job["date"], float(job["origin_s"]), env, movements=feature.p0.movements)
            core.import_state(snap["tm4_state"])
            ctl = ShiftControl(job["date"], float(job["origin_s"]), job["labels"])
            ctl.attach(core)
            ctl.import_state(snap["shift_state"])
            ctl.setup(raw)
            sensor = LocalSensor(ctl)
            idx = int(snap["decision"]["idx"])
            ctl.decided.discard(idx)                       # 저장 순간의 판단 지점을 다시 만든다
            ctl.phase_start[idx] = t0 - (float(snap["decision"]["length"]) - float(snap["decision"]["r"]))
            d = ctl.tick(raw, t0)
            if d is None or d.idx != idx or {str(k): v for k, v in d.options.items()} != snap["decision"]["options"]:
                mine = None if d is None else {"idx": d.idx, "r": d.r, "length": d.length, "options": {str(k): v for k, v in d.options.items()}}
                raise ValueError(f"복원 뒤 204822 판단 지점·허용 조정이 저장 순간과 다릅니다: 복원 {mine}, 저장 {snap['decision']}, 남은 {raw.trafficlight.getSpentDuration(NEIGHBOR)}초 지남")
            allowed = [int(a) for a in cons.allowed(env)]
            if allowed != [int(a) for a in job["allowed"]]:
                raise ValueError(f"복원 뒤 허용 녹색 {allowed}이 저장 순간 {job['allowed']}과 다릅니다.")
            z0 = np.concatenate([np.asarray([*feature.sensed(env), *nn.east_cells(core, env)], np.float32), sensor(raw, t0, d)])
            gap = float(np.max(np.abs(z0 - np.asarray(job["z"], np.float32))))
            if gap > 1e-5:
                raise ValueError(f"복원 뒤 입력 {INPUT_SIZE}칸이 저장 순간과 다릅니다(최대 차이 {gap:.3g}).")
            s = int(job["candidate"])
            ctl.apply(raw, t0, d, s)
            if len(allowed) == 1:
                first = allowed[0]
            else:
                x = np.asarray([*feature.sensed(env), *nn.east_cells(core, env)], np.float32)
                first = n3.choose(net, stack, x, allowed)[0]
            if s == 0 and first != int(job["executed"]):
                raise ValueError(f"0초 굴림의 석천사거리 첫 녹색 {first}이 본 판 {job['executed']}과 다릅니다.")
            meter = c1.NetMeter(raw, t0, desired, groups_of(Path(job["run_dir"]), movement_of), job["marks"])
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
                ctl.compare(raw, now, record)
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
                "collisions_204822": ej.junction_collisions(coll, ej.neighbor_layout()["nodes"], t0) if coll.exists() else 0, "absorbed": bool(absorbed),
                "collision_events_204822": collision_events(coll, t0),
                "timetable": {"checked": record["timetable_checked"], "mismatch": record["timetable_mismatch"]}, "z_gap": gap, "seconds": time.monotonic() - started,
                "marks": {str(h): meter.at[int(h)] for h in job["marks"]}, "traces": traces}
    except BaseException as error:
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        trip.unlink(missing_ok=True)
        coll.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- 수집
class Collector(c1.Collector):
    """NETR1 Collector와 같은 복원 확인·본 판 비용 셈. 표본은 204822 판단 지점(허용 조정 2개 이상), 굴림은 허용 조정 모두."""

    def maybe_sample(self, env, core, ctl: ShiftControl, z: np.ndarray, d: Decision, allowed: list[int], action: int) -> None:
        r = self.cfg["rollout"]
        self.counts["choices"] += 1
        elapsed = float(env.sim_step) - float(self.handover)
        if not c1.sampled(r["salt"], self.sid, elapsed, r["fraction"]):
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
        raw = c1.raw_of(env)
        decided = ctl.export_state()
        decided["decided"] = [i for i in decided["decided"] if i != d.idx]
        options = {str(s): v for s, v in d.options.items()}
        snap = c1.snapshot(env, stem, core, {"date": self.window["date"], "hour": int(self.window["hour"]), "sid": self.sid, "tls_204822": tls_view(raw),
                                             "shift_state": decided, "decision": {"idx": int(d.idx), "options": options, "r": d.r, "length": d.length}})
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        er.types_only_file(Path(self.window["run_dir"]) / c1.ROUTE_NAME)
        horizon = int(r["horizon_s"])
        base = {"stem": str(stem), "run_dir": str(self.window["run_dir"]), "eval_seed": int(self.window["eval_seed"]), "allowed": [int(a) for a in allowed], "horizon_s": horizon,
                "marks": [int(m) for m in r["marks"]], "z": z.tolist(), "date": str(self.window["date"]), "origin_s": float(self.window["origin_s"]), "policy_spec": self.spec,
                "labels": dict(ctl.labels), "executed": int(action)}
        self.points.append({"state": state_id, "t0": float(snap["t0"]), "elapsed_s": elapsed, "g": int(d.g), "r": d.r, "length": d.length, "options": options, "executed": 0, "green_executed": int(action), "z": z.tolist()})
        if 0 in self.trace_main:
            self.main_traces[(k, 0)] = bp.trace_table(raw)
        self.main_meter[k] = {"t0": float(snap["t0"]), "tl0": {v: float(raw.vehicle.getTimeLoss(v)) for v in raw.vehicle.getIDList()}, "at": None}
        for s in d.options:
            trace_at = list(self.trace_main) if int(s) == 0 else []
            self.jobs.append((k, int(s), self.pool.submit(rollout_worker, {**base, "candidate": int(s), "trace_at": trace_at})))

    def finish(self) -> dict:
        """굴림 결과를 지점에 붙이고 복원 확인(0초 굴림의 표 = 본 판 표). NETR1 Collector.finish와 같되 녹색 대신 조정이다."""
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
                failures.append(f"{point['state']} 조정 {s}: {got['error']}")
                continue
            if got["changed_by_rules"]:
                errors.append(f"{point['state']} 조정 {s}: 굴림 중 운영 규칙이 선택을 바꿈")
                continue
            if got["timetable"]["mismatch"]:
                errors.append(f"{point['state']} 조정 {s}: 204822 시간표 어긋남 {got['timetable']['mismatch']}")
                continue
            point["rollouts"][str(s)] = {key: got[key] for key in ("collisions_total", "collisions_in_204820", "collisions_204822", "collision_events_204822", "seconds", "marks", "z_gap", "absorbed", "first_green")}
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
                "rollouts": len(self.jobs), "counts": dict(self.counts), "state_bytes_max": self.state_bytes_max}

    def main_cost(self, k: int) -> dict | None:
        mm = self.main_meter.get(k)
        if mm is None or mm["at"] is None or self.arrivals is None:
            return None
        t0, M = mm["t0"], mm["t0"] + self.gap_mark
        desired, movement_of = c1.plan_of(Path(self.window["run_dir"]))
        arrived = {v: (a[1], a[2]) for v, a in self.arrivals.items() if t0 < a[1] <= M}
        departed = {v: d for v, d in mm["at"]["dep"].items() if d > t0}
        departed.update({v: a[0] for v, a in self.arrivals.items() if t0 < a[1] <= M and a[0] > t0 and v not in mm["tl0"]})
        return c1.mark_costs(t0, M, mm["tl0"], mm["at"]["tl"], mm["at"]["halting"], mm["at"]["pending"], departed, arrived, desired, groups_of(Path(self.window["run_dir"]), movement_of))


def collect_window(job: dict, collector: Collector, labels: dict, run_dir: Path) -> dict:
    """수집 본 판 하나(12개 지도 평가의 run_window 그대로 + 상태 저장 옵션). 204822는 언제나 0초다."""
    import network_eval as ne
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record = Counter()
    policy = driver_policy(job)
    cls = n12.seat_class(ShiftSeat, {**job, "name": "N5"}, labels, record, policy=policy, collector=collector)
    with n12.seated(cls), nn.planner_free(None), c1.state_options(), c1.capture_arrivals(collector):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "shift": cls.control.summary()}
