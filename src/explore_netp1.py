"""[추가 탐색] NETP1 — 방법 2: 고른 3곳을 교차로별 보상 PPO로 함께 학습(사전 등록 results/explore/netp1_20261112/사전등록.md).

석천사거리는 NR1(학습 없음). 대상 3곳(NETH0이 고름)의 녹색 길이를 NETR2와 같은 규칙(−10~+10초, 다음 녹색이 돌려받아 주기 유지)으로
한 신경망(빈 신경망, 곳 구분 칸)이 고르고, 곳마다 자기 보상 −(내 접근로 멈춘 차 + β × 내가 내보내는 도로 멈춘 차)를 받는다.
학습기는 TUNE PPO(explore_tune.PPOLearner·train)를 출력 5칸으로 쓰고, 곳마다 SMDP 줄을 나눠 넣는다(NET12A SharedPPO와 같음).
평가는 NETR2와 같은 거르기(표시 판 3개) → 확인(검증 2일 46조각 × seed 5) → NR1 저장 판과 짝 비교. 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netp1.py make-config --neth0 <Drive>/explore_neth0                 (NETH0 판정 뒤: 3곳·입력 눈금 고정)
  python src/explore_netp1.py smoke --n3 <…> --netr1 <…> --targets A,B,C --work <dir>     (맥: 작은 학습 2판, 판당 시간·보상 크기)
  python src/explore_netp1.py train --seed 42 --n3 <…> --netr1 <…> --out <Drive>/explore_netp1 --work /content/np1
  python src/explore_netp1.py evaluate --stage screen|final --n3 <…> --netr1 <…> --out <…> --work /content/np1e --shard 0 --shards 1 --workers 8
  python src/explore_netp1.py judge --root <…> --netr1 <…> --out <…/judge>
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np
import torch
from torch import nn as tnn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_ppo as pp  # noqa: E402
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
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETP1_V1"
CONFIG = ROOT / "config/explore_netp1_v1.json"
PREREG = ROOT / "results/explore/netp1_20261112/사전등록.md"
SOURCES = ("src/explore_netp1.py", "config/explore_netp1_v1.json", "results/explore/netp1_20261112/사전등록.md", "src/explore_neth0_core.py", "src/explore_tune.py", "src/arena3_ppo.py", *x2.SOURCES)
NAME = "NETP1"
K = c2.K
LOCAL = c2.LOCAL
BASE_SIZE = c2.INPUT_SIZE                     # NR1 120 + 그 곳 27
OUT_M = 300.0
BETA = 1.0
REWARD_SCALE = 1000.0
TRAINING = {"seeds": [42, 43, 44], "episodes": 1500, "parallel_episodes": 8, "marks": [500, 1000, 1500], "max_discarded": 30, "episode_max_seconds": 3 * 3600.0}
SCREEN_CLIP_S = r1.SCREEN_CLIP_S
RULES = {"adopt_gain_s": 0.2}


# ----------------------------------------------------------------------------- 내보내는 도로(지도 읽기만)
def _no_uturn(conns) -> bool:
    return any(c.getDirection() != "t" for c in conns)


@functools.lru_cache(maxsize=16)
def in_zone(tls: str) -> tuple[str, ...]:
    """보상용 '내 앞' 도로: X 접근로 4곳에서 거슬러 300 m, 다른 신호 교차로에서 멈춘다. 입력 감지 구간(tls_layout)과 같되 유턴 연결은 따라가지 않는다
    (따라가면 X의 나가는 도로가 '내 앞'에 들어가 내보내는 도로와 겹친다, 맥 시험)."""
    net = h0._net()
    zone: dict[str, float] = {}
    for a in h0.tls_layout(tls)["approaches"]:
        frontier = [(a, 0.0)]
        while frontier:
            eid, off = frontier.pop()
            if eid in zone and zone[eid] <= off:
                continue
            zone[eid] = off
            e = net.getEdge(eid)
            if e.getFromNode().getType() == "traffic_light" or off + e.getLength() >= h0.ZONE_M:
                continue
            frontier += [(p.getID(), off + e.getLength()) for p, conns in e.getIncoming().items() if p.getFunction() != "internal" and _no_uturn(conns)]
    return tuple(sorted(zone))


@functools.lru_cache(maxsize=16)
def out_zone(tls: str) -> tuple[str, ...]:
    """보상용 '내가 보내는 쪽' 도로: X의 나가는 도로에서 앞으로 300 m, 다음 신호 교차로로 들어가는 도로에서 멈춘다(그 도로는 넣는다).
    유턴 연결은 따라가지 않고, X의 '내 앞' 도로나 X로 다시 들어가는 도로는 넣지 않는다(같은 대기를 두 번 세지 않게)."""
    net = h0._net()
    lay = h0.tls_layout(tls)
    own = set(in_zone(tls))
    node = set(lay["nodes"])
    seen: dict[str, float] = {}
    frontier = [(to, 0.0) for to in sorted({to for _, _, to in lay["links"].values()})]
    while frontier:
        eid, off = frontier.pop()
        e = net.getEdge(eid)
        if eid in own or e.getToNode().getID() in node or (eid in seen and seen[eid] <= off):
            continue
        seen[eid] = off
        if e.getToNode().getType() == "traffic_light" or off + e.getLength() >= OUT_M:
            continue
        frontier += [(n.getID(), off + e.getLength()) for n, conns in e.getOutgoing().items() if n.getFunction() != "internal" and _no_uturn(conns)]
    return tuple(sorted(seen))


# ----------------------------------------------------------------------------- 신경망(출력 5칸)
class ShiftNet(t.TuneNet):
    """TuneNet과 같되 출력이 조정 5칸이다."""

    def __init__(self, hidden, mean, std, size: int):
        super().__init__(hidden, mean, std, size=size)
        last = self.net[-1].in_features
        self.net[-1] = tnn.Linear(last, K)


def shift_net_from_bytes(raw: bytes, hidden, scale: dict) -> ShiftNet:
    import io
    net = ShiftNet(hidden, scale["mean"], scale["std"], size=len(scale["mean"]))
    net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    net.eval()
    return net


def load_shift_net(folder: Path) -> ShiftNet:
    t.net_identity(folder)
    payload = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=False)
    state = payload["state"]
    net = ShiftNet(payload["network"], state["mean"], state["std"], size=len(state["mean"]))
    net.load_state_dict(state)
    return net.eval()


def pick_shift(net: ShiftNet, z: np.ndarray, mask: np.ndarray, sample: bool, rng: random.Random) -> dict:
    """허용 조정 안에서: 학습 때는 확률로, 평가 때는 가장 큰 칸. 칸 번호(SHIFTS 위치)를 돌려준다."""
    with torch.no_grad():
        scores = net(torch.from_numpy(np.asarray(z, np.float32)).view(1, -1))[0].double()
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("조정 점수가 유한하지 않습니다.")
    logp = t.masked_log_probs(scores, torch.from_numpy(np.asarray(mask, bool))).numpy()
    valid = [int(k) for k in np.flatnonzero(mask)]
    if sample:
        k = rng.choices(valid, weights=[math.exp(logp[a]) for a in valid])[0]
    else:
        k = max(valid, key=lambda a: (logp[a], -abs(c2.SHIFTS[a])))
    return {"action": int(k), "log_prob": float(logp[k])}


class ShiftPPO(t.PPOLearner):
    """TUNE PPOLearner를 출력 5칸 행위자로. 곳마다 SMDP 줄(agents)을 나눠 넣는다."""
    algo = "PPO_SHIFT"

    def __init__(self, seed: int, hidden, scale: dict, settings: dict):
        super().__init__(seed, hidden, scale, settings)
        torch.manual_seed(int(seed))
        self.actor = ShiftNet(hidden, scale["mean"], scale["std"], size=len(scale["mean"])).small_head()
        self.critic = t.TuneCritic(hidden, scale["mean"], scale["std"], size=len(scale["mean"]))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(settings["learning_rate"]), eps=float(settings["adam_eps"]))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(settings["learning_rate"]), eps=float(settings["adam_eps"]))

    def absorb(self, results: list[dict]) -> dict:
        return super().absorb([a for r in results for a in r["agents"]])


t.LEARNERS["PPO_SHIFT"] = ShiftPPO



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


# 정정 1 전 코드로 고정된 학습 폴더 기록(train/experiment.json)의 지문. Drive에 있는 그 파일을 읽어 셈(2026-11-14).
EARLIER_RECORDS = ("c42e7cf18351aef0e9118e0bc2bd62c4f8529fe6a86375aea77c41e58db7abdb",)
CORRECTION_FILE = "experiment_정정1.json"


def freeze_record(path: Path, record: dict, earlier=()) -> dict:
    """s2e._freeze와 같되, 정정 1 전 코드로 고정된 폴더(지문이 earlier 중 하나)는 그대로 이어 간다.
    experiment.json은 다시 쓰지 않는다(Drive에서 여러 런타임이 동시에 만들어 같은 이름 파일이 둘 있을 수 있어서, 하나만 바꾸면 다음에 옛것을 읽을 수 있다).
    바뀐 사실은 옆 파일(experiment_정정1.json)에 한 번 고정해 남긴다. 그 밖의 다른 기록이면 예전처럼 멈춘다."""
    path = Path(path)
    if not path.exists():
        return s2e._freeze(path, record)
    previous = w.read(path)
    if previous == record:
        return previous
    if w.digest(previous) not in tuple(earlier):
        raise ValueError(f"고정한 모델/배치와 새 요청이 다릅니다: {path}")
    s2e._freeze(path.with_name(CORRECTION_FILE), {"correction": 1, "earlier_fingerprint": w.digest(previous), "now": record})
    return previous

# ----------------------------------------------------------------------------- 대상 3곳(SUMO에 붙음)
class Agents:
    """대상 곳마다 조정기·입력·보상 줄. mode = sample(학습) | greedy(평가) | zero(0초만, 점검)."""

    def __init__(self, targets: list[str], date: str, origin_s: float, labels: dict, net: ShiftNet | None, mode: str, rng_seed: int):
        self.targets, self.mode, self.net = list(targets), mode, net
        self.rng = random.Random(int(rng_seed))
        self.controls, self.sensors = {}, {}
        for i, tls in enumerate(self.targets):
            ctl = c2.ShiftControl(date, origin_s, labels) if tls == h0.REFERENCE else h0.TlsShift.for_date(tls, date)
            self.controls[tls] = ctl
            self.sensors[tls] = c2.LocalSensor(ctl) if tls == h0.REFERENCE else h0.LocalSensorX(tls, ctl, origin_s)
        self.zones = {tls: (in_zone(tls), out_zone(tls)) for tls in self.targets}
        self.costs = {tls: [] for tls in self.targets}
        self.choices = {tls: [] for tls in self.targets}
        self.step = 0
        self.log = Counter()

    def attach(self, core) -> None:
        if h0.REFERENCE in self.controls:
            self.controls[h0.REFERENCE].attach(core)

    def cost(self, conn, tls: str) -> tuple[float, float]:
        zin, zout = self.zones[tls]
        return float(sum(conn.edge.getLastStepHaltingNumber(e) for e in zin)), float(sum(conn.edge.getLastStepHaltingNumber(e) for e in zout))

    def act(self, conn, now: float, x: np.ndarray) -> bool:
        """석천사거리 판단마다 한 번: 비용 기록 → 곳마다 판단 지점이면 고르고 조정. 204822 시간표를 바꿨으면 True."""
        changed_timetable = False
        for i, tls in enumerate(self.targets):
            q_in, q_out = self.cost(conn, tls)
            self.costs[tls].append(q_in + BETA * q_out)
            self.log[f"{tls}_q_in"] += q_in
            self.log[f"{tls}_q_out"] += q_out
            ctl = self.controls[tls]
            d = ctl.tick(conn, now)
            drop_short_targets(ctl, d)
            if d is None or len(d.options) < 2:
                continue
            mask = c2.option_mask(d.options)
            ident = [1.0 if k == i else 0.0 for k in range(len(self.targets))]
            z = np.concatenate([x, self.sensors[tls](conn, now, d), np.asarray(ident, np.float32)]).astype(np.float32)
            if self.mode == "zero":
                k, rec = c2.BASE, {}
            else:
                got = pick_shift(self.net, z, mask, self.mode == "sample", self.rng)
                k, rec = got["action"], {"log_prob": got["log_prob"]}
            s = int(c2.SHIFTS[k])
            ctl.apply(conn, now, d, s)
            changed_timetable |= bool(s != 0 and tls == h0.REFERENCE)
            self.log[f"{tls}_decisions"] += 1
            self.log[f"{tls}_shift_{s:+d}"] += 1
            self.choices[tls].append({"step": self.step, "observation": z, "mode": int(k), "mask": mask, **rec})
        self.step += 1
        return changed_timetable

    def rewards(self, tls: str) -> list[float]:
        """단계 k의 보상 = −(k+1번째 판단 때 본 비용) × 5초 ÷ REWARD_SCALE(NET12A와 같은 밀림). 마지막 단계는 마지막 값."""
        c = self.costs[tls]
        if not c:
            return []
        nxt = [*c[1:], c[-1]]
        return [-x * 5.0 / REWARD_SCALE for x in nxt]

    def summary(self) -> dict:
        out = {tls: {**ctl.summary(), "reward_sum": float(sum(self.rewards(tls))), "decisions": len(self.choices[tls])} for tls, ctl in self.controls.items()}
        return {"per_target": out, "steps": self.step, "log": dict(self.log)}


class PPOSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(NR1). 판단마다 ① 204822 시간표 대조 ② TM4 관측 ③ 대상 곳 판단 ④ 석천사거리 선택(204822를 바꿨으면 다시 봄)."""
    agents: Agents | None = None

    def _setup(self, env) -> None:
        super()._setup(env)
        self.agents.attach(self.policy.core)

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        self.compare_timetable(env) if h0.REFERENCE not in self.agents.controls else self.agents.controls[h0.REFERENCE].compare(raw, now, self.record)
        policy = self.policy
        core = policy.core
        core.observe(env)
        x = policy.features(env, self.feature.sensed(env), core)
        if self.agents.act(raw, now, x):
            x = policy.features(env, self.feature.sensed(env), core)
        allowed = [int(a) for a in allowed]
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            return allowed[0]
        return policy.pick(x, allowed)


def run_one(job: dict, run_dir: Path, agents: Agents, labels: dict) -> dict:
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record: Counter = Counter()
    policy = c2.driver_policy(job)
    with n12.seated(n12.seat_class(PPOSeat, {**job, "name": "N5"}, labels, record, policy=policy, agents=agents)), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "agents": agents.summary()}


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETP1 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETP1 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def input_scale(targets: list[str], neth0_root: Path | None, netr2_root: Path | None = None) -> dict:
    """입력 눈금: NETH0 자료에서 대상 곳 지점의 z(147칸) 평균·표준편차 + 곳 구분 칸(0, 1). neth0_root가 없으면(맥 점검) 0·1."""
    size = BASE_SIZE + len(targets)
    if neth0_root is None:
        return {"mean": [0.0] * size, "std": [1.0] * size, "source": "점검용 0·1"}
    import explore_neth0 as m0
    sets, _ = m0.load_points(Path(neth0_root) / "data", m0.config())
    rows = [sets[tls]["x"] for tls in targets if tls != h0.REFERENCE and sets.get(tls) is not None]
    if h0.REFERENCE in targets:
        ref25, _, _ = m0.load_reference(Path(netr2_root or Path(neth0_root).parent / "explore_netr2") / "data", m0.config())
        rows.append(ref25["x"])
    x = np.concatenate(rows).astype(np.float64)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    return {"mean": [*x.mean(axis=0).tolist(), *[0.0] * len(targets)], "std": [*std.tolist(), *[1.0] * len(targets)], "source": f"NETH0 자료 대상 지점 {len(x)}개"}


def make_config(targets: list[str], neth0_root: Path | None, netr2_root: Path | None = None) -> dict:
    if len(targets) != 3 or len(set(targets)) != 3:
        raise ValueError(f"대상은 서로 다른 3곳이어야 합니다: {targets}")
    rows = x2.data_windows()
    dates = sorted({r["date"] for r in rows})
    known = h0.neighbor_ids(dates[0])
    if any(tls not in known for tls in targets):
        raise ValueError(f"12개 지도 이웃이 아닌 곳이 있습니다: {targets}")
    nn12cfg = n12.config()
    scale = input_scale(targets, neth0_root, netr2_root)
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 303절, results/explore/netp1_20261112/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "targets": list(targets), "nr1": x2.NR1,
           "dates": {"train": dates, "screen": list(x2.SCREEN_DATES), "validation": list(n12.DATES)}, "train_windows": [[r["date"], int(r["hour"])] for r in rows],
           "cells": {NAME: {"algo": "PPO_SHIFT", "network": [64, 64], "settings": dict(t.PPO)}}, "training": TRAINING, "input": scale, "input_size": BASE_SIZE + len(targets),
           "reward": {"beta": BETA, "scale": REWARD_SCALE, "step_s": 5, "in_m": h0.ZONE_M, "out_m": OUT_M}, "screen_windows": r1.screen_windows(), "screen_seed": r1.SCREEN_SEED, "screen_clip_s": SCREEN_CLIP_S,
           "rules": RULES, "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1(학습 없음), 대상 3곳은 빈 신경망 PPO(교차로별 보상), 나머지 이웃은 실제 신호."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "targets": targets, "input_source": scale["source"]}


# ----------------------------------------------------------------------------- 학습
def scenario_maker(cfg: dict, models: dict, stacks: dict):
    windows = [tuple(x) for x in cfg["train_windows"]]

    def scenario_for(seed: int, episode: int) -> dict:
        rng = random.Random(ac.seed32("NETP1_SCENARIO", seed, episode))
        date, hour = windows[rng.randrange(len(windows))]
        return {"date": date, "period": f"{hour:02d}00", "hour": hour, "tag": f"NP{seed}e{episode}", "eval_seed": ac.seed32("NETP1_SUMO", seed, episode) % 100000 + 1000,
                "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t_)] for d, t_ in stacks[seed]]}
    return scenario_for


def episode_worker(job: dict) -> dict:
    """학습 한 판(explore_tune.train이 부른다). 곳마다 선택·보상 줄을 'agents'로, 합친 선택을 'choices'로 돌려준다."""
    started = time.monotonic()
    work = Path(job["work"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        s = job["situation"]
        net = shift_net_from_bytes(job["net"], job["network"], job["scale"])
        agents = Agents(job["targets"], s["date"], float(int(s["hour"]) * 3600 - nr.WARMUP_S), job["labels"], net, "sample", job["rng_seed"])
        extra = run_one(s, work, agents, job["labels"])
        m = w.read(work / "metrics.json")
        lines = [{"choices": agents.choices[tls], "rewards": agents.rewards(tls)} for tls in agents.targets if agents.choices[tls]]
        per = extra["agents"]["per_target"]
        metrics = {"mean_delay_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "vehicles": m["network"]["vehicles"], "collisions_total": m.get("collisions_total", 0),
                   "decisions": sum(len(a["choices"]) for a in lines), "shifted": {tls: per[tls].get("shifted", 0) for tls in per}, "reward_sum": {tls: per[tls]["reward_sum"] for tls in per}, "seconds": m.get("seconds")}
        return {"ok": True, "status": "ok", "errors": [], "metrics": metrics, "choices": [c for a in lines for c in a["choices"]], "agents": lines, "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "status": "error", "errors": [f"{type(error).__name__}: {error}"], "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


class TargetWorker:
    """프로세스 풀로 보낼 수 있게 함수 대신 객체로 감싼다(대상·이름표를 더함)."""

    def __init__(self, targets: list[str], labels: dict, worker=None):
        self.targets, self.labels, self.worker = list(targets), labels, worker or episode_worker

    def __call__(self, job: dict) -> dict:
        return self.worker({**job, "targets": self.targets, "labels": self.labels})


def train(seed: int, n3_root: Path, netr1_root: Path, out: Path, work: Path, cfg: dict, *, executor=None, worker=None, training: dict | None = None, overrides: dict | None = None) -> dict:
    models, stacks = x2.drivers(n3_root, netr1_root)
    run_cfg = {**cfg, "dates": {"train": cfg["dates"]["train"]}}
    return t.train(NAME, seed, Path(out) / "train", Path(work), run_cfg, executor=executor, worker=TargetWorker(cfg["targets"], n12.config()["neighbor_labels"], worker), training=training, overrides=overrides,
                   situation_of=scenario_maker(cfg, models, stacks))


# ----------------------------------------------------------------------------- 평가
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def mark_dirs(root: Path, mark: str, seeds) -> dict[int, Path]:
    """표시 판 이름(e500·e1000·final) → 난수별 모델 폴더. 마지막 표시 판은 final과 같은 판 수다."""
    out = {}
    for seed in seeds:
        base = Path(root) / "train" / f"seed_{seed}"
        out[int(seed)] = base / "final" if mark == "final" else base / "marks" / mark
    return out


def candidates(cfg: dict) -> list[str]:
    marks = [int(m) for m in cfg["training"]["marks"]]
    return [f"e{m}" for m in marks[:-1]] + ["final"]


def eval_jobs(name: str, models: dict, stacks: dict, ppo_dirs: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    jobs = x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels)
    for job in jobs:
        folder = ppo_dirs[int(job["model_seed"])]
        job.update(ppo_dir=str(folder), model_identity=f"{job['model_identity']}|{t.net_identity(folder)}")
    return jobs


def eval_job_worker(job: dict) -> dict:
    """평가 한 판: 대상 3곳 PPO(탐욕) + NR1. NN12 run_job과 같은 저장."""
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        net = load_shift_net(Path(job["ppo_dir"]))
        agents = Agents(job["targets"], job["date"], float(int(job["hour"]) * 3600 - nr.WARMUP_S), job["labels"], net, job.get("mode", "greedy"), ac.seed32("NETP1_EVAL", job["tag"]))
        extra = run_one(job, work, agents, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, "stats": extra["stats"]}
        metrics["netp1"] = extra["agents"]
        metrics["via_targets"] = via_targets(work, job["targets"], metrics)
        target.mkdir(parents=True, exist_ok=True)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def via_targets(run_dir: Path, targets: list[str], metrics: dict) -> dict:
    """대상 곳마다 지나는 차의 수(차량 파일 기준). 지연은 vehicles.csv가 없어 적지 않는다."""
    path = Path(run_dir) / c1.ROUTE_NAME
    if not path.exists():
        return {}
    return {tls: len(h0._via(str(path), path.stat().st_mtime, tls)) for tls in targets}


def run_stage(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    todo = [j for j in mine if not n12.finished(j, j["code"])]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    failed = []
    if todo:
        n12.prepare_caches()
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(eval_job_worker, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                if not r["ok"]:
                    failed.append(r)
                    w.write(Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json"), r)
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
    if failed:
        return False
    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=True)
    return True


def stage_jobs(stage: str, cfg: dict, n3_root: Path, netr1_root: Path, out: Path, work: Path, names: list[str] | None = None) -> list[dict]:
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    code = code_fingerprint()
    if stage == "screen":
        windows, seeds, names = cfg["screen_windows"], [cfg["screen_seed"]], candidates(cfg)
    else:
        windows, seeds = cfg["evaluation"]["windows"], cfg["evaluation"]["seeds"]
    jobs = []
    for name in names:
        dirs = mark_dirs(out, name, cfg["training"]["seeds"])
        for job in eval_jobs(name, models, stacks, dirs, windows, seeds, Path(out) / stage, Path(work) / stage, code, labels):
            jobs.append({**job, "targets": cfg["targets"]})
    return jobs


def selection(cfg: dict, root: Path, netr1_root: Path) -> dict:
    names = candidates(cfg)
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    rows = {name: n12.read_many(n12.policy_paths(name, sc, Path(root) / "screen")) for name in names}
    rows["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "screen", x2.config()))
    missing = {k: len(cfg["screen_windows"]) - len(v) for k, v in rows.items() if len(v) != len(cfg["screen_windows"])}
    if missing:
        raise FileNotFoundError(f"거르기 판이 덜 끝났습니다: {missing}")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    scores = {n: r1.clipped_gain(net[n], net["NR1"], float(cfg["screen_clip_s"])) for n in names}
    best = sorted(names, key=lambda n: (-round(scores[n], 9), names.index(n)))[0]
    return {"means": {k: statistics.fmean(v.values()) for k, v in net.items()}, "scores": scores, "winner": best, "gain_vs_nr1": {n: n12.paired(net[n], net["NR1"]) for n in names}}


def collect_report(root: Path, netr1_root: Path, cfg: dict, method1: Path | None = None) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT, "targets": cfg["targets"]}
    try:
        chosen = selection(cfg, root, netr1_root)
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    report["screen"] = chosen
    nn12cfg = n12.config()
    expected = len(nn12cfg["windows"]) * len(nn12cfg["seeds"])
    mine = n12.read_many(n12.policy_paths(chosen["winner"], nn12cfg, root / "final"))
    if len(mine) != expected:
        return {**report, "status": "incomplete", "missing": {chosen["winner"]: expected - len(mine)}}
    base = n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config()))
    for key, m in mine.items():
        if m["network"]["vehicles"] != base[key]["network"]["vehicles"]:
            raise ValueError(f"같은 조각·seed의 도로망 차 수가 다릅니다: {key}")
    net = {"cand": n12.per_window(mine, n12.network), "NR1": n12.per_window(base, n12.network)}
    seg = {"cand": n12.per_window(mine, n12.segment), "NR1": n12.per_window(base, n12.segment)}
    pair = n12.paired(net["cand"], net["NR1"])
    per = Counter()
    for m in mine.values():
        for tls, s in m["netp1"]["per_target"].items():
            per[f"{tls}_shifted"] += s.get("shifted", 0)
            per[f"{tls}_absorbed"] += s.get("absorbed", 0)
            per[f"{tls}_decisions"] += s.get("decisions", 0)
    report.update(status="done", winner=chosen["winner"], network={"cand": statistics.fmean(n12.network(m) for m in mine.values()), "NR1": statistics.fmean(n12.network(m) for m in base.values())},
                  pair=pair, segment_pair=n12.paired(seg["cand"], seg["NR1"]), per_target={k: v / len(mine) for k, v in sorted(per.items())},
                  bands={label: statistics.fmean(net["cand"][x] - net["NR1"][x] for x in net["NR1"] if int(x.split("_")[1]) in hours) for label, hours in n12.BANDS.items()},
                  collisions={"204820": sum(m.get("collisions_in_204820", 0) for m in mine.values()), "total": sum(m.get("collisions_total", 0) for m in mine.values())},
                  reading=x2.reading_of(pair, cfg["rules"]), updated_unix=time.time())
    if method1 is not None:
        other = n12.read_many(n12.policy_paths(method1.name, nn12cfg, method1.parent))
        if len(other) == expected:
            report["vs_method1"] = n12.paired(net["cand"], n12.per_window(other, n12.network))
    return report


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETP1 — 아직 끝나지 않았습니다\n\n상태: {report.get('status')}, 남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    p = report["pair"]
    lines = [f"# NETP1 — 방법 2(교차로별 보상 PPO, 대상 {', '.join(report['targets'])})", "",
             "거르기(거르기 2일 46조각 × seed 42, ±5초로 자른 짝 이득, +면 NR1보다 짧음): " + ", ".join(f"{k} {f(v)}" for k, v in report["screen"]["scores"].items()) + f" → 확인 {report['winner']}", "",
             f"확인(검증 2일 46조각 × seed 5): 도로망 {report['network']['cand']:.2f}초(NR1 {report['network']['NR1']:.2f}), 후보 − NR1 {f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}], 앞선 조각 {p['positive']}/{p['n']}.",
             f"석천사거리 구간 {f(report['segment_pair']['mean'])}, 충돌 석천 {report['collisions']['204820']}·전체 {report['collisions']['total']}.", "",
             "| 시간대 | 후보 − NR1 |", "|---|---:|", *[f"| {k} | {f(v)} |" for k, v in report["bands"].items()], "",
             "곳별 판당: " + ", ".join(f"{k} {v:.1f}" for k, v in report["per_target"].items()), "", f"**읽기: {report['reading']['word']}.**"]
    if "vs_method1" in report:
        v = report["vs_method1"]
        lines.append(f"방법 1과 견주기(방법 2 − 방법 1, +면 방법 2가 짧음): {f(v['mean'])} [{f(v['t95'][0])}, {f(v['t95'][1])}].")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- 맥 점검
def nm_same(a: dict, b: dict) -> bool:
    import explore_nn3map as nm
    return nm.same_values(a, b)


def smoke(n3_root: Path, netr1_root: Path, targets: list[str], work: Path, episodes: int = 2) -> dict:
    """작은 학습(빈 신경망, 무작위에 가까운 정책) 몇 판과 0초 한 판: 판당 시간·곳별 판단·바꿈·받기·보상 합·도로망 지연. 값은 판정 아님."""
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    n12.prepare_caches()
    scale = input_scale(targets, None)
    learner = ShiftPPO(42, [64, 64], scale, {**t.PPO, "episodes_per_update": episodes, "critic_warmup_updates": 1})
    make = scenario_maker({"train_windows": [[r["date"], int(r["hour"])] for r in x2.data_windows()]}, models, stacks)
    jobs = [{"situation": make(42, e), "work": str(work / f"e{e}"), "net": t.net_bytes(learner.net), "network": [64, 64], "scale": scale, "rng_seed": 7 + e, "targets": targets, "labels": labels} for e in range(episodes)]
    with n12.pool_of(max(1, episodes)) as pool:
        results = list(pool.map(episode_worker, jobs))
    out = {"episodes": [{k: r.get(k) for k in ("ok", "errors", "metrics", "seconds")} for r in results]}
    good = [r for r in results if r["ok"]]
    if good:
        out["learn"] = learner.absorb(good)
        rewards = [x for r in good for a in r["agents"] for x in a["rewards"]]
        out["reward_per_step"] = {"mean": float(np.mean(rewards)), "min": float(np.min(rewards)), "max": float(np.max(rewards))}
        out["decisions_per_target"] = Counter(len(a["choices"]) for r in good for a in r["agents"])
    zero = {**jobs[0], "work": str(work / "zero")}
    s = zero["situation"]
    try:
        agents = Agents(targets, s["date"], float(int(s["hour"]) * 3600 - nr.WARMUP_S), labels, None, "zero", 1)
        (work / "zero").mkdir(parents=True, exist_ok=True)
        extra = run_one(s, work / "zero", agents, labels)
        m = w.read(work / "zero" / "metrics.json")
        out["zero"] = {"network": m["network"]["mean_delay_s"], "agents": extra["agents"]["per_target"], "timetable_mismatch": extra["stats"].get("timetable_mismatch"), "action_counts": m["action_counts"]}
    finally:
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT
    import explore_neth0 as m0                                     # 같은 조각을 NETH0 자리(10곳 모두 0초, NN3MAP 경로와 같음을 NETH0 점검에서 확인)로
    same = m0.run_seat(s, work / "neth0_zero", labels, m0.config()["targets"])
    if same["ok"]:
        out["zero_equals_neth0"] = bool(nm_same(same["metrics"], m))
    out["ok"] = bool(good and len(good) == len(results) and "zero" in out and out.get("zero_equals_neth0"))
    s2e._write(work / "smoke.json", w.plain(out))
    return out


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("--targets", required=True)
    p.add_argument("--neth0")
    p.add_argument("--netr2")
    p = sub.add_parser("smoke")
    for name in ("n3", "netr1", "targets", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--episodes", type=int, default=2)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, required=True)
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--stage", choices=("screen", "final"), required=True)
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--method1")
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(args.targets.split(","), Path(args.neth0) if args.neth0 else None, Path(args.netr2) if args.netr2 else None), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "smoke":
        got = smoke(Path(args.n3), Path(args.netr1), args.targets.split(","), Path(args.work), args.episodes)
        print(json.dumps(w.plain(got), ensure_ascii=False, indent=1))
        return 0 if got["ok"] else 1
    cfg = config()
    if args.cmd == "train":
        freeze_record(Path(args.out) / "experiment.json", code_record(), EARLIER_RECORDS)
        print(json.dumps(train(args.seed, Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), cfg), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "evaluate":
        names = None
        if args.stage == "final":
            names = [selection(cfg, Path(args.out), Path(args.netr1))["winner"]]
        ok = run_stage(args.stage, stage_jobs(args.stage, cfg, Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), names), Path(args.out), args.shard, args.shards, args.workers)
        return 0 if ok else 1
    report = collect_report(Path(args.root), Path(args.netr1), cfg, Path(args.method1) if args.method1 else None)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
