"""[추가 탐색] NET12A — 12개 교차로: 석천사거리 라운드 3 정책 고정 + 이웃 11곳 공유 가중치 PPO(사전 등록 results/explore/net12_20261108/사전등록.md).

이웃은 JOINT2와 같은 '유지/다음'(실제 녹색 4개·순서·황색, 녹색 길이는 그날 실제 길이의 5~95% 안)으로 움직인다.
석천사거리는 NN3MAP·NN12와 같이 12개 지도 평가의 '단순 제어' 자리에 앉히고, 같은 자리에서 이웃도 함께 결정한다.
학습기는 TUNE의 PPO(explore_tune.PPOLearner·train)를 그대로 쓰고, 이웃 11곳의 결정을 한 신경망이 함께 배운다.
평가 코드(network_eval)·12개 지도·이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_net12.py make-config                                                             (맥, SUMO 없음)
  python src/explore_net12.py check --n3 <Drive>/explore_nn3 --out <dir> --work /content/ncc
  python src/explore_net12.py train --seed 42 --n3 <…> --out <Drive>/explore_net12 --work /content/nt
  python src/explore_net12.py evaluate --n3 <…> --out <…> --work /content/ne --workers 8
  python src/explore_net12.py baseline --n3 <…> --out <…> --work /content/nb --workers 8                (R3W, NN3MAP 코드)
  python src/explore_net12.py judge --root <…> --nn12 <Drive>/explore_nn12 --joint2 <Drive>/explore_joint2 --out <…/judge>
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_nn3r3 as r3  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import TARGET_TLS, environment_fingerprint  # noqa: E402

EXPERIMENT = "NET12A_V1"
CONFIG = ROOT / "config/explore_net12_v1.json"
PREREG = ROOT / "results/explore/net12_20261108/사전등록.md"
SOURCES = ("src/explore_net12.py", "config/explore_net12_v1.json", "results/explore/net12_20261108/사전등록.md", "src/explore_tune.py", "src/arena3_ppo.py", "src/arena3_g1.py", *nm.SOURCES)
NAME, BASELINE = "NET12A", "R3W"
GREENS = 4
EPS = 1e-6
TRAINING = {"seeds": [42, 43, 44], "episodes": 400, "parallel_episodes": 2, "marks": [100, 200, 300], "max_discarded": 30, "episode_max_seconds": 3 * 3600.0}
CURVE = {"date": "20220928", "hours": [8, 13, 18], "seed": 42}
REWARD_SCALE = 20000.0          # 도로망 전체를 세면 단독 지도보다 약 20배 커서(맥 점검 평가자 첫 오차 5,380) 단독 지도와 비슷한 크기로 맞춘다(292절)


# ----------------------------------------------------------------------------- 신호표(순수 계산)
MAX_ORDER_BREAK_SHARE = 0.01        # 실제 신호가 가끔 현시를 건너뛴 기록(15일 중 최대 6/1,728번 = 0.35%). 제어는 정해진 순서를 지킨다.


def bounds(phases: list[tuple[int, str]]) -> dict:
    """하루 실제 신호: 녹색 4개(처음 나온 순서), 녹색마다 뒤 황색과 그 길이(가장 흔한 값), 녹색 길이 5~95% 분위.
    분위 계산은 explore_joint2.green_bounds와 같다. 순서 어긋남만 '하루 2번 이하' 대신 '녹색 수의 1% 이하'로 본다(289·292절)."""
    greens, durations, yellow_after = [], {}, {}
    for i, (d, s_) in enumerate(phases):
        if "y" in s_:
            continue
        if s_ not in durations:
            greens.append(s_)
            durations[s_] = []
        durations[s_].append(d)
        nxt = phases[i + 1][1] if i + 1 < len(phases) else None
        if nxt and "y" in nxt:
            yellow_after.setdefault(s_, Counter())[nxt] += 1
    if len(greens) != GREENS or set(yellow_after) != set(greens):
        raise ValueError(f"녹색이 4개가 아니거나 황색이 없는 녹색이 있습니다: {len(greens)}")
    seq = [greens.index(s_) for d, s_ in phases if "y" not in s_]
    breaks = sum(b_ != (a_ + 1) % GREENS for a_, b_ in zip(seq, seq[1:]))
    if breaks > MAX_ORDER_BREAK_SHARE * len(seq):
        raise ValueError(f"녹색 순서 어긋남이 너무 많습니다: {breaks}/{len(seq)}")

    def q(xs, p_):
        xs = sorted(xs)
        return float(xs[int(p_ * (len(xs) - 1))])
    yellows = [yellow_after[g].most_common(1)[0][0] for g in greens]
    lengths: dict[str, Counter] = {}
    for i, (d, s_) in enumerate(phases):
        if "y" in s_ and i > 0 and "y" not in phases[i - 1][1]:
            lengths.setdefault(s_, Counter())[int(d)] += 1
    return {"greens": greens, "yellows": yellows, "min": [q(durations[g], ej.BOUND_Q[0]) for g in greens], "max": [q(durations[g], ej.BOUND_Q[1]) for g in greens],
            "yellow_s": [float(lengths[y].most_common(1)[0][0]) if y in lengths else 4.0 for y in yellows], "order_breaks": breaks}


def neighbor_ids(programs: dict) -> list[str]:
    return sorted(t_ for t_ in programs if t_ != TARGET_TLS)


# ----------------------------------------------------------------------------- 이웃 하나
class NeighborAgent:
    """이웃 신호 하나. 넘겨받은 뒤 5초마다 지금 녹색을 유지할지 다음 녹색으로 갈지 정한다(순서는 실제와 같다)."""

    def __init__(self, tls: str, index: int, count: int, phases: list[tuple[int, str]]):
        self.tls, self.index, self.count = tls, index, count
        self.b = bounds(phases)
        self.ready = False
        self.first = True                                   # 넘겨받을 때 켜져 있던 녹색(실제 신호가 이미 길게 켰을 수 있어 범위 검사에서 뺀다)
        self.green_start = 0.0
        self.phase_seen = -1
        self.log = Counter()
        self.durations: list[tuple[int, float]] = []

    def takeover(self, conn, now: float) -> None:
        from traci import trafficlight as tl
        b = self.b
        lanes = conn.trafficlight.getControlledLinks(self.tls)
        self.lanes = [sorted({link[0][0] for i, link in enumerate(lanes) if link and g[i] in "Gg"}) for g in b["greens"]]
        state, spent = conn.trafficlight.getRedYellowGreenState(self.tls), float(conn.trafficlight.getSpentDuration(self.tls))
        logic = tl.Logic("net12a", 0, 0, [p for g, y, mx, ys in zip(b["greens"], b["yellows"], b["max"], b["yellow_s"]) for p in (tl.Phase(mx, g), tl.Phase(ys, y))])
        conn.trafficlight.setProgramLogic(self.tls, logic)
        conn.trafficlight.setProgram(self.tls, "net12a")
        if state in b["greens"]:
            g = b["greens"].index(state)
            conn.trafficlight.setPhase(self.tls, 2 * g)
            conn.trafficlight.setPhaseDuration(self.tls, max(1.0, b["max"][g] - spent))
            self.green_start = now - spent
        else:
            g = min(range(GREENS), key=lambda k: sum(a != c for a, c in zip(b["yellows"][k], state)))
            conn.trafficlight.setPhase(self.tls, 2 * g + 1)
            conn.trafficlight.setPhaseDuration(self.tls, max(1.0, b["yellow_s"][g] - spent))
            self.green_start = now
            self.first = False
        self.phase_seen = conn.trafficlight.getPhase(self.tls)
        self.ready = True
        self.log["takeover"] += 1

    def _track(self, conn, now: float) -> int:
        idx = conn.trafficlight.getPhase(self.tls)
        if idx != self.phase_seen:
            if self.phase_seen % 2 == 0:                       # SUMO가 녹색을 최대 길이로 끝냄
                self._close(self.phase_seen // 2, now, forced=True)
            if idx % 2 == 0:
                self.green_start = now - float(conn.trafficlight.getSpentDuration(self.tls))
            self.phase_seen = idx
        return idx

    def _close(self, g: int, now: float, forced: bool) -> None:
        length = now - self.green_start
        self.durations.append((g, length))
        self.log["greens"] += 1
        self.log["forced_max"] += int(forced)
        if self.first:
            self.first = False
            self.log["first_green_skipped"] += 1
            return
        step_tol = 5.0 + EPS
        if length < self.b["min"][g] - step_tol or length > self.b["max"][g] + step_tol:
            self.log["out_of_bounds"] += 1

    def observe(self, conn, now: float) -> tuple[np.ndarray, bool]:
        """(입력 27칸, 고를 수 있는가). 황색이거나 최소 전·최대 직전이면 고르지 않는다."""
        idx = self._track(conn, now)
        g = idx // 2
        elapsed = now - self.green_start
        b = self.b
        lo, hi = b["min"][g], b["max"][g]
        halting = [sum(conn.lane.getLastStepHaltingNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        vehicles = [sum(conn.lane.getLastStepVehicleNumber(l) for l in ls) / 10.0 for ls in self.lanes]
        onehot = [1.0 if k == g else 0.0 for k in range(GREENS)]
        timing = [elapsed / hi, min(1.0, max(0.0, (elapsed - lo) / max(hi - lo, 1.0))), lo / 100.0, hi / 100.0]
        ident = [1.0 if k == self.index else 0.0 for k in range(self.count)]
        x = np.asarray([*halting, *vehicles, *onehot, *timing, *ident], np.float32)
        choice = idx % 2 == 0 and elapsed >= lo - EPS and elapsed < hi - EPS
        return x, choice

    def next_green(self, conn, now: float) -> None:
        idx = conn.trafficlight.getPhase(self.tls)
        if idx % 2 != 0:
            raise RuntimeError("황색에서 다음 녹색을 고를 수 없습니다.")
        self._close(idx // 2, now, forced=False)
        conn.trafficlight.setPhase(self.tls, idx + 1)
        self.phase_seen = idx + 1
        self.log["switches"] += 1


def input_size(count: int) -> int:
    return 4 * 3 + 4 + count


# ----------------------------------------------------------------------------- 이웃 전체
class Neighbors:
    """이웃 11곳 + 도로망 보상. mode = sample(학습) | greedy(평가) | random(점검) | off(넘겨받지 않음)."""

    def __init__(self, date: str, net, mode: str, rng_seed: int, settings: dict | None = None):
        import network_signals as ns
        programs = ns.day_programs(date)[0]
        ids = neighbor_ids(programs)
        self.agents = [NeighborAgent(tls, i, len(ids), programs[tls]) for i, tls in enumerate(ids)]
        self.net, self.mode, self.settings = net, mode, settings or {}
        self.rng = random.Random(int(rng_seed))
        self.choices: list[list[dict]] = [[] for _ in self.agents]
        self.costs: list[float] = []
        self.edges: list[str] | None = None
        self.step = 0

    def cost(self, conn) -> float:
        """도로망 모든 도로의 멈춘 차 + 진입 대기. 도로마다 묻지 않고 한 번 구독해 두고 한꺼번에 받는다."""
        import traci.constants as tc
        pending = len(conn.simulation.getPendingVehicles())
        if self.edges is None:
            self.edges = [e for e in conn.edge.getIDList() if not e.startswith(":")]
            for e in self.edges:
                conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
            return float(sum(conn.edge.getLastStepHaltingNumber(e) for e in self.edges) + pending)
        got = conn.edge.getAllSubscriptionResults()
        return float(sum(got[e][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for e in self.edges if e in got) + pending)

    def act(self, conn, now: float) -> None:
        """석천사거리 판단 직전마다 한 번(5초). 보상 기록 → 이웃 결정."""
        self.costs.append(self.cost(conn))
        if self.mode == "off":
            self.step += 1
            return
        for k, agent in enumerate(self.agents):
            if not agent.ready:
                agent.takeover(conn, now)
            x, choice = agent.observe(conn, now)
            if not choice:
                continue
            if self.mode == "random":
                a = self.rng.randrange(2)
                rec = {}
            else:
                got = t.pick(self.net, x, [0, 1], "PPO", self.settings, 0, self.rng) if self.mode == "sample" else {"action": nn.green_choice(self.net, x, [0, 1])}
                a = int(got["action"])
                rec = {k2: v for k2, v in got.items() if k2 != "action"}
            agent.log["decisions"] += 1
            self.choices[k].append({"step": self.step, "observation": x, "mode": a, "mask": t.mask_array([0, 1]), **rec})
            if a == 1:
                agent.next_green(conn, now)
        self.step += 1

    def rewards(self) -> list[float]:
        """단계 k의 보상 = −(k+1번째 판단 때 본 멈춘 차 + 진입 대기) × 5초 ÷ REWARD_SCALE. 마지막 단계는 마지막 값을 쓴다."""
        c = self.costs
        if not c:
            return []
        nxt = [*c[1:], c[-1]]
        return [-x * 5.0 / REWARD_SCALE for x in nxt]

    def summary(self) -> dict:
        logs = Counter()
        for a in self.agents:
            logs.update(a.log)
        return {**logs, "agents": len(self.agents), "steps": self.step, "per_agent": {a.tls: dict(a.log) for a in self.agents}}


# ----------------------------------------------------------------------------- 석천사거리 자리
class NeighborSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리. 판단마다 먼저 이웃을 움직인다."""
    neighbors: Neighbors | None = None

    def __call__(self, env, allowed: list[int]) -> int:
        raw = getattr(env.sumo, "_conn", env.sumo)
        self.neighbors.act(raw, float(env.sim_step))
        return super().__call__(env, allowed)


def driver(job: dict) -> n3.StackPolicy:
    net, manifest = nn.load_model(Path(job["model_dir"]))
    if nn.model_identity(Path(job["model_dir"])) != job["n5_identity"] or manifest["world"] != n3.WORLD:
        raise ValueError("석천사거리 모델이 설정에 고정한 것과 다릅니다.")
    return n3.StackPolicy(net, "R3W", [(nn.load_model(Path(d))[0], float(t_)) for d, t_ in job["stack"]])


def run_one(job: dict, run_dir: Path, neighbors: Neighbors, labels: dict) -> dict:
    """조각 하나(12개 지도 평가의 run_window 그대로). metrics.json은 run_dir에 생긴다."""
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record: Counter = Counter()
    policy = driver(job)
    with n12.seated(n12.seat_class(NeighborSeat, {**job, "name": "N5"}, labels, record, policy=policy, neighbors=neighbors)), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "neighbors": neighbors.summary()}


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NET12A 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("nn3r3_config_sha256", r3.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NET12A 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def train_windows() -> list[list]:
    """12개 지도 학습 13일의 막히지 않은 정시 조각(network_rl.training_scenarios에서 정각만)."""
    out = sorted({(d, int(p[:2])) for d, p in nr.training_scenarios() if p.endswith("00") and 1 <= int(p[:2]) <= 23})
    return [list(x) for x in out]


def make_config() -> dict:
    import network_signals as ns
    nn12cfg = n12.config()
    windows = train_windows()
    dates = sorted({d for d, _ in windows})
    if set(dates) & set(n12.DATES):
        raise ValueError("학습 날짜에 12개 지도 검증 날짜가 들어 있습니다.")
    ids = neighbor_ids(ns.day_programs(n12.DATES[0])[0])
    size = input_size(len(ids))
    ppo = {**t.PPO}
    cfg = {"experiment": EXPERIMENT, "design": "docs/12개교차로_동시제어_설계안_20261108.md, PROJECT_PROGRESS.md 291·292절, results/explore/net12_20261108/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG), "lock_sha256": w.file_hash(ac.CONFIG),
           "nn3r3_config_sha256": w.file_hash(r3.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP},
           "neighbors": ids, "input_size": size, "dates": {"train": dates, "validation": list(n12.DATES)}, "train_windows": windows,
           "cells": {NAME: {"algo": "PPO", "network": [64, 64], "settings": ppo}}, "training": TRAINING, "input": {"mean": [0.0] * size, "std": [1.0] * size, "note": "입력은 칸마다 정한 나눗셈으로 맞춘다"},
           "reward": {"kind": "network_halting_plus_pending", "step_s": 5, "scale": REWARD_SCALE}, "curve": CURVE, "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 이웃은 처음부터 강화학습, 석천사거리는 라운드 3 정책(학습 없음)."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "neighbors": len(ids), "train_windows": len(windows), "dates": dates}


def r3_judge(n3_root: Path) -> dict:
    return w.read(Path(n3_root) / "r3" / "judge" / "judge.json")


def drivers(n3_root: Path) -> tuple[dict, dict]:
    """라운드 3 정책(R3W) 난수별 N5 폴더·학생 목록. 해시는 NN3MAP이 라운드 3 기록과 대조한다."""
    return nm.policy_parts("R3W", Path(n3_root), r3.config(), r3_judge(n3_root))


# ----------------------------------------------------------------------------- 학습
def scenario_maker(cfg: dict, models: dict, stacks: dict):
    windows = [tuple(x) for x in cfg["train_windows"]]

    def scenario_for(seed: int, episode: int) -> dict:
        rng = random.Random(ac.seed32("NET12A_SCENARIO", seed, episode))
        date, hour = windows[rng.randrange(len(windows))]
        return {"date": date, "period": f"{hour:02d}00", "hour": hour, "tag": f"NT{seed}e{episode}", "eval_seed": ac.seed32("NET12A_SUMO", seed, episode) % 100000 + 1000,
                "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t_)] for d, t_ in stacks[seed]]}
    return scenario_for


def episode_worker(job: dict) -> dict:
    """학습 한 판(explore_tune.train이 부른다). 이웃 11곳의 선택을 'agents'로, 합친 수를 'choices'로 돌려준다."""
    started = time.monotonic()
    work = Path(job["work"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        s = job["situation"]
        net = t.net_from_bytes(job["net"], job["network"], job["scale"])
        nb = Neighbors(s["date"], net, "sample", job["rng_seed"], job["settings"])
        extra = run_one(s, work, nb, job["labels"])
        m = w.read(work / "metrics.json")
        rewards = nb.rewards()
        agents = [{"choices": ch, "rewards": rewards} for ch in nb.choices if ch]
        bad = int(extra["neighbors"].get("out_of_bounds", 0))
        if bad:
            return {"ok": False, "status": "error", "errors": [f"이웃 녹색 길이가 범위를 벗어남 {bad}번"], "seconds": time.monotonic() - started}
        metrics = {"mean_delay_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "vehicles": m["network"]["vehicles"], "collisions_total": m.get("collisions_total", 0), "decisions": sum(len(a["choices"]) for a in agents), "seconds": m.get("seconds")}
        return {"ok": True, "status": "ok", "errors": [], "metrics": metrics, "choices": [c for a in agents for c in a["choices"]], "agents": agents, "rewards": rewards, "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "status": "error", "errors": [f"{type(error).__name__}: {error}"], "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


class SharedPPO(t.PPOLearner):
    """이웃 11곳의 선택을 교차로별 SMDP 줄로 나눠 PPO 갱신에 넣는다(가중치 하나)."""

    def absorb(self, results: list[dict]) -> dict:
        return super().absorb([a for r in results for a in r["agents"]])


t.LEARNERS["PPO_SHARED"] = SharedPPO


class LabelWorker:
    """프로세스 풀로 보낼 수 있게 함수 대신 객체로 감싼다."""

    def __init__(self, labels: dict, worker=None):
        self.labels, self.worker = labels, worker or episode_worker

    def __call__(self, job: dict) -> dict:
        return self.worker({**job, "labels": self.labels})


def train(seed: int, n3_root: Path, out: Path, work: Path, cfg: dict, *, executor=None, worker=None, training: dict | None = None, overrides: dict | None = None) -> dict:
    models, stacks = drivers(n3_root)
    run_cfg = {**cfg, "cells": {NAME: {**cfg["cells"][NAME], "algo": "PPO_SHARED"}}, "dates": {"train": cfg["dates"]["train"]}}
    return t.train(NAME, seed, Path(out) / "train", Path(work), run_cfg, executor=executor, worker=LabelWorker(n12.config()["neighbor_labels"], worker), training=training, overrides=overrides, situation_of=scenario_maker(cfg, models, stacks))


# ----------------------------------------------------------------------------- 평가
def eval_job_worker(job: dict) -> dict:
    """평가 한 판: 학습한 이웃(탐욕) + 라운드 3 정책. NN12 run_job과 같은 저장."""
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        net = t.load_net(Path(job["neighbor_dir"])) if job["mode"] == "greedy" else None
        nb = Neighbors(job["date"], net, job["mode"], ac.seed32("NET12A_EVAL", job["tag"]))
        extra = run_one(job, work, nb, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, **extra}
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


def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def eval_jobs(name: str, mode: str, n3_root: Path, out: Path, work: Path, neighbor_dirs: dict | None, nn12cfg: dict, windows=None, seeds=None) -> list[dict]:
    models, stacks = drivers(n3_root)
    code = code_fingerprint()
    jobs = []
    cfg = {**nn12cfg, "windows": windows or nn12cfg["windows"], "seeds": seeds or nn12cfg["seeds"]}
    for job in n12.plan_jobs("N5", cfg, Path(out) / name, Path(work) / name, models=Path("unused")):
        seed = int(job["model_seed"])
        extra = {"neighbor_dir": str(neighbor_dirs[seed]), "neighbor_identity": t.net_identity(neighbor_dirs[seed])} if neighbor_dirs else {}
        jobs.append({**job, "name": name, "mode": mode, "model_dir": str(models[seed]), "n5_identity": job["model_identity"], "stack": [[str(d), float(t_)] for d, t_ in stacks[seed]],
                     "model_identity": "|".join([r3_identity(models[seed], stacks[seed]), *([extra["neighbor_identity"]] if extra else [])]), "labels": nn12cfg["neighbor_labels"], "code": code, **extra})
    return jobs


def r3_identity(model: Path, stack: list) -> str:
    import explore_nn3r2 as r2
    return r2.data_identity(model, stack)


def run_jobs(jobs: list[dict], workers: int, out: Path, worker=eval_job_worker) -> dict:
    todo = [j for j in jobs if not n12.finished(j, j["code"])]
    ref.stamp(f"NET12A: {len(jobs)}판 중 새로 {len(todo)}판")
    if worker is eval_job_worker and todo:
        n12.prepare_caches()
    failed, done = [], 0
    if todo:
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(worker, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                if r["ok"]:
                    done += 1
                else:
                    failed.append(r)
                    w.write(Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json"), r)
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
    status = {"total": len(jobs), "done_now": done, "failed": failed, "updated_unix": time.time()}
    s2e._write(Path(out) / "status.json", status)
    return status


def final_dirs(root: Path, cfg: dict, stage: str = "final") -> dict:
    out = {}
    for seed in cfg["training"]["seeds"]:
        folder = Path(root) / "train" / f"seed_{seed}" / (stage if stage == "final" else f"marks/{stage}")
        if not (folder / "manifest.json").exists():
            raise FileNotFoundError(f"학습이 끝나지 않았습니다: 난수 {seed} {stage}")
        out[seed] = folder
    return out


def evaluate(n3_root: Path, root: Path, work: Path, workers: int, cfg: dict) -> dict:
    root = Path(root)
    s2e._freeze(root / NAME / "experiment.json", code_record())
    nn12cfg = n12.config()
    jobs = eval_jobs(NAME, "greedy", n3_root, root, work, final_dirs(root, cfg), nn12cfg)
    curve_windows = [[cfg["curve"]["date"], h] for h in cfg["curve"]["hours"]]
    for mark in cfg["training"]["marks"]:
        jobs += eval_jobs(f"{NAME}_e{mark}", "greedy", n3_root, root, work, final_dirs(root, cfg, f"e{mark}"), nn12cfg, windows=curve_windows, seeds=[cfg["curve"]["seed"]])
    return run_jobs(jobs, workers, root / NAME)


def baseline(n3_root: Path, root: Path, work: Path, workers: int) -> dict:
    """R3W = 라운드 3 정책 + 이웃 실제 신호(NN3MAP 코드 그대로)."""
    return nm.run_policy("R3W", Path(n3_root), Path(root) / BASELINE, Path(work), workers, r3.config(), n12.config(), judge=r3_judge(n3_root))


# ----------------------------------------------------------------------------- 판정
def j2_paths(nn12cfg: dict, joint2: Path) -> dict:
    out = {}
    for date, hour in nn12cfg["windows"]:
        window = f"{date}_{int(hour):02d}"
        for seed in nn12cfg["seeds"]:
            out[(window, seed)] = Path(joint2) / n12.EVALUATION_FP / "windows" / window / f"j2_eval{seed}" / "metrics.json"
    return out


def collect_report(root: Path, nn12_root: Path, joint2: Path, cfg: dict) -> dict:
    root = Path(root)
    nn12cfg = n12.config()
    expected = len(nn12cfg["windows"]) * len(nn12cfg["seeds"])
    data = {NAME: n12.read_many(n12.policy_paths(NAME, nn12cfg, root)), BASELINE: n12.read_many(n12.policy_paths(BASELINE, nn12cfg, root))}
    missing = {k: expected - len(v) for k, v in data.items() if len(v) != expected}
    if missing:
        return {"experiment": EXPERIMENT, "status": "incomplete", "missing": missing}
    data["FIXC"] = n12.read_many(n12.reference_paths("FIXC", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["P2"] = n12.read_many(n12.reference_paths("P2", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["J2"] = n12.read_many(j2_paths(nn12cfg, joint2))
    data["N5"] = n12.read_many(n12.policy_paths("N5", nn12cfg, nn12_root))
    for name, rows in data.items():
        if len(rows) != expected:
            raise ValueError(f"{name}이 {expected}판이 아닙니다: {len(rows)}")
        for key, m in rows.items():
            if m.get("evaluation_fingerprint") != n12.EVALUATION_FP or m.get("network12_fingerprint") != n12.NETWORK_FP:
                raise ValueError(f"평가 지문이 다릅니다: {name} {key}")
            if m["network"]["vehicles"] != data[NAME][key]["network"]["vehicles"]:
                raise ValueError(f"같은 조각·seed의 도로망 차 수가 다릅니다: {name} {key}")
    fixed = n12.weighted_delay(list(data["FIXC"].values()))
    order = ("FIXC", "P2", "J2", "N5", BASELINE, NAME)
    table = {name: n12.summary_row("FIXC", data[name], fixed, nn12cfg) for name in order}
    for name in order:
        rows = list(data[name].values())
        table[name]["network_fixc_pct"] = 100.0 * (statistics.fmean(n12.network(m) for m in data["FIXC"].values()) - table[name]["network_mean_s"]) / statistics.fmean(n12.network(m) for m in data["FIXC"].values())
        if name == NAME:
            nbs = [m["nn12"]["neighbors"] for m in rows]
            table[name].update(neighbor_decisions_per_run=statistics.fmean(n.get("decisions", 0) for n in nbs), neighbor_switches_per_run=statistics.fmean(n.get("switches", 0) for n in nbs), out_of_bounds=sum(n.get("out_of_bounds", 0) for n in nbs), timetable_mismatch=sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in rows),
                               timetable_checked=sum(m["nn12"]["stats"].get("timetable_checked", 0) for m in rows), seconds_per_run=statistics.fmean(m["nn12"]["job_seconds"] for m in rows),
                               per_model={str(s): statistics.fmean(n12.network(m) for m in rows if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in rows})})
    seg = {name: n12.per_window(data[name], n12.segment) for name in order}
    net = {name: n12.per_window(data[name], n12.network) for name in order}
    via = {name: n12.per_window(data[name], lambda m: m["via_204822"]["mean_delay_s"]) for name in order}
    comparisons = [(NAME, BASELINE), (NAME, "FIXC"), (NAME, "J2"), (NAME, "N5"), (NAME, "P2"), (BASELINE, "N5"), (BASELINE, "FIXC")]
    pairs = {f"{a}-{b}": {"network": n12.paired(net[a], net[b]), "segment": n12.paired(seg[a], seg[b]), "via_204822": n12.paired(via[a], via[b])} for a, b in comparisons}
    bands = {label: {k: statistics.fmean(net[b][x] - net[a][x] for x in net["FIXC"] if int(x.split("_")[1]) in hours) for k, (a, b) in {"NET12A_vs_R3W": (NAME, BASELINE), "NET12A_vs_FIXC": (NAME, "FIXC")}.items()} for label, hours in n12.BANDS.items()}
    word = nm.word_of(pairs[f"{NAME}-{BASELINE}"]["network"])
    curve = {}
    for mark in cfg["training"]["marks"]:
        rows = n12.read_many({(f"{cfg['curve']['date']}_{h:02d}", cfg["curve"]["seed"]): root / f"{NAME}_e{mark}" / "runs" / n12.run_tag(cfg["curve"]["date"], h, cfg["curve"]["seed"]) / "metrics.json" for h in cfg["curve"]["hours"]})
        curve[str(mark)] = statistics.fmean(n12.network(m) for m in rows.values()) if len(rows) == len(cfg["curve"]["hours"]) else None
    final_rows = [data[NAME][(f"{cfg['curve']['date']}_{h:02d}", cfg["curve"]["seed"])] for h in cfg["curve"]["hours"]]
    curve[str(cfg["training"]["episodes"])] = statistics.fmean(n12.network(m) for m in final_rows)
    return {"experiment": EXPERIMENT, "status": "done", "table": table, "pairs": pairs, "bands": bands, "curve": curve, "reading": {"network_vs_r3w": word}, "updated_unix": time.time()}


NAMES = {"FIXC": "보정 고정신호(12곳)", "P2": "P2(석천사거리만 예측 제어)", "J2": "J2(석천사거리+204822 예측 제어)", "N5": "N5(석천사거리만 신경망)", BASELINE: "R3W(석천사거리 라운드 3 정책, 이웃 실제 신호)", NAME: "NET12A(R3W + 이웃 11곳 PPO)"}


def render(report: dict) -> str:
    if report["status"] != "done":
        return f"# NET12A — 아직 끝나지 않았습니다\n\n남은 판: {json.dumps(report['missing'], ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    lines = ["# NET12A — 12개 교차로: 석천사거리 고정 + 이웃 11곳 PPO(검증 2일 46조각 × seed 5개)", "", "| 제어 | 도로망 지연 | 고정신호 대비 | 구간 지연 | 이웃 지나는 차 | 300초 초과(도로망, 판당) | 못 들어온 차(판당) | 충돌(석천/전체) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["table"].items():
        lines.append(f"| {NAMES[name]} | {r['network_mean_s']:.2f} | {-r['network_fixc_pct']:+.1f}% | {r['weighted_delay_s']:.2f} | {r['via_204822_mean_s']:.2f} | {r['network_long_per_run']:.1f} | {r['not_inserted_per_run']:.1f} | {r['collisions_204820']}/{r['collisions_total']} |")
    lines += ["", "조각 짝 비교(46조각, +면 앞쪽이 짧음)", "", "| 비교 | 도로망 [t95] | 앞선 조각 | 구간 [t95] | 이웃 지나는 차 |", "|---|---|---:|---|---:|"]
    for key, p in report["pairs"].items():
        n_, s_ = p["network"], p["segment"]
        lines.append(f"| {key.replace('-', ' − ')} | {f(n_['mean'])} [{f(n_['t95'][0])}, {f(n_['t95'][1])}] | {n_['positive']}/{n_['n']} | {f(s_['mean'])} [{f(s_['t95'][0])}, {f(s_['t95'][1])}] | {f(p['via_204822']['mean'])} |")
    lines += ["", "| 시간대 | NET12A − R3W 도로망 | NET12A − 고정신호 도로망 |", "|---|---:|---:|"]
    for label, b in report["bands"].items():
        lines.append(f"| {label} | {f(b['NET12A_vs_R3W'])} | {f(b['NET12A_vs_FIXC'])} |")
    r = report["table"][NAME]
    lines += ["", f"이웃 판단 판당 {r['neighbor_decisions_per_run']:.0f}, 바꿈 {r['neighbor_switches_per_run']:.0f}, 범위 밖 녹색 {r['out_of_bounds']}, 석천사거리 시간표 어긋남 {r['timetable_mismatch']}/{r['timetable_checked']}, 판당 {r['seconds_per_run']:.0f}초, 모델별 도로망 {r['per_model']}.",
              f"학습 곡선(0928 {report['curve']} 도로망 지연, 조각 3개).", "", f"**읽기(NET12A − R3W 도로망):** {report['reading']['network_vs_r3w']}.", "", "- 12개 지도 검증 2일 개발 평가다. 이웃은 처음부터 강화학습, 석천사거리는 라운드 3 정책(학습 없음). 보상은 근사(멈춘 차 + 진입 대기)이고 평가는 차량별 실제 지연이다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 점검
def check(n3_root: Path, out: Path, work: Path, cfg: dict) -> dict:
    """(1) 지문이 NN12와 같다 (2) 무작위 이웃 한 판: 11곳 넘겨받음·판단 있음·범위 밖 0·보상 칸 = 단계 (3) 작은 학습 2판."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    nn12cfg = n12.config()
    models, stacks = drivers(n3_root)
    date, hour = nn12cfg["windows"][0]
    job = {"date": date, "hour": hour, "eval_seed": 42, "model_dir": str(models[42]), "n5_identity": nn.model_identity(models[42]), "stack": [[str(d), float(t_)] for d, t_ in stacks[42]]}
    started = time.monotonic()
    nb = Neighbors(date, None, "random", 7)
    extra = run_one(job, work / "random", nb, nn12cfg["neighbor_labels"])
    m = w.read(work / "random" / "metrics.json")
    random_seconds = time.monotonic() - started
    summary = extra["neighbors"]
    status = train(42, n3_root, work / "small", work / "episodes", cfg, training={"episodes": 2, "marks": [], "parallel_episodes": 2}, overrides={"episodes_per_update": 2, "critic_warmup_updates": 1})
    report = {"random": {"takeovers": summary.get("takeover", 0), "agents": summary["agents"], "decisions": summary.get("decisions", 0), "switches": summary.get("switches", 0), "out_of_bounds": summary.get("out_of_bounds", 0), "forced_max": summary.get("forced_max", 0), "rewards": len(nb.rewards()), "steps": nb.step,
                         "network_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "collisions_total": m.get("collisions_total", 0), "timetable_mismatch": extra["stats"].get("timetable_mismatch", 0), "planner_free": True, "seconds": random_seconds},
              "train": {k: status[k] for k in ("finished", "episodes", "decisions", "discarded", "recent_delay_s", "cpu_hours")}, "last": status["last"]}
    rr = report["random"]
    report["ok"] = bool(rr["takeovers"] == rr["agents"] == len(cfg["neighbors"]) and rr["decisions"] > 0 and rr["out_of_bounds"] == 0 and rr["rewards"] == rr["steps"] and rr["steps"] > 0 and report["train"]["finished"] and report["train"]["decisions"] > 0)
    s2e._write(out / "check.json", w.plain(report))
    shutil.rmtree(work, ignore_errors=True)
    return report


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    p = sub.add_parser("check")
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    for name in ("evaluate", "baseline"):
        p = sub.add_parser(name)
        p.add_argument("--n3", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "nn12", "joint2", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.out), Path(args.work), cfg)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "train":
        ref.register(Path(args.out) / "train", extra_files=SOURCES)
        result = train(args.seed, Path(args.n3), Path(args.out), Path(args.work), cfg)
        print(json.dumps(w.plain(result), ensure_ascii=False))
        return 0 if result["finished"] else 1
    if args.cmd == "evaluate":
        status = evaluate(Path(args.n3), Path(args.out), Path(args.work), args.workers, cfg)
        return 1 if status["failed"] else 0
    if args.cmd == "baseline":
        status = baseline(Path(args.n3), Path(args.out), Path(args.work), args.workers)
        return 1 if status["failed"] else 0
    report = collect_report(Path(args.root), Path(args.nn12), Path(args.joint2), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
