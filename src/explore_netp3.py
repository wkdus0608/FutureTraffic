"""[추가 탐색] NETP3 — 방법 3: 12곳 모두 처음부터 PPO, 교차로별 보상(사전 등록 results/explore/netp3_20261113/사전등록.md).

석천사거리: 빈 신경망 PPO가 판단마다 허용 녹색 중 고른다(TUNE 단독 지도 PPO와 같은 행동·입력 120칸).
이웃 11곳: NETP1과 같은 ±10초 조정, 한 신경망(곳 구분 11칸). 보상은 곳마다 −(내 앞 + 내가 보내는 쪽 멈춘 차) × 5 ÷ 1,000.
학습기는 TUNE PPO 두 개(석천사거리·이웃)를 한 학습 루프(explore_tune.train)에 묶는다. 평가는 NETP1과 같은 거르기 → 확인 → NR1 짝 비교.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netp3.py make-config --neth0 <Drive>/explore_neth0 --netr2 <Drive>/explore_netr2
  python src/explore_netp3.py smoke --n3 <…> --netr1 <…> --work <dir>
  python src/explore_netp3.py train --seed 42 --n3 <…> --netr1 <…> --out <Drive>/explore_netp3 --work /content/np3
  python src/explore_netp3.py evaluate --stage screen|final --n3 <…> --netr1 <…> --out <…> --work /content/np3e --workers 8
  python src/explore_netp3.py judge --root <…> --netr1 <…> --out <…/judge>
"""
from __future__ import annotations

import argparse
import io
import json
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
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_netp1 as p1  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import TARGET_TLS, environment_fingerprint  # noqa: E402

EXPERIMENT = "NETP3_V1"
CONFIG = ROOT / "config/explore_netp3_v1.json"
PREREG = ROOT / "results/explore/netp3_20261113/사전등록.md"
SOURCES = ("src/explore_netp3.py", "config/explore_netp3_v1.json", "results/explore/netp3_20261113/사전등록.md", *p1.SOURCES)
NAME = "NETP3"
SEOK_SIZE = n3.INPUT_SIZE
TRAINING = dict(p1.TRAINING)
RULES = dict(p1.RULES)
# 정정 1 전 코드로 고정된 학습 폴더 기록(train/experiment.json)의 지문. Drive에 있는 그 파일을 읽어 셈(2026-11-14).
EARLIER_RECORDS = ("eb79fd82cd2b889d7b678e60ed89ef1ec4f0f91ac04d0f63e8b7ecca73e90e48",)


# ----------------------------------------------------------------------------- 신경망 두 개
class DualNet(tnn.Module):
    """석천사거리 행위자(TuneNet, 녹색 4칸) + 이웃 행위자(ShiftNet, 조정 5칸). 학습기의 두 행위자를 그대로 가리킨다."""

    def __init__(self, seok: tnn.Module, neigh: tnn.Module):
        super().__init__()
        self.seok, self.neigh = seok, neigh


def dual_from_state(state: dict, hidden) -> DualNet:
    seok = t.TuneNet(hidden, state["seok.mean"], state["seok.std"], size=len(state["seok.mean"]))
    neigh = p1.ShiftNet(hidden, state["neigh.mean"], state["neigh.std"], size=len(state["neigh.mean"]))
    net = DualNet(seok, neigh)
    net.load_state_dict(state)
    return net.eval()


def dual_from_bytes(raw: bytes, hidden) -> DualNet:
    return dual_from_state(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), hidden)


def load_dual(folder: Path) -> DualNet:
    t.net_identity(folder)
    payload = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=False)
    return dual_from_state(payload["state"], payload["network"])


class DualPPO:
    """TUNE PPOLearner(석천사거리) + NETP1 ShiftPPO(이웃 11곳 공유) — explore_tune.train이 하나의 학습기로 쓴다."""
    algo = "PPO_DUAL"

    def __init__(self, seed: int, hidden, scale: dict, settings: dict):
        self.seed, self.settings = int(seed), settings
        self.seok = t.PPOLearner(seed, hidden, {"mean": scale["mean"]["seok"], "std": scale["std"]["seok"]}, settings)
        self.neigh = p1.ShiftPPO(seed + 1000, hidden, {"mean": scale["mean"]["neigh"], "std": scale["std"]["neigh"]}, settings)
        self.updates = 0

    @property
    def net(self) -> DualNet:
        return DualNet(self.seok.actor, self.neigh.actor)

    def round_size(self, parallel: int) -> int:
        return int(self.settings["episodes_per_update"])

    def absorb(self, results: list[dict]) -> dict:
        a = self.seok.absorb([r["seok"] for r in results if r["seok"]["choices"]])
        b = self.neigh.absorb(results)
        self.updates += 1
        return {"decisions": int(a.get("decisions", 0)) + int(b.get("decisions", 0)), "seok": a, "neigh": b}

    def checkpoint_due(self, episodes: int) -> bool:
        return True

    def payload(self) -> dict:
        return {"seok": self.seok.payload(), "neigh": self.neigh.payload(), "updates": self.updates}

    def restore(self, p: dict) -> None:
        self.seok.restore(p["seok"])
        self.neigh.restore(p["neigh"])
        self.updates = int(p["updates"])


t.LEARNERS["PPO_DUAL"] = DualPPO


# ----------------------------------------------------------------------------- 석천사거리 PPO(SUMO에 붙음)
class Seok:
    """석천사거리 고르기. mode = sample(학습) | greedy(평가) | nr1(점검: NR1 정책 그대로). 판단마다 보상 비용(내 앞 + 내가 보내는 쪽 멈춘 차)을 남긴다."""

    def __init__(self, net: tnn.Module | None, mode: str, rng_seed: int, settings: dict | None = None):
        self.net, self.mode, self.settings = net, mode, settings or {}
        self.rng = random.Random(int(rng_seed))
        self.zones = (p1.in_zone(TARGET_TLS), p1.out_zone(TARGET_TLS))
        self.costs: list[float] = []
        self.choices: list[dict] = []
        self.log = Counter()

    def record_cost(self, conn) -> None:
        zin, zout = self.zones
        self.costs.append(float(sum(conn.edge.getLastStepHaltingNumber(e) for e in zin)) + p1.BETA * float(sum(conn.edge.getLastStepHaltingNumber(e) for e in zout)))

    def pick(self, x: np.ndarray, allowed: list[int], step: int) -> int:
        if self.mode == "sample":
            got = t.pick(self.net, x, allowed, "PPO", self.settings, 0, self.rng)
            self.choices.append({"step": int(step), "observation": x, "mode": int(got["action"]), "mask": t.mask_array(allowed), "log_prob": got["log_prob"]})
            action = int(got["action"])
        else:
            action = int(nn.green_choice(self.net, x, allowed))
        self.log["planned"] += 1
        return action

    def rewards(self) -> list[float]:
        c = self.costs
        if not c:
            return []
        return [-v * 5.0 / p1.REWARD_SCALE for v in [*c[1:], c[-1]]]


class P3Seat(n12.NetSeat):
    """12개 지도 '단순 제어' 자리. 판단마다 ① 204822 시간표 대조 ② TM4 관측 ③ 석천사거리 비용 ④ 이웃 11곳 판단 ⑤ 석천사거리 선택(PPO 또는 점검용 NR1)."""
    agents: p1.Agents | None = None
    seok: Seok | None = None

    def _setup(self, env) -> None:
        super()._setup(env)
        self.agents.attach(self.policy.core)

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        self.agents.controls[h0.REFERENCE].compare(raw, now, self.record)
        policy = self.policy
        core = policy.core
        core.observe(env)
        x = policy.features(env, self.feature.sensed(env), core)
        step = self.agents.step
        self.seok.record_cost(raw)
        if self.agents.act(raw, now, x):
            x = policy.features(env, self.feature.sensed(env), core)
        allowed = [int(a) for a in allowed]
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            return allowed[0]
        if self.seok.mode == "nr1":
            return policy.pick(x, allowed)
        return self.seok.pick(x, allowed, step)


def run_one(job: dict, run_dir: Path, agents: p1.Agents, seok: Seok, labels: dict) -> dict:
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record: Counter = Counter()
    policy = p1.c2.driver_policy(job) if seok.mode == "nr1" else nn.NNPolicy("P", seok.net, "NETP3")
    with n12.seated(n12.seat_class(P3Seat, {**job, "name": "N5"}, labels, record, policy=policy, agents=agents, seok=seok)), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "agents": agents.summary(), "seok": {**seok.log, "reward_sum": float(sum(seok.rewards())), "decisions": len(seok.choices)}}


def neighbors(date: str) -> list[str]:
    return h0.neighbor_ids(date)


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETP3 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETP3 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def seok_scale() -> dict:
    tune = w.read(t.CONFIG)["input"]
    if len(tune["mean"]) != SEOK_SIZE:
        raise ValueError("TUNE 입력 눈금 크기가 석천사거리 입력과 다릅니다.")
    return {"mean": tune["mean"], "std": tune["std"], "source": tune.get("scale_from")}


def make_config(neth0_root: Path | None, netr2_root: Path | None) -> dict:
    rows = x2.data_windows()
    dates = sorted({r["date"] for r in rows})
    targets = neighbors(dates[0])
    for d in dates:
        if neighbors(d) != targets:
            raise ValueError(f"날짜마다 이웃 목록이 다릅니다: {d}")
    neigh = p1.input_scale(targets, neth0_root, netr2_root)
    seok = seok_scale()
    nn12cfg = n12.config()
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 308절, results/explore/netp3_20261113/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "targets": targets,
           "dates": {"train": dates, "screen": list(x2.SCREEN_DATES), "validation": list(n12.DATES)}, "train_windows": [[r["date"], int(r["hour"])] for r in rows],
           "cells": {NAME: {"algo": "PPO_DUAL", "network": [64, 64], "settings": dict(t.PPO)}}, "training": TRAINING,
           "input": {"mean": {"seok": seok["mean"], "neigh": neigh["mean"]}, "std": {"seok": seok["std"], "neigh": neigh["std"]}, "source": {"seok": seok["source"], "neigh": neigh["source"]}},
           "reward": {"beta": p1.BETA, "scale": p1.REWARD_SCALE, "step_s": 5}, "screen_windows": r1.screen_windows(), "screen_seed": r1.SCREEN_SEED, "screen_clip_s": p1.SCREEN_CLIP_S,
           "rules": RULES, "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리와 이웃 11곳 모두 빈 신경망 PPO(교차로별 보상)."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "targets": targets, "neigh_input": neigh["source"], "seok_input": seok["source"]}


# ----------------------------------------------------------------------------- 학습
def scenario_maker(cfg: dict, models: dict, stacks: dict):
    windows = [tuple(x) for x in cfg["train_windows"]]

    def scenario_for(seed: int, episode: int) -> dict:
        rng = random.Random(ac.seed32("NETP3_SCENARIO", seed, episode))
        date, hour = windows[rng.randrange(len(windows))]
        return {"date": date, "period": f"{hour:02d}00", "hour": hour, "tag": f"NP3_{seed}e{episode}", "eval_seed": ac.seed32("NETP3_SUMO", seed, episode) % 100000 + 1000,
                "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t_)] for d, t_ in stacks[seed]]}
    return scenario_for


def episode_worker(job: dict) -> dict:
    started = time.monotonic()
    work = Path(job["work"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        s = job["situation"]
        net = dual_from_bytes(job["net"], job["network"])
        origin = float(int(s["hour"]) * 3600 - nr.WARMUP_S)
        agents = p1.Agents(job["targets"], s["date"], origin, job["labels"], net.neigh, "sample", job["rng_seed"])
        seok = Seok(net.seok, "sample", job["rng_seed"] + 1, job["settings"])
        extra = run_one(s, work, agents, seok, job["labels"])
        m = w.read(work / "metrics.json")
        lines = [{"choices": agents.choices[tls], "rewards": agents.rewards(tls)} for tls in agents.targets if agents.choices[tls]]
        mine = {"choices": seok.choices, "rewards": seok.rewards()}
        metrics = {"mean_delay_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "vehicles": m["network"]["vehicles"], "collisions_total": m.get("collisions_total", 0),
                   "decisions": len(seok.choices) + sum(len(a["choices"]) for a in lines), "seok_decisions": len(seok.choices), "seok_reward_sum": float(sum(mine["rewards"])),
                   "shifted": sum(v.get("shifted", 0) for v in extra["agents"]["per_target"].values()), "seconds": m.get("seconds")}
        return {"ok": True, "status": "ok", "errors": [], "metrics": metrics, "choices": [*seok.choices, *(c for a in lines for c in a["choices"])], "agents": lines, "seok": mine,
                "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "status": "error", "errors": [f"{type(error).__name__}: {error}"], "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


class TargetWorker:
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


def eval_job_worker(job: dict) -> dict:
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        net = load_dual(Path(job["ppo_dir"]))
        origin = float(int(job["hour"]) * 3600 - nr.WARMUP_S)
        agents = p1.Agents(job["targets"], job["date"], origin, job["labels"], net.neigh, "greedy", ac.seed32("NETP3_EVAL", job["tag"]))
        seok = Seok(net.seok, "greedy", 0)
        extra = run_one(job, work, agents, seok, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, "stats": extra["stats"]}
        metrics["netp1"] = extra["agents"]
        metrics["netp3"] = {"seok": extra["seok"]}
        target.mkdir(parents=True, exist_ok=True)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def stage_jobs(stage: str, cfg: dict, n3_root: Path, netr1_root: Path, out: Path, work: Path, names: list[str] | None = None) -> list[dict]:
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    code = code_fingerprint()
    if stage == "screen":
        windows, seeds, names = cfg["screen_windows"], [cfg["screen_seed"]], p1.candidates(cfg)
    else:
        windows, seeds = cfg["evaluation"]["windows"], cfg["evaluation"]["seeds"]
    jobs = []
    for name in names:
        dirs = p1.mark_dirs(out, name, cfg["training"]["seeds"])
        for job in p1.eval_jobs(name, models, stacks, dirs, windows, seeds, Path(out) / stage, Path(work) / stage, code, labels):
            jobs.append({**job, "targets": cfg["targets"]})
    return jobs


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


def collect_report(root: Path, netr1_root: Path, cfg: dict) -> dict:
    report = p1.collect_report(root, netr1_root, {**cfg, "rules": cfg["rules"]})
    return {**report, "experiment": EXPERIMENT}


def render(report: dict) -> str:
    return p1.render(report).replace("# NETP1 — 방법 2(교차로별 보상 PPO", "# NETP3 — 방법 3(12곳 모두 PPO, 교차로별 보상").replace("NETP1 — 아직", "NETP3 — 아직")


# ----------------------------------------------------------------------------- 맥 점검
def smoke(n3_root: Path, netr1_root: Path, work: Path, episodes: int = 2) -> dict:
    """(1) 석천사거리 NR1 + 이웃 0초 = NN3MAP 경로(NETH0 '10곳 0초' 자리와 같은 값) (2) 작은 학습 몇 판 + 갱신 한 번. 값은 판정 아님."""
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    n12.prepare_caches()
    cfg = config()
    targets = cfg["targets"]
    scale = {k: cfg["input"][k] for k in ("mean", "std")}
    learner = DualPPO(42, [64, 64], scale, {**t.PPO, "episodes_per_update": episodes, "critic_warmup_updates": 0})
    make = scenario_maker(cfg, models, stacks)
    jobs = [{"situation": make(42, e), "work": str(work / f"e{e}"), "net": t.net_bytes(learner.net), "network": [64, 64], "scale": scale, "rng_seed": 7 + e, "settings": learner.settings, "targets": targets, "labels": labels}
            for e in range(episodes)]
    with n12.pool_of(max(1, episodes)) as pool:
        results = list(pool.map(episode_worker, jobs))
    out = {"episodes": [{k: r.get(k) for k in ("ok", "errors", "metrics", "seconds")} for r in results]}
    good = [r for r in results if r["ok"]]
    if good:
        info = learner.absorb(good)
        out["learn"] = {"seok": {k: info["seok"].get(k) for k in ("decisions", "actor_updated", "approx_kl", "explained_variance")}, "neigh": {k: info["neigh"].get(k) for k in ("decisions", "actor_updated", "approx_kl", "explained_variance")}}
        out["seok_reward_per_step"] = float(np.mean([x for r in good for x in r["seok"]["rewards"]]))
        out["neigh_reward_per_step"] = float(np.mean([x for r in good for a in r["agents"] for x in a["rewards"]]))
    s = jobs[0]["situation"]
    try:
        agents = p1.Agents(targets, s["date"], float(int(s["hour"]) * 3600 - nr.WARMUP_S), labels, None, "zero", 1)
        (work / "nr1").mkdir(parents=True, exist_ok=True)
        extra = run_one(s, work / "nr1", agents, Seok(None, "nr1", 0), labels)
        m = w.read(work / "nr1" / "metrics.json")
        out["nr1_zero"] = {"network": m["network"]["mean_delay_s"], "timetable_mismatch": extra["stats"].get("timetable_mismatch")}
    finally:
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT
    import explore_neth0 as m0
    same = m0.run_seat(s, work / "neth0_zero", labels, m0.config()["targets"])
    out["nr1_zero_equals_neth0"] = bool(same["ok"] and p1.nm_same(same["metrics"], m))
    out["ok"] = bool(good and len(good) == len(results) and out["nr1_zero_equals_neth0"])
    s2e._write(work / "smoke.json", w.plain(out))
    return out


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("--neth0")
    p.add_argument("--netr2")
    p = sub.add_parser("smoke")
    for name in ("n3", "netr1", "work"):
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
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(Path(args.neth0) if args.neth0 else None, Path(args.netr2) if args.netr2 else None), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "smoke":
        got = smoke(Path(args.n3), Path(args.netr1), Path(args.work), args.episodes)
        print(json.dumps(w.plain(got), ensure_ascii=False, indent=1))
        return 0 if got["ok"] else 1
    cfg = config()
    if args.cmd == "train":
        p1.freeze_record(Path(args.out) / "experiment.json", code_record(), EARLIER_RECORDS)
        print(json.dumps(train(args.seed, Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), cfg), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "evaluate":
        names = None
        if args.stage == "final":
            names = [p1.selection(cfg, Path(args.out), Path(args.netr1))["winner"]]
        ok = run_stage(args.stage, stage_jobs(args.stage, cfg, Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), names), Path(args.out), args.shard, args.shards, args.workers)
        return 0 if ok else 1
    report = collect_report(Path(args.root), Path(args.netr1), cfg)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
