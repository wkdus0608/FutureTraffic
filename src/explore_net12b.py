"""[추가 탐색] NET12B — 이웃 11곳이 실제 신호에서 출발해 확실할 때만 바꾼다(사전 등록 results/explore/net12b_20261109/사전등록.md).

NET12A(explore_net12.py)와 같은 자리·같은 학습기·같은 보상이다. 다른 점은 셋이다.
1. 5초마다 '지금 실제 신호표라면 유지인가 다음인가'(기준 행동)를 입력에 넣고, 신경망 출력에 2.94 × 기준 표시를 더한다(학습 전 = 기준).
2. 녹색 길이 범위를 그날 실제 최소~최대로 넓혀 기준을 따라갈 수 있게 한다.
3. 기준만 따르는 이웃(ANCHOR)을 함께 재 강화학습의 몫을 가른다.
NET12A 코드·결과와 평가 코드는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_net12b.py make-config
  python src/explore_net12b.py check --n3 <Drive>/explore_nn3 --out <dir> --work /content/nbc
  python src/explore_net12b.py train --seed 42 --n3 <…> --out <Drive>/explore_net12b --work /content/nbt
  python src/explore_net12b.py evaluate --n3 <…> --out <…> --work /content/nbe --workers 8
  python src/explore_net12b.py judge --root <…> --net12a <Drive>/explore_net12 --nn12 <Drive>/explore_nn12 --joint2 <Drive>/explore_joint2 --out <…/judge>
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_net12 as a12  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_nn3r3 as r3  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NET12B_V1"
CONFIG = ROOT / "config/explore_net12b_v1.json"
PREREG = ROOT / "results/explore/net12b_20261109/사전등록.md"
SOURCES = ("src/explore_net12b.py", "config/explore_net12b_v1.json", "results/explore/net12b_20261109/사전등록.md", *a12.SOURCES)
NAME, ANCHOR, BASELINE = "NET12B", "ANCHOR", "R3W"
ANCHOR_BIAS = math.log(19.0)              # 학습 점수 0이면 기준 행동 확률 95%
ANCHOR_COLS = (27, 28)                    # 입력의 기준 유지·기준 다음 칸
EXTRA = 4
TABLE_LAG_S = n12.TABLE_READ_LAG_S       # SUMO가 t초에 보여 주는 이웃 상태는 표의 t − 1초 칸이다(맥 점검: 늦춤 0초 6.3%, 1초 0%, 2초 5.2% 어긋남, 294절)


def input_size(count: int) -> int:
    return a12.input_size(count) + EXTRA


# ----------------------------------------------------------------------------- 신호표(순수 계산)
def full_bounds(phases: list[tuple[int, str]]) -> dict:
    """NET12A의 bounds와 같되 녹색 길이 범위를 그날 실제 최소~최대로 둔다."""
    b = a12.bounds(phases)
    durations: dict[str, list[int]] = {}
    for d, s_ in phases:
        if "y" not in s_:
            durations.setdefault(s_, []).append(d)
    b["min"] = [float(min(durations[g])) for g in b["greens"]]
    b["max"] = [float(max(durations[g])) for g in b["greens"]]
    return b


def per_second(phases: list[tuple[int, str]]) -> list[str]:
    return [s_ for d, s_ in phases for _ in range(d)]


def target_green(state: str, b: dict) -> int | None:
    """실제 상태 → 목표 녹색(녹색이면 그 녹색, 황색이면 다음 녹색). 둘 다 아니면 None."""
    if state in b["greens"]:
        return b["greens"].index(state)
    if state in b["yellows"]:
        return (b["yellows"].index(state) + 1) % a12.GREENS
    return None


def remaining_green(table: list[str], second: int, limit: int = 300) -> int:
    """실제 신호가 지금 상태를 몇 초 더 유지하나(최대 limit)."""
    if not 0 <= second < len(table):
        return 0
    s0, k = table[second], 0
    while k < limit and second + k + 1 < len(table) and table[second + k + 1] == s0:
        k += 1
    return k


# ----------------------------------------------------------------------------- 신경망
class AnchoredNet(t.TuneNet):
    """출력 = 학습 점수 + 2.94 × 기준 표시(입력 27·28칸 → 출력 0·1). 매개변수는 TuneNet과 같다(기준 덧셈에는 학습되는 값이 없다)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        bias = torch.zeros_like(out)
        bias[..., 0] = x[..., ANCHOR_COLS[0]] * ANCHOR_BIAS
        bias[..., 1] = x[..., ANCHOR_COLS[1]] * ANCHOR_BIAS
        return out + bias


def zero_head(net: t.TuneNet) -> t.TuneNet:
    head = net.net[-1]
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return net


def anchored_from_bytes(raw: bytes, hidden, scale: dict) -> AnchoredNet:
    net = AnchoredNet(hidden, scale["mean"], scale["std"], size=len(scale["mean"]))
    net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    net.eval()
    return net


def load_anchored(folder: Path) -> AnchoredNet:
    t.net_identity(folder)
    payload = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=False)
    state = payload["state"]
    net = AnchoredNet(payload["network"], state["mean"], state["std"], size=len(state["mean"]))
    net.load_state_dict(state)
    net.eval()
    return net


class AnchoredPPO(a12.SharedPPO):
    """행위자는 기준을 더한 신경망, 마지막 층 0으로 시작(학습 전 탐욕 = 기준)."""

    def __init__(self, seed: int, hidden, scale: dict, settings: dict):
        super().__init__(seed, hidden, scale, settings)
        torch.manual_seed(int(seed))
        self.actor = zero_head(AnchoredNet(hidden, scale["mean"], scale["std"], size=len(scale["mean"])))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(settings["learning_rate"]), eps=float(settings["adam_eps"]))


t.LEARNERS["PPO_ANCHORED"] = AnchoredPPO


# ----------------------------------------------------------------------------- 이웃
class AnchoredAgent(a12.NeighborAgent):
    def __init__(self, tls: str, index: int, count: int, phases: list[tuple[int, str]], origin_s: int):
        super().__init__(tls, index, count, phases)
        self.b = full_bounds(phases)
        self.table = per_second(phases)
        self.origin_s = int(origin_s)

    def anchor(self, now: float, g: int) -> tuple[int, list[float]]:
        """(기준 행동 0 유지 · 1 다음, 더할 입력 4칸)."""
        second = self.origin_s + int(now) - TABLE_LAG_S
        state = self.table[second] if 0 <= second < len(self.table) else None
        target = target_green(state, self.b) if state is not None else None
        same = target == g
        action = 0 if same or target is None else 1
        rest = remaining_green(self.table, second) if same else 0
        return action, [1.0 if action == 0 else 0.0, 1.0 if action == 1 else 0.0, rest / 60.0, 1.0 if same else 0.0]

    def observe(self, conn, now: float):
        x, choice = super().observe(conn, now)
        g = conn.trafficlight.getPhase(self.tls) // 2
        action, extra = self.anchor(now, g)
        self.last_anchor = action
        return np.asarray([*x, *extra], np.float32), choice


class AnchoredNeighbors(a12.Neighbors):
    """mode = sample | greedy | anchor(기준만) | off. 기준을 벗어난 판단을 센다."""

    def __init__(self, date: str, hour: int, net, mode: str, rng_seed: int, settings: dict | None = None):
        import network_signals as ns
        programs = ns.day_programs(date)[0]
        ids = a12.neighbor_ids(programs)
        origin = int(hour) * 3600 - nr.WARMUP_S
        self.agents = [AnchoredAgent(tls, i, len(ids), programs[tls], origin) for i, tls in enumerate(ids)]
        self.net, self.mode, self.settings = net, mode, settings or {}
        self.rng = random.Random(int(rng_seed))
        self.choices: list[list[dict]] = [[] for _ in self.agents]
        self.costs: list[float] = []
        self.edges = None
        self.step = 0
        self.table_check = Counter()

    def act(self, conn, now: float) -> None:
        self.costs.append(self.cost(conn))
        if self.mode == "off":
            for agent in self.agents:                    # 넘겨받지 않을 때 SUMO 이웃 상태와 기준 표가 맞는지(시각 정렬 점검)
                second = agent.origin_s + int(now) - TABLE_LAG_S
                if 0 <= second < len(agent.table):
                    self.table_check["checked"] += 1
                    self.table_check["mismatch"] += int(conn.trafficlight.getRedYellowGreenState(agent.tls) != agent.table[second])
            self.step += 1
            return
        for k, agent in enumerate(self.agents):
            if not agent.ready:
                agent.takeover(conn, now)
            x, choice = agent.observe(conn, now)
            if not choice:
                if agent.last_anchor == 1 and conn.trafficlight.getPhase(agent.tls) % 2 == 0 and now - agent.green_start < agent.b["min"][conn.trafficlight.getPhase(agent.tls) // 2]:
                    agent.log["anchor_blocked_by_min"] += 1
                continue
            if self.mode == "anchor":
                a, rec = agent.last_anchor, {}
            elif self.mode == "sample":
                got = t.pick(self.net, x, [0, 1], "PPO", self.settings, 0, self.rng)
                a, rec = int(got["action"]), {k2: v for k2, v in got.items() if k2 != "action"}
            else:
                a, rec = nn.green_choice(self.net, x, [0, 1]), {}
            agent.log["decisions"] += 1
            agent.log["off_anchor"] += int(a != agent.last_anchor)
            self.choices[k].append({"step": self.step, "observation": x, "mode": a, "mask": t.mask_array([0, 1]), **rec})
            if a == 1:
                agent.next_green(conn, now)
        self.step += 1

    def summary(self) -> dict:
        return {**super().summary(), "table_check": dict(self.table_check)}


class Seat(a12.NeighborSeat):
    pass


def run_one(job: dict, run_dir: Path, neighbors, labels: dict) -> dict:
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    a12.ej.install_metrics()
    record: Counter = Counter()
    policy = a12.driver(job)
    with n12.seated(n12.seat_class(Seat, {**job, "name": "N5"}, labels, record, policy=policy, neighbors=neighbors)), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "neighbors": neighbors.summary()}


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NET12B 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("net12a_config_sha256", a12.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NET12B 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def make_config() -> dict:
    base = a12.config()
    size = input_size(len(base["neighbors"]))
    cfg = {**{k: base[k] for k in ("neighbors", "dates", "train_windows", "training", "reward", "curve", "evaluation", "fingerprints")}, "experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 293·294절, results/explore/net12b_20261109/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "net12a_config_sha256": w.file_hash(a12.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "input_size": size, "anchor_bias": ANCHOR_BIAS, "anchor_cols": list(ANCHOR_COLS), "bounds": "그날 실제 녹색 길이 최소~최대",
           "cells": {NAME: {"algo": "PPO", "network": [64, 64], "settings": base["cells"]["NET12A"]["settings"]}}, "input": {"mean": [0.0] * size, "std": [1.0] * size, "note": "입력은 칸마다 정한 나눗셈으로 맞춘다"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 이웃은 실제 신호를 기준으로 강화학습, 석천사거리는 라운드 3 정책(학습 없음)."}
    if ANCHOR_COLS != (a12.input_size(len(base["neighbors"])), a12.input_size(len(base["neighbors"])) + 1):
        raise ValueError("기준 칸 위치가 입력과 다릅니다.")
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "input_size": size}


# ----------------------------------------------------------------------------- 학습
def episode_worker(job: dict) -> dict:
    started = time.monotonic()
    work = Path(job["work"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        s = job["situation"]
        net = anchored_from_bytes(job["net"], job["network"], job["scale"])
        nb = AnchoredNeighbors(s["date"], s["hour"], net, "sample", job["rng_seed"], job["settings"])
        extra = run_one(s, work, nb, job["labels"])
        m = w.read(work / "metrics.json")
        rewards = nb.rewards()
        agents = [{"choices": ch, "rewards": rewards} for ch in nb.choices if ch]
        bad = int(extra["neighbors"].get("out_of_bounds", 0))
        if bad:
            return {"ok": False, "status": "error", "errors": [f"이웃 녹색 길이가 범위를 벗어남 {bad}번"], "seconds": time.monotonic() - started}
        n = extra["neighbors"]
        metrics = {"mean_delay_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "vehicles": m["network"]["vehicles"], "collisions_total": m.get("collisions_total", 0), "decisions": n.get("decisions", 0), "off_anchor": n.get("off_anchor", 0), "seconds": m.get("seconds")}
        return {"ok": True, "status": "ok", "errors": [], "metrics": metrics, "choices": [c for a in agents for c in a["choices"]], "agents": agents, "rewards": rewards, "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "status": "error", "errors": [f"{type(error).__name__}: {error}"], "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def train(seed: int, n3_root: Path, out: Path, work: Path, cfg: dict, *, executor=None, worker=None, training: dict | None = None, overrides: dict | None = None) -> dict:
    models, stacks = a12.drivers(n3_root)
    run_cfg = {**cfg, "cells": {NAME: {**cfg["cells"][NAME], "algo": "PPO_ANCHORED"}}, "dates": {"train": cfg["dates"]["train"]}}
    return t.train(NAME, seed, Path(out) / "train", Path(work), run_cfg, executor=executor, worker=a12.LabelWorker(n12.config()["neighbor_labels"], worker or episode_worker), training=training, overrides=overrides, situation_of=a12.scenario_maker(cfg, models, stacks))


# ----------------------------------------------------------------------------- 평가
def eval_job_worker(job: dict) -> dict:
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        net = load_anchored(Path(job["neighbor_dir"])) if job["mode"] == "greedy" else None
        nb = AnchoredNeighbors(job["date"], job["hour"], net, job["mode"], ac.seed32("NET12B_EVAL", job["tag"]))
        extra = run_one(job, work, nb, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, **extra}
        target.mkdir(parents=True, exist_ok=True)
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
    jobs = a12.eval_jobs(name, mode, n3_root, out, work, neighbor_dirs, nn12cfg, windows, seeds)
    code = code_fingerprint()
    return [{**j, "code": code} for j in jobs]


def evaluate(n3_root: Path, root: Path, work: Path, workers: int, cfg: dict) -> dict:
    root = Path(root)
    s2e._freeze(root / NAME / "experiment.json", code_record())
    nn12cfg = n12.config()
    jobs = eval_jobs(NAME, "greedy", n3_root, root, work, a12.final_dirs(root, cfg), nn12cfg)
    jobs += eval_jobs(ANCHOR, "anchor", n3_root, root, work, None, nn12cfg)
    curve_windows = [[cfg["curve"]["date"], h] for h in cfg["curve"]["hours"]]
    for mark in cfg["training"]["marks"]:
        jobs += eval_jobs(f"{NAME}_e{mark}", "greedy", n3_root, root, work, a12.final_dirs(root, cfg, f"e{mark}"), nn12cfg, windows=curve_windows, seeds=[cfg["curve"]["seed"]])
    n12.prepare_caches()
    return a12.run_jobs(jobs, workers, root / NAME, worker=eval_job_worker)


# ----------------------------------------------------------------------------- 판정
def collect_report(root: Path, net12a: Path, nn12_root: Path, joint2: Path, cfg: dict) -> dict:
    root = Path(root)
    nn12cfg = n12.config()
    expected = len(nn12cfg["windows"]) * len(nn12cfg["seeds"])
    data = {NAME: n12.read_many(n12.policy_paths(NAME, nn12cfg, root)), ANCHOR: n12.read_many(n12.policy_paths(ANCHOR, nn12cfg, root)), BASELINE: n12.read_many(n12.policy_paths(BASELINE, nn12cfg, Path(net12a)))}
    missing = {k: expected - len(v) for k, v in data.items() if len(v) != expected}
    if missing:
        return {"experiment": EXPERIMENT, "status": "incomplete", "missing": missing}
    data["FIXC"] = n12.read_many(n12.reference_paths("FIXC", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["P2"] = n12.read_many(n12.reference_paths("P2", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["J2"] = n12.read_many(a12.j2_paths(nn12cfg, joint2))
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
    fixed_net = statistics.fmean(n12.network(m) for m in data["FIXC"].values())
    order = ("FIXC", "P2", "J2", "N5", BASELINE, ANCHOR, NAME)
    table = {name: n12.summary_row("FIXC", data[name], fixed, nn12cfg) for name in order}
    for name in order:
        table[name]["network_fixc_pct"] = 100.0 * (fixed_net - table[name]["network_mean_s"]) / fixed_net
        if name in (NAME, ANCHOR):
            rows = list(data[name].values())
            nbs = [m["nn12"]["neighbors"] for m in rows]
            decisions = sum(n.get("decisions", 0) for n in nbs)
            table[name].update(neighbor_decisions_per_run=decisions / len(rows), neighbor_switches_per_run=statistics.fmean(n.get("switches", 0) for n in nbs), off_anchor_share=sum(n.get("off_anchor", 0) for n in nbs) / max(decisions, 1),
                               out_of_bounds=sum(n.get("out_of_bounds", 0) for n in nbs), anchor_blocked_by_min=sum(n.get("anchor_blocked_by_min", 0) for n in nbs), timetable_mismatch=sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in rows),
                               timetable_checked=sum(m["nn12"]["stats"].get("timetable_checked", 0) for m in rows), seconds_per_run=statistics.fmean(m["nn12"]["job_seconds"] for m in rows),
                               per_model={str(s): statistics.fmean(n12.network(m) for m in rows if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in rows})})
    seg = {name: n12.per_window(data[name], n12.segment) for name in order}
    net = {name: n12.per_window(data[name], n12.network) for name in order}
    via = {name: n12.per_window(data[name], lambda m: m["via_204822"]["mean_delay_s"]) for name in order}
    comparisons = [(NAME, BASELINE), (NAME, ANCHOR), (ANCHOR, BASELINE), (NAME, "FIXC"), (NAME, "J2"), (NAME, "N5"), (BASELINE, "FIXC")]
    pairs = {f"{a}-{b}": {"network": n12.paired(net[a], net[b]), "segment": n12.paired(seg[a], seg[b]), "via_204822": n12.paired(via[a], via[b])} for a, b in comparisons}
    bands = {label: {f"{a}_vs_{b}": statistics.fmean(net[b][x] - net[a][x] for x in net["FIXC"] if int(x.split("_")[1]) in hours) for a, b in ((NAME, BASELINE), (NAME, ANCHOR), (NAME, "FIXC"))} for label, hours in n12.BANDS.items()}
    curve = {}
    for mark in cfg["training"]["marks"]:
        rows = n12.read_many({(f"{cfg['curve']['date']}_{h:02d}", cfg["curve"]["seed"]): root / f"{NAME}_e{mark}" / "runs" / n12.run_tag(cfg["curve"]["date"], h, cfg["curve"]["seed"]) / "metrics.json" for h in cfg["curve"]["hours"]})
        curve[str(mark)] = statistics.fmean(n12.network(m) for m in rows.values()) if len(rows) == len(cfg["curve"]["hours"]) else None
    curve[str(cfg["training"]["episodes"])] = statistics.fmean(n12.network(data[NAME][(f"{cfg['curve']['date']}_{h:02d}", cfg["curve"]["seed"])]) for h in cfg["curve"]["hours"])
    reading = {"network_vs_r3w": nm.word_of(pairs[f"{NAME}-{BASELINE}"]["network"]), "network_vs_anchor": nm.word_of(pairs[f"{NAME}-{ANCHOR}"]["network"]), "anchor_vs_r3w": nm.word_of(pairs[f"{ANCHOR}-{BASELINE}"]["network"])}
    return {"experiment": EXPERIMENT, "status": "done", "table": table, "pairs": pairs, "bands": bands, "curve": curve, "reading": reading, "updated_unix": time.time()}


NAMES = {**a12.NAMES, ANCHOR: "ANCHOR(R3W + 이웃이 실제 신호표만 따라감)", NAME: "NET12B(R3W + 이웃 실제 신호 출발 PPO)"}


def render(report: dict) -> str:
    if report["status"] != "done":
        return f"# NET12B — 아직 끝나지 않았습니다\n\n남은 판: {json.dumps(report['missing'], ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    lines = ["# NET12B — 12개 교차로: 이웃이 실제 신호에서 출발해 확실할 때만 바꿈(검증 2일 46조각 × seed 5개)", "", "| 제어 | 도로망 지연 | 고정신호 대비 | 구간 지연 | 이웃 지나는 차 | 300초 초과(도로망, 판당) | 못 들어온 차(판당) | 충돌(석천/전체) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["table"].items():
        lines.append(f"| {NAMES[name]} | {r['network_mean_s']:.2f} | {-r['network_fixc_pct']:+.1f}% | {r['weighted_delay_s']:.2f} | {r['via_204822_mean_s']:.2f} | {r['network_long_per_run']:.1f} | {r['not_inserted_per_run']:.1f} | {r['collisions_204820']}/{r['collisions_total']} |")
    lines += ["", "조각 짝 비교(46조각, +면 앞쪽이 짧음)", "", "| 비교 | 도로망 [t95] | 앞선 조각 | 구간 [t95] | 이웃 지나는 차 |", "|---|---|---:|---|---:|"]
    for key, p in report["pairs"].items():
        n_, s_ = p["network"], p["segment"]
        lines.append(f"| {key.replace('-', ' − ')} | {f(n_['mean'])} [{f(n_['t95'][0])}, {f(n_['t95'][1])}] | {n_['positive']}/{n_['n']} | {f(s_['mean'])} [{f(s_['t95'][0])}, {f(s_['t95'][1])}] | {f(p['via_204822']['mean'])} |")
    keys = list(next(iter(report["bands"].values())))
    lines += ["", "| 시간대 | " + " | ".join(k.replace("_vs_", " − ") + " 도로망" for k in keys) + " |", "|---|" + "---:|" * len(keys)]
    for label, b in report["bands"].items():
        lines.append(f"| {label} | " + " | ".join(f(b[k]) for k in keys) + " |")
    for name in (ANCHOR, NAME):
        r = report["table"][name]
        lines.append(f"\n{name}: 이웃 판단 판당 {r['neighbor_decisions_per_run']:.0f}, 기준을 벗어난 판단 {r['off_anchor_share']:.1%}, 바꿈 {r['neighbor_switches_per_run']:.0f}, 최소 길이에 막힌 기준 {r['anchor_blocked_by_min']}, 범위 밖 녹색 {r['out_of_bounds']}, 석천사거리 시간표 어긋남 {r['timetable_mismatch']}/{r['timetable_checked']}, 판당 {r['seconds_per_run']:.0f}초, 모델별 도로망 {r['per_model']}.")
    g = report["reading"]
    lines += ["", f"학습 곡선(0928 조각 3개, 도로망): {report['curve']}", "", f"**읽기:** NET12B − R3W {g['network_vs_r3w']}, NET12B − ANCHOR {g['network_vs_anchor']}, ANCHOR − R3W {g['anchor_vs_r3w']}.", "", "- 12개 지도 검증 2일 개발 평가다. 보상은 근사이고 평가는 차량별 실제 지연이다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 점검
def check(n3_root: Path, out: Path, work: Path, cfg: dict) -> dict:
    """(1) 지문 (2) 넘겨받지 않은 판: SUMO 이웃 상태 = 기준 표 (3) 기준만 따른 판: 벗어난 판단 0·범위 밖 0 (4) 작은 학습 2판."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    nn12cfg = n12.config()
    models, stacks = a12.drivers(n3_root)
    date, hour = nn12cfg["windows"][0]
    job = {"date": date, "hour": hour, "eval_seed": 42, "model_dir": str(models[42]), "n5_identity": nn.model_identity(models[42]), "stack": [[str(d), float(t_)] for d, t_ in stacks[42]]}
    runs = {}
    for mode in ("off", "anchor"):
        started = time.monotonic()
        nb = AnchoredNeighbors(date, hour, None, mode, 7)
        extra = run_one(job, work / mode, nb, nn12cfg["neighbor_labels"])
        m = w.read(work / mode / "metrics.json")
        s = extra["neighbors"]
        runs[mode] = {"network_s": m["network"]["mean_delay_s"], "segment_s": m["window_204820"]["mean_delay_s"], "takeovers": s.get("takeover", 0), "decisions": s.get("decisions", 0), "off_anchor": s.get("off_anchor", 0), "switches": s.get("switches", 0),
                      "out_of_bounds": s.get("out_of_bounds", 0), "anchor_blocked_by_min": s.get("anchor_blocked_by_min", 0), "table_check": s.get("table_check", {}), "timetable_mismatch": extra["stats"].get("timetable_mismatch", 0), "rewards": len(nb.rewards()), "steps": nb.step, "seconds": time.monotonic() - started}
    status = train(42, n3_root, work / "small", work / "episodes", cfg, training={"episodes": 2, "marks": [], "parallel_episodes": 2}, overrides={"episodes_per_update": 2, "critic_warmup_updates": 1})
    off, anc = runs["off"], runs["anchor"]
    tc = off["table_check"]
    report = {"runs": runs, "train": {k: status[k] for k in ("finished", "episodes", "decisions", "discarded", "recent_delay_s", "cpu_hours")}, "last": status["last"], "table_mismatch_share": tc.get("mismatch", 0) / max(tc.get("checked", 1), 1)}
    report["ok"] = bool(report["table_mismatch_share"] < 0.01 and anc["takeovers"] == len(cfg["neighbors"]) and anc["decisions"] > 0 and anc["off_anchor"] == 0 and anc["out_of_bounds"] == 0 and anc["rewards"] == anc["steps"] and report["train"]["finished"] and report["train"]["decisions"] > 0)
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
    p = sub.add_parser("evaluate")
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "net12a", "nn12", "joint2", "out"):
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
    report = collect_report(Path(args.root), Path(args.net12a), Path(args.nn12), Path(args.joint2), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
