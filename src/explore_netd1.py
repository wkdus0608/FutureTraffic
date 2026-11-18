"""[추가 탐색] NETD1 — 1단계: 이웃 11곳이 함께 쓰는 학생 신경망 + DAgger식 흉내(선생님 ALL10)(사전 등록 results/explore/netd1_20261118/사전등록.md).

석천사거리는 NR1(학습 없음). 이웃 11곳은 NETH1 ALL10과 같은 조정 규칙(±10초, 다음 녹색이 돌려받아 주기 유지).
  D0  선생님(ALL10)이 운전한 253판의 판단 지점 → S0(CE·CW)
  Dk  S(k−1)-CW 학생이 11곳을 운전하고 선생님은 이름표(모든 허용 조정의 비용)만 → D0..Dk로 Sk (k = 1·2·3)
후보 8개(S0~S3 × CE·CW)를 거르기 2일에서 ALL10과 견줘 하나를 고르고, 검증 2일 230판에서 저장 NR1·ALL10과 짝 비교한다.
실행 때는 신경망만 쓴다(선생님은 학습 자료의 이름표에만). 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netd1.py make-config
  python src/explore_netd1.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --neth1 <Drive>/explore_neth1 --out <dir> --work <dir> [--stored] --workers 8
  python src/explore_netd1.py run --n3 <…> --netr1 <…> --out <Drive>/explore_netd1 --work /content/nd1 --shard 0 --shards 4 --workers 8
  python src/explore_netd1.py judge --root <…> --netr1 <…> --neth1 <…> [--neth2 <…>] --out <…/judge>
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_neth1 as nh1  # noqa: E402
import explore_neth2 as n2  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr1 as r1  # noqa: E402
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

EXPERIMENT = "NETD1_V1"
CONFIG = ROOT / "config/explore_netd1_v1.json"
PREREG = ROOT / "results/explore/netd1_20261118/사전등록.md"
SOURCES = ("src/explore_netd1.py", "config/explore_netd1_v1.json", "results/explore/netd1_20261118/사전등록.md", *n2.SOURCES)
REFERENCE = h0.REFERENCE                                   # "204822"
RULE = "ALL10"
TARGETS = ("201292", "201293", "201300", "201301", "201305", "201306", "201329", "201330", "204822", "204920", "cluster_204796_205202")
BINS_M = (75.0, 150.0, 225.0)                              # 정지선까지 거리 칸: 0~75·75~150·150~225·225 m 이상
DETAIL = 4 * (len(BINS_M) + 1)                             # 접근로 4개 × 4칸
INPUT_SIZE = c2.INPUT_SIZE + DETAIL + len(TARGETS)         # 120 + 27 + 16 + 11 = 174
KIND = "netd1-shared-v1"
LOSSES = ("CE", "CW")
DRIVER_LOSS = "CW"                                         # D1~D3을 운전하는 학생
ITERATIONS = 4                                             # S0~S3
TERMINAL_S = m1.TERMINAL_S                                 # 75초
FLIP_TERMINALS = (25.0, 150.0)
TRAINING = {"seeds": [42, 43, 44], "network": [64, 64], "batch_size": 256, "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": 20, "grad_clip": 10.0, "weight_clip": [0.1, 10.0]}
RULES = {"adopt_gain_s": 0.2, "screen_clip_s": 5.0}
FIXED_NETWORK_S = nh1.FIXED_NETWORK_S                      # 93.97초(299절), 고정신호 대비 %는 단순 계산
UNSTABLE = nh1.UNSTABLE                                    # "20220928_08"
CHECK = {"window": ["20220928", 8], "seed": 42, "data_window": "20220811_08"}
EARLIER: tuple[str, ...] = ()


def candidates() -> list[str]:
    return [f"S{k}_{loss}" for k in range(ITERATIONS) for loss in LOSSES]


# ----------------------------------------------------------------------------- 선생님(NETH1 ALL10, 비용 두 항을 따로 남김)
def plan_parts(q0: list[float], arrivals: list[list[float]], line: list[tuple[str, float]], now: float, rates_of) -> tuple[float, float]:
    """m1.plan_cost와 같은 굴림. (대기 합, 끝 줄)을 돌려준다. 비용 = 대기 합 + TERMINAL_S × 끝 줄(같은 부동소수 연산)."""
    q, cost = tuple(q0), 0.0
    for i, (state, start) in enumerate(line):
        rate, eff = m1.service(state, start, now + i, rates_of)
        q2 = ep.step_queue(q, arrivals[i], rate, eff)
        cost += (sum(q) + sum(q2)) / 2.0
        q = q2
    return cost, sum(q)


def total_of(parts: tuple[float, float], terminal: float = TERMINAL_S) -> float:
    return parts[0] + terminal * parts[1]


class PartsTeacher(nh1.WideTeacher):
    """NETH1 WideTeacher(= ALL10 선생님)와 같은 선택. 비용 두 항을 last_parts에 남긴다."""

    last_parts: dict[int, tuple[float, float]] | None = None

    def choose(self, conn, now: float, d, durations: list[float], states: list[str]):
        started = time.perf_counter()
        lay = self.lay
        q0, arrivals = self._scan(conn, now, count=True)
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
        for (approach, m), r in ep.entry_rates(self._entries, now, self._first).items():
            for k in range(math.ceil(lay["travel"][approach]), m1.HORIZON_S):
                arrivals[k][m] += r
        parts = {int(s): plan_parts(q0, arrivals, nh1.line_x(d, int(s), durations, states, m1.HORIZON_S), now, self.rates_of) for s in d.options}
        costs = {s: total_of(p) for s, p in parts.items()}
        s = m1.best_shift(costs)
        self.last_parts = parts
        took = time.perf_counter() - started
        self.log["decisions"] += 1
        self.log["seconds"] += took
        self.log["max_ms"] = max(self.log["max_ms"], int(took * 1000))
        return s, costs


# ----------------------------------------------------------------------------- 학생 입력·신경망
def bin_of(dist: float) -> int:
    return sum(dist >= b for b in BINS_M)


class ApproachBins:
    """접근로 4개 × 정지선까지 거리 4칸: 그 곳 300 m 감지 구간에서 움직이는 차 수 ÷ 10(멈춘 차는 27칸에 이미 있음)."""

    def __init__(self, tls: str):
        lay, net = h0.tls_layout(tls), h0._net()
        self.edges = [[(e, float(lay["zone"][e][1]), float(net.getEdge(e).getLength())) for e in lay["zone_of"][a]] for a in lay["approaches"]]

    def __call__(self, conn) -> list[float]:
        out = []
        for edges in self.edges:
            c = [0.0] * (len(BINS_M) + 1)
            for e, off, length in edges:
                for v in conn.edge.getLastStepVehicleIDs(e):
                    if conn.vehicle.getSpeed(v) < 0.1:
                        continue
                    c[bin_of(off + max(0.0, length - conn.vehicle.getLanePosition(v)))] += 1.0
            out += [x / 10.0 for x in c]
        return out


def place_onehot(tls: str) -> list[float]:
    return [1.0 if t == tls else 0.0 for t in TARGETS]


def fit(x: np.ndarray, y: np.ndarray, mask: np.ndarray, weight: np.ndarray, seed: int, st: dict) -> m1.ImitNet:
    """무게 있는 교차 엔트로피(무게가 모두 1이면 보통 교차 엔트로피)."""
    torch.manual_seed(int(seed))
    mean, std = nn.scale_of(x)
    net = m1.ImitNet(x.shape[1], mean, std, tuple(st["network"]))
    opt = torch.optim.Adam(net.parameters(), lr=float(st["learning_rate"]), weight_decay=float(st["weight_decay"]))
    rng = np.random.default_rng(int(seed))
    X, Y = torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(np.asarray(y, np.int64))
    M, W = torch.from_numpy(np.asarray(mask, bool)), torch.from_numpy(np.asarray(weight, np.float32))
    b = int(st["batch_size"])
    net.train()
    for _ in range(int(st["epochs"])):
        order = torch.from_numpy(rng.permutation(len(X)))
        for k in range(0, len(order), b):
            i = order[k:k + b]
            logits = net(X[i]).masked_fill(~M[i], -1e9)
            loss = (F.cross_entropy(logits, Y[i], reduction="none") * W[i]).sum() / W[i].sum().clamp_min(1e-9)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(st["grad_clip"]))
            opt.step()
    return net.eval()


def load_student(folder: Path) -> tuple[m1.ImitNet, dict]:
    manifest = w.read(Path(folder) / "manifest.json")
    if manifest.get("kind") != KIND or w.file_hash(Path(folder) / "model.pt") != manifest["model_sha256"] or int(manifest["input_size"]) != INPUT_SIZE:
        raise ValueError(f"NETD1 학생이 아니거나 파일 해시·입력 칸이 다릅니다: {folder}")
    state = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=False)["state"]
    net = m1.ImitNet(INPUT_SIZE, state["mean"], state["std"], tuple(manifest["network"]))
    net.load_state_dict(state)
    return net.eval(), manifest


# ----------------------------------------------------------------------------- 11곳(SUMO에 붙음)
class SharedPlaces:
    """11곳 ALL10 조정기. mode: teacher(선생님 운전) | label(학생 운전, 선생님은 이름표만) | student(학생만) | zero(모두 0초).
    record면 판단 지점(입력·허용·적용·선생님 선택·비용 두 항)을 남긴다. m1.M1Seat가 부르는 attach·act·controls·summary를 갖춘다."""

    def __init__(self, mode: str, date: str, origin_s: float, labels: dict, student: m1.ImitNet | None = None, record: bool = False):
        if mode not in ("teacher", "label", "student", "zero"):
            raise ValueError(f"모르는 방식: {mode}")
        if mode in ("label", "student") and student is None:
            raise ValueError("학생 방식에는 학생 신경망이 필요합니다.")
        self.mode, self.student, self.recording = mode, student, bool(record)
        self.var = nh1.VARIANTS[RULE]
        self.targets = nh1.targets_of(RULE, date)
        if tuple(self.targets) != TARGETS:
            raise ValueError(f"이웃 11곳이 설정과 다릅니다: {self.targets}")
        self.controls, self.sensors, self.bins, self.teachers = {}, {}, {}, {}
        for tls in self.targets:
            if tls == REFERENCE:
                ctl = nh1.WideShift204822(date, origin_s, labels, self.var)
                self.sensors[tls] = c2.LocalSensor(ctl)
            else:
                ctl = nh1.WideShiftX(tls, h0.TlsShift.for_date(tls, date).b, self.var, origin_s)
                self.sensors[tls] = h0.LocalSensorX(tls, ctl, origin_s)
            self.controls[tls] = ctl
            self.bins[tls] = ApproachBins(tls)
        self.points: list[dict] = []
        self.log = Counter()
        self.per = {tls: Counter() for tls in self.targets}

    def attach(self, core, route_file: Path | None) -> None:
        if REFERENCE in self.controls:
            self.controls[REFERENCE].attach(core)
        if self.mode in ("teacher", "label"):
            self.teachers = {tls: PartsTeacher(tls, route_file) for tls in self.targets}

    def features(self, conn, now: float, tls: str, d, x) -> np.ndarray:
        z = np.concatenate([np.asarray(x, np.float32), self.sensors[tls](conn, now, d), np.asarray(self.bins[tls](conn), np.float32), np.asarray(place_onehot(tls), np.float32)]).astype(np.float32)
        if z.shape != (INPUT_SIZE,):
            raise ValueError(f"{tls} 입력 칸 수가 {z.shape}입니다(기대 {INPUT_SIZE}).")
        return z

    def act(self, conn, now: float, x) -> bool:
        changed = False
        for tls in self.targets:
            ctl, teacher = self.controls[tls], self.teachers.get(tls)
            d = ctl.tick(conn, now)
            m1.drop_short_targets(ctl, d)
            if d is None or len(d.options) < 2:
                if teacher is not None:
                    teacher.observe(conn, now)
                continue
            costs = parts = None
            best = None
            if teacher is not None:
                best, costs = teacher.choose(conn, now, d, ctl.durations, ctl.states)
                parts = teacher.last_parts
            z = self.features(conn, now, tls, d, x) if (self.recording or self.mode in ("label", "student")) else None
            if self.mode == "teacher":
                s = best
            elif self.mode == "zero":
                s = 0
            else:
                s = int(c2.SHIFTS[m1.imit_choice(self.student, z, c2.option_mask(d.options))])
            ctl.apply(conn, now, d, s)
            changed |= bool(s != 0 and tls == REFERENCE)
            p = self.per[tls]
            p["decisions"] += 1
            p["shifted"] += int(s != 0)
            p[f"shift_{s:+d}"] += 1
            if costs is not None:
                p["agree"] += int(s == best)
                p["regret"] += float(costs[s] - costs[best])
            self.log["decisions"] += 1
            if self.recording:
                self.points.append({"tls": tls, "t": float(now), "g": int(d.g), "z": [round(float(v), 5) for v in z], "options": sorted(int(k) for k in d.options), "choice": int(s),
                                    "best": None if best is None else int(best), "costs": {str(k): float(v) for k, v in (costs or {}).items()},
                                    "parts": {str(k): [float(a), float(b)] for k, (a, b) in (parts or {}).items()}})
        return changed

    def summary(self) -> dict:
        out = {tls: {**ctl.summary(), "student": dict(self.per[tls])} for tls, ctl in self.controls.items()}
        for tls, t_ in self.teachers.items():
            out[tls]["teacher"] = dict(t_.log)
        return {"mode": self.mode, "per_target": out, "log": dict(self.log)}


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def make_config() -> dict:
    nn12cfg = n12.config()
    rows, screen = x2.data_windows(), r1.screen_windows()
    dates = sorted({r["date"] for r in rows})
    if set(dates) & set(n12.DATES) or set(dates) & {d for d, _ in screen} or len(screen) != 46 or len(rows) != 253:
        raise ValueError("자료·거르기·검증 날짜가 겹치거나 조각 수가 다릅니다.")
    for d in sorted(set(dates) | set(n12.DATES) | {d for d, _ in screen}):
        if tuple(h0.neighbor_ids(d)) != TARGETS:
            raise ValueError(f"{d} 이웃 목록이 다릅니다.")
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 323·325·327절, results/explore/netd1_20261118/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "netm1_config_sha256": w.file_hash(m1.CONFIG),
           "neth1_config_sha256": w.file_hash(nh1.CONFIG), "neth2_config_sha256": w.file_hash(n2.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "nr1": x2.NR1, "targets": list(TARGETS), "rule": RULE, "variant": nh1.VARIANTS[RULE],
           "student": {"input_size": INPUT_SIZE, "bins_m": list(BINS_M), "losses": list(LOSSES), "driver_loss": DRIVER_LOSS, "iterations": ITERATIONS, "candidates": candidates()},
           "teacher": {"horizon_s": m1.HORIZON_S, "terminal_s": TERMINAL_S, "flip_terminals": list(FLIP_TERMINALS), "startup_s": m1.STARTUP_S, "entry_window_s": ep.ENTRY_WINDOW_S, "zone_m": h0.ZONE_M},
           "data_windows": rows, "screen_windows": screen, "screen_seed": r1.SCREEN_SEED, "training": TRAINING, "rules": RULES, "fixed_network_s": FIXED_NETWORK_S, "unstable_window": UNSTABLE, "check": CHECK,
           "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1, 이웃 11곳은 함께 쓰는 학생 신경망(실행 때 신경망만). 선생님(ALL10)은 학습 자료의 이름표에만 쓴다."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows), "screen_windows": len(screen)}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETD1 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG), ("netm1_config_sha256", m1.CONFIG),
                      ("neth1_config_sha256", nh1.CONFIG), ("neth2_config_sha256", n2.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETD1 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


# ----------------------------------------------------------------------------- 판
def job_worker(job: dict) -> dict:
    """한 판: 11곳 방식(job['mode'])으로 NR1과 함께 돈다. 자료 판(role=data)은 판단 지점을 points.jsonl.gz에 남긴다."""
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        student = load_student(Path(job["student"]))[0] if job.get("student") else None
        inner = SharedPlaces(job["mode"], job["date"], float(int(job["hour"]) * 3600 - nr.WARMUP_S), job["labels"], student, record=job.get("role") == "data")
        places = n2.Measured(inner) if job.get("measure") else inner
        extra = m1.run_one(job, work, places, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"],
                           "planner_free": job["mode"] in ("student", "zero"), "stats": extra["stats"]}
        metrics["netd1"] = extra["places"]
        target.mkdir(parents=True, exist_ok=True)
        if job.get("role") == "data":
            metrics["points_sha256"] = pt.write_points(target, inner.points)
            metrics["netd1"]["points"] = len(inner.points)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def _with_student(job: dict, folder: Path | None) -> dict:
    if folder is None:
        return job
    return {**job, "student": str(folder), "model_identity": "|".join([job["model_identity"], w.read(Path(folder) / "manifest.json")["model_sha256"]])}


def policy_jobs(name: str, mode: str, students: Path | None, models: dict, stacks: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict, measure: bool) -> list[dict]:
    """평가 판(NN12 조각·seed·운전 모델 돌려 쓰기). 학생 판은 운전 모델과 같은 난수의 학생(students/name/seed_N)."""
    jobs = []
    for job in x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels):
        folder = None if students is None else Path(students) / name / f"seed_{int(job['model_seed'])}"
        jobs.append(_with_student({**job, "mode": mode, "measure": bool(measure)}, folder))
    return jobs


def data_jobs(k: int, cfg: dict, models: dict, stacks: dict, students: Path | None, out: Path, work: Path, code: str, labels: dict, rows: list[dict] | None = None) -> list[dict]:
    """Dk 자료 판(학습 11일 × 23시). D0은 선생님 운전, D1~은 S(k−1)-CW 학생 운전 + 선생님 이름표."""
    jobs = []
    for row in rows if rows is not None else cfg["data_windows"]:
        seed = int(row["driver_seed"])
        job = {"name": f"D{k}", "role": "data", "mode": "teacher" if k == 0 else "label", "measure": False, "tag": row["sid"], "date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]),
               "model_seed": seed, "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t)] for d, t in stacks[seed]],
               "model_identity": x2.data_identity(models, stacks, seed), "labels": labels, "code": code, "work": str(Path(work) / f"D{k}" / row["sid"]), "target": str(Path(out) / f"D{k}" / "runs" / row["sid"])}
        jobs.append(_with_student(job, None if k == 0 else Path(students) / f"S{k - 1}_{DRIVER_LOSS}" / f"seed_{seed}"))
    return jobs


def run_jobs(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    todo = [j for j in mine if not n12.finished(j, j["code"], EARLIER)]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    path = r1.stage_status(out, stage, shard)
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
                    r1.write_status(path, jobs=len(mine), done=False, finished=k + len(mine) - len(todo), failed=len(failed))
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판(첫 오류: {failed[0].get('error')}). 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(path, jobs=len(mine), done=True, finished=len(mine), failed=0)
    return True


def wait_done(out: Path, stage: str, shards: int, every_s: float = 60.0, sleep=time.sleep) -> None:
    """네 런타임이 그 단계를 끝낼 때까지(상태 파일의 done = true) 기다린다."""
    while True:
        left = [k for k in range(shards) if not (w.read(r1.stage_status(out, stage, k)) if r1.stage_status(out, stage, k).exists() else {}).get("done")]
        if not left:
            return
        ref.stamp(f"{stage}: 다른 런타임을 기다립니다(남은 조각 {left}).")
        sleep(every_s)


def wait_file(path: Path, label: str, every_s: float = 60.0, sleep=time.sleep) -> None:
    while not Path(path).exists():
        ref.stamp(f"{label}: 기다립니다.")
        sleep(every_s)


# ----------------------------------------------------------------------------- 자료 → 배열
def point_arrays(p: dict) -> dict:
    """판단 지점 하나 → 학습·진단 값. 선생님 선택은 비용으로 다시 구해 기록과 맞는지 본다."""
    costs = {int(k): float(v) for k, v in p["costs"].items()}
    parts = {int(k): (float(a), float(b)) for k, (a, b) in p["parts"].items()}
    if set(costs) != set(int(k) for k in p["options"]) or any(costs[s] != total_of(parts[s]) for s in costs):
        raise ValueError("자료의 비용과 두 항이 맞지 않습니다.")
    best = m1.best_shift(costs)
    if best != int(p["best"]):
        raise ValueError("자료의 선생님 선택이 비용과 다릅니다.")
    low = costs[best]
    flips = [int(m1.best_shift({s: total_of(parts[s], t) for s in parts}) != best) for t in FLIP_TERMINALS]
    return {"x": p["z"], "y": c2.SHIFTS.index(best), "mask": c2.option_mask({int(k): None for k in p["options"]}), "raw": statistics.fmean(c - low for c in costs.values()),
            "regret": costs[int(p["choice"])] - low, "agree": int(int(p["choice"]) == best), "teacher_changed": int(best != 0), "flips": flips, "place": TARGETS.index(p["tls"])}


def stage_arrays(k: int, root: Path, cfg: dict, cache: Path, rows: list[dict] | None = None) -> dict:
    """Dk 자료(253판)를 배열로. cache(로컬)에 npz로 두고 판 해시가 같으면 다시 읽지 않는다."""
    rows = rows if rows is not None else cfg["data_windows"]
    code = code_fingerprint()
    shas = []
    for row in rows:
        m = w.read(Path(root) / f"D{k}" / "runs" / row["sid"] / "metrics.json")
        if m.get("nn12", {}).get("code") not in (code, *EARLIER):
            raise ValueError(f"D{k} 자료의 코드가 지금과 다릅니다: {row['sid']}")
        shas.append(m["points_sha256"])
    key = w.digest({"k": k, "rows": [r["sid"] for r in rows], "shas": shas})
    path = Path(cache) / f"D{k}_{key[:16]}.npz"
    if path.exists():
        return dict(np.load(path))
    acc: dict[str, list] = {n: [] for n in ("x", "y", "mask", "raw", "regret", "agree", "teacher_changed", "flips", "place", "hour", "run")}
    for i, row in enumerate(rows):
        for p in pt.read_points(Path(root) / f"D{k}" / "runs" / row["sid"]):
            a = point_arrays(p)
            for n in ("x", "y", "mask", "raw", "regret", "agree", "teacher_changed", "flips", "place"):
                acc[n].append(a[n])
            acc["hour"].append(int(row["hour"]))
            acc["run"].append(i)
    out = {"x": np.asarray(acc["x"], np.float32).reshape(-1, INPUT_SIZE), "y": np.asarray(acc["y"], np.int64), "mask": np.asarray(acc["mask"], bool).reshape(-1, c2.K), "raw": np.asarray(acc["raw"], np.float64),
           "regret": np.asarray(acc["regret"], np.float64), "agree": np.asarray(acc["agree"], np.int8), "teacher_changed": np.asarray(acc["teacher_changed"], np.int8),
           "flips": np.asarray(acc["flips"], np.int8).reshape(-1, len(FLIP_TERMINALS)), "place": np.asarray(acc["place"], np.int16), "hour": np.asarray(acc["hour"], np.int16), "run": np.asarray(acc["run"], np.int32)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return out


def cw_weights(raw: np.ndarray, clip: list[float]) -> tuple[np.ndarray, float]:
    """CW 무게 = 허용 조정 평균 손해 ÷ (양수인 판단들의 중앙값), clip으로 자름."""
    pos = raw[raw > 0]
    med = float(np.median(pos)) if len(pos) else 1.0
    return np.clip(raw / med, float(clip[0]), float(clip[1])).astype(np.float32), med


def diagnose(a: dict, runs: int) -> dict:
    """학생 운전 자료(D1~)의 일치율·손해(선생님 비용 기준), 손해 상위 10%의 몫, 끝 항 무게로 뒤집힘 — 곳별·시간대별."""
    def block(sel: np.ndarray) -> dict:
        reg = a["regret"][sel]
        top = np.sort(reg)[::-1][:max(1, int(np.ceil(0.1 * len(reg))))] if len(reg) else reg
        return {"points": int(sel.sum()), "agree": float(a["agree"][sel].mean()) if sel.any() else None, "regret_mean": float(reg.mean()) if len(reg) else None,
                "regret_per_run": float(reg.sum() / max(1, runs)), "top10_share": float(top.sum() / reg.sum()) if len(reg) and reg.sum() > 0 else None,
                "teacher_changed": float(a["teacher_changed"][sel].mean()) if sel.any() else None,
                "flips": {str(int(t)): float(a["flips"][sel, j].mean()) if sel.any() else None for j, t in enumerate(FLIP_TERMINALS)}}
    everything = np.ones(len(a["y"]), bool)
    return {"all": block(everything), "places": {t: block(a["place"] == i) for i, t in enumerate(TARGETS)},
            "bands": {label: block(np.isin(a["hour"], list(hours))) for label, hours in n12.BANDS.items()}}


def _train_task(args: tuple) -> dict:
    path, loss, seed, st, folder = args
    torch.set_num_threads(1)
    started = time.monotonic()
    d = np.load(path)
    weight = d["w_cw"] if loss == "CW" else np.ones(len(d["y"]), np.float32)
    net = fit(d["x"], d["y"], d["mask"], weight, seed, st)
    meta = {"kind": KIND, "loss": loss, "seed": int(seed), "input_size": INPUT_SIZE, "network": list(st["network"]), "shifts": list(c2.SHIFTS), "targets": list(TARGETS),
            "training": {"points": int(len(d["y"])), "seconds": time.monotonic() - started, "epochs": int(st["epochs"])}}
    sha = nn.save_model(Path(folder), net, meta)
    return {"loss": loss, "seed": int(seed), "points": int(len(d["y"])), "seconds": meta["training"]["seconds"], "model_sha256": sha}


def learn(k: int, root: Path, students: Path, cache: Path, cfg: dict, workers: int, *, rows: list[dict] | None = None, st: dict | None = None) -> dict:
    """Sk = D0..Dk로 학습(CE·CW × 난수). students/Sk_done.json에 요약·진단."""
    st = st or cfg["training"]
    parts = [stage_arrays(j, root, cfg, cache, rows) for j in range(k + 1)]
    keys = ("x", "y", "mask", "raw")
    data = {n: np.concatenate([p[n] for p in parts]) for n in keys}
    data["w_cw"], median = cw_weights(data["raw"], st["weight_clip"])
    path = Path(cache) / f"train_S{k}.npz"
    np.savez(path, **data)
    tasks = [(str(path), loss, int(seed), st, str(Path(students) / f"S{k}_{loss}" / f"seed_{seed}")) for loss in LOSSES for seed in st["seeds"]]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=multiprocessing.get_context("spawn"), initializer=ref._worker_init) as pool:
        done = list(pool.map(_train_task, tasks))
    runs = len(rows if rows is not None else cfg["data_windows"])
    summary = {"k": k, "models": done, "points": {f"D{j}": int(len(p["y"])) for j, p in enumerate(parts)}, "cw_median": median,
               "teacher_changed": {f"D{j}": float(p["teacher_changed"].mean()) for j, p in enumerate(parts)},
               "points_per_place": {f"D{j}": {t: int((p["place"] == i).sum()) for i, t in enumerate(TARGETS)} for j, p in enumerate(parts)},
               "flips_all": {f"D{j}": {str(int(t)): float(p["flips"][:, i].mean()) for i, t in enumerate(FLIP_TERMINALS)} for j, p in enumerate(parts)},
               "on_policy": None if k == 0 else {"driver": f"S{k - 1}_{DRIVER_LOSS}", **diagnose(parts[k], runs)}}
    s2e._write(Path(students) / f"S{k}_done.json", w.plain(summary))
    path.unlink(missing_ok=True)
    return summary


# ----------------------------------------------------------------------------- 거르기 → 고르기
def clipped_gain(base: dict, cand: dict, clip: float) -> float:
    return statistics.fmean(max(-clip, min(clip, base[x] - cand[x])) for x in base)


def choose_candidate(gains: dict[str, float]) -> str:
    """자른 이득이 가장 큰 후보. 같으면 뒤 단계, 같은 단계면 CW."""
    return max(gains, key=lambda n: (round(gains[n], 9), int(n.split("_")[0][1:]), LOSSES.index(n.split("_")[1])))


def selection(root: Path, netr1_root: Path, cfg: dict) -> dict:
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    names = ["ALL10", *candidates()]
    rows = {n: n12.read_many(n12.policy_paths(n, sc, Path(root) / "screen")) for n in names}
    rows["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "screen", x2.config())) if netr1_root else {}
    missing = {n: len(cfg["screen_windows"]) - len(v) for n, v in rows.items() if n != "NR1" and len(v) != len(cfg["screen_windows"])}
    if missing:
        return {"status": "incomplete", "missing": missing}
    net = {n: n12.per_window(v, n12.network) for n, v in rows.items() if v}
    clip = float(cfg["rules"]["screen_clip_s"])
    table = {n: {"network_s": statistics.fmean(n12.network(m) for m in rows[n].values()), "clipped_gain_vs_ALL10": clipped_gain(net["ALL10"], net[n], clip), "vs_ALL10": n12.paired(net[n], net["ALL10"]),
                 "vs_NR1": n12.paired(net[n], net["NR1"]) if "NR1" in net else None} for n in candidates()}
    chosen = choose_candidate({n: r["clipped_gain_vs_ALL10"] for n, r in table.items()})
    return {"status": "done", "chosen": chosen, "table": table, "ALL10_network_s": statistics.fmean(n12.network(m) for m in rows["ALL10"].values()),
            "NR1_network_s": statistics.fmean(n12.network(m) for m in rows["NR1"].values()) if rows["NR1"] else None, "updated_unix": time.time()}


# ----------------------------------------------------------------------------- 단계 실행
def run_all(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    out, work = Path(out), Path(work)
    if shard != 0:
        wait_file(out / "experiment.json", "실험 지문(조각 0 점검 뒤)", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    code = code_fingerprint()
    students, cache = out / "students", work / "cache"
    screen = (cfg["screen_windows"], [cfg["screen_seed"]])
    for k in range(ITERATIONS + 1):
        jobs = []
        if k < ITERATIONS:
            jobs += data_jobs(k, cfg, models, stacks, students, out / "data", work / "data", code, labels)
        if k == 0:
            jobs += policy_jobs("ALL10", "teacher", None, models, stacks, *screen, out / "screen", work / "screen", code, labels, False)
        else:
            jobs += [j for loss in LOSSES for j in policy_jobs(f"S{k - 1}_{loss}", "student", students, models, stacks, *screen, out / "screen", work / "screen", code, labels, False)]
        if not run_jobs(f"s{k}", jobs, out, shard, shards, workers):
            return 1
        wait_done(out, f"s{k}", shards, every_s)
        if k < ITERATIONS:
            if shard == 0 and not (students / f"S{k}_done.json").exists():
                got = learn(k, out / "data", students, cache, cfg, workers)
                ref.stamp(f"S{k} 학생 끝: 지점 {got['points']}")
            wait_file(students / f"S{k}_done.json", f"S{k} 학생", every_s)
    if shard == 0 and not (out / "select.json").exists():
        sel = selection(out, netr1_root, cfg)
        if sel["status"] != "done":
            ref.stamp(f"거르기 판이 모자랍니다: {sel['missing']}")
            return 1
        s2e._write(out / "select.json", w.plain(sel))
    wait_file(out / "select.json", "고르기", every_s)
    chosen = w.read(out / "select.json")["chosen"]
    ref.stamp(f"고른 학생: {chosen}")
    ev = cfg["evaluation"]
    if not run_jobs("final", policy_jobs(chosen, "student", students, models, stacks, ev["windows"], ev["seeds"], out / "final", work / "final", code, labels, True), out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임 끝. 네 조각이 모두 끝나면 판정 노트북을 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def reading_of(pair: dict, rules: dict) -> dict:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if gain >= float(rules["adopt_gain_s"]) and low > 0:
        word, nxt = "채택", "이 학생을 새 출발점으로 2단계(되돌려 굴리기 라운드)를 준비할지 사용자와 정한다(학생 하나를 보관하고 복사본만 라운드에)."
    elif low > 0:
        word, nxt = "작은 효과(채택 기준 미달)", "흉내가 선생님 몫을 지키지 못했다. 진단(곳·시간대·판단별 손해)을 보고 사용자와 정한다."
    elif high < 0:
        word, nxt = "나빠짐", "원인을 진단하고 멈춘다."
    else:
        word, nxt = "구분 안 됨", "흉내가 선생님 몫을 지키지 못했다. 진단(곳·시간대·판단별 손해)을 보고 사용자와 정한다."
    return {"word": word, "adopted": word == "채택", "next": nxt}


def veh_weighted(rows: dict) -> float:
    return sum(m["network"]["total_delay_s"] for m in rows.values()) / sum(m["network"]["vehicles"] for m in rows.values())


def stopped_of(rows: dict, key: str) -> dict:
    tot = Counter()
    for m in rows.values():
        for t, v in m[key]["measure"]["stopped_veh_s"].items():
            tot[t] += v
    return {t: v / max(1, len(rows)) for t, v in sorted(tot.items())}


def collect_report(root: Path, netr1_root: Path, neth1_root: Path, neth2_root: Path | None, cfg: dict) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT}
    sel_path = root / "select.json"
    if not sel_path.exists():
        return {**report, "status": "incomplete", "missing": {"select.json": 1}}
    sel = w.read(sel_path)
    chosen = sel["chosen"]
    fc = n12.config()
    rows = {"S": n12.read_many(n12.policy_paths(chosen, fc, root / "final")), "NR1": n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config())),
            "ALL10": n12.read_many(n12.policy_paths("ALL10", fc, Path(neth1_root) / "final"))}
    expected = len(fc["windows"]) * len(fc["seeds"])
    missing = {k: expected - len(v) for k, v in rows.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    for key, m in rows["S"].items():
        if m["nn12"]["model_seed"] != rows["NR1"][key]["nn12"]["model_seed"]:
            raise ValueError(f"{key} 운전 모델이 저장 NR1 판과 다릅니다.")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    tot = {k: n12.per_window(v, lambda m: m["network"]["total_delay_s"]) for k, v in rows.items()}
    seg = {k: n12.per_window(v, n12.segment) for k, v in rows.items()}
    via = {k: n12.per_window(v, lambda m: m["via_204822"]["mean_delay_s"]) for k, v in rows.items()}
    fixed = float(cfg["fixed_network_s"])
    report["chosen"] = chosen
    report["select"] = sel
    report["table"] = {k: {"network_s": statistics.fmean(n12.network(m) for m in v.values()), "vs_fixed_pct": 100.0 * (statistics.fmean(n12.network(m) for m in v.values()) - fixed) / fixed,
                           "veh_weighted_s": veh_weighted(v), "segment_s": statistics.fmean(n12.segment(m) for m in v.values()), "via_204822_s": statistics.fmean(m["via_204822"]["mean_delay_s"] for m in v.values()),
                           "collisions": {"204820": sum(m.get("collisions_in_204820", 0) for m in v.values()), "204822": sum(m.get("collisions_204822", 0) for m in v.values()), "total": sum(m.get("collisions_total", 0) for m in v.values())},
                           "seconds_per_run": statistics.fmean(m["nn12"]["job_seconds"] for m in v.values())} for k, v in rows.items()}
    report["table"]["S"].update(rules_changed=sum(sum(m.get("guard", {}).get("changed_by_rules", {}).values()) for m in rows["S"].values()),
                                timetable_mismatch=sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in rows["S"].values()))
    pairs = {"S-NR1": ("S", "NR1"), "S-ALL10": ("S", "ALL10"), "ALL10-NR1": ("ALL10", "NR1")}
    report["pairs"] = {k: {"network": n12.paired(net[a], net[b]), "network_drop_unstable": n12.paired(net[a], net[b], drop=UNSTABLE), "veh_s_per_hour": n12.paired(tot[a], tot[b]),
                           "segment": n12.paired(seg[a], seg[b]), "via_204822": n12.paired(via[a], via[b])} for k, (a, b) in pairs.items()}
    gap = report["pairs"]["ALL10-NR1"]["network"]["mean"]
    report["kept_share"] = report["pairs"]["S-NR1"]["network"]["mean"] / gap if abs(gap) > 1e-9 else None
    bands = {}
    for label, hours in n12.BANDS.items():
        keys = [x for x in net["NR1"] if int(x.split("_")[1]) in hours]
        sub = lambda d: {x: d[x] for x in keys}  # noqa: E731
        bands[label] = {"chunks": len(keys), **{f"{a}-{b}": {"network": n12.paired(sub(net[a]), sub(net[b])), "veh_s_per_hour": n12.paired(sub(tot[a]), sub(tot[b]))} for a, b in pairs.values()}}
    report["bands"] = bands
    report["per_model"] = {k: {str(s): statistics.fmean(n12.network(m) for m in v.values() if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in v.values()})} for k, v in rows.items()}
    report["unstable"] = {k: net[k][UNSTABLE] for k in net}
    places = {}
    for m in rows["S"].values():
        for t, s in m["netd1"]["per_target"].items():
            c = places.setdefault(t, Counter())
            for key in ("decisions", "shifted"):
                c[key] += s.get("student", {}).get(key, 0)
            for key in ("shifted", "absorbed"):
                c[f"control_{key}"] += s.get(key, 0)
    report["places"] = {t: {k: v / expected for k, v in sorted(c.items())} for t, c in sorted(places.items())}
    s_stop = stopped_of(rows["S"], "netd1")
    report["stopped"] = {"S": s_stop}
    if neth2_root is not None:
        h2 = {k: n12.read_many(n12.policy_paths(k, fc, Path(neth2_root) / "final")) for k in ("ZERO", "ALL10")}
        if all(len(v) == expected for v in h2.values()):
            z, a = stopped_of(h2["ZERO"], "neth2"), stopped_of(h2["ALL10"], "neth2")
            report["stopped"].update({"ZERO": z, "ALL10": a, "S-ALL10": {t: s_stop[t] - a[t] for t in a}, "S-ZERO": {t: s_stop[t] - z[t] for t in z}})
    report["students"] = {f"S{k}": w.read(root / "students" / f"S{k}_done.json") for k in range(ITERATIONS) if (root / "students" / f"S{k}_done.json").exists()}
    report["reading"] = reading_of(report["pairs"]["S-NR1"]["network"], cfg["rules"])
    return {**report, "status": "done", "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETD1 — 아직 끝나지 않았습니다\n\n남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    t, p = report["table"], report["pairs"]
    sel = report["select"]
    lines = ["# NETD1 — 11곳 공유 학생 + DAgger(선생님 ALL10)", "", f"거르기(0820·0823 46조각 × seed 42, ALL10 {sel['ALL10_network_s']:.2f}초" + (f", NR1 {sel['NR1_network_s']:.2f}초" if sel.get("NR1_network_s") else "") + "), +면 후보가 짧음", "",
             "| 후보 | 도로망 | − ALL10(±5초 자름) | − ALL10 [t95] | − NR1 [t95] |", "|---|---:|---:|---|---|"]
    for n, r in sel["table"].items():
        a, b = r["vs_ALL10"], r["vs_NR1"]
        lines.append(f"| {n}{' ←' if n == report['chosen'] else ''} | {r['network_s']:.2f} | {f(r['clipped_gain_vs_ALL10'])} | {f(a['mean'])} [{f(a['t95'][0])}, {f(a['t95'][1])}] | " + ("" if b is None else f"{f(b['mean'])} [{f(b['t95'][0])}, {f(b['t95'][1])}]") + " |")
    lines += ["", f"확인(검증 2일 46조각 × seed 5), 고른 학생 {report['chosen']}", "", "| 정책 | 도로망 | 고정신호 대비 | 차 가중 |", "|---|---:|---:|---:|"]
    for k in ("NR1", "ALL10", "S"):
        lines.append(f"| {report['chosen'] if k == 'S' else k} | {t[k]['network_s']:.2f} | {t[k]['vs_fixed_pct']:+.1f}% | {t[k]['veh_weighted_s']:.2f} |")
    lines += ["", "| 비교 | 도로망 [t95] | 앞선 조각 | 0928 8시 뺌 |", "|---|---|---:|---:|"]
    for k, v in p.items():
        q = v["network"]
        lines.append(f"| {k.replace('S', report['chosen'], 1) if k.startswith('S') else k} | {f(q['mean'])} [{f(q['t95'][0])}, {f(q['t95'][1])}] | {q['positive']}/{q['n']} | {f(v['network_drop_unstable']['mean'])} |")
    if report.get("kept_share") is not None:
        lines += ["", f"지킨 몫(학생 − NR1) ÷ (ALL10 − NR1) = {report['kept_share']:.2f}"]
    lines += ["", f"**읽기: {report['reading']['word']}.** {report['reading']['next']}"]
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
    code = code_fingerprint()
    base = pick(x2.eval_jobs("NR1", models, stacks, None, *full, work / "runs", work / "work", "CHECK", labels))
    teach = pick(policy_jobs("T", "teacher", None, models, stacks, *full, work / "runs", work / "work", "CHECK", labels, False))
    jobs = {"nm": (nm.run_job, {**base, "target": str(work / "runs" / "nm"), "work": str(work / "work" / "nm")}),
            "ALL10_old": (nh1.job_worker, pick(nh1.eval_jobs("ALL10", models, stacks, *full, work / "runs_old", work / "work_old", "CHECK", labels))),
            "T": (job_worker, {**teach, "role": "data"}),
            "ZERO": (job_worker, pick(policy_jobs("ZERO", "zero", None, models, stacks, *full, work / "runs", work / "work", "CHECK", labels, True)))}
    row = next(r for r in cfg["data_windows"] if r["sid"] == c["data_window"])
    jobs["D0"] = (job_worker, data_jobs(0, cfg, models, stacks, None, work / "data", work / "data_work", code, labels, [row])[0])
    with n12.pool_of(max(1, min(workers, len(jobs)))) as pool:
        futures = {k: pool.submit(fn, j) for k, (fn, j) in jobs.items()}
        got = {k: f.result() for k, f in futures.items()}
    m = {k: w.read(Path(jobs[k][1]["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    report: dict = {"ok_runs": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "seconds": {k: v["seconds"] for k, v in got.items()},
                    "network": {k: v["network"]["mean_delay_s"] for k, v in m.items()}}
    ctl_of = lambda mm, key: {t: {k: v for k, v in s.items() if k not in ("teacher", "student")} for t, s in mm[key]["per_target"].items()}  # noqa: E731
    report["teacher_equals_neth1"] = bool("ALL10_old" in m and "T" in m and nm.same_values(m["ALL10_old"], m["T"]) and ctl_of(m["ALL10_old"], "neth1") == ctl_of(m["T"], "netd1"))
    report["zero_equals_nm"] = bool("nm" in m and "ZERO" in m and nm.same_values(m["nm"], m["ZERO"]))
    if "T" in m:
        points = pt.read_points(Path(jobs["T"][1]["target"]))
        arrays = [point_arrays(p) for p in points]                    # 비용 = 두 항, 선생님 선택 = 비용 최소(어긋나면 오류)
        report["teacher_points"] = {"points": len(points), "applied_is_best": all(p["choice"] == p["best"] for p in points), "z_size": sorted({len(p["z"]) for p in points}),
                                    "by_place": Counter(p["tls"] for p in points), "changed": sum(a["teacher_changed"] for a in arrays),
                                    "flips": {str(int(t)): sum(a["flips"][i] for a in arrays) for i, t in enumerate(FLIP_TERMINALS)}}
    if stored:
        key = (f"{c['window'][0]}_{int(c['window'][1]):02d}", int(c["seed"]))
        s_nr1 = w.read(x2.baseline_paths(netr1_root, "final", x2.config())[key])
        s_all = w.read(n12.policy_paths("ALL10", n12.config(), Path(neth1_root) / "final")[key])
        report["zero_equals_stored"] = bool("ZERO" in m and nm.same_values(m["ZERO"], s_nr1))
        report["teacher_equals_stored"] = bool("T" in m and nm.same_values(m["T"], s_all))
        report["stored_network"] = {"NR1": s_nr1["network"]["mean_delay_s"], "ALL10": s_all["network"]["mean_delay_s"]}
    # 자료 한 판 → 작은 학생 → 학생 운전 + 이름표 판 = 학생만 판
    report["student"] = {}
    if "D0" in m:
        tiny = {**cfg["training"], "epochs": 2}
        got_l = learn(0, work / "data", work / "students", work / "cache", cfg, workers, rows=[row], st=tiny)
        report["student"]["learn"] = {"points": got_l["points"], "cw_median": got_l["cw_median"], "teacher_changed": got_l["teacher_changed"], "models": len(got_l["models"])}
        sj = {"label": (pick(policy_jobs("S0_CW", "label", work / "students", models, stacks, *full, work / "s_runs", work / "s_work", "CHECK", labels, False)), True),
              "student": (pick(policy_jobs("S0_CW", "student", work / "students", models, stacks, *full, work / "s_runs2", work / "s_work2", "CHECK", labels, True)), False)}
        with n12.pool_of(2) as pool:
            futures = {k: pool.submit(job_worker, {**j, "role": "data"} if rec else j) for k, (j, rec) in sj.items()}
            got_s = {k: f.result() for k, f in futures.items()}
        ms = {k: w.read(Path(sj[k][0]["target"]) / "metrics.json") for k in got_s if got_s[k]["ok"]}
        report["student"].update(ok_runs={k: v["ok"] for k, v in got_s.items()}, errors={k: v.get("error") for k, v in got_s.items() if not v["ok"]}, network={k: v["network"]["mean_delay_s"] for k, v in ms.items()},
                                 seconds={k: v["seconds"] for k, v in got_s.items()})
        if len(ms) == 2:
            same = nm.same_values(ms["label"], ms["student"]) and ctl_of(ms["label"], "netd1") == ctl_of(ms["student"], "netd1")
            lp = pt.read_points(Path(sj["label"][0]["target"]))
            la = [point_arrays(p) for p in lp]
            per = ms["student"]["netd1"]["per_target"]
            report["student"].update(label_equals_student=bool(same), points=len(lp), agree=statistics.fmean(a["agree"] for a in la) if la else None,
                                     regret_per_run=sum(a["regret"] for a in la), shifted=sum(s["student"].get("shifted", 0) for s in per.values()),
                                     unabsorbed_max=max(s.get("shifted", 0) - s.get("absorbed", 0) for s in per.values()),
                                     timetable={k: ms["student"]["nn12"]["stats"].get(k) for k in ("timetable_checked", "timetable_mismatch")},
                                     rules_changed=sum(ms["student"].get("guard", {}).get("changed_by_rules", {}).values()), measure_ticks=ms["student"]["netd1"]["measure"]["ticks"])
    tp, sp = report.get("teacher_points", {}), report["student"]
    tt = m.get("T", {}).get("nn12", {}).get("stats", {})
    ok = (all(report["ok_runs"].values()) and report["teacher_equals_neth1"] and report["zero_equals_nm"] and tp.get("applied_is_best") and tp.get("z_size") == [INPUT_SIZE] and tp.get("points", 0) > 0
          and (tt.get("timetable_mismatch") or 0) == 0 and all(sp.get("ok_runs", {"x": False}).values()) and sp.get("label_equals_student") and sp.get("points", 0) > 0
          and (sp.get("timetable", {}).get("timetable_mismatch") or 0) == 0 and (sp.get("timetable", {}).get("timetable_checked") or 0) > 0 and sp.get("rules_changed") == 0 and sp.get("unabsorbed_max", 9) <= 1)
    if stored:
        ok = ok and report["zero_equals_stored"] and report["teacher_equals_stored"]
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
    p.add_argument("--neth2")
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
    report = collect_report(Path(args.root), Path(args.netr1), Path(args.neth1), Path(args.neth2) if args.neth2 else None, cfg)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
