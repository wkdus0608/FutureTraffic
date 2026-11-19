"""EQ12R1 — 5-2 방법 1 라운드 1번(사전 등록 5절 '5-2 세부'). 흉내 학생 위에서 되돌려 굴리기 라운드를 한 번 한다.

1. 자료(되돌려 굴리기): 흉내 학생 IM(난수 42, 5-1 거르기에서 도로망이 가장 짧은 학생)이 12곳을 모두 운전하는 자료 판(EQ12TEACH와 같은 253판).
   12곳의 고를 수 있는 판단(허용 2개 이상) 중 표본(해시 규칙, 결과와 무관)에서 SUMO 상태를 저장하고, 그 곳의 허용 녹색마다 300초를 굴린다.
   굴림에서는 그 곳의 그 판단만 바꾸고, 같은 시각 다른 곳의 판단과 그 뒤 모든 판단은 IM이 한다(정책 반복 한 걸음).
   이름표 = 그 곳 지연(그 곳 감지 구간 시간 손실 + 구간에서 출발할 차의 출발 대기, 7절 곳별 지연과 같은 정의)을 300초 동안 더한 값
          + 25초 × 300초째 그 곳에 남은 정체(구간의 멈춘 차 + 진입 대기 차). 굴림마다 12곳 값을 모두 남긴다(이름표는 자기 곳만 씀).
2. 라운드 학생: 곳마다 입력 68칸 + IM 선택 표시 → 64-64 → 녹색 4칸의 'IM 선택 대비 이득'(Huber). 난수 42·43·44 평균.
   실행: IM 선택 b보다 예측 이득이 가장 큰 허용 녹색 a의 이득이 문턱 τ 이상일 때만 a, 아니면 b. 신경망만(IM + 라운드 학생).
   문턱 τ: 날짜 보류(0926·1030을 빼고 배운 학생 3개)의 보류 날짜 예측에서 '가장 큰 예측 이득'의 상위 5·10·20% 값 → 후보 R05·R10·R20.
3. 거르기 2일(0820·0823) 46조각 × SUMO 난수 42·43·44: 후보 3개, IM, 고정신호. 고르기 = 도로망 IM 대비 이득이 가장 큰 후보,
   채택 = 그 후보 − IM ≥ +0.2초 그리고 t95 하한 > 0(조각 짝 비교, 조각마다 난수 3개 평균). 채택이면 그 후보, 아니면 IM이 방법 1 최종.
   검증 2일은 쓰지 않는다(7단계).

사용:
  python src/eq12_round.py make-config --im-root <eq12_im 결과 폴더>
  python src/eq12_round.py run --im <Drive>/eq12_im --out <Drive>/eq12_r1 --work /content/eq12r --shard 0 --shards 4 --workers 8
  python src/eq12_round.py check --name 20220820_08 --im <dir> --out <dir> --work <dir> --limit 3       (맥 점검: 수집 본 판 + 굴림)
  python src/eq12_round.py summary --root <Drive>/eq12_r1 --im <Drive>/eq12_im --out <dir> [--partial]
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import math
import os
import pickle
import shutil
import statistics
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402

CONFIG = PROJECT / "config/eq12_r1_v1.json"
EXPERIMENT = "EQ12R1_V1"
KIND = "EQ12R1_ROUND_V1"
BASE_SEED = 42
ROLLOUT = {"horizon_s": 300, "terminal_weight_s": 25.0, "fraction": 0.08, "salt": "eq12r1", "last_start_s": 3300,
           "restore_tolerance": 1e-5, "max_failed_fraction": 0.01}
TRAINING = {"seeds": [42, 43, 44], "network": [64, 64], "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": 30,
            "grad_clip": 10.0, "huber_delta": 1.0}
HOLDOUT = {"dates": ["20220926", "20221030"]}
THRESHOLDS = {"R05": 0.05, "R10": 0.10, "R20": 0.20}
SCREEN_SEEDS = [42, 43, 44]
ADOPT = {"min_gain_s": 0.2}
STATE_OPTS = "--save-state.rng true --save-state.precision 20 --route-steps 0"
CODE = ("src/eq12_common.py", "src/eq12_run.py", "src/eq12_imit.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")
INPUTS = im.INPUTS
N = im.N_GREENS


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def pool_of(workers: int) -> ProcessPoolExecutor:
    """굴림·거르기 일꾼. spawn: 본 판의 SUMO 연결(traci)이 일꾼에 복사되지 않게(NETR1·NETM1B와 같음)."""
    import multiprocessing
    return ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init)


# ----------------------------------------------------------------------------- 설정
def make_config(im_root: Path) -> dict:
    teach = json.loads((PROJECT / "config/eq12_teach_v1.json").read_text())
    imc = im.config()
    done = im.check_models(Path(im_root) / "models")
    base = {x: done["models_sha256"][im.model_path(Path("."), x, BASE_SEED).name] for x in ec.TLS}
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md(v1, 5절 '5-2 세부')",
           "base": {"policy": f"EQ12IM 흉내 학생 난수 {BASE_SEED}", "seed": BASE_SEED, "models_sha256": base},
           "rollout": ROLLOUT, "training": TRAINING, "holdout": HOLDOUT, "thresholds": THRESHOLDS, "adopt": ADOPT,
           "data": {"source": "config/eq12_teach_v1.json data.windows(EQ12TEACH 자료와 같은 253판)", "windows": teach["data"]["windows"]},
           "screen": {"windows": imc["screen"]["windows"], "seeds": SCREEN_SEEDS, "im_seed42_runs": "eq12_im/runs(EQ12IM_V1, 같은 코드)"},
           "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()}, "code_sha256": {c: _sha(PROJECT / c) for c in CODE},
           "im_config_sha256": _sha(im.CONFIG)}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12R1 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if _sha(im.CONFIG) != cfg["im_config_sha256"]:
        raise SystemExit("EQ12IM 설정이 바뀌었습니다.")
    return cfg


def base_models(im_root: Path, cfg: dict) -> dict:
    """곳 → IM(난수 42) 가중치. 해시가 설정과 같아야 한다."""
    out = {}
    for x in ec.TLS:
        p = im.model_path(Path(im_root) / "models", x, BASE_SEED)
        if _sha(p) != cfg["base"]["models_sha256"][x]:
            raise SystemExit(f"IM 학생 해시가 다릅니다: {p}")
        out[x] = im.load_model(p)
    return out


# ----------------------------------------------------------------------------- 판단 미리 보기·곳 지연 셈(순수 계산)
def peek(sig: ec.Signal | None, t: int) -> list[int] | None:
    """sig.tick(conn, t)가 이 시각 판단을 하면 그 허용 목록(규칙이 바꾸지 않는 선택), 판단이 없으면 None. 상태를 바꾸지 않는다."""
    if sig is None or t < sig.handover or sig.cur is None or sig.switch_at is not None:
        return None
    lay = sig.lay
    el = t - sig.since
    if el < lay.phase_min[sig.cur] or (el - lay.phase_min[sig.cur]) % ec.DECISION_S:
        return None
    log, served = sig.log.copy(), list(sig.served)
    try:
        options, _ = sig.allowed(t, el)
    finally:
        sig.log, sig.served = log, served
    return [int(k) for k in options]


class ZoneCost:
    """곳마다 누적 지연(차·초): 1초마다 그 곳 구간 차(교차로 안 포함, Meter의 cur)의 시간 손실 증가분 + 그 곳 진입 대기 차 수.
    증가분은 직전 초에 차가 속했던 곳에 붙인다(Meter 기록과 같은 정의, 곳이 바뀌는 순간 1초 이내 차이)."""

    def __init__(self, meter):
        self.cum = dict.fromkeys(meter.lays, 0.0)
        self.prev = {v: ((st.get("cur") or {}).get("tls"), float(st["tl"])) for v, st in meter.state.items()}

    def update(self, meter) -> None:
        prev, cum = self.prev, self.cum
        nxt = {}
        for v, st in meter.state.items():
            tl = float(st["tl"])
            p = prev.get(v)
            if p is not None and p[0] is not None:
                cum[p[0]] += max(0.0, tl - p[1])
            cur = st.get("cur")
            nxt[v] = (cur["tls"] if cur else None, tl)
        self.prev = nxt
        for x, rows in meter.pending.items():
            cum[x] += len(rows)


def jam_of(meter) -> dict[str, int]:
    """곳마다 지금 정체(구간의 멈춘 차 + 진입 대기 차) = Meter.queue 합."""
    return {x: int(sum(meter.queue.get(x, {}).values())) for x in meter.lays}


def label_of(delay: dict, jam: dict, w: float) -> dict:
    return {x: float(delay[x]) + float(w) * float(jam[x]) for x in delay}


def sampled(salt: str, tls: str, sid: str, elapsed_s: float, fraction: float) -> bool:
    """판단 표본(결과와 무관한 해시 규칙): 같은 곳·조각·경과 초는 언제나 같은 답."""
    v = int(hashlib.sha256(f"{salt}|{tls}|{sid}|{int(round(elapsed_s))}".encode()).hexdigest()[:8], 16) % 10000
    return v < round(float(fraction) * 10000)


METER_FIELDS = ("state", "now_in", "pending", "queue", "t", "subscribed", "h0", "h1")
SIGNAL_SKIP = {"lay", "chooser", "meter", "handover", "origin", "trail"}


def meter_state(meter) -> dict:
    return pickle.loads(pickle.dumps({k: getattr(meter, k) for k in METER_FIELDS}))


def signal_state(sig) -> dict:
    return pickle.loads(pickle.dumps({k: v for k, v in sig.__dict__.items() if k not in SIGNAL_SKIP}))


class TrailSignal(ec.Signal):
    """eq12_common.Signal과 같고, 전환을 시작할 때 (시각, 곳, 지금 녹색, 다음 녹색)을 trail에 남긴다(굴림과 본 판 대조용)."""
    trail: list | None = None

    def tick(self, conn, t: int) -> None:
        before = self.switch_at
        super().tick(conn, t)
        if self.trail is not None and before is None and self.switch_at is not None:
            self.trail.append((int(t), self.lay.tls, int(self.cur), int(self.target)))


# ----------------------------------------------------------------------------- 라운드 학생(학습 torch, 실행 numpy)
def gain_forward(w: dict, z: np.ndarray, base: np.ndarray) -> np.ndarray:
    """(n, 68), (n,) → (n, 4) 'base 대비 이득'(base 칸 = 0). 입력 표준화 + base 표시 4칸 → 64-64 → 4, adv − adv[base]."""
    z = np.atleast_2d(np.asarray(z, np.float32))
    base = np.atleast_1d(np.asarray(base, np.int64))
    h = np.concatenate([(z - w["mean"]) / w["std"], np.eye(N, dtype=np.float32)[base]], axis=1)
    h = np.maximum(h @ w["w1"].T + w["b1"], 0.0)
    h = np.maximum(h @ w["w2"].T + w["b2"], 0.0)
    adv = h @ w["w3"].T + w["b3"]
    return (adv - adv[np.arange(len(base)), base][:, None]) * float(w["scale"])


def round_pick(gains: np.ndarray, allowed, base: int, tau: float) -> tuple[int, float]:
    """IM 선택 base보다 예측 이득이 가장 큰 다른 허용 녹색을, 그 이득이 문턱 이상이고 0보다 클 때만. (녹색, 가장 큰 예측 이득)."""
    allowed = sorted(int(a) for a in allowed)
    if base not in allowed or len(allowed) < 2:
        raise ValueError("IM 선택이 허용 밖이거나 고를 녹색이 없습니다.")
    if not np.all(np.isfinite(gains)):
        raise ValueError("라운드 학생 예측이 유한하지 않습니다.")
    best = max((a for a in allowed if a != base), key=lambda a: (round(float(gains[a]), 9), -a))
    g = float(gains[best])
    return (best if g >= float(tau) and g > 0 else int(base)), g


def gains_of(cost: np.ndarray, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """이름표(n, 4) → IM 선택 대비 이득(양수 = 그 녹색이 짧음). 허용 밖·굴림 실패는 nan, base 칸은 0."""
    g = cost[np.arange(len(base)), base][:, None] - cost
    g = np.where(mask, g, np.nan)
    g[np.arange(len(base)), base] = 0.0
    return g


def fit_gain(x: np.ndarray, base: np.ndarray, gains: np.ndarray, seed: int, st: dict) -> dict:
    """곳 하나·난수 하나. 이득은 곳의 표준편차로 나눠 배우고(scale), 예측 때 다시 곱한다. 맞추는 칸 = 허용 · 이름표 있음 · base 아님."""
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    mean, std = im.scale_of(x)
    valid = np.isfinite(gains)
    valid[np.arange(len(base)), base] = False
    scale = float(np.nanstd(np.where(valid, gains, np.nan))) if valid.any() else 1.0
    scale = scale if scale > 1e-6 else 1.0
    h1, h2 = st["network"]
    net = tnn.Sequential(tnn.Linear(x.shape[1] + N, h1), tnn.ReLU(), tnn.Linear(h1, h2), tnn.ReLU(), tnn.Linear(h2, N))
    opt = torch.optim.Adam(net.parameters(), lr=float(st["learning_rate"]), weight_decay=float(st["weight_decay"]))
    rng = np.random.default_rng(int(seed))
    X = torch.from_numpy(np.concatenate([(np.asarray(x, np.float32) - mean) / std, np.eye(N, dtype=np.float32)[base]], axis=1))
    B = torch.from_numpy(np.asarray(base, np.int64))
    G = torch.from_numpy(np.nan_to_num(gains / scale).astype(np.float32))
    V = torch.from_numpy(valid)
    net.train()
    for _ in range(int(st["epochs"])):
        order = rng.permutation(len(X))
        for k in range(0, len(order), int(st["batch_size"])):
            i = torch.from_numpy(order[k:k + int(st["batch_size"])])
            adv = net(X[i])
            rel = adv - adv.gather(1, B[i][:, None])
            v = V[i]
            if not bool(v.any()):
                continue
            loss = F.smooth_l1_loss(rel[v], G[i][v], beta=float(st["huber_delta"]))
            if not bool(torch.isfinite(loss)):
                raise ValueError("라운드 학생 손실이 유한하지 않습니다.")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(st["grad_clip"]))
            opt.step()
    net.eval()
    lin = [m for m in net if isinstance(m, tnn.Linear)]
    w = {"mean": mean, "std": std, "scale": np.float32(scale)}
    for k, m in enumerate(lin, 1):
        w[f"w{k}"] = m.weight.detach().numpy().astype(np.float32)
        w[f"b{k}"] = m.bias.detach().numpy().astype(np.float32)
    return w


def ensemble_gains(ws: list[dict], z, base) -> np.ndarray:
    return np.mean([gain_forward(w, z, base) for w in ws], axis=0)


def best_other(g: np.ndarray, mask: np.ndarray, base: np.ndarray) -> np.ndarray:
    """점마다 base가 아닌 허용 녹색 중 가장 큰 예측 이득(없으면 −inf)."""
    m = mask.copy()
    m[np.arange(len(base)), base] = False
    return np.where(m, g, -np.inf).max(axis=1)


def thresholds_of(best: np.ndarray, qs: dict) -> dict:
    """보류 날짜 예측의 '가장 큰 예측 이득' 상위 q 값(그보다 크거나 같으면 바꿈)."""
    best = best[np.isfinite(best)]
    return {k: float(np.quantile(best, 1.0 - q)) for k, q in qs.items()} if len(best) else {k: math.inf for k in qs}


def save_round(path: Path, w: dict, meta: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **w, meta=np.array(json.dumps(meta, ensure_ascii=False)))
    tmp.replace(path)
    return _sha(path)


def load_round(path: Path) -> dict:
    z = np.load(path)
    if json.loads(str(z["meta"])).get("kind") != KIND:
        raise ValueError(f"EQ12R1 라운드 학생이 아닙니다: {path}")
    return {k: z[k] for k in z.files if k != "meta"}


class RoundStudent:
    """chooser 자리. IM(numpy) 선택 b, 라운드 학생(난수 3개 평균)이 문턱 이상 확신하면 다른 허용 녹색."""

    def __init__(self, base_w: dict, round_ws: list[dict] | None, tau: float):
        self.base_w, self.round_ws, self.tau = base_w, round_ws, float(tau)
        self.stats = Counter()

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        z = sig.obs(t, allowed)
        allowed = sorted(allowed)
        b = im.pick(im.scores(self.base_w, z), allowed, int(sig.cur))
        self.stats["decisions"] += 1
        choice = b
        if self.round_ws:
            g = ensemble_gains(self.round_ws, z, [b])[0]
            choice, _ = round_pick(g, allowed, b, self.tau)
            self.stats["changed"] += choice != b
        self.stats["keep"] += choice == sig.cur
        return choice


# ----------------------------------------------------------------------------- 굴림(따로 도는 SUMO)
def _types_only(route_file: Path, out: Path) -> Path:
    root = ET.Element("routes")
    root.extend(ET.parse(route_file).getroot().findall("vType"))
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


class FirstChoice:
    """굴림의 그 곳 chooser: 시작 시각 t0의 판단만 후보 녹색, 그 뒤는 IM."""

    def __init__(self, base, t0: int, candidate: int | None):
        self.base, self.t0, self.candidate, self.used = base, int(t0), candidate, False

    def __call__(self, sig, t, allowed):
        if self.candidate is not None and not self.used and int(t) == self.t0:
            self.used = True
            if self.candidate not in allowed:
                raise ValueError(f"{sig.lay.tls}: 후보 {self.candidate}가 허용 {allowed} 밖")
            return int(self.candidate)
        return self.base(sig, t, allowed)


def restore(job: dict):
    """저장 상태에서 새 SUMO를 t0에 띄우고 측정기·12곳 신호를 되살린다. (env, raw, meter, signals, snap, trail)."""
    from focused_rl import ZoneObservation, zone_queue_reward
    from focused_scenario import AIHUB_YELLOW_S
    from focused_sumo import make_environment
    from network_map import network_12
    stem = Path(job["stem"])
    snap = pickle.loads(stem.with_suffix(".pkl").read_bytes())
    files = Path(job["files"])
    t0 = int(snap["t0"])
    extra = (f"-a {(files / 'neighbors.add.xml').resolve()},{(files / 'target.add.xml').resolve()} {STATE_OPTS} "
             f"--load-state {stem.with_suffix('.xml').resolve()} --begin {t0} --collision-output {Path(job['collisions']).resolve()} --no-step-log true")
    for p in extra.split():
        if " " in p:
            raise ValueError(f"SUMO 경로에 공백이 있으면 안 됩니다: {p}")
    env = make_environment(seed=int(job["eval_seed"]), fixed_ts=True, net_file=network_12(), route_file=files / "types.rou.xml",
                           simulation_duration_sec=t0 + int(job["horizon_s"]) + 10, observation_class=ZoneObservation, reward_fn=zone_queue_reward,
                           additional_sumo_cmd=extra, min_green=15, max_green=120, yellow_time=AIHUB_YELLOW_S)
    start = env._start_simulation

    def start_at_t0():                      # SUMO-RL은 시작 시각을 '-b t'로 넘긴다. --begin을 따로 넘기고 신호 객체 시각만 t0로(explore_netr1_core.restore와 같음)
        env.begin_time = 0
        start()
        env.begin_time = t0
    env._start_simulation = start_at_t0
    try:
        env.reset(seed=int(job["eval_seed"]))
        raw = getattr(env.sumo, "_conn", env.sumo)
        now = int(round(raw.simulation.getTime()))
        if now != t0:
            raise ValueError(f"복원 시각 {now}이 저장 시각 {t0}과 다릅니다.")
        lays = ec.layouts()
        meter = ec.Meter(lays, files / "routes.rou.xml", snap["meter"]["h0"], snap["meter"]["h1"], keep_records=False)
        for k, v in snap["meter"].items():
            setattr(meter, k, v)
        on = set(raw.vehicle.getIDList())
        if on != set(meter.state):
            raise ValueError(f"복원 차 {len(on)}대가 측정기 기록 {len(meter.state)}대와 다릅니다(다른 차 {len(on ^ set(meter.state))}대).")
        for v in on:
            raw.vehicle.subscribe(v, meter.vars)
        for x, s in snap["tls"].items():
            raw.trafficlight.setRedYellowGreenState(x, s)
        return env, raw, meter, lays, snap
    except BaseException:
        env.close()
        raise


def rollout(job: dict) -> dict:
    """후보 하나: 저장 상태에서 job['tls']의 t0 판단만 job['candidate'](None이면 IM)로, 나머지·그 뒤는 IM으로 horizon초."""
    started = time.monotonic()
    env = None
    fd, coll = tempfile.mkstemp(prefix="eq12r_coll_", suffix=".xml")
    os.close(fd)
    try:
        env, raw, meter, lays, snap = restore({**job, "collisions": coll})
        t0, H, tls = int(snap["t0"]), int(job["horizon_s"]), str(job["tls"])
        base = base_models(Path(job["im"]), config(Path(job["config"]))) if job.get("_base") is None else job["_base"]
        trail: list = []
        signals = {}
        for x in ec.TLS:
            stu = RoundStudent(base[x], None, math.inf)
            chooser = FirstChoice(stu, t0, int(job["candidate"]) if x == tls else None)
            sig = TrailSignal(lays[x], snap["handover"], chooser, meter, snap["origin"])
            for k, v in snap["signals"][x].items():
                setattr(sig, k, v)
            sig.trail = trail
            signals[x] = sig
        if any(s.cur is None for s in signals.values()):
            raise ValueError("저장 상태에 아직 넘겨받지 않은 곳이 있습니다.")
        point = next(p for p in snap["points"] if p["tls"] == tls)
        options = peek(signals[tls], t0)
        if options != point["options"]:
            raise ValueError(f"복원 뒤 {tls} 허용 {options}이 저장 {point['options']}과 다릅니다.")
        z = signals[tls].obs(t0, options)
        gap = float(np.max(np.abs(z - np.asarray(point["z"], np.float32))))
        if gap > float(job["tolerance"]):
            raise ValueError(f"복원 뒤 {tls} 입력 68칸이 저장과 다릅니다(최대 차이 {gap:.3g}).")
        b = im.pick(im.scores(base[tls], z), sorted(options), int(signals[tls].cur))
        if b != int(point["im"]):
            raise ValueError(f"복원 뒤 {tls} IM 선택 {b}이 저장 {point['im']}과 다릅니다.")
        zone = ZoneCost(meter)
        for s in signals.values():
            s.tick(raw, t0)
        if not signals[tls].chooser.used:
            raise ValueError(f"{tls}: 굴림 첫 판단에서 후보가 쓰이지 않았습니다.")
        for _ in range(H):
            raw.simulationStep()
            t = int(round(raw.simulation.getTime()))
            meter.tick(raw, t)
            zone.update(meter)
            if t >= t0 + H:
                break
            for s in signals.values():
                s.tick(raw, t)
        jam = jam_of(meter)
        env.close()
        env = None
        import eq12_run as er
        col = er.place_collisions(Path(coll), lays, t0)
        return {"ok": True, "candidate": int(job["candidate"]), "delay": dict(zone.cum), "jam": jam, "z_gap": gap, "collisions": col,
                "trail": trail, "seconds": time.monotonic() - started}
    except BaseException as error:  # noqa: BLE001
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        Path(coll).unlink(missing_ok=True)


# ----------------------------------------------------------------------------- 수집 본 판
class Collector:
    """본 판(IM 운전) 하나의 표본 판단에서 상태를 저장하고 굴림을 pool에 넣는다. 본 판의 같은 300초 값(실행 선택)도 함께 잰다."""

    def __init__(self, pool, job: dict, cfg: dict, base: dict, state_dir: Path, limit: int | None = None):
        self.pool, self.job, self.cfg, self.base = pool, job, cfg, base
        self.r = cfg["rollout"]
        self.state_dir = Path(state_dir)
        self.limit = limit
        self.signals: dict[str, ec.Signal] = {}
        self.trail: list = []
        self.zone: ZoneCost | None = None
        self.points: list[dict] = []
        self.futures: list = []
        self.snapshots = 0
        self.counts = Counter()
        self.by_tls = defaultdict(Counter)
        self.state_bytes_max = 0
        self.files: Path | None = None
        self.marks: dict[int, list[int]] = defaultdict(list)       # t0 + H → 점 번호

    def _files(self, run_dir: Path) -> Path:
        if self.files is None:
            d = self.state_dir / "files"
            d.mkdir(parents=True, exist_ok=True)
            for n in ("routes.rou.xml", "neighbors.add.xml", "target.add.xml"):
                shutil.copy2(run_dir / n, d / n)
            _types_only(d / "routes.rou.xml", d / "types.rou.xml")
            self.files = d
        return self.files

    def after_meter(self, conn, meter, t: int) -> None:
        raw = getattr(conn, "_conn", conn)
        if self.zone is None:
            self.zone = ZoneCost(meter)
        else:
            self.zone.update(meter)
        for k in self.marks.pop(int(t), []):
            p = self.points[k]
            p["main_delay"] = {x: self.zone.cum[x] - p["cum0"][x] for x in ec.TLS}
            p["main_jam"] = jam_of(meter)
            del p["cum0"]
        ho = float(self.job["handover"])
        if t < ho:
            return
        if len(self.signals) < len(ec.TLS) or any(s.cur is None for s in self.signals.values()):
            self.counts["before_all_taken_over"] += 1      # 아직 실제 신호로 도는 곳이 있으면 표본을 뽑지 않는다(복원 SUMO는 그 현시의 지난 시간을 잃음)
            return
        deciding = []
        for x in ec.TLS:
            opts = peek(self.signals.get(x), t)
            if opts is not None:
                self.counts["decisions"] += 1
                if len(opts) >= 2:
                    deciding.append((x, opts))
        elapsed = t - ho
        chosen = []
        for x, opts in deciding:
            c = self.by_tls[x]
            c["choices"] += 1
            if not sampled(self.r["salt"], x, self.job["sid"], elapsed, self.r["fraction"]):
                continue
            c["sampled"] += 1
            if elapsed > float(self.r["last_start_s"]):
                c["late_skipped"] += 1
                continue
            if self.limit is not None and c["points"] >= self.limit:
                continue
            c["points"] += 1
            chosen.append((x, opts))
        if not chosen:
            return
        files = self._files(Path(self.job["run_dir"]))
        stem = self.state_dir / f"s{self.snapshots:04d}"
        self.snapshots += 1
        raw.simulation.saveState(str(stem.with_suffix(".xml")))
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        pts = []
        for x, opts in chosen:
            sig = self.signals[x]
            z = sig.obs(t, opts)
            b = im.pick(im.scores(self.base[x], z), sorted(opts), int(sig.cur))
            pts.append({"tls": x, "options": opts, "im": int(b), "cur": int(sig.cur), "z": z.tolist()})
        snap = {"t0": int(t), "handover": ho, "origin": float(self.job["origin"]), "meter": meter_state(meter),
                "signals": {x: signal_state(s) for x, s in self.signals.items()}, "tls": {x: raw.trafficlight.getRedYellowGreenState(x) for x in ec.TLS},
                "points": pts, "deciding": [x for x, _ in deciding]}
        stem.with_suffix(".pkl").write_bytes(pickle.dumps(snap))
        H = int(self.r["horizon_s"])
        base_job = {"stem": str(stem), "files": str(files), "eval_seed": int(self.job["seed"]), "horizon_s": H, "im": self.job["im"],
                    "config": self.job["config"], "tolerance": float(self.r["restore_tolerance"])}
        for p in pts:
            k = len(self.points)
            self.points.append({**p, "t0": int(t), "elapsed": float(elapsed), "stem": stem.name, "cum0": dict(self.zone.cum), "rollouts": {}})
            self.marks[int(t) + H].append(k)
            for a in p["options"]:
                self.futures.append((k, int(a), self.pool.submit(rollout, {**base_job, "tls": p["tls"], "candidate": int(a)})))
        self.counts["points"] += len(pts)
        self.counts["rollouts"] += sum(len(p["options"]) for p in pts)

    def finish(self) -> dict:
        """굴림을 모두 기다려 점에 붙이고, 실행 선택 굴림 = 본 판 대조(300초 판단, 비용 차이)."""
        cpu, failures = 0.0, []
        H = int(self.r["horizon_s"])
        for k, a, f in self.futures:
            got = f.result()
            cpu += float(got.get("seconds") or 0.0)
            p = self.points[k]
            if not got["ok"]:
                failures.append(f"{p['tls']} t0={p['t0']} 후보 {a}: {got['error']}")
                continue
            p["rollouts"][str(a)] = {"delay": got["delay"], "jam": got["jam"], "collisions": got["collisions"], "z_gap": got["z_gap"], "seconds": got["seconds"]}
            if a == int(p["im"]):
                t0 = p["t0"]
                main = [e for e in self.trail if t0 <= e[0] < t0 + H]
                mine = [tuple(e) for e in got["trail"] if e[0] < t0 + H]
                first = next((i for i, (u, v) in enumerate(zip(main, mine)) if tuple(u) != v), None)
                if first is None and len(main) != len(mine):
                    first = min(len(main), len(mine))
                p["restore"] = {"trail_same": first is None, "first_differ_s": None if first is None else
                                (main[first] if first < len(main) else mine[first])[0] - t0}
        bad = len(failures)
        allowed = max(3, int(float(self.r["max_failed_fraction"]) * max(1, len(self.futures))))
        shutil.rmtree(self.state_dir, ignore_errors=True)
        if bad > allowed:
            raise RuntimeError(f"굴림 실패 {bad}/{len(self.futures)}(허용 {allowed}), 첫 번째: {failures[0]}")
        return {"rollout_cpu_seconds": cpu, "rollout_failures": bad, "first_failure": failures[0] if failures else None,
                "rollouts": len(self.futures), "counts": dict(self.counts), "by_tls": {x: dict(c) for x, c in sorted(self.by_tls.items())},
                "snapshots": self.snapshots, "state_bytes_max": self.state_bytes_max}


@contextlib.contextmanager
def collecting(collector: Collector):
    """er.run_window이 만드는 SUMO 명령에 상태 저장 옵션을 더하고, 측정기 뒤에 수집 고리를, 신호에 전환 기록을 붙인다(끝나면 되돌림)."""
    import focused_sumo as fs
    orig_opts, orig_meter, orig_signal = fs.sumo_output_options, ec.Meter, ec.Signal

    def opts(run_dir):
        command, trip, stats = orig_opts(run_dir)
        return f"{command} {STATE_OPTS}", trip, stats

    class HookedMeter(orig_meter):
        def tick(self, conn, t):
            super().tick(conn, t)
            collector.after_meter(conn, self, int(t))

    class HookedSignal(TrailSignal):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.trail = collector.trail
            collector.signals[self.lay.tls] = self

    fs.sumo_output_options, ec.Meter, ec.Signal = opts, HookedMeter, HookedSignal
    try:
        yield
    finally:
        fs.sumo_output_options, ec.Meter, ec.Signal = orig_opts, orig_meter, orig_signal


def data_jobs(cfg: dict, im_root: Path, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    for w in cfg["data"]["windows"]:
        d, h = str(w["date"]), int(w["hour"])
        rows.append({"name": f"r1data_{w['sid']}", "sid": w["sid"], "date": d, "hour": h, "seed": int(w["seed"]), "policy": "im_collect",
                     "handover": er.handover_of(d, h), "origin": h * 3600 - _warmup(), "out": str(out), "work": str(work), "im": str(im_root),
                     "config": str(CONFIG)})
    return rows


def _warmup() -> float:
    import network_rl as nr
    return float(nr.WARMUP_S)


def collect_job(job: dict, pool, limit: int | None = None) -> dict:
    """자료 판 하나: IM(난수 42) 운전 + 표본 굴림 → data/<sid>.npz, runs/<name>.json.gz."""
    import eq12_run as er
    cfg = config(Path(job["config"]))
    base = base_models(Path(job["im"]), cfg)
    run_dir = Path(job["work"]) / job["name"]
    job = {**job, "run_dir": str(run_dir)}
    state_dir = Path(job["work"]) / f"{job['name']}_states"
    shutil.rmtree(state_dir, ignore_errors=True)
    col = Collector(pool, job, cfg, base, state_dir, limit)
    seats = {}

    def make(x):
        seats[x] = RoundStudent(base[x], None, math.inf)
        return seats[x]
    started = time.time()
    with collecting(col):
        r = er.run_window(job, make)
    main_s = time.time() - started
    info = col.finish()
    r.update(role="data", sid=job["sid"], seat_stats={x: dict(s.stats) for x, s in seats.items()}, collect=info, main_seconds=round(main_s, 1),
             total_seconds=round(time.time() - started, 1))
    arrays = points_to_arrays(col.points, cfg)
    r["data_points"] = int(len(arrays["place"]))
    r["restore"] = {"checked": sum("restore" in p for p in col.points), "trail_same": sum(bool(p.get("restore", {}).get("trail_same")) for p in col.points)}
    out = Path(job["out"])
    dest = out / "data" / f"{job['sid']}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(dest)
    r["data_sha256"] = _sha(dest)
    _write_run(out / "runs" / f"{job['name']}.json.gz", r)
    return {"name": job["name"], "seconds": r["total_seconds"], "points": r["data_points"], "rollouts": info["rollouts"]}


def points_to_arrays(points: list[dict], cfg: dict) -> dict:
    w = float(cfg["rollout"]["terminal_weight_s"])
    n = len(points)
    P = len(ec.TLS)
    cost = np.full((n, N), np.nan, np.float32)
    allc = np.full((n, N, P), np.nan, np.float32)
    coll = np.zeros((n, N), np.int16)
    main = np.full((n, P), np.nan, np.float32)
    for i, p in enumerate(points):
        x = p["tls"]
        for a, ro in p["rollouts"].items():
            lab = label_of(ro["delay"], ro["jam"], w)
            cost[i, int(a)] = lab[x]
            allc[i, int(a)] = [lab[y] for y in ec.TLS]
            coll[i, int(a)] = int(ro["collisions"].get(x, 0))
        if "main_delay" in p:
            lab = label_of(p["main_delay"], p["main_jam"], w)
            main[i] = [lab[y] for y in ec.TLS]
    mask = np.zeros((n, N), np.uint8)
    for i, p in enumerate(points):
        mask[i, p["options"]] = 1
    return {"place": np.array([ec.TLS.index(p["tls"]) for p in points], np.int8), "t0": np.array([p["t0"] for p in points], np.int32),
            "elapsed": np.array([p["elapsed"] for p in points], np.float32), "obs": np.array([p["z"] for p in points], np.float32).reshape(n, ec.OBS_SIZE),
            "allowed": mask, "im": np.array([p["im"] for p in points], np.int8), "cur": np.array([p["cur"] for p in points], np.int8),
            "cost": cost, "cost_all": allc, "collisions": coll, "main_cost_all": main,
            "trail_same": np.array([int(p.get("restore", {}).get("trail_same", -1)) for p in points], np.int8),
            "first_differ_s": np.array([p.get("restore", {}).get("first_differ_s") if p.get("restore", {}).get("first_differ_s") is not None else -1 for p in points], np.int32)}


def _write_run(dest: Path, r: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(r, f, ensure_ascii=False)
    tmp.replace(dest)


# ----------------------------------------------------------------------------- 학습
def load_points(data_dir: Path, cfg: dict, partial: bool = False) -> dict[str, dict]:
    parts = defaultdict(list)
    for w in cfg["data"]["windows"]:
        path = Path(data_dir) / f"{w['sid']}.npz"
        if partial and not path.exists():
            continue
        z = np.load(path)
        for i, x in enumerate(ec.TLS):
            sel = z["place"] == i
            if sel.any():
                parts[x].append({k: z[k][sel] for k in ("obs", "allowed", "im", "cost", "cur")} | {"date": np.full(int(sel.sum()), str(w["date"]))})
    out = {}
    for x in ec.TLS:
        rows = parts.get(x, [])
        out[x] = {k: np.concatenate([r[k] for r in rows]) for k in ("obs", "allowed", "im", "cost", "cur", "date")} if rows else None
    return out


def _fit_job(args):
    key, x, base, gains, seed, st = args
    t = time.time()
    return key, fit_gain(x, base, gains, seed, st), time.time() - t


def train(data_dir: Path, out: Path, workers: int, partial: bool = False) -> dict:
    """곳마다 최종 학생 3개(자료 전부) + 날짜 보류 학생 3개(0926·1030 뺌) → 문턱 τ. out/models/…, train_report.json, done.json."""
    cfg = config()
    st = cfg["training"]
    models = Path(out) / "models"
    pts = load_points(data_dir, cfg, partial)
    hold = set(cfg["holdout"]["dates"])
    jobs = []
    prepared = {}
    for x in ec.TLS:
        d = pts[x]
        mask = d["allowed"].astype(bool) & np.isfinite(d["cost"])
        base = d["im"].astype(np.int64)
        ok = mask[np.arange(len(base)), base] & (mask.sum(axis=1) >= 2)
        g = gains_of(d["cost"][ok].astype(np.float64), base[ok], mask[ok])
        prepared[x] = {"x": d["obs"][ok], "base": base[ok], "gains": g, "mask": mask[ok], "date": d["date"][ok], "dropped": int((~ok).sum())}
        keep = ~np.isin(prepared[x]["date"], list(hold))
        for s in st["seeds"]:
            jobs.append(((x, s, "final"), prepared[x]["x"], prepared[x]["base"], g, s, st))
            jobs.append(((x, s, "holdout"), prepared[x]["x"][keep], prepared[x]["base"][keep], g[keep], s, st))
    fitted = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(_fit_job, j) for j in jobs]):
            key, w, took = f.result()
            fitted[key] = w
            print(f"라운드 학습 끝 {key} {took:.0f}초", flush=True)
    report = {"experiment": EXPERIMENT, "training": st, "holdout": cfg["holdout"], "places": {}}
    hashes = {}
    for x in ec.TLS:
        d = prepared[x]
        finals = [fitted[(x, s, "final")] for s in st["seeds"]]
        holds = [fitted[(x, s, "holdout")] for s in st["seeds"]]
        for s, w in zip(st["seeds"], finals):
            hashes[f"{x}_s{s}.npz"] = save_round(models / f"{x}_s{s}.npz", w, {"kind": KIND, "tls": x, "seed": s, "role": "final"})
        for s, w in zip(st["seeds"], holds):
            hashes[f"holdout/{x}_s{s}.npz"] = save_round(models / "holdout" / f"{x}_s{s}.npz", w, {"kind": KIND, "tls": x, "seed": s, "role": "holdout"})
        isin = np.isin(d["date"], list(hold))
        rep = {"points": int(len(d["base"])), "dropped": d["dropped"], "holdout_points": int(isin.sum()),
               "label_gain_positive_share": float(np.nanmean(best_other(np.nan_to_num(d["gains"], nan=-np.inf), d["mask"], d["base"]) > 0)) if len(d["base"]) else None}
        if isin.any():
            gh = ensemble_gains(holds, d["x"][isin], d["base"][isin])
            bo = best_other(gh, d["mask"][isin], d["base"][isin])
            tau = thresholds_of(bo, cfg["thresholds"])
            rep["tau"] = tau
            real = d["gains"][isin]
            arg = np.where(d["mask"][isin] & (np.arange(N)[None, :] != d["base"][isin][:, None]), gh, -np.inf).argmax(axis=1)
            realized = real[np.arange(int(isin.sum())), arg]
            rep["holdout"] = {k: {"changed_share": float((bo >= t).mean()), "realized_gain_mean": float(np.nanmean(realized[bo >= t])) if (bo >= t).any() else None,
                                  "realized_positive_share": float(np.nanmean(realized[bo >= t] > 0)) if (bo >= t).any() else None} for k, t in tau.items()}
            fin = best_other(ensemble_gains(finals, d["x"], d["base"]), d["mask"], d["base"])
            rep["train_changed_share"] = {k: float((fin >= t).mean()) for k, t in tau.items()}
        else:
            rep["tau"] = {k: math.inf for k in cfg["thresholds"]}
        report["places"][x] = rep
    tau_path = models / "tau.json"
    tau_path.write_text(json.dumps({x: report["places"][x]["tau"] for x in ec.TLS}, ensure_ascii=False, indent=1))
    hashes["tau.json"] = _sha(tau_path)
    (models / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (models / "done.json").write_text(json.dumps({"experiment": EXPERIMENT, "models_sha256": hashes}, ensure_ascii=False, indent=1))
    return report


def check_models(models: Path) -> dict:
    done = json.loads((Path(models) / "done.json").read_text())
    for name, h in done["models_sha256"].items():
        if _sha(Path(models) / name) != h:
            raise SystemExit(f"라운드 학생 파일 해시가 다릅니다: {name}")
    return done


def round_models(models: Path, cfg: dict) -> tuple[dict, dict]:
    check_models(models)
    ws = {x: [load_round(Path(models) / f"{x}_s{s}.npz") for s in cfg["training"]["seeds"]] for x in ec.TLS}
    tau = json.loads((Path(models) / "tau.json").read_text())
    return ws, tau


# ----------------------------------------------------------------------------- 거르기 판
def screen_jobs(cfg: dict, out: Path, work: Path, im_root: Path) -> list[dict]:
    """후보 3개 × 46조각 × 난수 3, IM(난수 42 학생) × 난수 43·44, 고정신호 × 난수 43·44. IM·고정신호의 난수 42는 EQ12IM 저장 판."""
    import eq12_run as er
    rows = []
    for d, h in cfg["screen"]["windows"]:
        d, h = str(d), int(h)
        base = {"date": d, "hour": h, "handover": er.handover_of(d, h), "out": str(out), "work": str(work), "im": str(im_root), "config": str(CONFIG)}
        for s in cfg["screen"]["seeds"]:
            for c in cfg["thresholds"]:
                rows.append({**base, "name": f"{d}_{h:02d}_{c}_{s}", "policy": c, "seed": int(s)})
            if s != 42:
                rows.append({**base, "name": f"{d}_{h:02d}_im42_{s}", "policy": "im", "seed": int(s)})
                rows.append({**base, "name": f"{d}_{h:02d}_fixc_{s}", "policy": "fixc", "seed": int(s)})
    return rows


def screen_job(job: dict) -> dict:
    import eq12_run as er
    cfg = config(Path(job["config"]))
    seats = {}
    if job["policy"] == "fixc":
        make = None
    else:
        base = base_models(Path(job["im"]), cfg)
        if job["policy"] == "im":
            ws, tau = None, {x: {} for x in ec.TLS}
        else:
            ws, tau = round_models(Path(job["models"]), cfg)

        def make(x):
            seats[x] = RoundStudent(base[x], None if ws is None else ws[x], math.inf if ws is None else tau[x][job["policy"]])
            return seats[x]
    r = er.run_window(job, make)
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    _write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": r["seconds"]}


# ----------------------------------------------------------------------------- Colab 조각 실행
def _status(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kw, ensure_ascii=False))


def local_im(im_root: Path, work: Path, cfg: dict) -> Path:
    """IM 학생(난수 42) 12개를 런타임 안으로 복사한다(굴림마다 Drive를 읽지 않게). 해시는 설정과 같아야 한다."""
    dest = Path(work) / "im"
    (dest / "models").mkdir(parents=True, exist_ok=True)
    for x in ec.TLS:
        name = im.model_path(Path("."), x, BASE_SEED).name
        shutil.copy2(Path(im_root) / "models" / name, dest / "models" / name)
    base_models(dest, cfg)
    return dest


def check_job(cfg: dict, im_root: Path, out: Path, work: Path, name: str, pool, limit: int, im_local: Path | None = None) -> dict:
    """점검: 거르기 조각 하나를 수집 장치를 켜고 IM(난수 42, 그 조각 SUMO 난수 42)으로 돌려 EQ12IM 저장 판과 같은지 + 굴림 복원 확인."""
    import eq12_run as er
    d, h = name.split("_")
    job = {"name": f"check_{name}", "sid": f"check_{name}", "date": d, "hour": int(h), "seed": 42, "policy": "im_collect",
           "handover": er.handover_of(d, int(h)), "origin": int(h) * 3600 - _warmup(), "out": str(out / "check"), "work": str(work),
           "im": str(im_local or im_root), "config": str(CONFIG)}
    got = collect_job(job, pool, limit=limit)
    with gzip.open(out / "check" / "runs" / f"{job['name']}.json.gz", "rt") as f:
        mine = json.load(f)
    with gzip.open(Path(im_root) / "runs" / f"{name}_im42_42.json.gz", "rt") as f:
        saved = json.load(f)
    same = mine["network"] == saved["network"] and mine["places"] == saved["places"] and mine["signals"] == saved["signals"]
    z = np.load(out / "check" / "data" / f"{job['sid']}.npz")
    rep = {"name": name, "same_as_eq12im": bool(same), "network": [mine["network"]["mean_delay_s"], saved["network"]["mean_delay_s"]],
           "points": int(len(z["place"])), "rollouts": mine["collect"]["rollouts"], "failures": mine["collect"]["rollout_failures"],
           "first_failure": mine["collect"]["first_failure"], "trail_same": int((z["trail_same"] == 1).sum()), "trail_checked": int((z["trail_same"] >= 0).sum()),
           "rollout_cpu_s_mean": mine["collect"]["rollout_cpu_seconds"] / max(1, mine["collect"]["rollouts"]), "main_seconds": mine["main_seconds"],
           "state_bytes_max": mine["collect"]["state_bytes_max"], **got}
    sel = np.isfinite(z["main_cost_all"][:, 0])
    if sel.any():
        own = z["cost"][np.arange(len(z["place"])), z["im"]]
        main_own = z["main_cost_all"][np.arange(len(z["place"])), z["place"]]
        rep["executed_vs_main_abs_mean"] = float(np.nanmean(np.abs(own - main_own)))
        rep["executed_vs_main_rel_mean"] = float(np.nanmean(np.abs(own - main_own) / np.maximum(1.0, np.abs(main_own))))
    return rep


def run(im_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, check_limit: int = 3) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    status = out / "status" / f"shard{shard}.json"
    im.check_models(Path(im_root) / "models")
    im_local = local_im(im_root, work, cfg)
    with pool_of(workers) as pool:
        # 1) 점검(조각마다 다른 거르기 조각 하나)
        chk_path = out / "check" / f"shard{shard}.json"
        if not chk_path.exists():
            _status(status, phase="check", done=False)
            names = [f"{d}_{int(h):02d}" for d, h in cfg["screen"]["windows"]]
            pick = names[(7 + 11 * shard) % len(names)]
            rep = check_job(cfg, im_root, out, work, pick, pool, check_limit, im_local)
            chk_path.parent.mkdir(parents=True, exist_ok=True)
            chk_path.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
            print("점검", json.dumps(rep, ensure_ascii=False), flush=True)
        rep = json.loads(chk_path.read_text())
        ok = rep["same_as_eq12im"] and rep["failures"] == 0 and rep["trail_checked"] > 0
        if not ok:
            _status(status, phase="check", done=True, ok=False, failed=1, check=rep)
            print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False), flush=True)
            return 1
        # 2) 자료 판(조각 몫)
        mine = [j for k, j in enumerate(data_jobs(cfg, im_local, out, work)) if k % shards == shard]
        todo = [j for j in mine if not (out / "data" / f"{j['sid']}.npz").exists()]
        done = failed = 0
        _status(status, phase="data", jobs=len(mine), left=len(todo), finished=0, failed=0, done=False)
        for j in todo:
            try:
                r = collect_job(j, pool)
                done += 1
                print(f"자료 끝 {r['name']} {r['seconds']}초 점 {r['points']} 굴림 {r['rollouts']}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"자료 실패 {j['name']}: {e!r}", flush=True)
            _status(status, phase="data", jobs=len(mine), left=len(todo) - done - failed, finished=done, failed=failed, done=False)
        if failed:
            _status(status, phase="data", jobs=len(mine), finished=done, failed=failed, done=True, ok=False)
            return 1
        _status(status, phase="data", jobs=len(mine), finished=done, failed=0, done=True, ok=True)
    # 3) 학생(조각 0, 네 조각 자료가 다 끝난 뒤)
    models = out / "models"
    if shard == 0 and not (models / "done.json").exists():
        while not all((out / "data" / f"{w['sid']}.npz").exists() for w in cfg["data"]["windows"]):
            print(time.strftime("%H:%M"), "다른 조각 자료를 기다리는 중", flush=True)
            time.sleep(120)
        _status(status, phase="train", done=False)
        local = work / "r1data"
        local.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(16) as tp:
            list(tp.map(lambda w: shutil.copy2(out / "data" / f"{w['sid']}.npz", local / f"{w['sid']}.npz"), cfg["data"]["windows"]))
        tmp = work / "models_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        train(local, tmp, workers)
        shutil.copytree(tmp / "models", models, dirs_exist_ok=True)
        check_models(models)
    while not (models / "done.json").exists():
        print(time.strftime("%H:%M"), "라운드 학생을 기다리는 중(조각 0이 학습)", flush=True)
        time.sleep(120)
    local_models = work / "r1models"
    shutil.rmtree(local_models, ignore_errors=True)
    shutil.copytree(models, local_models)
    check_models(local_models)
    # 4) 거르기 판
    jobs = [j for k, j in enumerate(screen_jobs(cfg, out, work, im_local)) if k % shards == shard]
    todo = [{**j, "models": str(local_models)} for j in jobs if not (out / "runs" / f"{j['name']}.json.gz").exists()]
    done = failed = 0
    _status(status, phase="screen", jobs=len(jobs), left=len(todo), finished=0, failed=0, done=not todo, ok=True)
    with pool_of(workers) as pool:
        futs = {pool.submit(screen_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"거르기 끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"거르기 실패 {futs[f]['name']}: {e!r}", flush=True)
            _status(status, phase="screen", jobs=len(jobs), left=len(todo) - done - failed, finished=done, failed=failed, done=done + failed == len(todo), ok=failed == 0)
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _load(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def summary(root: Path, im_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    root, im_root = Path(root), Path(im_root)
    want = screen_jobs(cfg, root, Path("/tmp"), im_root)
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in want}
    for d, h in cfg["screen"]["windows"]:
        for p in ("im42", "fixc"):
            n = f"{d}_{int(h):02d}_{p}_42"
            paths[n] = im_root / "runs" / f"{n}.json.gz"
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(_load, have.values())))
    pols = ["fixc", "im42", *cfg["thresholds"]]
    by = {p: defaultdict(list) for p in pols}
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
    full = [k for k in by["im42"] if all(len(by[p].get(k, [])) == len(cfg["screen"]["seeds"]) for p in pols)]
    sub = {p: {k: by[p][k] for k in full} for p in pols}
    rep: dict = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    tr = root / "models" / "train_report.json"
    rep["training"] = json.loads(tr.read_text()) if tr.exists() else None
    rep["data"] = data_summary(root, cfg)
    if full:
        rows = {}
        for x in [*ec.TLS, "network"]:
            get = im._net if x == "network" else im._place(x)
            rows[x] = {c: im._paired(sub[c], sub["im42"], get) for c in cfg["thresholds"]}
            rows[x]["im_vs_fixc"] = im._paired(sub["im42"], sub["fixc"], get)
            for c in cfg["thresholds"]:
                rows[x][f"{c}_vs_fixc"] = im._paired(sub[c], sub["fixc"], get)
        rep["compare"] = rows
        net = rows["network"]
        best = max(cfg["thresholds"], key=lambda c: net[c]["gain_s"])
        b = net[best]
        adopted = b["gain_s"] >= float(cfg["adopt"]["min_gain_s"]) and b["t95"][0] > 0
        rep["decision"] = {"best": best, "gain_s": b["gain_s"], "t95": b["t95"], "adopted": bool(adopted), "method1_final": best if adopted else "IM(난수 42)"}
        jam = ("20220823", 8)
        if jam in full:
            rest = {p: {k: v for k, v in sub[p].items() if k != jam} for p in pols}
            rep["without_0823_08"] = {c: im._paired(rest[c], rest["im42"], im._net) for c in cfg["thresholds"]}
        rep["seat_stats"] = {c: {x: _share([r["seat_stats"].get(x, {}) for v in sub[c].values() for r in v]) for x in ec.TLS} for c in cfg["thresholds"]}
        rep["safety"] = {p: {x: {"collisions": sum(r["place_collisions"][x] for v in sub[p].values() for r in v),
                                 "min_green_violations": sum(r["signals"].get(x, {}).get("min_green_violations", 0) for v in sub[p].values() for r in v)} for x in ec.TLS}
                         for p in pols}
        rep["collisions_total"] = {p: sum(r.get("collisions_total") or 0 for v in sub[p].values() for r in v) for p in pols}
    out.mkdir(parents=True, exist_ok=True)
    (out / "r1_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / "r1_summary.md").write_text(markdown(rep))
    return rep


def _share(stats: list[dict]) -> dict:
    d = sum(s.get("decisions", 0) for s in stats)
    return {"decisions": d, "changed_share": sum(s.get("changed", 0) for s in stats) / max(1, d), "keep_share": sum(s.get("keep", 0) for s in stats) / max(1, d)}


def data_summary(root: Path, cfg: dict) -> dict | None:
    files = [Path(root) / "data" / f"{w['sid']}.npz" for w in cfg["data"]["windows"]]
    files = [f for f in files if f.exists()]
    if not files:
        return None
    n, per, same, checked, gaps = 0, Counter(), 0, 0, []
    for f in files:
        z = np.load(f)
        n += len(z["place"])
        per.update(int(p) for p in z["place"])
        same += int((z["trail_same"] == 1).sum())
        checked += int((z["trail_same"] >= 0).sum())
        idx = np.arange(len(z["place"]))
        own = z["cost"][idx, z["im"]]
        main = z["main_cost_all"][idx, z["place"]]
        gaps.extend(np.abs(own - main)[np.isfinite(own - main)].tolist())
    return {"windows": len(files), "points": n, "per_place": {ec.TLS[k]: v for k, v in sorted(per.items())}, "trail_same": same, "trail_checked": checked,
            "executed_vs_main_abs_mean": float(np.mean(gaps)) if gaps else None, "executed_vs_main_abs_median": float(np.median(gaps)) if gaps else None}


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 5-2 라운드 1번(판 {rep['runs']}/{rep['expected_runs']}, 거르기 2일 {rep['windows']}조각 × 난수 3, 판정 아님)", ""]
    d = rep.get("data")
    if d:
        L += [f"자료: {d['windows']}판, 점 {d['points']:,}개, 실행 선택 굴림 300초 판단이 본 판과 같은 점 {d['trail_same']}/{d['trail_checked']}, "
              f"실행 선택 이름표 − 본 판 |차| 평균 {d['executed_vs_main_abs_mean']:.1f}(중앙값 {d['executed_vs_main_abs_median']:.1f}) 차·초", ""]
    t = rep.get("training")
    if t:
        L += ["| 곳 | 점 | 이름표상 IM보다 나은 녹색이 있는 점 | 문턱 R05·R10·R20 | 보류 날짜 바꾼 비율(R10) | 보류 날짜 실제 이득 평균(R10) |", "|---|---:|---:|---|---:|---:|"]
        for x, v in t["places"].items():
            tau = v["tau"]
            h = (v.get("holdout") or {}).get("R10") or {}
            L.append(f"| {x} | {v['points']:,} | {v['label_gain_positive_share'] or 0:.2f} | {' · '.join(f'{tau[k]:.0f}' for k in tau)} | "
                     f"{h.get('changed_share') or 0:.3f} | {h.get('realized_gain_mean') if h.get('realized_gain_mean') is not None else float('nan'):.1f} |")
        L.append("")
    if rep.get("compare"):
        cs = list(rep["decision"] and rep["compare"]["network"].keys())
        cands = [c for c in cs if not c.endswith("_vs_fixc") and c != "im_vs_fixc"]
        L += ["## 거르기(양수 = 앞쪽이 짧음, 조각마다 난수 3개 평균)", "",
              "| 곳 | 고정신호 | IM | IM 감소율 | " + " | ".join(f"{c} − IM [t95]" for c in cands) + " |", "|---|---:|---:|---:|" + "---:|" * len(cands)]
        for x, v in rep["compare"].items():
            a = v["im_vs_fixc"]
            L.append(f"| {'도로망' if x == 'network' else x} | {a['b_s']:.2f} | {a['a_s']:.2f} | {a['pct']:+.1f}% | " +
                     " | ".join(f"{v[c]['gain_s']:+.2f} [{v[c]['t95'][0]:+.2f}, {v[c]['t95'][1]:+.2f}]" for c in cands) + " |")
        dec = rep["decision"]
        L += ["", f"고르기: {dec['best']} (도로망 {dec['gain_s']:+.2f}초 [{dec['t95'][0]:+.2f}, {dec['t95'][1]:+.2f}]) → "
              f"{'채택' if dec['adopted'] else '미채택'}, 방법 1 최종 = {dec['method1_final']}"]
        if rep.get("without_0823_08"):
            L.append("참고(0823 8시 뺌): " + ", ".join(f"{c} {v['gain_s']:+.2f} [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]" for c, v in rep["without_0823_08"].items()))
        L += ["", "바꾼 비율: " + "; ".join(f"{c} " + ", ".join(f"{x[:6]} {s['changed_share']:.3f}" for x, s in v.items()) for c, v in rep["seat_stats"].items()), "",
              "교차로 안 충돌(판 합): " + "; ".join(f"{p} " + ", ".join(f"{x[:6]} {s['collisions']}" for x, s in v.items() if s["collisions"]) for p, v in rep["safety"].items()),
              "도로망 충돌(판 합): " + ", ".join(f"{p} {n}" for p, n in rep["collisions_total"].items())]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--im-root", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--im", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("check")
    c.add_argument("--name", required=True)
    c.add_argument("--im", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--limit", type=int, default=3)
    c.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--partial", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--im", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config(a.im_root)
        print(json.dumps({"data": len(cfg["data"]["windows"]), "screen": len(cfg["screen"]["windows"])}))
        return 0
    if a.cmd == "run":
        return run(a.im, a.out, a.work, a.shard, a.shards, a.workers)
    if a.cmd == "check":
        cfg = config()
        with pool_of(a.workers) as pool:
            rep = check_job(cfg, a.im, a.out, a.work, a.name, pool, a.limit)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "train":
        rep = train(a.data, a.out, a.workers, a.partial)
        print(json.dumps({x: v["tau"] for x, v in rep["places"].items()}, ensure_ascii=False, indent=1))
        return 0
    rep = summary(a.root, a.im, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
