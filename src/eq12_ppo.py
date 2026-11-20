"""EQ12P2(6단계 방법 2) — 12곳이 신경망 하나를 함께 쓰는 PPO, 빈 신경망에서(사전 등록 5절 '6단계 방법 2 세부').

학습: 판(조각 하나 = 준비 30분 + 넘겨받은 뒤 60분)을 eq12_run.run_window로 돌리며 12곳 모두 같은 신경망이 허용 녹색 중 확률로 고른다.
  곳마다 판단 지점 기록(입력 68칸 + 곳 구분 12칸, 허용, 행동, 로그 확률)과 1초마다 그 곳 지연(eq12_round.ZoneCost, 방법 1 이름표와 같은 정의)을
  모아 판단 사이 할인 보상을 만들고, 판 8개마다 TUNE1 PPO_64(286절)와 같은 갱신을 한다. 판 끝은 시간 제한이라 끝 상태의 평가자 값으로 잇는다.
실행·거르기: 신경망만. 허용 칸 중 점수가 가장 큰 녹색(같으면 지금 녹색, 그다음 작은 번호, 방법 1과 같음).
eq12_common·eq12_run은 고치지 않는다(측정기 뒤 고리를 실행할 때만 끼운다).

사용:
  .venv/bin/python src/eq12_ppo.py make-config --r1-data results/explore/eq12_20261118/r1/colab/data
  .venv/bin/python src/eq12_ppo.py check --im <eq12_im> --out <dir> --work <dir>
  .venv/bin/python src/eq12_ppo.py train --seed 42 --out <dir> --work <dir> --workers 8 [--episodes 4 --per-update 2 --warmup 1 --marks 4]
  .venv/bin/python src/eq12_ppo.py screen-one --model <marks/e500> --name 20220820_08_p2s42e500_42 --out <dir> --work <dir>
  .venv/bin/python src/eq12_ppo.py run --im <Drive>/eq12_im --out <Drive>/eq12_p2 --work /content/eq12p --shard 0 --workers 8
  .venv/bin/python src/eq12_ppo.py summary --root <eq12_p2> --im <eq12_im> --r1 <eq12_r1> --out <dir>
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_round as rd  # noqa: E402

CONFIG = PROJECT / "config/eq12_p2_v1.json"
EXPERIMENT = "EQ12P2_V1"
KIND = "EQ12P2_PPO_V1"
SEEDS = [42, 43, 44]
NETWORK = [64, 64]
N = im.N_GREENS
SIZE = ec.OBS_SIZE_SHARED                     # 68 + 곳 구분 12 = 80
# TUNE1 PPO_64와 같은 값(src/explore_tune.py PPO, 286절)
PPO = {"episodes_per_update": 8, "critic_warmup_updates": 2, "learning_rate": 0.0003, "adam_eps": 1e-05, "n_epochs": 10, "batch_size": 64, "clip_range": 0.2,
       "gamma_per_5s": 0.99, "gae_lambda_per_5s": 0.95, "normalize_advantage": True, "ent_coef": 0.0, "vf_coef": 0.5, "max_grad_norm": 0.5, "target_kl": None}
TRAINING = {"seeds": SEEDS, "episodes": 1500, "marks": [500, 1000, 1500], "max_discarded": 30, "episode_max_seconds": 3600.0, "reward_scale": 1000.0, "salt": "eq12p2"}
SCREEN_SEEDS = [42, 43, 44]
CHECK = {"window": ["20220823", 3], "seed": 42, "episode_s": 900}
CODE = ("src/eq12_common.py", "src/eq12_run.py", "src/eq12_round.py", "src/eq12_imit.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")
INPUTS = im.INPUTS
SHARDS = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- 설정
def make_config(r1_data: Path) -> dict:
    """입력 눈금 = EQ12R1 자료 지점(IM이 운전한 상태)의 68칸 평균·표준편차(12곳 합침), 곳 구분 12칸은 0·1 그대로."""
    r1c = rd.config()
    imc = im.config()
    files = [Path(r1_data) / f"{w['sid']}.npz" for w in r1c["data"]["windows"]]
    obs = np.concatenate([np.load(f)["obs"] for f in files]).astype(np.float32)
    mean, std = im.scale_of(obs)
    mean = np.concatenate([mean, np.zeros(len(ec.TLS), np.float32)])
    std = np.concatenate([std, np.ones(len(ec.TLS), np.float32)])
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md(v1, 5절 '6단계 방법 2 세부')",
           "network": NETWORK, "input_size": SIZE, "ppo": PPO, "training": TRAINING,
           "scale": {"source": "EQ12R1 자료 data/<조각>.npz의 obs(IM 운전 상태, 12곳 합침) + 곳 구분 12칸(평균 0, 표준편차 1)", "points": int(len(obs)),
                     "obs_sha256": hashlib.sha256(obs.tobytes()).hexdigest(), "mean": [float(v) for v in mean], "std": [float(v) for v in std]},
           "data": {"source": "config/eq12_r1_v1.json data.windows(EQ12TEACH·EQ12R1과 같은 253조각)", "windows": r1c["data"]["windows"]},
           "screen": {"windows": imc["screen"]["windows"], "seeds": SCREEN_SEEDS,
                      "baselines": "고정신호·IM 난수 42: eq12_im/runs, 난수 43·44와 R05: eq12_r1/runs(같은 코드·Colab)"},
           "check": CHECK,
           "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()}, "code_sha256": {c: _sha(PROJECT / c) for c in CODE},
           "im_config_sha256": _sha(im.CONFIG), "r1_config_sha256": _sha(rd.CONFIG)}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12P2 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if _sha(im.CONFIG) != cfg["im_config_sha256"] or _sha(rd.CONFIG) != cfg["r1_config_sha256"]:
        raise SystemExit("EQ12IM·EQ12R1 설정이 바뀌었습니다.")
    if cfg["ppo"] != PPO or cfg["training"] != TRAINING or cfg["network"] != NETWORK:
        raise SystemExit("PPO·학습 설정이 코드와 다릅니다.")
    return cfg


def scale_of(cfg: dict) -> dict:
    return {"mean": np.asarray(cfg["scale"]["mean"], np.float32), "std": np.asarray(cfg["scale"]["std"], np.float32)}


# ----------------------------------------------------------------------------- 학습 판 순서(결과와 무관한 해시)
def episode_of(cfg: dict, seed: int, idx: int) -> dict:
    """판 idx: 253조각을 바퀴마다 새로 섞어 돈다. 첫 바퀴는 EQ12TEACH와 같은 SUMO 난수, 다음 바퀴는 조각·바퀴로 정한 새 난수."""
    wins = cfg["data"]["windows"]
    p, k = divmod(int(idx), len(wins))
    order = np.random.default_rng(_h(TRAINING["salt"], "order", seed, p)).permutation(len(wins))
    w = wins[int(order[k])]
    sumo = int(w["seed"]) if p == 0 else _h(TRAINING["salt"], "sumo", w["sid"], p) % 100000 + 1
    return {"sid": w["sid"], "date": str(w["date"]), "hour": int(w["hour"]), "seed": int(sumo), "pass": int(p)}


# ----------------------------------------------------------------------------- 신경망(TUNE PPOLearner와 같은 구조·초기화·이름)
def _torch():
    import torch
    from torch import nn as tnn
    return torch, tnn


def make_actor(scale: dict, hidden=NETWORK):
    """explore_tune.TuneNet과 같다: 고정 눈금 → (Linear, ReLU) × 은닉 → 녹색 4칸. small_head로 마지막 층을 작게(SB3 기본)."""
    torch, tnn = _torch()

    class Actor(tnn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.as_tensor(scale["mean"], dtype=torch.float32))
            self.register_buffer("std", torch.as_tensor(scale["std"], dtype=torch.float32))
            layers, last = [], len(scale["mean"])
            for width in hidden:
                layers += [tnn.Linear(last, int(width)), tnn.ReLU()]
                last = int(width)
            layers.append(tnn.Linear(last, N))
            self.net = tnn.Sequential(*layers)

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

        def small_head(self, gain: float = 0.01):
            head = self.net[-1]
            tnn.init.orthogonal_(head.weight, gain)
            tnn.init.zeros_(head.bias)
            return self
    return Actor()


def make_critic(scale: dict, hidden=NETWORK):
    """explore_tune.TuneCritic과 같다: tanh, 직교 초기화(은닉 √2, 출력 1)."""
    torch, tnn = _torch()

    class Critic(tnn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.as_tensor(scale["mean"], dtype=torch.float32))
            self.register_buffer("std", torch.as_tensor(scale["std"], dtype=torch.float32))
            layers, last = [], len(scale["mean"])
            for width in hidden:
                layers += [tnn.Linear(last, int(width)), tnn.Tanh()]
                last = int(width)
            self.body = tnn.Sequential(*layers)
            self.out = tnn.Linear(last, 1)
            for layer in self.body:
                if isinstance(layer, tnn.Linear):
                    tnn.init.orthogonal_(layer.weight, math.sqrt(2.0))
                    tnn.init.zeros_(layer.bias)
            tnn.init.orthogonal_(self.out.weight, 1.0)
            tnn.init.zeros_(self.out.bias)

        def forward(self, x):
            return self.out(self.body((x - self.mean) / self.std)).squeeze(1)
    return Critic()


def actor_bytes(actor) -> bytes:
    torch, _ = _torch()
    buf = io.BytesIO()
    torch.save(actor.state_dict(), buf)
    return buf.getvalue()


def actor_from_bytes(raw: bytes, scale: dict):
    torch, _ = _torch()
    a = make_actor(scale)
    a.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    a.eval()
    return a


def weights_of(actor) -> dict:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in actor.state_dict().items()}
    return {"mean": sd["mean"], "std": sd["std"], "w1": sd["net.0.weight"], "b1": sd["net.0.bias"], "w2": sd["net.2.weight"], "b2": sd["net.2.bias"],
            "w3": sd["net.4.weight"], "b3": sd["net.4.bias"]}


def scores(w: dict, z: np.ndarray) -> np.ndarray:
    """numpy 앞 계산(행위자 점수, 흉내 학생과 같은 모양). z: (n, 80) 또는 (80,)."""
    return im.scores(w, z)


def mask_of(allowed) -> np.ndarray:
    return np.isin(np.arange(N), np.asarray(sorted(allowed), dtype=np.int64))


def z_of(sig: ec.Signal, t: int, allowed) -> np.ndarray:
    return np.concatenate([sig.obs(t, allowed), ec.one_hot(sig.lay.tls)]).astype(np.float32)


# ----------------------------------------------------------------------------- 보상(순수 계산)
def rewards_of(times: list[int], cum: np.ndarray, base: int, t_end: int, gamma_per_5s: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """판단 시각 t_k마다 r_k = −Σ_{s=t_k+1}^{t_(k+1)} γ1^(s−t_k−1) · (cum[s] − cum[s−1]) ÷ scale, 간격 = t_(k+1) − t_k(마지막은 t_end).
    cum[i]는 시각 base + i의 그 곳 누적 지연(그 초까지). γ1 = γ(5초당)^(1/5)."""
    g1 = float(gamma_per_5s) ** 0.2
    n = len(times)
    r, gaps = np.zeros(n), np.zeros(n)
    for k, t in enumerate(times):
        nxt = times[k + 1] if k + 1 < n else int(t_end)
        if not (base <= t < nxt):
            raise ValueError(f"판단 시각이 올바르지 않습니다: {t} → {nxt} (시작 {base})")
        inc = cum[t + 1 - base:nxt + 1 - base] - cum[t - base:nxt - base]
        if len(inc) != nxt - t:
            raise ValueError("누적 지연 기록에 빈 초가 있습니다.")
        r[k] = -float(np.dot(g1 ** np.arange(len(inc)), inc)) / float(scale)
        gaps[k] = nxt - t
    return r, gaps


def gae(rewards, discounts, factors, values, next_values) -> np.ndarray:
    """arena3_ppo.gae와 같은 식(끝 전이도 다음 값으로 잇는다: 판 끝은 시간 제한). A_k = δ_k + c_k·A_(k+1)."""
    adv = np.zeros(len(rewards), dtype=np.float64)
    last = 0.0
    for k in range(len(rewards) - 1, -1, -1):
        delta = float(rewards[k]) + float(discounts[k]) * float(next_values[k]) - float(values[k])
        last = delta + float(factors[k]) * last
        adv[k] = last
    return adv


# ----------------------------------------------------------------------------- 학습 판(일꾼)
class EpisodeTimeout(Exception):
    pass


@contextlib.contextmanager
def costed(series: dict):
    """er.run_window이 만드는 측정기 뒤에 곳 지연 누적(ZoneCost)을 붙인다: series[t] = 12곳 누적(넘겨받은 뒤부터)."""
    orig = ec.Meter

    class CostMeter(orig):
        def tick(self, conn, t):
            super().tick(conn, t)
            zc = getattr(self, "_zc", None)
            if zc is None:
                self._zc = zc = rd.ZoneCost(self)
            else:
                zc.update(self)
            if t >= self.h0:
                series[int(t)] = np.asarray([zc.cum[x] for x in ec.TLS], np.float64)

    ec.Meter = CostMeter
    try:
        yield
    finally:
        ec.Meter = orig


class Sampler:
    """학습 운전: 12곳이 같은 행위자로 허용 녹색 중 확률로 고른다(TUNE pick과 같은 계산). 판단 지점마다 기록."""

    def __init__(self, actor, rng_seed: int, deadline: float):
        self.actor, self.rng, self.deadline = actor, random.Random(int(rng_seed)), float(deadline)
        self.traj = {x: [] for x in ec.TLS}
        self.sigs: dict[str, ec.Signal] = {}

    def chooser(self, x: str):
        torch, _ = _torch()

        def choose(sig, t, allowed):
            if time.monotonic() > self.deadline:
                raise EpisodeTimeout(f"실제 시간 상한을 넘었습니다(시각 {t})")
            self.sigs[x] = sig
            z = z_of(sig, t, allowed)
            mask = mask_of(allowed)
            with torch.no_grad():
                s = self.actor(torch.from_numpy(z).view(1, -1))[0]
            if not bool(torch.isfinite(s).all()):
                raise ValueError("행위자 점수가 유한하지 않습니다.")
            logp = torch.log_softmax(s.double().masked_fill(~torch.from_numpy(mask), float("-inf")), dim=0).numpy()
            valid = sorted(int(a) for a in allowed)
            a = self.rng.choices(valid, weights=[math.exp(logp[k]) for k in valid])[0]
            self.traj[x].append((int(t), z, mask, int(a), float(logp[a])))
            return a
        return choose


def end_obs(sig: ec.Signal, t: int) -> np.ndarray:
    """판 끝 상태의 입력(평가자 값으로 잇기). 전환 중이면 허용 = 받을 녹색 하나로 본다. 상태는 바꾸지 않는다."""
    if sig.switch_at is not None:
        options = [int(sig.target)]
    else:
        log, served = sig.log.copy(), list(sig.served)
        try:
            options, _ = sig.allowed(t, t - sig.since)
        finally:
            sig.log, sig.served = log, served
    return z_of(sig, t, options)


def run_episode(job: dict, actor, settings: dict, scale_r: float) -> dict:
    """판 하나(학습 운전) → 곳마다 궤적. job: name, date, hour, seed, handover, work, rng_seed, max_seconds, (until)."""
    import eq12_run as er
    import network_rl as nr
    series: dict[int, np.ndarray] = {}
    sampler = Sampler(actor, job["rng_seed"], time.monotonic() + float(job["max_seconds"]))
    with costed(series):
        r = er.run_window(job, sampler.chooser)
    handover = int(job["handover"])
    t_end = handover + nr.CONTROL_S if job.get("until") is None else min(handover + nr.CONTROL_S, int(job["until"]))
    ts = sorted(series)
    if not ts or ts[0] != handover or ts[-1] != t_end or len(ts) != t_end - handover + 1:
        raise RuntimeError(f"누적 지연 기록이 {handover}~{t_end}초를 빈틈없이 덮지 않습니다({ts[:1]}~{ts[-1:]}, {len(ts)}개).")
    cum = np.stack([series[t] for t in ts])
    traj = {}
    for k, x in enumerate(ec.TLS):
        rows = [row for row in sampler.traj[x] if row[0] < t_end]
        if not rows:
            continue
        times = [row[0] for row in rows]
        rew, gaps = rewards_of(times, cum[:, k], handover, t_end, settings["gamma_per_5s"], scale_r)
        flat, _ = rewards_of(times, cum[:, k], handover, t_end, 1.0, scale_r)          # 할인 없는 합 = −(첫 판단 뒤 지연) ÷ scale(장부 점검)
        traj[x] = {"t": np.asarray(times, np.int64), "obs": np.stack([row[1] for row in rows]), "mask": np.stack([row[2] for row in rows]),
                   "act": np.asarray([row[3] for row in rows], np.int64), "logp": np.asarray([row[4] for row in rows], np.float64),
                   "rew": rew, "gap": gaps, "end": end_obs(sampler.sigs[x], t_end), "cost": float(cum[-1, k] - cum[0, k]),
                   "cost_from_first": float(cum[-1, k] - cum[times[0] - handover, k]), "flat_sum": float(flat.sum())}
    sig = r["signals"]
    rules = {x: sum(v for kk, v in sig.get(x, {}).items() if kk.startswith("rule_")) for x in ec.TLS}
    metrics = {"network_mean_delay_s": (r["network"] or {}).get("mean_delay_s"), "vehicles": (r["network"] or {}).get("vehicles"),
               "places_mean_delay_s": {x: r["places"][x]["mean_delay_s"] for x in ec.TLS}, "collisions_total": r.get("collisions_total"),
               "place_collisions": sum(r["place_collisions"].values()), "run_seconds": r["seconds"],
               "choices": {x: len(sampler.traj[x]) for x in ec.TLS},
               "choice_points": {x: sig.get(x, {}).get("decisions", 0) - rules[x] for x in ec.TLS},
               "switches": {x: sum(v for kk, v in sig.get(x, {}).items() if ">" in kk) for x in ec.TLS},
               "min_green_violations": sum(sig.get(x, {}).get("min_green_violations", 0) for x in ec.TLS)}
    return {"traj": traj, "metrics": metrics, "run": r}


def episode_worker(job: dict) -> dict:
    started = time.monotonic()
    work = Path(job["work"]) / job["name"]
    try:
        torch, _ = _torch()
        torch.set_num_threads(1)
        actor = actor_from_bytes(job["actor"], job["scale"])
        try:
            got = run_episode({**job, "work": str(work)}, actor, job["settings"], float(job["reward_scale"]))
        except EpisodeTimeout as e:
            return {"ok": True, "status": "discard", "name": job["name"], "reason": str(e), "seconds": time.monotonic() - started}
        return {"ok": True, "status": "ok", "name": job["name"], "traj": got["traj"], "metrics": got["metrics"], "seconds": time.monotonic() - started}
    except BaseException as e:  # noqa: BLE001
        return {"ok": False, "status": "error", "name": job["name"], "errors": [f"{type(e).__name__}: {e}"], "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------- 학습기(TUNE PPOLearner.update와 같은 순서)
class Learner:
    def __init__(self, seed: int, scale: dict, settings: dict):
        torch, _ = _torch()
        torch.manual_seed(int(seed))
        self.seed, self.settings = int(seed), settings
        self.actor = make_actor(scale).small_head()
        self.critic = make_critic(scale)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(settings["learning_rate"]), eps=float(settings["adam_eps"]))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(settings["learning_rate"]), eps=float(settings["adam_eps"]))
        self.rng = np.random.default_rng(self.seed + 300_000)
        self.updates = 0

    def batch_of(self, tr: dict, lam: float) -> dict:
        torch, _ = _torch()
        g = float(self.settings["gamma_per_5s"])
        obs = np.asarray(tr["obs"], np.float32)
        nxt = np.concatenate([obs[1:], np.asarray(tr["end"], np.float32)[None]], axis=0)
        with torch.no_grad():
            v = self.critic(torch.from_numpy(obs)).numpy().astype(np.float64)
            nv = self.critic(torch.from_numpy(nxt)).numpy().astype(np.float64)
        steps = np.asarray(tr["gap"], np.float64) / ec.DECISION_S
        adv = gae(tr["rew"], g ** steps, (g * float(lam)) ** steps, v, nv)
        return {"obs": obs, "mode": np.asarray(tr["act"], np.int64), "mask": np.asarray(tr["mask"], bool), "log_prob": np.asarray(tr["logp"], np.float64),
                "advantages": adv, "returns": adv + v, "values": v}

    def absorb(self, results: list[dict]) -> dict:
        warm = self.updates < int(self.settings["critic_warmup_updates"])
        lam = 1.0 if warm else float(self.settings["gae_lambda_per_5s"])
        parts = [self.batch_of(tr, lam) for r in results for x in ec.TLS if (tr := r["traj"].get(x)) is not None and len(tr["act"])]
        self.updates += 1
        if not parts:
            return {"decisions": 0, "warmup": warm, "actor_updated": False}
        batch = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return {"warmup": warm, **self.update(batch, update_actor=not warm)}

    def update(self, batch: dict, update_actor: bool) -> dict:
        """explore_tune.PPOLearner.update와 같다: 에포크마다 섞고, 미니배치마다 이득 정규화 → 클립 목적 → 평가자 MSE."""
        torch, tnn = _torch()
        F = torch.nn.functional
        s = self.settings
        n = len(batch["obs"])
        obs, mode, mask = torch.from_numpy(batch["obs"]), torch.from_numpy(batch["mode"]), torch.from_numpy(batch["mask"])
        old, adv_all, ret = torch.from_numpy(batch["log_prob"]).float(), torch.from_numpy(batch["advantages"]).float(), torch.from_numpy(batch["returns"]).float()
        clip, size = float(s["clip_range"]), int(s["batch_size"])
        log = {"policy_loss": [], "value_loss": [], "approx_kl": [], "clip_fraction": [], "entropy": []}
        stopped = False
        for _ in range(int(s["n_epochs"])):
            order = self.rng.permutation(n)
            for start in range(0, n, size):
                ix = torch.from_numpy(order[start:start + size])
                if update_actor:
                    logits = self.actor(obs[ix]).masked_fill(~mask[ix], float("-inf"))
                    logp = torch.log_softmax(logits, dim=1).gather(1, mode[ix].view(-1, 1)).squeeze(1)
                    log_ratio = logp - old[ix]
                    ratio = torch.exp(log_ratio)
                    adv = adv_all[ix]
                    if s["normalize_advantage"] and len(ix) > 1:
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv).mean()
                    ent = _entropy(logits).mean()
                    loss = pg - float(s["ent_coef"]) * ent
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("PPO 행위자 손실이 유한하지 않습니다.")
                    with torch.no_grad():
                        kl = float(((ratio - 1.0) - log_ratio).mean())
                    if s["target_kl"] is not None and kl > 1.5 * float(s["target_kl"]):
                        stopped = True
                        break
                    self.actor_opt.zero_grad()
                    loss.backward()
                    tnn.utils.clip_grad_norm_(self.actor.parameters(), float(s["max_grad_norm"]))
                    self.actor_opt.step()
                    log["policy_loss"].append(float(pg.detach()))
                    log["approx_kl"].append(kl)
                    log["clip_fraction"].append(float(((ratio.detach() - 1.0).abs() > clip).float().mean()))
                    log["entropy"].append(float(ent.detach()))
                vloss = float(s["vf_coef"]) * F.mse_loss(self.critic(obs[ix]), ret[ix])
                if not bool(torch.isfinite(vloss)):
                    raise ValueError("PPO 평가자 손실이 유한하지 않습니다.")
                self.critic_opt.zero_grad()
                vloss.backward()
                tnn.utils.clip_grad_norm_(self.critic.parameters(), float(s["max_grad_norm"]))
                self.critic_opt.step()
                log["value_loss"].append(float(vloss.detach()))
            if stopped:
                break
        var = float(np.var(batch["returns"]))
        explained = 1.0 - float(np.var(batch["returns"] - batch["values"])) / var if var > 0 else None
        return {"decisions": int(n), "actor_updated": bool(update_actor), "stopped_by_kl": stopped, "explained_variance": explained,
                "advantage_std": float(np.std(batch["advantages"])), **{k: (float(np.mean(v)) if v else None) for k, v in log.items()}}

    def payload(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "rng": self.rng.bit_generator.state, "updates": self.updates}

    def restore(self, p: dict) -> None:
        self.actor.load_state_dict(p["actor"])
        self.critic.load_state_dict(p["critic"])
        self.actor_opt.load_state_dict(p["actor_opt"])
        self.critic_opt.load_state_dict(p["critic_opt"])
        self.rng.bit_generator.state = p["rng"]
        self.updates = int(p["updates"])


def _entropy(logits):
    """arena3_ppo.entropy와 같다: 막힌 칸(−inf)을 빼고 더한다."""
    torch, _ = _torch()
    logp = torch.log_softmax(logits, dim=1)
    finite = torch.isfinite(logp)
    safe = torch.where(finite, logp, torch.zeros_like(logp))
    p = safe.exp() * finite
    return -(p * safe).sum(dim=1)


# ----------------------------------------------------------------------------- 저장
def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=float))
    os.replace(tmp, path)


def save_mark(folder: Path, actor, meta: dict) -> str:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w = weights_of(actor)
    tmp = folder / ".model.npz.tmp.npz"
    np.savez(tmp, **w)
    os.replace(tmp, folder / "model.npz")
    sha = _sha(folder / "model.npz")
    _write_json(folder / "manifest.json", {**meta, "kind": KIND, "model_sha256": sha})
    return sha


def load_mark(folder: Path) -> dict:
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text())
    if man.get("kind") != KIND or _sha(folder / "model.npz") != man["model_sha256"]:
        raise ValueError(f"EQ12P2 모델이 아니거나 해시가 다릅니다: {folder}")
    with np.load(folder / "model.npz") as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def save_checkpoint(seed_dir: Path, learner: Learner, state: dict, identity: dict) -> None:
    torch, _ = _torch()
    tmp = seed_dir / "checkpoint.pt.tmp"
    torch.save({"kind": KIND, "identity": identity, "seed": learner.seed, "state": state, "learner": learner.payload(), "torch_rng": torch.get_rng_state()}, tmp)
    sha = _sha(tmp)
    os.replace(tmp, seed_dir / "checkpoint.pt")
    _write_json(seed_dir / "checkpoint.json", {"sha256": sha, "episodes": state["episodes"], "updated_unix": time.time()})


def load_checkpoint(seed_dir: Path, seed: int, identity: dict, make) -> tuple | None:
    torch, _ = _torch()
    path = seed_dir / "checkpoint.pt"
    if not path.exists():
        return None
    meta = json.loads((seed_dir / "checkpoint.json").read_text())
    if _sha(path) != meta["sha256"]:
        raise ValueError("체크포인트 해시가 다릅니다.")
    p = torch.load(path, map_location="cpu", weights_only=False)
    if p.get("kind") != KIND or p.get("identity") != identity or p.get("seed") != seed or p["state"]["episodes"] != meta["episodes"]:
        raise ValueError("체크포인트의 설정·난수가 다릅니다. 기존 결과를 보존하고 새 폴더를 쓰세요.")
    learner = make()
    learner.restore(p["learner"])
    torch.set_rng_state(p["torch_rng"])
    return learner, p["state"]


# ----------------------------------------------------------------------------- 학습 고리(난수 하나, 끊기면 체크포인트에서 이어 감)
def episode_job(cfg: dict, seed: int, idx: int, raw: bytes, work: Path, settings: dict, until: int | None = None) -> dict:
    import eq12_run as er
    e = episode_of(cfg, seed, idx)
    return {"name": f"p2s{seed}_e{idx}_{e['sid']}", "episode": int(idx), "sid": e["sid"], "pass": e["pass"], "date": e["date"], "hour": e["hour"], "seed": e["seed"],
            "policy": "ppo_train", "handover": er.handover_of(e["date"], e["hour"]), "work": str(work), "until": until,
            "actor": raw, "scale": scale_of(cfg), "settings": settings, "reward_scale": float(cfg["training"]["reward_scale"]),
            "rng_seed": _h(TRAINING["salt"], "act", seed, idx), "max_seconds": float(cfg["training"]["episode_max_seconds"])}


def train(seed: int, out: Path, work: Path, workers: int, cfg: dict, *, episodes: int | None = None, per_update: int | None = None,
          warmup: int | None = None, marks: list[int] | None = None, until_s: int | None = None) -> dict:
    """난수 하나 학습. out/train/seed_<n>/ 에 체크포인트·저장 판(marks/e<n>)·상태·기록을 쓴다. 작은 값(episodes 등)은 맥 점검용."""
    if seed not in cfg["training"]["seeds"]:
        raise ValueError(f"난수는 {cfg['training']['seeds']} 중 하나여야 합니다.")
    settings = {**cfg["ppo"], **({"episodes_per_update": int(per_update)} if per_update else {}), **({"critic_warmup_updates": int(warmup)} if warmup is not None else {})}
    budget = int(episodes or cfg["training"]["episodes"])
    marks = [int(m) for m in (marks or cfg["training"]["marks"])]
    seed_dir = Path(out) / "train" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    identity = {"experiment": EXPERIMENT, "seed": int(seed), "network": cfg["network"], "settings": settings, "episodes": budget, "marks": marks,
                "scale_sha256": cfg["scale"]["obs_sha256"], "until_s": until_s}
    make = lambda: Learner(seed, scale_of(cfg), settings)  # noqa: E731
    loaded = load_checkpoint(seed_dir, seed, identity, make)
    if loaded is None:
        learner = make()
        state = {"episodes": 0, "decisions": 0, "discarded": [], "history": [], "log": [], "saved_marks": [], "seconds": 0.0}
        save_checkpoint(seed_dir, learner, state, identity)
    else:
        learner, state = loaded

    def status(finished: bool = False) -> dict:
        recent = [h["network_mean_delay_s"] for h in state["history"][-24:] if h.get("network_mean_delay_s") is not None]
        rep = {"seed": seed, "finished": finished, "episodes": state["episodes"], "budget": budget, "decisions": state["decisions"], "discarded": len(state["discarded"]),
               "recent_network_s": statistics.fmean(recent) if recent else None, "hours": state["seconds"] / 3600, "saved_marks": state["saved_marks"],
               "last": state["log"][-1] if state["log"] else {}, "updated_unix": time.time()}
        _write_json(seed_dir / "status.json", rep)
        return rep

    status()
    if state["episodes"] < budget:
        with rd.pool_of(workers) as pool:
            while state["episodes"] < budget:
                started = time.monotonic()
                nxt_mark = min([m for m in marks if m > state["episodes"]] or [budget])
                n = min(int(settings["episodes_per_update"]), budget - state["episodes"], nxt_mark - state["episodes"])
                raw = actor_bytes(learner.actor)
                jobs = [episode_job(cfg, seed, state["episodes"] + b, raw, Path(work) / f"seed_{seed}", settings) for b in range(n)]
                if until_s is not None:                                      # 맥 점검만: 넘겨받은 뒤 until_s초까지
                    jobs = [{**j, "until": int(j["handover"]) + int(until_s)} for j in jobs]
                results = list(pool.map(episode_worker, jobs))
                bad = [r for r in results if not r["ok"]]
                if bad:
                    raise RuntimeError(f"난수 {seed} 판 {bad[0]['name']} 실패: {bad[0]['errors']}")
                keep = []
                for job, r in zip(jobs, results):
                    state["episodes"] += 1
                    if r["status"] == "discard":
                        state["discarded"].append({"episode": job["episode"], "sid": job["sid"], "seed": job["seed"], "reason": r.get("reason")})
                        if len(state["discarded"]) > int(cfg["training"]["max_discarded"]):
                            raise RuntimeError(f"버린 판이 {cfg['training']['max_discarded']}개를 넘었습니다.")
                        continue
                    keep.append(r)
                    m = r["metrics"]
                    state["decisions"] += sum(m["choices"].values())
                    state["history"].append({"episode": job["episode"], "sid": job["sid"], "seed": job["seed"], "pass": job["pass"], "seconds": round(r["seconds"], 1),
                                             **{k: m[k] for k in ("network_mean_delay_s", "vehicles", "collisions_total", "place_collisions", "min_green_violations")},
                                             "choices": sum(m["choices"].values()), "switches": sum(m["switches"].values()),
                                             "places_mean_delay_s": m["places_mean_delay_s"],
                                             "reward_sum": float(sum(tr["rew"].sum() for tr in r["traj"].values()))})
                learn0 = time.monotonic()
                info = learner.absorb(keep)
                state["log"].append({"episodes": state["episodes"], "learn_seconds": round(time.monotonic() - learn0, 1), "round_seconds": round(time.monotonic() - started, 1), **info})
                state["seconds"] += time.monotonic() - started
                for mark in marks:
                    if state["episodes"] >= mark and mark not in state["saved_marks"]:
                        save_mark(seed_dir / "marks" / f"e{mark}", learner.actor, {"experiment": EXPERIMENT, "seed": seed, "episodes": state["episodes"], "network": cfg["network"],
                                                                                    "settings": settings, "scale_sha256": cfg["scale"]["obs_sha256"]})
                        state["saved_marks"].append(mark)
                save_checkpoint(seed_dir, learner, state, identity)
                now = status()
                print(f"난수 {seed}: {state['episodes']}/{budget}판, 최근 도로망 {now['recent_network_s']}, 버림 {len(state['discarded'])}, "
                      f"한 바퀴 {state['log'][-1]['round_seconds']}초, 학습 {info.get('decisions')}판단 kl {info.get('approx_kl')}", flush=True)
    finished = state["episodes"] >= budget
    if finished:
        _write_json(seed_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return status(finished)


# ----------------------------------------------------------------------------- 거르기(신경망만)
class Greedy:
    """chooser 자리. 12곳이 같은 가중치, 곳 구분 칸만 다르다. 허용 칸 중 가장 큰 점수(같으면 지금 녹색, 그다음 작은 번호)."""

    def __init__(self, w: dict):
        self.w = w
        self.stats = Counter()

    def __call__(self, sig, t, allowed):
        choice = im.pick(scores(self.w, z_of(sig, t, allowed)), sorted(allowed), int(sig.cur))
        self.stats["decisions"] += 1
        self.stats["keep"] += choice == sig.cur
        return choice


def candidates(cfg: dict) -> list[tuple[int, int]]:
    return [(s, m) for m in cfg["training"]["marks"] for s in cfg["training"]["seeds"]]


def cand_name(seed: int, mark: int) -> str:
    return f"p2s{seed}e{mark}"


def screen_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    """후보 9개(난수 3 × 저장 3) × 46조각 × SUMO 난수 3."""
    import eq12_run as er
    rows = []
    for seed, mark in candidates(cfg):
        for d, h in cfg["screen"]["windows"]:
            d, h = str(d), int(h)
            for s in cfg["screen"]["seeds"]:
                rows.append({"name": f"{d}_{h:02d}_{cand_name(seed, mark)}_{s}", "date": d, "hour": h, "seed": int(s), "policy": "p2", "train_seed": int(seed), "mark": int(mark),
                             "handover": er.handover_of(d, h), "out": str(out), "work": str(work)})
    return rows


def shard_candidates(cfg: dict, shard: int) -> list[tuple[int, int]]:
    """조각 0~2 = 그 난수의 마지막 저장(1,500판), 조각 3 = 세 난수의 500·1,000판(나오는 대로)."""
    seeds, marks = cfg["training"]["seeds"], cfg["training"]["marks"]
    if shard < len(seeds):
        return [(seeds[shard], marks[-1])]
    return [(s, m) for m in marks[:-1] for s in seeds]


def screen_job(job: dict) -> dict:
    import eq12_run as er
    w = load_mark(Path(job["model"]))
    seats = {}

    def make(x):
        seats[x] = Greedy(w)
        return seats[x]
    r = er.run_window(job, make)
    r["model"] = {"train_seed": job["train_seed"], "mark": job["mark"], "model_sha256": _sha(Path(job["model"]) / "model.npz")}
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": r["seconds"]}


# ----------------------------------------------------------------------------- 점검(Colab 본 실행 전)
def check(im_root: Path, out: Path, work: Path, workers: int) -> dict:
    """밤 조각 하나: 고정신호·IM(난수 42) 판이 EQ12IM 저장 판과 같고, 짧은 학습 판 하나의 판단 수·보상 합이 맞고, 학습기가 한 번 돈다."""
    import eq12_run as er
    cfg = config()
    d, h = cfg["check"]["window"]
    s = int(cfg["check"]["seed"])
    name = f"{d}_{int(h):02d}"
    ho = er.handover_of(d, int(h))
    out, work = Path(out), Path(work)
    rep: dict = {"window": name, "seed": s}
    local = work / "im_models"
    local.mkdir(parents=True, exist_ok=True)
    for x in ec.TLS:
        p = im.model_path(Path(im_root) / "models", x, 42)
        shutil.copy2(p, local / p.name)
    same = {}
    for pol in ("fixc", "im42"):
        job = {"name": f"{name}_{pol}_{s}", "date": d, "hour": int(h), "seed": s, "handover": ho, "out": str(out / "check"), "work": str(work / "check"),
               "policy": "fixc" if pol == "fixc" else "im", "model_seed": 42, "models": str(local)}
        im.run_job(job)
        mine = rd._load(out / "check" / "runs" / f"{job['name']}.json.gz")
        saved = rd._load(Path(im_root) / "runs" / f"{job['name']}.json.gz")
        same[pol] = mine["network"] == saved["network"] and mine["places"] == saved["places"] and mine["signals"] == saved["signals"]
        rep[f"{pol}_network"] = [mine["network"]["mean_delay_s"], saved["network"]["mean_delay_s"]]
    rep["same_as_eq12im"] = same
    learner = Learner(SEEDS[0], scale_of(cfg), cfg["ppo"])
    job = {**episode_job(cfg, SEEDS[0], 0, actor_bytes(learner.actor), work / "check_train", cfg["ppo"]), "date": d, "hour": int(h), "seed": s, "handover": ho,
           "name": f"check_train_{name}", "until": ho + int(cfg["check"]["episode_s"])}
    with rd.pool_of(1) as pool:
        r = pool.submit(episode_worker, job).result()
    if not r["ok"] or r["status"] != "ok":
        rep.update(train_episode_ok=False, train_error=r.get("errors") or r.get("reason"))
        return rep
    m = r["metrics"]
    rep["choices_match"] = {x: m["choices"][x] == m["choice_points"][x] for x in ec.TLS}
    gaps_ok, sums_ok = True, True
    for x, tr in r["traj"].items():
        gaps_ok &= bool(abs(tr["gap"].sum() - (ho + int(cfg["check"]["episode_s"]) - int(tr["t"][0]))) < 1e-9)
        want = -tr["cost_from_first"] / cfg["training"]["reward_scale"]
        sums_ok &= bool(abs(tr["flat_sum"] - want) <= 1e-9 * max(1.0, abs(want)))
    rep["gaps_cover_episode"], rep["reward_sums_match"] = gaps_ok, sums_ok
    rep["places_with_choices"] = len(r["traj"])
    rep["choices"] = sum(m["choices"].values())
    rep["train_episode_seconds"] = round(r["seconds"], 1)
    info = learner.absorb([r])                       # 첫 갱신은 평가자만(λ = 1)
    learner.updates = int(cfg["ppo"]["critic_warmup_updates"])      # 점검만: 행위자 갱신도 한 번 돌려 본다
    info2 = learner.absorb([r])
    rep["learner"] = {"critic_only": info, "actor": {k: info2.get(k) for k in ("decisions", "actor_updated", "approx_kl", "value_loss", "policy_loss")}}
    rep["ok"] = bool(all(same.values()) and all(rep["choices_match"].values()) and gaps_ok and sums_ok and len(r["traj"]) == len(ec.TLS) and info2.get("actor_updated")
                     and all(np.isfinite(v) for v in (info2["approx_kl"], info2["value_loss"], info2["policy_loss"])))
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행
def _status(path: Path, **kw) -> None:
    _write_json(path, kw)


def _screen(cfg: dict, cands: list[tuple[int, int]], out: Path, work: Path, workers: int, status: Path, wait: bool) -> tuple[int, int]:
    """후보마다(저장 판이 나올 때까지 기다린 뒤) 모델을 런타임 안으로 복사하고 거르기 판을 돌린다."""
    all_jobs = screen_jobs(cfg, out, work)
    done = failed = 0
    total = sum(1 for j in all_jobs if (j["train_seed"], j["mark"]) in cands)
    for seed, mark in cands:
        src = out / "train" / f"seed_{seed}" / "marks" / f"e{mark}"
        while not (src / "manifest.json").exists():
            if not wait:
                raise SystemExit(f"저장 판이 없습니다: {src}")
            _status(status, phase="screen-wait", waiting=f"{cand_name(seed, mark)}", jobs=total, finished=done, failed=failed, done=False, ok=True)
            print(time.strftime("%H:%M"), f"{cand_name(seed, mark)} 저장을 기다리는 중", flush=True)
            time.sleep(300)
        dest = work / "marks" / cand_name(seed, mark)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest)
        load_mark(dest)
        todo = [{**j, "model": str(dest)} for j in all_jobs if (j["train_seed"], j["mark"]) == (seed, mark) and not (out / "runs" / f"{j['name']}.json.gz").exists()]
        done += sum(1 for j in all_jobs if (j["train_seed"], j["mark"]) == (seed, mark)) - len(todo)
        with rd.pool_of(workers) as pool:
            futs = {pool.submit(screen_job, j): j for j in todo}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    done += 1
                    print(f"거르기 끝 {r['name']} {r['seconds']}초", flush=True)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"거르기 실패 {futs[f]['name']}: {e!r}", flush=True)
                _status(status, phase="screen", jobs=total, finished=done, failed=failed, done=False, ok=failed == 0)
    return done, failed


def run(im_root: Path, out: Path, work: Path, shard: int, workers: int) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        _status(status, phase="check", done=False, ok=True)
        rep = check(im_root, out / "check" / f"shard{shard}", work / "check", workers)
        _write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        _status(status, phase="check", done=True, ok=False, failed=1, check=rep)
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False), flush=True)
        return 1
    seeds = cfg["training"]["seeds"]
    if shard < len(seeds):
        _status(status, phase="train", seed=seeds[shard], done=False, ok=True)
        st = train(seeds[shard], out, work / "train", workers, cfg)
        if not st["finished"]:
            _status(status, phase="train", seed=seeds[shard], done=True, ok=False, failed=1)
            return 1
    done, failed = _screen(cfg, shard_candidates(cfg, shard), out, work, workers, status, wait=True)
    _status(status, phase="done", jobs=done + failed, finished=done, failed=failed, done=True, ok=failed == 0)
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _baseline_paths(cfg: dict, im_root: Path, r1_root: Path) -> dict[str, Path]:
    paths = {}
    for d, h in cfg["screen"]["windows"]:
        for s in cfg["screen"]["seeds"]:
            for p in ("fixc", "im42"):
                n = f"{d}_{int(h):02d}_{p}_{s}"
                paths[n] = (Path(im_root) if s == 42 else Path(r1_root)) / "runs" / f"{n}.json.gz"
            n = f"{d}_{int(h):02d}_R05_{s}"
            paths[n] = Path(r1_root) / "runs" / f"{n}.json.gz"
    return paths


def summary(root: Path, im_root: Path, r1_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    root = Path(root)
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in screen_jobs(cfg, root, Path("/tmp"))}
    paths.update(_baseline_paths(cfg, im_root, r1_root))
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    names = [cand_name(s, m) for s, m in candidates(cfg)]
    pols = ["fixc", "im42", "R05", *names]
    by = {p: defaultdict(list) for p in pols}
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
    ns = len(cfg["screen"]["seeds"])
    full_base = [k for k in by["fixc"] if all(len(by[p].get(k, [])) == ns for p in ("fixc", "im42", "R05"))]
    rep: dict = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20]}
    cands = {}
    for c in names:
        keys = [k for k in full_base if len(by[c].get(k, [])) == ns]
        if not keys:
            continue
        sub = {p: {k: by[p][k] for k in keys} for p in ("fixc", "im42", "R05", c)}
        cands[c] = {"windows": len(keys), "vs_fixc": im._paired(sub[c], sub["fixc"], im._net), "vs_R05": im._paired(sub[c], sub["R05"], im._net),
                    "vs_im42": im._paired(sub[c], sub["im42"], im._net),
                    "collisions_total": sum(r.get("collisions_total") or 0 for v in sub[c].values() for r in v),
                    "place_collisions": sum(sum(r["place_collisions"].values()) for v in sub[c].values() for r in v),
                    "min_green_violations": sum(sum(s.get("min_green_violations", 0) for s in r["signals"].values()) for v in sub[c].values() for r in v),
                    "keep_share": _keep([r for v in sub[c].values() for r in v])}
    rep["candidates"] = cands
    n_windows = len(cfg["screen"]["windows"])
    complete = [c for c, v in cands.items() if v["windows"] == n_windows]
    rep["windows"] = n_windows
    if complete:
        best = min(complete, key=lambda c: cands[c]["vs_fixc"]["a_s"])
        rep["decision"] = {"best": best, "network_s": cands[best]["vs_fixc"]["a_s"], "method2_final": best,
                           "complete_candidates": len(complete), "all_candidates": len(names)}
        sub = {p: {k: by[p][k] for k in full_base} for p in ("fixc", "im42", "R05", best)}
        rows = {}
        for x in [*ec.TLS, "network"]:
            get = im._net if x == "network" else im._place(x)
            rows[x] = {"vs_fixc": im._paired(sub[best], sub["fixc"], get), "vs_R05": im._paired(sub[best], sub["R05"], get),
                       "R05_vs_fixc": im._paired(sub["R05"], sub["fixc"], get)}
        rep["best_rows"] = rows
        jam = ("20220823", 8)
        if jam in full_base:
            rest = {p: {k: v for k, v in sub[p].items() if k != jam} for p in sub}
            rep["best_without_0823_08"] = {"vs_fixc": im._paired(rest[best], rest["fixc"], im._net), "vs_R05": im._paired(rest[best], rest["R05"], im._net)}
        rep["best_safety"] = {x: {"collisions": sum(r["place_collisions"][x] for v in sub[best].values() for r in v),
                                  "min_green_violations": sum(r["signals"].get(x, {}).get("min_green_violations", 0) for v in sub[best].values() for r in v)} for x in ec.TLS}
    rep["training"] = _training(root, cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "p2_summary.json", rep)
    (out / "p2_summary.md").write_text(markdown(rep))
    return rep


def _keep(rs: list[dict]) -> float | None:
    d = sum(s.get("decisions", 0) for r in rs for s in r.get("seat_stats", {}).values())
    k = sum(s.get("keep", 0) for r in rs for s in r.get("seat_stats", {}).values())
    return k / d if d else None


def _training(root: Path, cfg: dict) -> dict:
    out = {}
    for s in cfg["training"]["seeds"]:
        p = Path(root) / "train" / f"seed_{s}" / "history.json"
        st = Path(root) / "train" / f"seed_{s}" / "status.json"
        info = {"status": json.loads(st.read_text()) if st.exists() else None}
        if p.exists():
            h = json.loads(p.read_text())["history"]
            blocks = defaultdict(list)
            for row in h:
                if row.get("network_mean_delay_s") is not None:
                    blocks[int(row["episode"]) // 250].append(row["network_mean_delay_s"])
            info["network_by_250"] = {f"{250 * b}-{250 * b + 249}": statistics.fmean(v) for b, v in sorted(blocks.items())}
            info["collisions_last_250"] = sum((row.get("collisions_total") or 0) for row in h if row["episode"] >= cfg["training"]["episodes"] - 250)
        out[str(s)] = info
    return out


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 6단계 방법 2 공유 PPO(판 {rep['runs']}/{rep['expected_runs']}, 거르기 2일 {rep.get('windows')}조각 × 난수 3, 판정 아님)", ""]
    L += ["## 후보(양수 = 앞쪽이 짧음, 조각마다 난수 3개 평균)", "", "| 후보 | 조각 | 도로망 | − 고정신호 [t95] | 감소율 | − R05 [t95] | − IM [t95] | 유지 비율 | 도로망 충돌 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in rep["candidates"].items():
        f, r, i = v["vs_fixc"], v["vs_R05"], v["vs_im42"]
        L.append(f"| {c} | {v['windows']} | {f['a_s']:.2f} | {f['gain_s']:+.2f} [{f['t95'][0]:+.2f}, {f['t95'][1]:+.2f}] | {f['pct']:+.1f}% | "
                 f"{r['gain_s']:+.2f} [{r['t95'][0]:+.2f}, {r['t95'][1]:+.2f}] | {i['gain_s']:+.2f} [{i['t95'][0]:+.2f}, {i['t95'][1]:+.2f}] | "
                 f"{(v['keep_share'] or 0):.2f} | {v['collisions_total']} |")
    d = rep.get("decision")
    if d:
        L += ["", f"고르기: **{d['best']}**(도로망 {d['network_s']:.2f}초) → 방법 2 최종 = {d['method2_final']} (완료 후보 {d['complete_candidates']}/{d['all_candidates']})", ""]
        L += ["## 고른 후보의 곳마다", "", "| 곳 | 고정신호 | 방법 2 | 감소율 | 방법 2 − 고정 [t95] | R05 | 방법 2 − R05 [t95] |", "|---|---:|---:|---:|---:|---:|---:|"]
        for x, v in rep["best_rows"].items():
            f, r = v["vs_fixc"], v["vs_R05"]
            L.append(f"| {x} | {f['b_s']:.2f} | {f['a_s']:.2f} | {f['pct']:+.1f}% | {f['gain_s']:+.2f} [{f['t95'][0]:+.2f}, {f['t95'][1]:+.2f}] | {r['b_s']:.2f} | "
                     f"{r['gain_s']:+.2f} [{r['t95'][0]:+.2f}, {r['t95'][1]:+.2f}] |")
        w = rep.get("best_without_0823_08")
        if w:
            L.append(f"\n참고(0823 8시 뺌): − 고정 {w['vs_fixc']['gain_s']:+.2f} [{w['vs_fixc']['t95'][0]:+.2f}, {w['vs_fixc']['t95'][1]:+.2f}], "
                     f"− R05 {w['vs_R05']['gain_s']:+.2f} [{w['vs_R05']['t95'][0]:+.2f}, {w['vs_R05']['t95'][1]:+.2f}]")
        sf = rep["best_safety"]
        L.append("교차로 안 충돌(판 합): " + ", ".join(f"{x} {v['collisions']}" for x, v in sf.items() if v["collisions"]) + "; 최소 녹색 위반 " + str(sum(v["min_green_violations"] for v in sf.values())))
    L += ["", "## 학습(250판마다 학습 판 도로망 평균, 확률 운전)", ""]
    for s, v in rep["training"].items():
        st = v.get("status") or {}
        L.append(f"- 난수 {s}: {st.get('episodes')}/{st.get('budget')}판, 버림 {st.get('discarded')}, {st.get('hours', 0):.1f}시간; "
                 + ", ".join(f"{k} {x:.1f}" for k, x in (v.get("network_by_250") or {}).items()))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--r1-data", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--im", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--episodes", type=int)
    t.add_argument("--per-update", type=int)
    t.add_argument("--warmup", type=int)
    t.add_argument("--marks", type=int, nargs="*")
    t.add_argument("--until", type=int, help="맥 점검: 넘겨받은 뒤 이 초까지만")
    o = sub.add_parser("screen-one")
    o.add_argument("--model", type=Path, required=True)
    o.add_argument("--name", required=True, help="<날짜>_<시>_<후보>_<SUMO 난수>")
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--work", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--im", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--im", type=Path, required=True)
    s.add_argument("--r1", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config(a.r1_data)
        print(json.dumps({"points": cfg["scale"]["points"], "windows": len(cfg["data"]["windows"]), "screen": len(cfg["screen"]["windows"])}, ensure_ascii=False))
        return 0
    if a.cmd == "check":
        rep = check(a.im, a.out, a.work, a.workers)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep.get("ok") else 1
    if a.cmd == "train":
        st = train(a.seed, a.out, a.work, a.workers, config(), episodes=a.episodes, per_update=a.per_update, warmup=a.warmup, marks=a.marks, until_s=a.until)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "screen-one":
        import eq12_run as er
        d, h, c, sd = a.name.split("_")
        job = {"name": a.name, "date": d, "hour": int(h), "seed": int(sd), "policy": "p2", "train_seed": None, "mark": None, "handover": er.handover_of(d, int(h)),
               "out": str(a.out), "work": str(a.work), "model": str(a.model)}
        print(json.dumps(screen_job(job), ensure_ascii=False))
        return 0
    if a.cmd == "run":
        return run(a.im, a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.im, a.r1, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
