"""Phase 2 Multi-Architecture Shared PPO Trainer & Evaluator (MLP vs Phase-Card Attention vs Neighbor GNN).

Design guarantees:
- Zero modifications to locked `src/eq12_*.py` or `config/eq12_*.json`.
- Identical reward definition (`ZoneCost` incremental delay / 1000), action masking, GAE, PPO clipping,
  and deterministic episode schedule across all architectures for strict apples-to-apples comparison.
- Supports partial-network control (e.g., 3-intersection train -> 4-intersection zero-shot PoC, or full 12/15 TLS).
- Atomic checkpointing & resume (`checkpoint.pt` + SHA-256) and cached evaluation runs (`.json.gz`).
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
import eq12_ppo as ep_legacy  # noqa: E402
import eq12_round as rd  # noqa: E402
from ft2.baselines import make_chooser_factory  # noqa: E402
from ft2.downstream import DOWNSTREAM_M, DownstreamMeter  # noqa: E402
from ft2.features import extract_ego_graph, extract_phase_cards, phase_spec_of  # noqa: E402
from ft2.graph import MAX_NEIGHBORS, RoadGraph, build_road_graph  # noqa: E402
from ft2.models import ARCHS, build_actor_critic, load_eq12un_mlp_scale, param_count  # noqa: E402
from ft2.shield import (  # noqa: E402
    cached_clearing_edges,
    can_extend_all_red_safely,
    count_moving_clearing_vehicles,
)
from ft2.splits import (  # noqa: E402
    POC4_TLS,
    POC4_TRAIN_TLS,
    assert_no_test_leakage,
    split_windows,
)

KIND = "FT2_PPO_V1"
SALT = "ft2_step1_v1"

DEFAULT_PPO = {
    "episodes_per_update": 8,
    "critic_warmup_updates": 2,
    "learning_rate": 3e-4,
    "adam_eps": 1e-5,
    "n_epochs": 10,
    "batch_size": 64,
    "clip_range": 0.2,
    "gamma_per_5s": 0.99,
    "gae_lambda_per_5s": 0.95,
    "normalize_advantage": True,
    "ent_coef": 0.005,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,
    "reward_scale": 1000.0,
    "episode_max_seconds": 3600.0,
    "max_discarded": 20,
}

# Predefined Step 1 PoC, Step 2 (12-TLS), & Step 3 (15-TLS V3) regimes: (train_tls, eval_tls)
REGIMES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "poc4_zero": (POC4_TRAIN_TLS, POC4_TLS),  # Train 3 (cluster, 204820, 201293) -> Zero-shot add swapped 204822
    "poc4_all": (POC4_TLS, POC4_TLS),         # Train & eval all 4 connected corridor intersections
    "all12": (tuple(ec.TLS), tuple(ec.TLS)),
}
REGIME_CHOICES: tuple[str, ...] = ("poc4_zero", "poc4_all", "all12", "v3_15")


def ensure_map_env(regime: str) -> None:
    """Install 15-TLS V3 map/rules/demand when regime == 'v3_15', or ensure clean 12-TLS map otherwise."""
    import eq12_n15v3 as v3

    if regime == "v3_15":
        if not v3.installed():
            v3.install()
            phase_spec_of.cache_clear()
            cached_clearing_edges.cache_clear()
    elif v3.installed():
        v3.uninstall()
        ec.layout.cache_clear()
        phase_spec_of.cache_clear()
        cached_clearing_edges.cache_clear()


def resolve_regime(regime: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ensure_map_env(regime)
    if regime == "v3_15":
        tls15 = tuple(ec.TLS)
        return (tls15, tls15)
    return REGIMES[regime]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(Path(path).read_bytes())


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float) + "\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- Runtime Hooks (No Edits to eq12_*)
@contextlib.contextmanager
def ft2_runtime_hooks(
    hold_tls: set[str],
    sigs_registry: dict[str, ec.Signal],
    series: dict[int, np.ndarray] | None = None,
    track_tls: tuple[str, ...] = (),
    max_m: float = DOWNSTREAM_M,
    shield_max_extra_s: int = 0,
    pet_recorder=None,
):
    """Compose DownstreamMeter (+ optional ZoneCost), HeldSignal, Dynamic Clearance Shield, and PET recorder."""
    orig_meter = ec.Meter
    orig_signal = ec.Signal
    track = tuple(track_tls)
    clear_map = cached_clearing_edges() if shield_max_extra_s > 0 else {}
    last_tls = ec.TLS[-1]

    class _Ft2Meter(DownstreamMeter):
        def __init__(self, lays, route_file, h0, h1, keep_records=True):
            super().__init__(lays, route_file, h0, h1, keep_records=keep_records, max_m=max_m)
            self._zc = None

        def tick(self, conn, t):
            super().tick(conn, t)
            if series is not None:
                if self._zc is None:
                    self._zc = rd.ZoneCost(self)
                else:
                    self._zc.update(self)
                if t >= self.h0:
                    series[int(t)] = np.asarray([self._zc.cum[x] for x in track], dtype=np.float64)

    class _Ft2Signal(orig_signal):
        def __init__(self, lay, handover, chooser=None, meter=None, origin_s=0.0):
            super().__init__(lay, handover, chooser=chooser, meter=meter, origin_s=origin_s)
            self._shield_ext = 0
            self._shield_holding = False
            sigs_registry[lay.tls] = self

        def tick(self, conn, t):
            if self.lay.tls not in hold_tls:
                if shield_max_extra_s > 0 and self.switch_at is not None and t >= self.switch_at:
                    edges = clear_map.get(self.lay.tls, {}).get((int(self.cur), int(self.target)), ())
                    can_ext = (
                        self._shield_ext < shield_max_extra_s
                        and count_moving_clearing_vehicles(conn, edges) > 0
                        and can_extend_all_red_safely(self.lay, int(t), int(self.cur), int(self.target), self.served)
                    )
                    if can_ext:
                        conn.trafficlight.setRedYellowGreenState(self.lay.tls, self.phase_state.replace("y", "r"))
                        self._shield_ext += 1
                        self._shield_holding = True
                        self.switch_at = int(t) + 1
                        self.log["shield_ext_s"] += 1
                        if self._shield_ext == 1:
                            self.log["shield_triggers"] += 1
                    elif self._shield_holding:
                        conn.trafficlight.setRedYellowGreenState(self.lay.tls, self.lay.greens[self.target])
                        self.cur, self.since, self.switch_at = self.target, t, None
                        self._shield_ext = 0
                        self._shield_holding = False
                    else:
                        super().tick(conn, t)
                else:
                    super().tick(conn, t)
            if pet_recorder is not None and self.lay.tls == last_tls:
                pet_recorder.tick(conn, t)

    ec.Meter = _Ft2Meter
    ec.Signal = _Ft2Signal
    try:
        yield
    finally:
        ec.Meter = orig_meter
        ec.Signal = orig_signal


# ----------------------------------------------------------------------------- Observation Packing
def build_obs_item(
    arch: str,
    tls: str,
    sigs: dict[str, ec.Signal],
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    t: int,
    allowed: list[int],
    graph: RoadGraph | None,
    specs: dict,
) -> dict[str, np.ndarray]:
    sig = sigs[tls]
    tod_s = sig.origin + float(t)
    if arch == "mlp":
        return {"obs": np.asarray(sig.obs(t, allowed), dtype=np.float32)}
    if arch == "attn":
        return {"self_cards": extract_phase_cards(lays[tls], meter, sig, t, tod_s, allowed, spec=specs[tls])}
    if arch == "gnn":
        assert graph is not None
        return extract_ego_graph(
            tls, sigs, lays, meter, t, tod_s, allowed, graph, specs=specs, max_neighbors=MAX_NEIGHBORS
        )
    raise ValueError(f"Unknown arch: {arch!r}")


def obs_item_to_torch(item: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).unsqueeze(0) for k, v in item.items()}


def stack_obs_items(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = items[0].keys()
    return {k: np.stack([it[k] for it in items], axis=0) for k in keys}


def slice_obs_torch(obs_batch: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in obs_batch.items()}


def end_obs_item(
    arch: str,
    tls: str,
    sigs: dict[str, ec.Signal],
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    t: int,
    graph: RoadGraph | None,
    specs: dict,
) -> dict[str, np.ndarray]:
    sig = sigs[tls]
    if sig.switch_at is not None and sig.target is not None:
        options = [int(sig.target)]
    else:
        log_copy, served_copy = sig.log.copy(), list(sig.served)
        try:
            options, _ = sig.allowed(t, max(0, t - int(sig.since)))
        finally:
            sig.log, sig.served = log_copy, served_copy
    return build_obs_item(arch, tls, sigs, lays, meter, t, options, graph, specs)


def mask_of(allowed: list[int], n_phases: int = 4) -> np.ndarray:
    m = np.zeros(n_phases, dtype=bool)
    for a in allowed:
        m[int(a)] = True
    return m


# ----------------------------------------------------------------------------- Rollout Policies (Stochastic & Greedy)
class RolloutSampler:
    def __init__(
        self,
        arch: str,
        actor: nn.Module,
        active_tls: tuple[str, ...],
        sigs_registry: dict[str, ec.Signal],
        lays: dict[str, ec.Layout],
        graph: RoadGraph | None,
        specs: dict,
        rng_seed: int,
        deadline: float,
    ):
        self.arch = arch
        self.actor = actor
        self.active_tls = active_tls
        self.sigs = sigs_registry
        self.lays = lays
        self.graph = graph
        self.specs = specs
        self.rng = random.Random(int(rng_seed))
        self.deadline = float(deadline)
        self.traj: dict[str, list[tuple]] = {x: [] for x in active_tls}

    def chooser(self, tls: str):
        def choose(sig: ec.Signal, t: int, allowed: list[int]) -> int:
            if time.monotonic() > self.deadline:
                raise ep_legacy.EpisodeTimeout(f"Episode time limit exceeded at t={t}")
            obs_item = build_obs_item(self.arch, tls, self.sigs, self.lays, sig.meter, t, allowed, self.graph, self.specs)
            mask = mask_of(allowed, sig.lay.n)
            with torch.no_grad():
                logits = self.actor(obs_item_to_torch(obs_item))[0]
            if not bool(torch.isfinite(logits).all()):
                raise ValueError(f"Non-finite actor logits at {tls} t={t}")
            logp = torch.log_softmax(logits.double().masked_fill(~torch.from_numpy(mask), float("-inf")), dim=0).numpy()
            valid = sorted(int(a) for a in allowed)
            a = self.rng.choices(valid, weights=[math.exp(logp[k]) for k in valid])[0]
            self.traj[tls].append((int(t), obs_item, mask, int(a), float(logp[a])))
            return a

        return choose


class GreedyPolicy:
    def __init__(
        self,
        arch: str,
        actor: nn.Module,
        sigs_registry: dict[str, ec.Signal],
        lays: dict[str, ec.Layout],
        graph: RoadGraph | None,
        specs: dict,
    ):
        self.arch = arch
        self.actor = actor
        self.sigs = sigs_registry
        self.lays = lays
        self.graph = graph
        self.specs = specs

    def chooser(self, tls: str):
        def choose(sig: ec.Signal, t: int, allowed: list[int]) -> int:
            if len(allowed) == 1:
                return int(allowed[0])
            obs_item = build_obs_item(self.arch, tls, self.sigs, self.lays, sig.meter, t, allowed, self.graph, self.specs)
            with torch.no_grad():
                logits = self.actor(obs_item_to_torch(obs_item))[0].cpu().numpy()
            cur = int(sig.cur)
            return int(max(allowed, key=lambda p: (float(logits[p]), p == cur, -p)))

        return choose


# ----------------------------------------------------------------------------- Serialization Helpers
def state_dict_bytes(mod: nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(mod.state_dict(), buf)
    return buf.getvalue()


def load_actor_from_bytes(arch: str, raw: bytes, hidden_dim: int = 64, num_heads: int = 4) -> nn.Module:
    actor, _ = build_actor_critic(arch, hidden_dim=hidden_dim, num_heads=num_heads)
    actor.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    actor.eval()
    return actor


# ----------------------------------------------------------------------------- Episode Execution (Worker)
def run_training_episode(job: dict, actor: nn.Module) -> dict:
    import eq12_run as er
    import network_rl as nr

    ensure_map_env(str(job.get("regime", "all12")))
    arch = str(job["arch"])
    active_tls = tuple(job["active_tls"])
    hold_tls = set(ec.TLS) - set(active_tls)
    lays = ec.layouts()
    specs = {x: phase_spec_of(x) for x in ec.TLS}
    graph = build_road_graph(ec._sumo_net(), lays, active_tls=active_tls, max_neighbors=MAX_NEIGHBORS) if arch == "gnn" else None

    sigs_registry: dict[str, ec.Signal] = {}
    series: dict[int, np.ndarray] = {}
    sampler = RolloutSampler(
        arch=arch,
        actor=actor,
        active_tls=active_tls,
        sigs_registry=sigs_registry,
        lays=lays,
        graph=graph,
        specs=specs,
        rng_seed=int(job["rng_seed"]),
        deadline=time.monotonic() + float(job["max_seconds"]),
    )
    with ft2_runtime_hooks(hold_tls, sigs_registry, series=series, track_tls=active_tls):
        r = er.run_window(job, sampler.chooser)

    handover = int(job["handover"])
    t_end = handover + nr.CONTROL_S if job.get("until") is None else min(handover + nr.CONTROL_S, int(job["until"]))
    ts = sorted(series)
    if not ts or ts[0] != handover or ts[-1] != t_end or len(ts) != t_end - handover + 1:
        raise RuntimeError(f"ZoneCost series gap: {ts[:1]}..{ts[-1:]} ({len(ts)} steps vs expected {t_end - handover + 1})")
    cum = np.stack([series[t] for t in ts], axis=0)

    settings = job["settings"]
    reward_scale = float(settings["reward_scale"])
    traj = {}
    for k, x in enumerate(active_tls):
        rows = [row for row in sampler.traj[x] if row[0] < t_end]
        if not rows:
            continue
        times = [row[0] for row in rows]
        rew, gaps = ep_legacy.rewards_of(times, cum[:, k], handover, t_end, settings["gamma_per_5s"], reward_scale)
        end_item = end_obs_item(arch, x, sigs_registry, lays, sigs_registry[x].meter, t_end, graph, specs)
        traj[x] = {
            "t": np.asarray(times, dtype=np.int64),
            "obs": stack_obs_items([row[1] for row in rows]),
            "end": end_item,
            "mask": np.stack([row[2] for row in rows], axis=0),
            "act": np.asarray([row[3] for row in rows], dtype=np.int64),
            "logp": np.asarray([row[4] for row in rows], dtype=np.float64),
            "rew": rew,
            "gap": gaps,
        }

    # Compute corridor vehicle-weighted delay across active_tls
    c_delay = sum(r["places"][x]["total_delay_s"] for x in active_tls)
    c_vehs = sum(r["places"][x]["vehicles"] for x in active_tls)
    sig_info = r["signals"]
    metrics = {
        "network_mean_delay_s": (r["network"] or {}).get("mean_delay_s"),
        "corridor_vw_delay_s": round(c_delay / c_vehs, 4) if c_vehs else None,
        "corridor_vehicles": int(c_vehs),
        "places_mean_delay_s": {x: round(r["places"][x]["mean_delay_s"], 3) for x in active_tls},
        "place_collisions": int(sum(r["place_collisions"][x] for x in active_tls)),
        "collisions_total": r.get("collisions_total"),
        "min_green_violations": int(sum(sig_info.get(x, {}).get("min_green_violations", 0) for x in active_tls)),
        "choices": {x: len(sampler.traj[x]) for x in active_tls},
        "run_seconds": r["seconds"],
    }
    return {"traj": traj, "metrics": metrics}


def _is_transient_traci_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc)
    return (
        "TraCI" in name
        or "Could not connect" in msg
        or "Connection refused" in msg
        or isinstance(exc, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError))
    )


def _run_with_traci_retry(fn, work_dir: Path | None = None, max_attempts: int = 4, jitter_s: float = 0.4):
    """Retry transient SUMO/TraCI startup port collisions under 8-worker parallel launch."""
    if jitter_s > 0:
        time.sleep(random.uniform(0.0, jitter_s))
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001
            if not _is_transient_traci_error(exc) or attempt >= max_attempts:
                raise
            last_exc = exc
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
            wait_s = random.uniform(1.5, 4.0) * attempt
            print(f"[traci-retry] attempt {attempt}/{max_attempts} failed ({type(exc).__name__}: {exc}); retrying in {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
    raise last_exc  # pragma: no cover


def _train_worker(job: dict) -> dict:
    started = time.monotonic()
    work = Path(job["work"]) / job["name"]
    try:
        torch.set_num_threads(1)
        actor = load_actor_from_bytes(
            job["arch"], job["actor_bytes"],
            hidden_dim=int(job["hidden_dim"]), num_heads=int(job["num_heads"]),
        )
        try:
            got = _run_with_traci_retry(
                lambda: run_training_episode({**job, "work": str(work)}, actor),
                work_dir=work,
            )
        except ep_legacy.EpisodeTimeout as e:
            return {"ok": True, "status": "discard", "name": job["name"], "reason": str(e), "seconds": time.monotonic() - started}
        return {"ok": True, "status": "ok", "name": job["name"], "traj": got["traj"], "metrics": got["metrics"], "seconds": time.monotonic() - started}
    except BaseException as e:  # noqa: BLE001
        return {"ok": False, "status": "error", "name": job["name"], "error": f"{type(e).__name__}: {e}", "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------- PPO Learner
def _masked_entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=1)
    finite = torch.isfinite(logp)
    safe = torch.where(finite, logp, torch.zeros_like(logp))
    p = safe.exp() * finite
    return -(p * safe).sum(dim=1)


class Ft2Learner:
    def __init__(self, arch: str, seed: int, settings: dict, hidden_dim: int = 64, num_heads: int = 4):
        torch.manual_seed(int(seed))
        self.arch = arch
        self.seed = int(seed)
        self.settings = dict(settings)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.actor, self.critic = build_actor_critic(arch, hidden_dim=self.hidden_dim, num_heads=self.num_heads)
        base_lr = float(settings["learning_rate"])
        self.actor_lr_init = float(settings.get("actor_lr") or base_lr)
        self.critic_lr_init = float(settings.get("critic_lr") or base_lr)
        self.lr_schedule = str(settings.get("lr_schedule", "constant"))
        self.min_lr_ratio = float(settings.get("min_lr_ratio", 0.15))
        self.total_updates = int(settings.get("total_updates") or 1)
        eps = float(settings["adam_eps"])
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr_init, eps=eps)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr_init, eps=eps)
        self.rng = np.random.default_rng(self.seed + 300_000)
        self.updates = 0

    def _apply_lr_schedule(self, update_actor: bool) -> tuple[float, float]:
        if self.lr_schedule != "cosine" or not update_actor:
            actor_lr = self.actor_lr_init
            critic_lr = self.critic_lr_init
        else:
            warm = int(self.settings["critic_warmup_updates"])
            # self.updates was already incremented in absorb() before calling update()
            u_act = max(0, (self.updates - 1) - warm)
            n_act = max(1, self.total_updates - warm)
            progress = min(1.0, u_act / max(1, n_act - 1)) if n_act > 1 else 0.0
            scale = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            actor_lr = self.actor_lr_init * scale
            critic_lr = self.critic_lr_init * scale
        for pg in self.actor_opt.param_groups:
            pg["lr"] = actor_lr
        for pg in self.critic_opt.param_groups:
            pg["lr"] = critic_lr
        return actor_lr, critic_lr

    def _batch_of(self, tr: dict, lam: float) -> dict:
        g = float(self.settings["gamma_per_5s"])
        obs_np = tr["obs"]
        end_np = tr["end"]
        nxt_np = {k: np.concatenate([obs_np[k][1:], end_np[k][None]], axis=0) for k in obs_np}
        with torch.no_grad():
            v = self.critic({k: torch.from_numpy(a) for k, a in obs_np.items()}).numpy().astype(np.float64)
            nv = self.critic({k: torch.from_numpy(a) for k, a in nxt_np.items()}).numpy().astype(np.float64)
        steps = np.asarray(tr["gap"], dtype=np.float64) / ec.DECISION_S
        adv = ep_legacy.gae(tr["rew"], g ** steps, (g * float(lam)) ** steps, v, nv)
        return {
            "obs": obs_np,
            "act": np.asarray(tr["act"], dtype=np.int64),
            "mask": np.asarray(tr["mask"], dtype=bool),
            "logp": np.asarray(tr["logp"], dtype=np.float64),
            "advantages": adv,
            "returns": adv + v,
            "values": v,
        }

    def absorb(self, results: list[dict], active_tls: tuple[str, ...]) -> dict:
        warm = self.updates < int(self.settings["critic_warmup_updates"])
        lam = 1.0 if warm else float(self.settings["gae_lambda_per_5s"])
        parts = [
            self._batch_of(tr, lam)
            for r in results
            for x in active_tls
            if (tr := r["traj"].get(x)) is not None and len(tr["act"]) > 0
        ]
        self.updates += 1
        if not parts:
            return {"decisions": 0, "warmup": warm, "actor_updated": False}
        obs_keys = parts[0]["obs"].keys()
        batch = {
            "obs": {k: np.concatenate([p["obs"][k] for p in parts], axis=0) for k in obs_keys},
            **{k: np.concatenate([p[k] for p in parts], axis=0) for k in ("act", "mask", "logp", "advantages", "returns", "values")},
        }
        return {"warmup": warm, **self.update(batch, update_actor=not warm)}

    def update(self, batch: dict, update_actor: bool) -> dict:
        s = self.settings
        n = len(batch["act"])
        obs_t = {k: torch.from_numpy(v) for k, v in batch["obs"].items()}
        act_t = torch.from_numpy(batch["act"])
        mask_t = torch.from_numpy(batch["mask"])
        old_t = torch.from_numpy(batch["logp"]).float()
        adv_all = torch.from_numpy(batch["advantages"]).float()
        ret_t = torch.from_numpy(batch["returns"]).float()

        clip = float(s["clip_range"])
        mb = int(s["batch_size"])
        target_kl = s.get("target_kl")
        cur_actor_lr, cur_critic_lr = self._apply_lr_schedule(update_actor)
        log = {"policy_loss": [], "value_loss": [], "approx_kl": [], "clip_fraction": [], "entropy": []}
        stopped = False

        self.actor.train()
        self.critic.train()
        for _ in range(int(s["n_epochs"])):
            order = self.rng.permutation(n)
            for start in range(0, n, mb):
                ix = torch.from_numpy(order[start : start + mb])
                ob = slice_obs_torch(obs_t, ix)
                if update_actor:
                    logits = self.actor(ob).masked_fill(~mask_t[ix], float("-inf"))
                    logp = torch.log_softmax(logits, dim=1).gather(1, act_t[ix].view(-1, 1)).squeeze(1)
                    log_ratio = logp - old_t[ix]
                    ratio = torch.exp(log_ratio)
                    adv = adv_all[ix]
                    if s["normalize_advantage"] and len(ix) > 1:
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv).mean()
                    ent = _masked_entropy(logits).mean()
                    loss = pg - float(s["ent_coef"]) * ent
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Non-finite PPO actor loss")
                    with torch.no_grad():
                        kl = float(((ratio - 1.0) - log_ratio).mean())
                    if target_kl is not None and kl > 1.5 * float(target_kl):
                        stopped = True
                        break
                    self.actor_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), float(s["max_grad_norm"]))
                    self.actor_opt.step()
                    log["policy_loss"].append(float(pg.detach()))
                    log["approx_kl"].append(kl)
                    log["clip_fraction"].append(float(((ratio.detach() - 1.0).abs() > clip).float().mean()))
                    log["entropy"].append(float(ent.detach()))

                vloss = float(s["vf_coef"]) * nn.functional.mse_loss(self.critic(ob), ret_t[ix])
                if not bool(torch.isfinite(vloss)):
                    raise ValueError("Non-finite PPO critic loss")
                self.critic_opt.zero_grad()
                vloss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), float(s["max_grad_norm"]))
                self.critic_opt.step()
                log["value_loss"].append(float(vloss.detach()))
            if stopped:
                break

        var = float(np.var(batch["returns"]))
        explained = 1.0 - float(np.var(batch["returns"] - batch["values"])) / var if var > 0 else None
        return {
            "decisions": int(n),
            "actor_updated": bool(update_actor),
            "stopped_by_kl": stopped,
            "actor_lr": float(cur_actor_lr),
            "critic_lr": float(cur_critic_lr),
            "explained_variance": explained,
            "advantage_std": float(np.std(batch["advantages"])),
            **{k: (float(np.mean(v)) if v else None) for k, v in log.items()},
        }

    def payload(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "rng": self.rng.bit_generator.state,
            "updates": self.updates,
        }

    def restore(self, p: dict) -> None:
        self.actor.load_state_dict(p["actor"])
        self.critic.load_state_dict(p["critic"])
        self.actor_opt.load_state_dict(p["actor_opt"])
        self.critic_opt.load_state_dict(p["critic_opt"])
        self.rng.bit_generator.state = p["rng"]
        self.updates = int(p["updates"])


# ----------------------------------------------------------------------------- Checkpointing & Episode Schedule
def episode_spec(windows: list[tuple[str, int]], seed: int, idx: int) -> dict:
    p, k = divmod(int(idx), len(windows))
    order = np.random.default_rng(_h(SALT, "order", seed, p)).permutation(len(windows))
    d, h = windows[int(order[k])]
    sumo_seed = _h(SALT, "sumo", d, h, p) % 100000 + 1
    return {"date": str(d), "hour": int(h), "seed": int(sumo_seed), "pass": int(p), "sid": f"{d}_{h:02d}"}


def save_mark(folder: Path, actor: nn.Module, meta: dict) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / ".actor.pt.tmp"
    torch.save(actor.state_dict(), tmp)
    sha = _sha_file(tmp)
    os.replace(tmp, folder / "actor.pt")
    _write_json(folder / "manifest.json", {**meta, "kind": KIND, "actor_sha256": sha})
    return sha


def load_mark(folder: Path) -> tuple[nn.Module, dict]:
    man = json.loads((folder / "manifest.json").read_text())
    pt = folder / "actor.pt"
    if man.get("kind") != KIND or _sha_file(pt) != man["actor_sha256"]:
        raise ValueError(f"Corrupt or non-FT2 mark: {folder}")
    actor, _ = build_actor_critic(
        man["arch"], hidden_dim=int(man.get("hidden_dim", 64)), num_heads=int(man.get("num_heads", 4))
    )
    actor.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
    actor.eval()
    return actor, man


def save_checkpoint(run_dir: Path, learner: Ft2Learner, state: dict, identity: dict) -> None:
    tmp = run_dir / ".checkpoint.pt.tmp"
    torch.save(
        {
            "kind": KIND,
            "identity": identity,
            "seed": learner.seed,
            "state": state,
            "learner": learner.payload(),
            "torch_rng": torch.get_rng_state(),
        },
        tmp,
    )
    sha = _sha_file(tmp)
    os.replace(tmp, run_dir / "checkpoint.pt")
    _write_json(run_dir / "checkpoint.json", {"sha256": sha, "episodes": state["episodes"], "updated_unix": time.time()})


def load_checkpoint(run_dir: Path, seed: int, identity: dict, make_fn) -> tuple[Ft2Learner, dict] | None:
    pt = run_dir / "checkpoint.pt"
    if not pt.exists():
        return None
    meta = json.loads((run_dir / "checkpoint.json").read_text())
    if _sha_file(pt) != meta["sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch in {run_dir}")
    p = torch.load(pt, map_location="cpu", weights_only=False)
    if p.get("kind") != KIND or p.get("identity") != identity or p.get("seed") != seed or p["state"]["episodes"] != meta["episodes"]:
        raise ValueError(f"Checkpoint identity mismatch in {run_dir}. Use a fresh folder.")
    learner = make_fn()
    learner.restore(p["learner"])
    torch.set_rng_state(p["torch_rng"])
    return learner, p["state"]


def _planned_update_count(episodes: int, episodes_per_update: int, mark_list: list[int]) -> int:
    ep = 0
    cnt = 0
    while ep < episodes:
        nxt_mark = min([m for m in mark_list if m > ep] or [episodes])
        n_batch = min(int(episodes_per_update), episodes - ep, nxt_mark - ep)
        ep += n_batch
        cnt += 1
    return max(1, cnt)


# ----------------------------------------------------------------------------- Main Training Loop
def train_model(
    arch: str,
    regime: str,
    seed: int,
    out_dir: Path,
    work_dir: Path,
    *,
    train_split: str = "poc_train",
    episodes: int = 250,
    marks: list[int] | None = None,
    workers: int = 8,
    hidden_dim: int = 64,
    num_heads: int = 4,
    per_update: int | None = None,
    warmup: int | None = None,
    until_s: int | None = None,
    init_mark: Path | None = None,
    actor_lr: float | None = None,
    critic_lr: float | None = None,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.15,
    batch_size: int | None = None,
    target_kl: float | None = None,
    n_epochs: int | None = None,
    ent_coef: float | None = None,
) -> dict:
    import eq12_run as er

    train_tls, eval_tls = resolve_regime(regime)
    windows = split_windows(train_split)
    assert_no_test_leakage(sorted({d for d, _ in windows}))

    mark_list = sorted(set(int(m) for m in (marks or [50, 100, 150, 200, episodes]) if int(m) <= episodes))
    if episodes not in mark_list:
        mark_list.append(episodes)

    settings = dict(DEFAULT_PPO)
    if per_update is not None:
        settings["episodes_per_update"] = int(per_update)
    if warmup is not None:
        settings["critic_warmup_updates"] = int(warmup)
    if batch_size is not None:
        settings["batch_size"] = int(batch_size)
    if target_kl is not None:
        settings["target_kl"] = float(target_kl)
    if n_epochs is not None:
        settings["n_epochs"] = int(n_epochs)
    if ent_coef is not None:
        settings["ent_coef"] = float(ent_coef)
    if actor_lr is not None:
        settings["actor_lr"] = float(actor_lr)
    if critic_lr is not None:
        settings["critic_lr"] = float(critic_lr)
    if lr_schedule != "constant":
        settings["lr_schedule"] = str(lr_schedule)
        settings["min_lr_ratio"] = float(min_lr_ratio)
        settings["total_updates"] = _planned_update_count(episodes, int(settings["episodes_per_update"]), mark_list)

    init_actor_sd = None
    init_meta: dict | None = None
    if init_mark is not None:
        init_actor, init_man = load_mark(Path(init_mark))
        if init_man["arch"] != arch or int(init_man.get("hidden_dim", 64)) != int(hidden_dim) or int(init_man.get("num_heads", 4)) != int(num_heads):
            raise ValueError(
                f"init_mark mismatch: expected ({arch}, H={hidden_dim}, heads={num_heads}), "
                f"got ({init_man['arch']}, H={init_man.get('hidden_dim')}, heads={init_man.get('num_heads')})"
            )
        init_actor_sd = init_actor.state_dict()
        init_meta = {
            "init_mark_dir": str(init_mark),
            "init_mark_sha256": str(init_man["actor_sha256"]),
            "init_mark_regime": str(init_man.get("regime", "")),
            "init_mark_episodes": int(init_man.get("episodes", 0)),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "kind": KIND,
        "arch": arch,
        "regime": regime,
        "train_tls": list(train_tls),
        "eval_tls": list(eval_tls),
        "train_split": train_split,
        "seed": int(seed),
        "hidden_dim": int(hidden_dim),
        "num_heads": int(num_heads),
        "episodes": int(episodes),
        "marks": mark_list,
        "settings": settings,
        "until_s": until_s,
    }
    if init_meta is not None:
        identity["init_mark_sha256"] = init_meta["init_mark_sha256"]

    make_fn = lambda: Ft2Learner(arch, seed, settings, hidden_dim=hidden_dim, num_heads=num_heads)  # noqa: E731
    loaded = load_checkpoint(out_dir, seed, identity, make_fn)
    if loaded is None:
        learner = make_fn()
        if init_actor_sd is not None:
            learner.actor.load_state_dict(init_actor_sd)
        state = {
            "episodes": 0,
            "decisions": 0,
            "discarded": [],
            "history": [],
            "log": [],
            "saved_marks": [],
            "seconds": 0.0,
            "actor_params": param_count(learner.actor),
            "critic_params": param_count(learner.critic),
            **({"init_mark": init_meta} if init_meta is not None else {}),
        }
        save_checkpoint(out_dir, learner, state, identity)
    else:
        learner, state = loaded

    def write_status(finished: bool = False) -> dict:
        rec = [h["corridor_vw_delay_s"] for h in state["history"][-16:] if h.get("corridor_vw_delay_s") is not None]
        rep = {
            "arch": arch,
            "regime": regime,
            "seed": seed,
            "finished": finished,
            "episodes": state["episodes"],
            "budget": episodes,
            "decisions": state["decisions"],
            "actor_params": state["actor_params"],
            "recent_corridor_vw_s": round(statistics.fmean(rec), 3) if rec else None,
            "hours": round(state["seconds"] / 3600.0, 3),
            "saved_marks": state["saved_marks"],
            "last": state["log"][-1] if state["log"] else {},
            "updated_unix": time.time(),
        }
        _write_json(out_dir / "status.json", rep)
        return rep

    write_status(state["episodes"] >= episodes)
    if state["episodes"] < episodes:
        # Use spawn context so PyTorch + TraCI never fork-deadlock
        ctx = mp.get_context("spawn")
        max_w = max(1, int(workers))
        with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
            while state["episodes"] < episodes:
                t0 = time.monotonic()
                nxt_mark = min([m for m in mark_list if m > state["episodes"]] or [episodes])
                n_batch = min(int(settings["episodes_per_update"]), episodes - state["episodes"], nxt_mark - state["episodes"])
                raw_actor = state_dict_bytes(learner.actor)
                jobs = []
                for b in range(n_batch):
                    idx = state["episodes"] + b
                    es = episode_spec(windows, seed, idx)
                    ho = er.handover_of(es["date"], es["hour"])
                    jobs.append({
                        "name": f"{arch}_{regime}_s{seed}_e{idx}_{es['sid']}",
                        "episode": idx,
                        "sid": es["sid"],
                        "pass": es["pass"],
                        "date": es["date"],
                        "hour": es["hour"],
                        "seed": es["seed"],
                        "policy": f"ft2_{arch}_train",
                        "handover": ho,
                        "work": str(work_dir),
                        "until": (ho + int(until_s)) if until_s is not None else None,
                        "arch": arch,
                        "regime": regime,
                        "active_tls": list(train_tls),
                        "hidden_dim": hidden_dim,
                        "num_heads": num_heads,
                        "actor_bytes": raw_actor,
                        "settings": settings,
                        "rng_seed": _h(SALT, "act", arch, regime, seed, idx),
                        "max_seconds": float(settings["episode_max_seconds"]),
                    })

                results = list(pool.map(_train_worker, jobs))
                bad = [r for r in results if not r["ok"]]
                if bad:
                    raise RuntimeError(f"Worker failed on {bad[0]['name']}: {bad[0]['error']}")

                keep = []
                for job, r in zip(jobs, results):
                    state["episodes"] += 1
                    if r["status"] == "discard":
                        state["discarded"].append({"episode": job["episode"], "sid": job["sid"], "reason": r.get("reason")})
                        if len(state["discarded"]) > int(settings["max_discarded"]):
                            raise RuntimeError("Too many discarded episodes")
                        continue
                    keep.append(r)
                    m = r["metrics"]
                    state["decisions"] += sum(m["choices"].values())
                    state["history"].append({
                        "episode": job["episode"],
                        "sid": job["sid"],
                        "seed": job["seed"],
                        "seconds": round(r["seconds"], 1),
                        "corridor_vw_delay_s": m["corridor_vw_delay_s"],
                        "network_mean_delay_s": m["network_mean_delay_s"],
                        "places_mean_delay_s": m["places_mean_delay_s"],
                        "place_collisions": m["place_collisions"],
                        "min_green_violations": m["min_green_violations"],
                        "reward_sum": round(float(sum(tr["rew"].sum() for tr in r["traj"].values())), 4),
                    })

                learn0 = time.monotonic()
                torch.set_num_threads(min(4, os.cpu_count() or 1))
                info = learner.absorb(keep, train_tls)
                state["log"].append({
                    "episodes": state["episodes"],
                    "learn_seconds": round(time.monotonic() - learn0, 2),
                    "round_seconds": round(time.monotonic() - t0, 1),
                    **info,
                })
                state["seconds"] += time.monotonic() - t0

                for m_ep in mark_list:
                    if state["episodes"] >= m_ep and m_ep not in state["saved_marks"]:
                        save_mark(
                            out_dir / "marks" / f"e{m_ep}",
                            learner.actor,
                            {
                                "arch": arch,
                                "regime": regime,
                                "train_tls": list(train_tls),
                                "eval_tls": list(eval_tls),
                                "seed": seed,
                                "episodes": state["episodes"],
                                "hidden_dim": hidden_dim,
                                "num_heads": num_heads,
                                **({"init_mark_sha256": init_meta["init_mark_sha256"]} if init_meta is not None else {}),
                            },
                        )
                        state["saved_marks"].append(m_ep)

                save_checkpoint(out_dir, learner, state, identity)
                st = write_status(state["episodes"] >= episodes)
                print(
                    f"[{arch}/{regime}/s{seed}] ep {state['episodes']}/{episodes} | "
                    f"corr_vw={st['recent_corridor_vw_s']}s | dec={info.get('decisions')} | "
                    f"kl={info.get('approx_kl')} | ent={info.get('entropy')} | {state['log'][-1]['round_seconds']}s",
                    flush=True,
                )

    if state["episodes"] >= episodes:
        _write_json(out_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return write_status(state["episodes"] >= episodes)


# ----------------------------------------------------------------------------- Evaluation (Greedy Model or Baseline on Subset)
def _eval_worker(task: dict) -> tuple[str, dict]:
    import eq12_run as er

    out_file = Path(task["out_file"])
    if out_file.exists():
        return out_file.name, json.loads(gzip.decompress(out_file.read_bytes()))

    torch.set_num_threads(1)
    ensure_map_env(str(task.get("regime", "all12")))
    active_tls = tuple(task["active_tls"])
    hold_tls = set(ec.TLS) - set(active_tls)
    lays = ec.layouts()
    sigs_registry: dict[str, ec.Signal] = {}

    policy_kind = task["policy_kind"]
    if policy_kind == "mark":
        actor, man = load_mark(Path(task["mark_dir"]))
        arch = man["arch"]
        specs = {x: phase_spec_of(x) for x in ec.TLS}
        graph = build_road_graph(ec._sumo_net(), lays, active_tls=active_tls, max_neighbors=MAX_NEIGHBORS) if arch == "gnn" else None
        chooser_factory = GreedyPolicy(arch, actor, sigs_registry, lays, graph, specs).chooser
    else:
        chooser_factory = make_chooser_factory(policy_kind)

    job = {
        "name": task["name"],
        "date": task["date"],
        "hour": int(task["hour"]),
        "seed": int(task["seed"]),
        "policy": task["policy_label"],
        "handover": er.handover_of(task["date"], int(task["hour"])),
        "work": str(task["work_dir"]),
        "until": task.get("until"),
    }
    shield_max = int(task.get("shield_max_extra_s", 0))
    record_pet = bool(task.get("record_pet", False))

    def _do_eval():
        sigs_registry.clear()
        pet_rec = None
        pet_geos = None
        if record_pet:
            import eq12_pet as ep
            pet_geos, pet_radii = ep.geos()
            pet_rec = ep.Recorder(pet_geos, pet_radii)
        with ft2_runtime_hooks(
            hold_tls,
            sigs_registry,
            shield_max_extra_s=shield_max,
            pet_recorder=pet_rec,
        ):
            res = er.run_window(job, chooser_factory)
        if record_pet and pet_rec is not None and pet_geos is not None:
            import eq12_final as ef
            import eq12_pet as ep
            events = {x: ep.analyze(pet_rec, x, job["handover"]) for x in pet_geos}
            p_rows = ef.pet_rows(events)
            res["pet_rows"] = p_rows
            res["pet"] = {x: ef.pet_counts(rows) for x, rows in p_rows.items()}
        return res

    r = _run_with_traci_retry(_do_eval, work_dir=Path(task["work_dir"]) / task["name"])

    tmp = out_file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(r, ensure_ascii=False).encode()))
    os.replace(tmp, out_file)
    return out_file.name, r


def summarize_corridor_runs(runs: list[dict], eval_tls: tuple[str, ...]) -> dict:
    """Summarize corridor & network vehicle-weighted delay, per-TLS delay, worst-10%, shield & PET."""
    by_win: dict[tuple[str, int], list[dict]] = {}
    for r in runs:
        by_win.setdefault((str(r["date"]), int(r["hour"])), []).append(r)

    per_tls = {}
    corr_td, corr_tv = 0.0, 0
    for x in eval_tls:
        td = sum(r["places"][x]["total_delay_s"] for r in runs)
        tv = sum(r["places"][x]["vehicles"] for r in runs)
        per_tls[x] = round(td / tv, 4) if tv else 0.0
        corr_td += td
        corr_tv += tv

    win_corr = []
    win_net = []
    net_td, net_tv = 0.0, 0
    for _w, grp in sorted(by_win.items()):
        w_vals = []
        n_vals = []
        for g in grp:
            d = sum(g["places"][x]["total_delay_s"] for x in eval_tls)
            v = sum(g["places"][x]["vehicles"] for x in eval_tls)
            if v > 0:
                w_vals.append(d / v)
            net = g.get("network") or {}
            nv = int(net.get("vehicles", 0))
            if nv > 0:
                n_vals.append(float(net.get("mean_delay_s", 0.0)))
            net_tv += nv
            net_td += float(net.get("mean_delay_s", 0.0)) * nv
        if w_vals:
            win_corr.append(statistics.fmean(w_vals))
        if n_vals:
            win_net.append(statistics.fmean(n_vals))

    k_tail = max(1, math.ceil(len(win_corr) * 0.1))
    worst10 = statistics.fmean(sorted(win_corr, reverse=True)[:k_tail]) if win_corr else 0.0
    k_net_tail = max(1, math.ceil(len(win_net) * 0.1))
    net_worst10 = statistics.fmean(sorted(win_net, reverse=True)[:k_net_tail]) if win_net else 0.0

    col_corr = sum(r["place_collisions"].get(x, 0) for r in runs for x in eval_tls)
    col_net = sum(int(r.get("collisions_total") or 0) for r in runs)
    mg_viol = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in eval_tls)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in eval_tls)
    shield_trig = sum((r.get("signals") or {}).get(x, {}).get("shield_triggers", 0) for r in runs for x in eval_tls)
    shield_ext = sum((r.get("signals") or {}).get(x, {}).get("shield_ext_s", 0) for r in runs for x in eval_tls)

    out = {
        "runs": len(runs),
        "windows": len(by_win),
        "corridor_vw_delay_s": round(corr_td / corr_tv, 4) if corr_tv else 0.0,
        "corridor_window_mean_s": round(statistics.fmean(win_corr), 4) if win_corr else 0.0,
        "corridor_worst10pct_s": round(worst10, 4),
        "network_vw_delay_s": round(net_td / net_tv, 4) if net_tv else 0.0,
        "network_window_mean_s": round(statistics.fmean(win_net), 4) if win_net else 0.0,
        "network_worst10pct_s": round(net_worst10, 4),
        "per_tls_vw_s": per_tls,
        "corridor_collisions": int(col_corr),
        "network_collisions": int(col_net),
        "min_green_violations": int(mg_viol),
        "ped_infeasible": int(ped_inf),
        "shield_triggers": int(shield_trig),
        "shield_ext_s": int(shield_ext),
    }

    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    if pet_runs:
        p_lt0 = sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in eval_tls)
        p_lt1 = sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in eval_tls)
        p_blk = sum(p.get(x, {}).get("blocked", 0) for p in pet_runs for x in eval_tls)
        p_tr = sum(p.get(x, {}).get("transitions", 0) for p in pet_runs for x in eval_tls)
        p_mins = [p[x]["pet_min"] for p in pet_runs for x in eval_tls if x in p and p[x].get("pet_min") is not None]
        out["pet"] = {
            "transitions": int(p_tr),
            "blocked": int(p_blk),
            "pet_lt_0": int(p_lt0),
            "pet_lt_1": int(p_lt1),
            "pet_min": round(min(p_mins), 3) if p_mins else None,
        }
    return out


def eval_policy(
    *,
    eval_tls: tuple[str, ...],
    split: str,
    seeds: list[int],
    out_dir: Path,
    work_dir: Path,
    workers: int = 8,
    regime: str = "all12",
    mark_dir: Path | None = None,
    baseline_policy: str | None = None,
    allow_locked_test: bool = False,
    limit: int | None = None,
    until: int | None = None,
    shield_max_extra_s: int = 0,
    record_pet: bool = False,
) -> dict:
    assert (mark_dir is not None) ^ (baseline_policy is not None), "Specify exactly one of mark_dir or baseline_policy"
    ensure_map_env(regime)
    wins = split_windows(split, allow_locked_test=allow_locked_test)
    if limit is not None:
        wins = wins[: int(limit)]

    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    base_label = f"mark_{mark_dir.name}" if mark_dir is not None else str(baseline_policy)
    policy_label = f"{base_label}_sh{shield_max_extra_s}" if shield_max_extra_s > 0 else base_label
    tasks = []
    for d, h in wins:
        for s in seeds:
            name = f"{d}_{h:02d}_{policy_label}_{s}"
            tasks.append({
                "name": name,
                "date": d,
                "hour": h,
                "seed": int(s),
                "policy_kind": "mark" if mark_dir is not None else str(baseline_policy),
                "policy_label": policy_label,
                "mark_dir": str(mark_dir) if mark_dir is not None else None,
                "regime": regime,
                "active_tls": list(eval_tls),
                "out_file": str(runs_dir / f"{name}.json.gz"),
                "work_dir": str(work_dir),
                "until": until,
                "shield_max_extra_s": int(shield_max_extra_s),
                "record_pet": bool(record_pet),
            })

    results = []
    if workers <= 1:
        for t in tasks:
            _, r = _eval_worker(t)
            results.append(r)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
            futs = [pool.submit(_eval_worker, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                name, r = fut.result()
                results.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[eval {policy_label}] {i}/{len(tasks)} ({name})", flush=True)

    summary = summarize_corridor_runs(results, eval_tls)
    _write_json(out_dir / f"summary_{split}.json", summary)
    return summary


def select_and_confirm_best_mark(
    train_dir: Path,
    eval_tls: tuple[str, ...],
    split: str,
    work_dir: Path,
    *,
    regime: str = "all12",
    marks: list[int] | None = None,
    select_seed: int = 42,
    confirm_seeds: list[int] | None = None,
    workers: int = 8,
    tail_weight: float = 0.0,
) -> dict:
    """Screen saved checkpoints on 1 seed to prevent late-collapse bias, then confirm best mark on 3 seeds.

    When `tail_weight > 0` (e.g. 0.25), ranks marks by composite `vw_delay + tail_weight * worst10pct_delay`
    so peak-collapsing checkpoints cannot win on off-peak averages alone.
    """
    ensure_map_env(regime)
    marks_root = train_dir / "marks"
    if marks is None:
        marks = sorted(int(p.name[1:]) for p in marks_root.glob("e*") if p.is_dir() and p.name[1:].isdigit())
    eval_root = train_dir / f"eval_{split}"
    screen_scores = {}
    is_full = len(eval_tls) >= len(ec.TLS)
    vw_key = "network_vw_delay_s" if is_full else "corridor_vw_delay_s"
    tail_key = "network_worst10pct_s" if is_full else "corridor_worst10pct_s"
    tw = float(tail_weight)

    for m in marks:
        mdir = marks_root / f"e{m}"
        if not (mdir / "actor.pt").exists():
            continue
        s = eval_policy(
            eval_tls=eval_tls,
            split=split,
            seeds=[select_seed],
            out_dir=eval_root / f"e{m}",
            work_dir=work_dir / f"eval_e{m}",
            workers=workers,
            regime=regime,
            mark_dir=mdir,
        )
        s["composite_score"] = round(float(s[vw_key]) + tw * float(s[tail_key]), 4)
        screen_scores[m] = s
        print(
            f"[select] e{m}: {vw_key}={s[vw_key]:.2f}s | {tail_key}={s[tail_key]:.2f}s | "
            f"score(tw={tw})={s['composite_score']:.2f} | per_tls={s['per_tls_vw_s']}",
            flush=True,
        )

    best_m = min(
        screen_scores,
        key=lambda m: (float(screen_scores[m][vw_key]) + tw * float(screen_scores[m][tail_key]), float(screen_scores[m][tail_key])),
    )
    c_seeds = confirm_seeds or [42, 43, 44]
    confirmed = eval_policy(
        eval_tls=eval_tls,
        split=split,
        seeds=c_seeds,
        out_dir=eval_root / f"e{best_m}",
        work_dir=work_dir / f"eval_e{best_m}",
        workers=workers,
        regime=regime,
        mark_dir=marks_root / f"e{best_m}",
    )
    decision = {
        "best_mark": int(best_m),
        "select_seed": int(select_seed),
        "confirm_seeds": [int(x) for x in c_seeds],
        "tail_weight": tw,
        "screen_by_mark": {str(k): v for k, v in screen_scores.items()},
        "confirmed": confirmed,
    }
    _write_json(eval_root / "selection.json", decision)
    print(f"[BEST e{best_m}] confirmed ({len(c_seeds)} seeds): {vw_key}={confirmed[vw_key]:.2f}s | {tail_key}={confirmed[tail_key]:.2f}s", flush=True)
    return decision


# ----------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="FT2 Phase 2 Multi-Architecture PPO Trainer & Evaluator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train a PPO agent (mlp | attn | gnn)")
    tr.add_argument("--arch", choices=ARCHS, required=True)
    tr.add_argument("--regime", choices=sorted(REGIME_CHOICES), required=True)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--train-split", default="poc_train")
    tr.add_argument("--episodes", type=int, default=250)
    tr.add_argument("--marks", type=int, nargs="+", default=[50, 100, 150, 200, 250])
    tr.add_argument("--per-update", type=int, default=None)
    tr.add_argument("--warmup", type=int, default=None)
    tr.add_argument("--until-s", type=int, default=None)
    tr.add_argument("--workers", type=int, default=8)
    tr.add_argument("--hidden-dim", type=int, default=64)
    tr.add_argument("--num-heads", type=int, default=4)
    tr.add_argument("--init-mark", type=Path, default=None, help="Pretrained FT2 mark dir for warm-start fine-tuning.")
    tr.add_argument("--actor-lr", type=float, default=None, help="Override actor initial learning rate.")
    tr.add_argument("--critic-lr", type=float, default=None, help="Override critic initial learning rate.")
    tr.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    tr.add_argument("--min-lr-ratio", type=float, default=0.15)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--target-kl", type=float, default=None)
    tr.add_argument("--n-epochs", type=int, default=None)
    tr.add_argument("--ent-coef", type=float, default=None)
    tr.add_argument("--work", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)

    ev = sub.add_parser("select-eval", help="Screen marks on 1 seed and confirm best mark on 3 seeds")
    ev.add_argument("--train-dir", type=Path, required=True)
    ev.add_argument("--regime", choices=sorted(REGIME_CHOICES), required=True)
    ev.add_argument("--split", default="poc_screen")
    ev.add_argument("--marks", type=int, nargs="+", default=[100, 150, 200, 250])
    ev.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ev.add_argument("--tail-weight", type=float, default=0.0, help="Composite selection weight on worst-10%% tail delay.")
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--work", type=Path, required=True)

    bl = sub.add_parser("eval-baseline", help="Evaluate fixc/queue_first/max_pressure/actuated on a regime's eval_tls")
    bl.add_argument("--policy", choices=("fixc", "queue_first", "max_pressure", "actuated"), required=True)
    bl.add_argument("--regime", choices=sorted(REGIME_CHOICES), default="poc4_all")
    bl.add_argument("--split", default="poc_screen")
    bl.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    bl.add_argument("--workers", type=int, default=8)
    bl.add_argument("--limit", type=int, default=None)
    bl.add_argument("--until", type=int, default=None)
    bl.add_argument("--shield", type=int, default=0, help="Dynamic clearance shield max extra all-red seconds (0=off).")
    bl.add_argument("--record-pet", action="store_true", help="Record per-transition PET counts (eq12_pet.Recorder).")
    bl.add_argument("--work", type=Path, required=True)
    bl.add_argument("--out", type=Path, required=True)

    em = sub.add_parser("eval-mark", help="Evaluate any saved FT2 mark zero-shot on a chosen regime (e.g. 4-TLS mark -> all12 or v3_15)")
    em.add_argument("--mark-dir", type=Path, required=True)
    em.add_argument("--regime", choices=sorted(REGIME_CHOICES), default="all12")
    em.add_argument("--split", default="dev_eval")
    em.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    em.add_argument("--allow-locked-test", action="store_true")
    em.add_argument("--workers", type=int, default=8)
    em.add_argument("--limit", type=int, default=None)
    em.add_argument("--until", type=int, default=None)
    em.add_argument("--shield", type=int, default=0, help="Dynamic clearance shield max extra all-red seconds (0=off, e.g. 3).")
    em.add_argument("--record-pet", action="store_true", help="Record per-transition PET counts (eq12_pet.Recorder).")
    em.add_argument("--work", type=Path, required=True)
    em.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        train_model(
            arch=args.arch,
            regime=args.regime,
            seed=args.seed,
            out_dir=args.out,
            work_dir=args.work,
            train_split=args.train_split,
            episodes=args.episodes,
            marks=args.marks,
            workers=args.workers,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            per_update=args.per_update,
            warmup=args.warmup,
            until_s=args.until_s,
            init_mark=args.init_mark,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            lr_schedule=args.lr_schedule,
            min_lr_ratio=args.min_lr_ratio,
            batch_size=args.batch_size,
            target_kl=args.target_kl,
            n_epochs=args.n_epochs,
            ent_coef=args.ent_coef,
        )
        return 0
    if args.cmd == "select-eval":
        _, eval_tls = resolve_regime(args.regime)
        select_and_confirm_best_mark(
            train_dir=args.train_dir,
            eval_tls=eval_tls,
            split=args.split,
            work_dir=args.work,
            regime=args.regime,
            marks=args.marks,
            select_seed=args.seeds[0],
            confirm_seeds=args.seeds,
            workers=args.workers,
            tail_weight=args.tail_weight,
        )
        return 0
    if args.cmd == "eval-baseline":
        _, eval_tls = resolve_regime(args.regime)
        s = eval_policy(
            eval_tls=eval_tls,
            split=args.split,
            seeds=args.seeds,
            out_dir=args.out,
            work_dir=args.work,
            workers=args.workers,
            regime=args.regime,
            baseline_policy=args.policy,
            limit=args.limit,
            until=args.until,
            shield_max_extra_s=args.shield,
            record_pet=args.record_pet,
        )
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "eval-mark":
        _, eval_tls = resolve_regime(args.regime)
        s = eval_policy(
            eval_tls=eval_tls,
            split=args.split,
            seeds=args.seeds,
            out_dir=args.out,
            work_dir=args.work,
            workers=args.workers,
            regime=args.regime,
            mark_dir=args.mark_dir,
            allow_locked_test=args.allow_locked_test,
            limit=args.limit,
            until=args.until,
            shield_max_extra_s=args.shield,
            record_pet=args.record_pet,
        )
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
