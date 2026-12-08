"""FT3 Stage 1–5 Unified PPO Trainer & Evaluator.

Features:
- High-speed direct `libsumo` / TraCI engine (`ft3.sim_fast`) with zero `sumo-rl` overhead
- Complete 100% leak-free 13-day rules (`config/ft3_rules_13d_v2.json`) across all 4 rule families
- Supports all 5 FT3 architectures: `mlp` (A0), `attn` (A1/A2), `gnn_legacy` (A3), `dir_gnn` (A4/A5), `colight` (B_ext)
- PopArt adaptive value normalization (van Hasselt et al., NeurIPS 2016)
- Cooperative MARL reward (`r_i = -(ZoneCost_i + coop_alpha * mean(ZoneCost_nbr))`) + per-decision collision penalty
- Optional CTDE Critic (`--ctde-critic`) using 8-dim global/2-hop context while Actor remains decentralized
- Optional Domain Randomization (`--domain-rand`) & Realistic 100m Sensor Mode (`--sensor-mode realistic_100m`)
- Optional handover warmup snapshot cache (`--snap-cache`) for faster repeated passes
"""
from __future__ import annotations

import argparse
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
from typing import Any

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
from ft2.features import phase_spec_of  # noqa: E402
from ft2.ppo import ensure_map_env, resolve_regime  # noqa: E402
from ft2.shield import CongestionFallbackGuard  # noqa: E402
from ft2.splits import assert_no_test_leakage, split_windows  # noqa: E402
from ft3.features import extract_ft3_obs  # noqa: E402
from ft3.graph import MAX_PHASES, DirectionalRoadGraph, build_directional_road_graph  # noqa: E402
from ft3.models import ARCHS, build_ft3_actor_critic, param_count  # noqa: E402
from ft3.rules_13d import use_ft3_13d_rules  # noqa: E402
from ft3.sim_fast import (  # noqa: E402
    DRIVER_SHIFT_PRESET,
    run_full_day_fast,
    run_window_fast,
    sample_domain_randomization_params,
)

KIND = "FT3_PPO_V1"
SALT = "ft3_stage2_v1"

DEFAULT_FT3_PPO: dict[str, Any] = {
    "episodes_per_update": 8,
    "critic_warmup_updates": 2,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "lr_schedule": "cosine",
    "min_lr_ratio": 0.10,
    "adam_eps": 1e-5,
    "n_epochs": 6,
    "batch_size": 256,
    "clip_range": 0.2,
    "gamma_per_5s": 0.99,
    "gae_lambda_per_5s": 0.95,
    "normalize_advantage": True,
    "ent_coef": 0.005,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.02,
    "reward_scale": 1000.0,
    "coop_alpha": 0.0,
    "collision_penalty": 0.0,
    "use_popart": True,
    "ctde_critic": False,
    "include_downstream": True,
    "domain_rand": False,
    "sensor_mode": "none",
    "episode_max_seconds": 1800.0,
    "max_discarded": 20,
}


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def mask_of_padded(allowed: list[int], max_phases: int = MAX_PHASES) -> np.ndarray:
    m = np.zeros(max_phases, dtype=bool)
    for a in allowed:
        m[int(a)] = True
    return m


def _obs_to_torch(item: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).unsqueeze(0) for k, v in item.items()}


def _stack_obs(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = items[0].keys()
    return {k: np.stack([it[k] for it in items], axis=0) for k in keys}


def _slice_obs(obs_t: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in obs_t.items()}


def _masked_entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=1)
    finite = torch.isfinite(logp)
    safe = torch.where(finite, logp, torch.zeros_like(logp))
    p = safe.exp() * finite
    return -(p * safe).sum(dim=1)


# ----------------------------------------------------------------------------- Policies (Stochastic & Greedy)
class Ft3RolloutSampler:
    def __init__(
        self,
        arch: str,
        actor: nn.Module,
        active_tls: tuple[str, ...],
        sigs: dict[str, ec.Signal],
        lays: dict[str, ec.Layout],
        graph: DirectionalRoadGraph,
        specs: dict,
        *,
        include_downstream: bool = True,
        include_global_ctx: bool = False,
        rng_seed: int = 42,
        deadline: float = float("inf"),
    ):
        self.arch = arch
        self.actor = actor
        self.active_tls = active_tls
        self.sigs = sigs
        self.lays = lays
        self.graph = graph
        self.specs = specs
        self.include_downstream = bool(include_downstream)
        self.include_global_ctx = bool(include_global_ctx)
        self.rng = random.Random(int(rng_seed))
        self.deadline = float(deadline)
        self.traj: dict[str, list[tuple]] = {x: [] for x in active_tls}

    def chooser(self, tls: str):
        def choose(sig: ec.Signal, t: int, allowed: list[int]) -> int:
            if time.monotonic() > self.deadline:
                raise ep_legacy.EpisodeTimeout(f"Episode time limit exceeded at t={t}")
            obs_item = extract_ft3_obs(
                self.arch, tls, self.sigs, self.lays, sig.meter, t, allowed, self.graph,
                specs=self.specs, include_downstream=self.include_downstream,
                include_global_ctx=self.include_global_ctx,
            )
            mask = mask_of_padded(allowed, MAX_PHASES)
            with torch.no_grad():
                logits = self.actor(_obs_to_torch(obs_item))[0]
            if not bool(torch.isfinite(logits).all()):
                raise ValueError(f"Non-finite actor logits at {tls} t={t}")
            logp = torch.log_softmax(
                logits.double().masked_fill(~torch.from_numpy(mask), float("-inf")), dim=0
            ).numpy()
            valid = sorted(int(a) for a in allowed)
            a = self.rng.choices(valid, weights=[math.exp(logp[k]) for k in valid])[0]
            self.traj[tls].append((int(t), obs_item, mask, int(a), float(logp[a])))
            return a

        return choose


class Ft3GreedyPolicy:
    def __init__(
        self,
        arch: str,
        actor: nn.Module,
        sigs: dict[str, ec.Signal],
        lays: dict[str, ec.Layout],
        graph: DirectionalRoadGraph,
        specs: dict,
        *,
        include_downstream: bool = True,
    ):
        self.arch = arch
        self.actor = actor
        self.sigs = sigs
        self.lays = lays
        self.graph = graph
        self.specs = specs
        self.include_downstream = bool(include_downstream)

    def chooser(self, tls: str):
        def choose(sig: ec.Signal, t: int, allowed: list[int]) -> int:
            if len(allowed) == 1:
                return int(allowed[0])
            obs_item = extract_ft3_obs(
                self.arch, tls, self.sigs, self.lays, sig.meter, t, allowed, self.graph,
                specs=self.specs, include_downstream=self.include_downstream, include_global_ctx=False,
            )
            with torch.no_grad():
                logits = self.actor(_obs_to_torch(obs_item))[0].cpu().numpy()
            cur = int(sig.cur)
            return int(max(allowed, key=lambda p: (float(logits[p]), p == cur, -p)))

        return choose


def _end_obs_item(
    arch: str,
    tls: str,
    sigs: dict[str, ec.Signal],
    lays: dict[str, ec.Layout],
    meter: ec.Meter,
    t: int,
    graph: DirectionalRoadGraph,
    specs: dict,
    *,
    include_downstream: bool,
    include_global_ctx: bool,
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
    return extract_ft3_obs(
        arch, tls, sigs, lays, meter, t, options, graph,
        specs=specs, include_downstream=include_downstream, include_global_ctx=include_global_ctx,
    )


# ----------------------------------------------------------------------------- Serialization
def state_dict_bytes(mod: nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(mod.state_dict(), buf)
    return buf.getvalue()


def load_actor_from_bytes(arch: str, raw: bytes, hidden_dim: int = 64, num_heads: int = 4) -> nn.Module:
    actor, _ = build_ft3_actor_critic(arch, hidden_dim=hidden_dim, num_heads=num_heads)
    actor.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    actor.eval()
    return actor


def save_mark(folder: Path, actor: nn.Module, meta: dict[str, Any]) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / ".actor.pt.tmp"
    torch.save(actor.state_dict(), tmp)
    sha = _sha_file(tmp)
    os.replace(tmp, folder / "actor.pt")
    _write_json(folder / "manifest.json", {**meta, "kind": KIND, "actor_sha256": sha})
    return sha


def load_mark(folder: Path) -> tuple[nn.Module, dict[str, Any]]:
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    pt = folder / "actor.pt"
    if man.get("kind") != KIND or _sha_file(pt) != man["actor_sha256"]:
        raise ValueError(f"Corrupt or non-FT3 mark: {folder}")
    actor, _ = build_ft3_actor_critic(
        man["arch"], hidden_dim=int(man.get("hidden_dim", 64)), num_heads=int(man.get("num_heads", 4))
    )
    actor.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
    actor.eval()
    return actor, man


# ----------------------------------------------------------------------------- Episode Execution (Worker)
def run_training_episode(job: dict[str, Any], actor: nn.Module) -> dict[str, Any]:
    import network_rl as nr

    ensure_map_env(str(job.get("regime", "all12")))
    rules_13d = bool(job.get("rules_13d_v2", True))
    arch = str(job["arch"])
    active_tls = tuple(job["active_tls"])
    settings = job["settings"]
    include_ds = bool(settings.get("include_downstream", True))
    ctde = bool(settings.get("ctde_critic", False))
    coop_alpha = float(settings.get("coop_alpha", 0.0))
    col_pen = float(settings.get("collision_penalty", 0.0))
    sensor_mode = str(settings.get("sensor_mode", "none"))
    driver_params = None
    if bool(settings.get("domain_rand", False)):
        driver_params = sample_domain_randomization_params(random.Random(int(job["rng_seed"]) + 999))

    with use_ft3_13d_rules(rules_13d):
        hold_tls = set(ec.TLS) - set(active_tls)
        lays = ec.layouts()
        specs = {x: phase_spec_of(x) for x in ec.TLS}
        graph = build_directional_road_graph(ec._sumo_net(), lays, active_tls=active_tls)
        sigs_registry: dict[str, ec.Signal] = {}
        zone_series: dict[int, np.ndarray] = {}

        sampler = Ft3RolloutSampler(
            arch=arch,
            actor=actor,
            active_tls=active_tls,
            sigs=sigs_registry,
            lays=lays,
            graph=graph,
            specs=specs,
            include_downstream=include_ds,
            include_global_ctx=ctde,
            rng_seed=int(job["rng_seed"]),
            deadline=time.monotonic() + float(job["max_seconds"]),
        )
        r = run_window_fast(
            job,
            sampler.chooser,
            backend=str(job.get("backend", "auto")),
            rules_13d_v2=False,  # already active inside `use_ft3_13d_rules`
            hold_tls=hold_tls,
            sigs_registry=sigs_registry,
            zone_series=zone_series,
            track_tls=active_tls,
            driver_params=driver_params,
            sensor_mode=sensor_mode,
            handover_cache_dir=Path(job["snap_cache"]) if job.get("snap_cache") else None,
        )

        handover = int(r["handover"])
        t_end = handover + nr.CONTROL_S if job.get("until") is None else min(handover + nr.CONTROL_S, int(job["until"]))
        ts = sorted(zone_series)
        if not ts or ts[0] != handover or ts[-1] != t_end or len(ts) != t_end - handover + 1:
            raise RuntimeError(f"ZoneCost series gap: {ts[:1]}..{ts[-1:]} ({len(ts)} vs {t_end - handover + 1})")
        cum = np.stack([zone_series[t] for t in ts], axis=0)

        idx_of = {x: k for k, x in enumerate(active_tls)}
        col_times_map = r.get("place_collision_times", {})
        reward_scale = float(settings["reward_scale"])
        gamma_5s = float(settings["gamma_per_5s"])
        traj = {}
        for k, x in enumerate(active_tls):
            rows = [row for row in sampler.traj[x] if row[0] < t_end]
            if not rows:
                continue
            times = [row[0] for row in rows]
            eff_cum = cum[:, k].copy()
            if coop_alpha > 0.0:
                nbr_idxs = [idx_of[nb] for nb in graph.neighbors.get(x, ()) if nb in idx_of]
                if nbr_idxs:
                    eff_cum = eff_cum + coop_alpha * cum[:, nbr_idxs].mean(axis=1)
            rew, gaps = ep_legacy.rewards_of(times, eff_cum, handover, t_end, gamma_5s, reward_scale)

            # Credit in-intersection collisions at `x` directly to the decision interval containing them
            if col_pen > 0.0 and col_times_map.get(x):
                c_ts = col_times_map[x]
                n_dec = len(times)
                for m_i, t0 in enumerate(times):
                    t1 = times[m_i + 1] if m_i + 1 < n_dec else t_end
                    hits = sum(1 for ct in c_ts if t0 <= ct < t1)
                    if hits > 0:
                        rew[m_i] -= col_pen * hits

            end_item = _end_obs_item(
                arch, x, sigs_registry, lays, sigs_registry[x].meter, t_end, graph, specs,
                include_downstream=include_ds, include_global_ctx=ctde,
            )
            traj[x] = {
                "t": np.asarray(times, dtype=np.int64),
                "obs": _stack_obs([row[1] for row in rows]),
                "end": end_item,
                "mask": np.stack([row[2] for row in rows], axis=0),
                "act": np.asarray([row[3] for row in rows], dtype=np.int64),
                "logp": np.asarray([row[4] for row in rows], dtype=np.float64),
                "rew": rew,
                "gap": gaps,
            }

        c_delay = sum(r["places"][x]["total_delay_s"] for x in active_tls)
        c_vehs = sum(r["places"][x]["vehicles"] for x in active_tls)
        sig_info = r["signals"]
        metrics = {
            "network_mean_delay_s": (r["network"] or {}).get("mean_delay_s"),
            "corridor_vw_delay_s": round(c_delay / c_vehs, 4) if c_vehs else None,
            "corridor_vehicles": int(c_vehs),
            "place_collisions": int(sum(r["place_collisions"][x] for x in active_tls)),
            "collisions_total": r.get("collisions_total"),
            "min_green_violations": int(sum(sig_info.get(x, {}).get("min_green_violations", 0) for x in active_tls)),
            "choices": {x: len(sampler.traj[x]) for x in active_tls},
            "run_seconds": r["seconds"],
            "backend": r.get("backend"),
            "used_snapshot": r.get("used_snapshot"),
        }
        return {"traj": traj, "metrics": metrics}


def _train_worker(job: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    work = Path(job["work"]) / job["name"]
    try:
        torch.set_num_threads(1)
        actor = load_actor_from_bytes(
            job["arch"], job["actor_bytes"],
            hidden_dim=int(job["hidden_dim"]), num_heads=int(job["num_heads"]),
        )
        try:
            got = run_training_episode({**job, "work": str(work)}, actor)
        except ep_legacy.EpisodeTimeout as e:
            return {"ok": True, "status": "discard", "name": job["name"], "reason": str(e), "seconds": time.monotonic() - started}
        return {"ok": True, "status": "ok", "name": job["name"], "traj": got["traj"], "metrics": got["metrics"], "seconds": time.monotonic() - started}
    except BaseException as e:  # noqa: BLE001
        return {"ok": False, "status": "error", "name": job["name"], "error": f"{type(e).__name__}: {e}", "seconds": time.monotonic() - started}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------- PopArt + CTDE PPO Learner
class Ft3Learner:
    def __init__(self, arch: str, seed: int, settings: dict[str, Any], hidden_dim: int = 64, num_heads: int = 4):
        torch.manual_seed(int(seed))
        self.arch = arch
        self.seed = int(seed)
        self.settings = dict(settings)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.actor, self.critic = build_ft3_actor_critic(
            arch,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            ctde_critic=bool(settings.get("ctde_critic", False)),
            use_popart=bool(settings.get("use_popart", True)),
        )
        self.actor_lr_init = float(settings["actor_lr"])
        self.critic_lr_init = float(settings["critic_lr"])
        self.lr_schedule = str(settings.get("lr_schedule", "cosine"))
        self.min_lr_ratio = float(settings.get("min_lr_ratio", 0.10))
        self.total_updates = int(settings.get("total_updates") or 1)
        eps = float(settings["adam_eps"])
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr_init, eps=eps)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr_init, eps=eps)
        self.rng = np.random.default_rng(self.seed + 300_000)
        self.updates = 0

    def _apply_lr_schedule(self, update_actor: bool) -> tuple[float, float]:
        if self.lr_schedule != "cosine" or not update_actor:
            a_lr, c_lr = self.actor_lr_init, self.critic_lr_init
        else:
            warm = int(self.settings["critic_warmup_updates"])
            u_act = max(0, (self.updates - 1) - warm)
            n_act = max(1, self.total_updates - warm)
            progress = min(1.0, u_act / max(1, n_act - 1)) if n_act > 1 else 0.0
            scale = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            a_lr, c_lr = self.actor_lr_init * scale, self.critic_lr_init * scale
        for pg in self.actor_opt.param_groups:
            pg["lr"] = a_lr
        for pg in self.critic_opt.param_groups:
            pg["lr"] = c_lr
        return a_lr, c_lr

    def _batch_of(self, tr: dict[str, Any], lam: float) -> dict[str, Any]:
        g = float(self.settings["gamma_per_5s"])
        obs_np = tr["obs"]
        end_np = tr["end"]
        nxt_np = {k: np.concatenate([obs_np[k][1:], end_np[k][None]], axis=0) for k in obs_np}
        self.critic.eval()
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

    def absorb(self, results: list[dict[str, Any]], active_tls: tuple[str, ...]) -> dict[str, Any]:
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

    def update(self, batch: dict[str, Any], update_actor: bool) -> dict[str, Any]:
        s = self.settings
        n = len(batch["act"])
        obs_t = {k: torch.from_numpy(v) for k, v in batch["obs"].items()}
        act_t = torch.from_numpy(batch["act"])
        mask_t = torch.from_numpy(batch["mask"])
        old_t = torch.from_numpy(batch["logp"]).float()
        adv_all = torch.from_numpy(batch["advantages"]).float()
        ret_t = torch.from_numpy(batch["returns"]).float()

        # Update PopArt target normalization statistics while preserving unnormalized V(s) identically
        pop_mu, pop_sigma = self.critic.popart.update_stats(ret_t)
        ret_norm_t = self.critic.popart.normalize_targets(ret_t)

        clip = float(s["clip_range"])
        mb = int(s["batch_size"])
        target_kl = s.get("target_kl")
        cur_a_lr, cur_c_lr = self._apply_lr_schedule(update_actor)
        log = {"policy_loss": [], "value_loss": [], "approx_kl": [], "clip_fraction": [], "entropy": []}
        stopped = False

        self.actor.train()
        self.critic.train()
        for _ in range(int(s["n_epochs"])):
            order = self.rng.permutation(n)
            for start in range(0, n, mb):
                ix = torch.from_numpy(order[start : start + mb])
                ob = _slice_obs(obs_t, ix)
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

                # Critic MSE in normalized PopArt space (O(1) gradient scale across 5x volume spread!)
                v_pred_norm = self.critic.forward_normalized(ob)
                vloss = float(s["vf_coef"]) * nn.functional.mse_loss(v_pred_norm, ret_norm_t[ix])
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
            "actor_lr": float(cur_a_lr),
            "critic_lr": float(cur_c_lr),
            "popart_mu": round(pop_mu, 4),
            "popart_sigma": round(pop_sigma, 4),
            "explained_variance": explained,
            "advantage_std": float(np.std(batch["advantages"])),
            **{k: (float(np.mean(v)) if v else None) for k, v in log.items()},
        }

    def payload(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "rng": self.rng.bit_generator.state,
            "updates": self.updates,
        }

    def restore(self, p: dict[str, Any]) -> None:
        self.actor.load_state_dict(p["actor"])
        self.critic.load_state_dict(p["critic"])
        self.actor_opt.load_state_dict(p["actor_opt"])
        self.critic_opt.load_state_dict(p["critic_opt"])
        self.rng.bit_generator.state = p["rng"]
        self.updates = int(p["updates"])


# ----------------------------------------------------------------------------- Episode Schedule & Checkpointing
def episode_spec(windows: list[tuple[str, int]], seed: int, idx: int, *, reuse_pass_seed: bool = False) -> dict[str, Any]:
    p, k = divmod(int(idx), len(windows))
    order = np.random.default_rng(_h(SALT, "order", seed, p)).permutation(len(windows))
    d, h = windows[int(order[k])]
    sumo_p = 0 if reuse_pass_seed else p
    sumo_seed = _h(SALT, "sumo", d, h, sumo_p) % 100000 + 1
    return {"date": str(d), "hour": int(h), "seed": int(sumo_seed), "pass": int(p), "sid": f"{d}_{h:02d}"}


def _planned_updates(episodes: int, per_update: int, mark_list: list[int]) -> int:
    ep, cnt = 0, 0
    while ep < episodes:
        nxt_m = min([m for m in mark_list if m > ep] or [episodes])
        ep += min(per_update, episodes - ep, nxt_m - ep)
        cnt += 1
    return max(1, cnt)


def save_checkpoint(run_dir: Path, learner: Ft3Learner, state: dict[str, Any], identity: dict[str, Any]) -> None:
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


def load_checkpoint(run_dir: Path, seed: int, identity: dict[str, Any], make_fn) -> tuple[Ft3Learner, dict[str, Any]] | None:
    pt = run_dir / "checkpoint.pt"
    if not pt.exists():
        return None
    meta = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
    if _sha_file(pt) != meta["sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch in {run_dir}")
    p = torch.load(pt, map_location="cpu", weights_only=False)
    if p.get("kind") != KIND or p.get("identity") != identity or p.get("seed") != seed or p["state"]["episodes"] != meta["episodes"]:
        raise ValueError(f"Checkpoint identity mismatch in {run_dir}. Use a fresh folder.")
    learner = make_fn()
    learner.restore(p["learner"])
    torch.set_rng_state(p["torch_rng"])
    return learner, p["state"]


# ----------------------------------------------------------------------------- Main Training Loop
def train_ft3(
    arch: str,
    regime: str,
    seed: int,
    out_dir: Path,
    work_dir: Path,
    *,
    train_split: str = "train_peak",
    episodes: int = 250,
    marks: list[int] | None = None,
    workers: int = 8,
    backend: str = "auto",
    hidden_dim: int = 64,
    num_heads: int = 4,
    rules_13d_v2: bool = True,
    init_mark: Path | None = None,
    snap_cache: Path | None = None,
    until_s: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    train_tls, eval_tls = resolve_regime(regime)
    windows = split_windows(train_split)
    assert_no_test_leakage(sorted({d for d, _ in windows}))

    mark_list = sorted(set(int(m) for m in (marks or [100, 150, 200, episodes]) if int(m) <= episodes))
    if episodes not in mark_list:
        mark_list.append(episodes)

    settings = {**DEFAULT_FT3_PPO, **(overrides or {})}
    settings["total_updates"] = _planned_updates(episodes, int(settings["episodes_per_update"]), mark_list)
    use_snap = snap_cache is not None and not bool(settings.get("domain_rand", False))

    init_actor_sd = None
    init_meta = None
    if init_mark is not None:
        init_actor, init_man = load_mark(Path(init_mark))
        if init_man["arch"] != arch or int(init_man.get("hidden_dim", 64)) != int(hidden_dim):
            raise ValueError(f"init_mark mismatch: {init_man['arch']} vs {arch}")
        init_actor_sd = init_actor.state_dict()
        init_meta = {"init_mark_dir": str(init_mark), "init_mark_sha256": str(init_man["actor_sha256"])}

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
        "rules_13d_v2": bool(rules_13d_v2),
        "settings": settings,
        "until_s": until_s,
    }
    if init_meta is not None:
        identity["init_mark_sha256"] = init_meta["init_mark_sha256"]

    make_fn = lambda: Ft3Learner(arch, seed, settings, hidden_dim=hidden_dim, num_heads=num_heads)  # noqa: E731
    loaded = load_checkpoint(out_dir, seed, identity, make_fn)
    if loaded is None:
        learner = make_fn()
        if init_actor_sd is not None:
            learner.actor.load_state_dict(init_actor_sd)
        state: dict[str, Any] = {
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

    def write_status(finished: bool = False) -> dict[str, Any]:
        rec = [h["network_mean_delay_s"] for h in state["history"][-16:] if h.get("network_mean_delay_s") is not None]
        rep = {
            "kind": KIND,
            "arch": arch,
            "regime": regime,
            "seed": seed,
            "finished": finished,
            "episodes": state["episodes"],
            "budget": episodes,
            "decisions": state["decisions"],
            "actor_params": state["actor_params"],
            "critic_params": state["critic_params"],
            "recent_network_s": round(statistics.fmean(rec), 3) if rec else None,
            "hours": round(state["seconds"] / 3600.0, 3),
            "saved_marks": state["saved_marks"],
            "last": state["log"][-1] if state["log"] else {},
            "updated_unix": time.time(),
        }
        _write_json(out_dir / "status.json", rep)
        return rep

    write_status(state["episodes"] >= episodes)
    if state["episodes"] < episodes:
        import eq12_run as er

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as pool:
            while state["episodes"] < episodes:
                t0 = time.monotonic()
                nxt_mark = min([m for m in mark_list if m > state["episodes"]] or [episodes])
                n_batch = min(int(settings["episodes_per_update"]), episodes - state["episodes"], nxt_mark - state["episodes"])
                raw_actor = state_dict_bytes(learner.actor)
                jobs = []
                for b in range(n_batch):
                    idx = state["episodes"] + b
                    es = episode_spec(windows, seed, idx, reuse_pass_seed=use_snap)
                    ho = er.handover_of(es["date"], es["hour"])
                    jobs.append({
                        "name": f"ft3_{arch}_{regime}_s{seed}_e{idx}_{es['sid']}",
                        "episode": idx,
                        "sid": es["sid"],
                        "pass": es["pass"],
                        "date": es["date"],
                        "hour": es["hour"],
                        "seed": es["seed"],
                        "policy": f"ft3_{arch}_train",
                        "handover": ho,
                        "work": str(work_dir),
                        "until": (ho + int(until_s)) if until_s is not None else None,
                        "arch": arch,
                        "regime": regime,
                        "active_tls": list(train_tls),
                        "hidden_dim": hidden_dim,
                        "num_heads": num_heads,
                        "rules_13d_v2": bool(rules_13d_v2),
                        "backend": backend,
                        "snap_cache": str(snap_cache) if use_snap else None,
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
                        "network_mean_delay_s": m["network_mean_delay_s"],
                        "corridor_vw_delay_s": m["corridor_vw_delay_s"],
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
                                "include_downstream": bool(settings["include_downstream"]),
                                "coop_alpha": float(settings["coop_alpha"]),
                                "collision_penalty": float(settings["collision_penalty"]),
                                "use_popart": bool(settings["use_popart"]),
                                "ctde_critic": bool(settings["ctde_critic"]),
                                "domain_rand": bool(settings["domain_rand"]),
                                "sensor_mode": str(settings["sensor_mode"]),
                                "rules_13d_v2": bool(rules_13d_v2),
                            },
                        )
                        state["saved_marks"].append(m_ep)

                save_checkpoint(out_dir, learner, state, identity)
                st = write_status(state["episodes"] >= episodes)
                print(
                    f"[FT3 {arch}/s{seed}] ep {state['episodes']}/{episodes} | net={st['recent_network_s']}s | "
                    f"dec={info.get('decisions')} | kl={info.get('approx_kl')} | ent={info.get('entropy')} | "
                    f"ev={info.get('explained_variance')} | pop=({info.get('popart_mu')},{info.get('popart_sigma')}) | "
                    f"{state['log'][-1]['round_seconds']}s",
                    flush=True,
                )

    if state["episodes"] >= episodes:
        _write_json(out_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return write_status(state["episodes"] >= episodes)


# ----------------------------------------------------------------------------- Evaluation (Window & Full-Day)
def _eval_mark_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    out_file = Path(task["out_file"])
    if out_file.exists():
        return out_file.name, json.loads(gzip.decompress(out_file.read_bytes()))

    torch.set_num_threads(1)
    ensure_map_env(str(task.get("regime", "all12")))
    rules_13d = bool(task.get("rules_13d_v2", True))
    actor, man = load_mark(Path(task["mark_dir"]))
    arch = man["arch"]
    include_ds = bool(man.get("include_downstream", True))
    active_tls = tuple(task["active_tls"])

    stress = str(task.get("stress", "none"))
    demand_surge = 0.25 if stress == "demand_plus25" else 0.0
    driver_params = DRIVER_SHIFT_PRESET if stress == "driver_shift" else None
    sensor_mode = str(task.get("sensor_mode") or "none")
    if stress == "sensor_drop20":
        sensor_mode = "drop20"
    elif stress == "detector_blackout":
        sensor_mode = "blackout"
    elif sensor_mode == "none" and man.get("sensor_mode") == "realistic_100m":
        sensor_mode = "realistic_100m"

    with use_ft3_13d_rules(rules_13d):
        hold_tls = set(ec.TLS) - set(active_tls)
        lays = ec.layouts()
        specs = {x: phase_spec_of(x) for x in ec.TLS}
        graph = build_directional_road_graph(ec._sumo_net(), lays, active_tls=active_tls)
        sigs_registry: dict[str, ec.Signal] = {}
        base_factory = Ft3GreedyPolicy(
            arch, actor, sigs_registry, lays, graph, specs, include_downstream=include_ds
        ).chooser
        chooser_factory = (lambda x: CongestionFallbackGuard(base_factory(x))) if task.get("fallback") else base_factory

        r = run_window_fast(
            {
                "name": task["name"],
                "date": task["date"],
                "hour": int(task["hour"]),
                "seed": int(task["seed"]),
                "policy": task["policy_label"],
                "work": str(task["work_dir"]),
                "until": task.get("until"),
            },
            chooser_factory,
            backend=str(task.get("backend", "auto")),
            rules_13d_v2=False,
            hold_tls=hold_tls,
            sigs_registry=sigs_registry,
            shield_max_extra_s=int(task.get("shield_max_extra_s", 0)),
            record_pet=bool(task.get("record_pet", False)),
            record_emissions=bool(task.get("record_emissions", False)),
            demand_surge_frac=demand_surge,
            driver_params=driver_params,
            sensor_mode=sensor_mode,
        )
    r["ft3_meta"] = {
        "arch": arch,
        "mark_dir": str(task["mark_dir"]),
        "stress": stress,
        "sensor_mode": sensor_mode,
        "shield_max_extra_s": int(task.get("shield_max_extra_s", 0)),
        "fallback": bool(task.get("fallback", False)),
        "rules_13d_v2": rules_13d,
    }
    tmp = out_file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(r, ensure_ascii=False).encode()))
    os.replace(tmp, out_file)
    return out_file.name, r


def summarize_eval_runs(runs: list[dict[str, Any]], eval_tls: tuple[str, ...]) -> dict[str, Any]:
    by_win: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in runs:
        by_win.setdefault((str(r["date"]), int(r["hour"])), []).append(r)

    net_td, net_tv, arrived = 0.0, 0, 0
    co2_tot, fuel_tot = 0.0, 0.0
    p95s: list[float] = []
    win_net: list[float] = []
    for _w, grp in sorted(by_win.items()):
        n_vals = []
        for g in grp:
            net = g.get("network") or {}
            nv = int(net.get("vehicles", 0))
            if nv > 0:
                n_vals.append(float(net.get("mean_delay_s", 0.0)))
                net_tv += nv
                net_td += float(net.get("mean_delay_s", 0.0)) * nv
            if "arrived_vehicles" in net:
                arrived += int(net["arrived_vehicles"])
            if "co2_kg" in net:
                co2_tot += float(net["co2_kg"])
            if "fuel_l" in net:
                fuel_tot += float(net["fuel_l"])
            if "p95_delay_s" in net:
                p95s.append(float(net["p95_delay_s"]))
        if n_vals:
            win_net.append(statistics.fmean(n_vals))

    k_tail = max(1, math.ceil(len(win_net) * 0.1)) if win_net else 1
    w10 = statistics.fmean(sorted(win_net, reverse=True)[:k_tail]) if win_net else 0.0
    col_in = sum(r.get("place_collisions", {}).get(x, 0) for r in runs for x in eval_tls)
    col_net = sum(int(r.get("collisions_total") or 0) for r in runs)
    mg = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in eval_tls)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in eval_tls)

    out: dict[str, Any] = {
        "runs": len(runs),
        "windows": len(by_win),
        "vehicles_total": int(net_tv),
        "network_vw_delay_s": round(net_td / net_tv, 4) if net_tv else 0.0,
        "network_window_mean_s": round(statistics.fmean(win_net), 4) if win_net else 0.0,
        "network_worst10pct_s": round(w10, 4),
        "p95_delay_s": round(statistics.fmean(p95s), 2) if p95s else None,
        "throughput_pct": round(100.0 * arrived / net_tv, 2) if (net_tv and arrived > 0) else None,
        "co2_kg_per_run": round(co2_tot / len(runs), 1) if (runs and co2_tot > 0) else None,
        "fuel_l_per_run": round(fuel_tot / len(runs), 1) if (runs and fuel_tot > 0) else None,
        "collisions_in": int(col_in),
        "collisions_total": int(col_net),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped_inf),
    }
    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    if pet_runs:
        out["pet"] = {
            "pet_lt_0": int(sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in eval_tls)),
            "pet_lt_1": int(sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in eval_tls)),
        }
    return out


def eval_ft3_mark(
    *,
    mark_dir: Path,
    eval_tls: tuple[str, ...],
    split: str,
    seeds: list[int],
    out_dir: Path,
    work_dir: Path,
    workers: int = 8,
    regime: str = "all12",
    backend: str = "auto",
    rules_13d_v2: bool = True,
    shield_max_extra_s: int = 0,
    fallback: bool = False,
    record_pet: bool = False,
    record_emissions: bool = False,
    stress: str = "none",
    sensor_mode: str = "none",
    allow_locked_test: bool = False,
    limit: int | None = None,
    until: int | None = None,
) -> dict[str, Any]:
    ensure_map_env(regime)
    wins = split_windows(split, allow_locked_test=allow_locked_test)
    if limit is not None:
        wins = wins[: int(limit)]
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    tag = f"ft3_{mark_dir.name}"
    if shield_max_extra_s > 0:
        tag += f"_sh{shield_max_extra_s}"
    if fallback:
        tag += "_fb"
    if stress != "none":
        tag += f"_{stress}"

    tasks = [
        {
            "name": f"{d}_{h:02d}_{tag}_{s}",
            "date": d,
            "hour": h,
            "seed": int(s),
            "policy_label": tag,
            "mark_dir": str(mark_dir),
            "regime": regime,
            "active_tls": list(eval_tls),
            "backend": backend,
            "rules_13d_v2": bool(rules_13d_v2),
            "shield_max_extra_s": int(shield_max_extra_s),
            "fallback": bool(fallback),
            "record_pet": bool(record_pet),
            "record_emissions": bool(record_emissions),
            "stress": stress,
            "sensor_mode": sensor_mode,
            "out_file": str(runs_dir / f"{d}_{h:02d}_{tag}_{s}.json.gz"),
            "work_dir": str(work_dir),
            "until": until,
        }
        for d, h in wins
        for s in seeds
    ]

    results = []
    if workers <= 1:
        for t in tasks:
            _, r = _eval_mark_worker(t)
            results.append(r)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
            futs = [pool.submit(_eval_mark_worker, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                name, r = fut.result()
                results.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[eval {tag}] {i}/{len(tasks)} ({name})", flush=True)

    summary = summarize_eval_runs(results, eval_tls)
    _write_json(out_dir / f"summary_{split}.json", summary)
    return summary


def select_best_mark(
    train_dir: Path,
    eval_tls: tuple[str, ...],
    split: str,
    work_dir: Path,
    *,
    regime: str = "all12",
    marks: list[int] | None = None,
    select_seed: int = 42,
    workers: int = 8,
    backend: str = "auto",
    tail_weight: float = 0.25,
    rules_13d_v2: bool = True,
) -> dict[str, Any]:
    marks_root = train_dir / "marks"
    if marks is None:
        marks = sorted(int(p.name[1:]) for p in marks_root.glob("e*") if p.is_dir() and p.name[1:].isdigit())
    eval_root = train_dir / f"select_{split}"
    scores: dict[int, dict[str, Any]] = {}
    tw = float(tail_weight)

    for m in marks:
        mdir = marks_root / f"e{m}"
        if not (mdir / "actor.pt").exists():
            continue
        s = eval_ft3_mark(
            mark_dir=mdir, eval_tls=eval_tls, split=split, seeds=[select_seed],
            out_dir=eval_root / f"e{m}", work_dir=work_dir / f"sel_e{m}",
            workers=workers, regime=regime, backend=backend, rules_13d_v2=rules_13d_v2,
        )
        s["composite_score"] = round(float(s["network_vw_delay_s"]) + tw * float(s["network_worst10pct_s"]), 4)
        scores[m] = s
        print(
            f"[select] e{m}: vw={s['network_vw_delay_s']:.2f}s | w10={s['network_worst10pct_s']:.2f}s | "
            f"score(tw={tw})={s['composite_score']:.2f} | col={s['collisions_in']}",
            flush=True,
        )

    best_m = min(scores, key=lambda m: (scores[m]["composite_score"], scores[m]["network_worst10pct_s"]))
    decision = {"best_mark": int(best_m), "select_seed": int(select_seed), "tail_weight": tw, "screen_by_mark": {str(k): v for k, v in scores.items()}}
    _write_json(eval_root / "selection.json", decision)
    print(f"[BEST MARK] e{best_m}: vw={scores[best_m]['network_vw_delay_s']:.2f}s | w10={scores[best_m]['network_worst10pct_s']:.2f}s", flush=True)
    return decision


# ----------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="FT3 Stage 1–5 Unified PPO Trainer & Evaluator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train an FT3 agent")
    tr.add_argument("--arch", choices=ARCHS, required=True)
    tr.add_argument("--regime", default="all12")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--train-split", default="train_peak")
    tr.add_argument("--episodes", type=int, default=250)
    tr.add_argument("--marks", type=int, nargs="+", default=[100, 150, 200, 250])
    tr.add_argument("--per-update", type=int, default=None)
    tr.add_argument("--warmup", type=int, default=None)
    tr.add_argument("--actor-lr", type=float, default=None)
    tr.add_argument("--critic-lr", type=float, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--target-kl", type=float, default=None)
    tr.add_argument("--n-epochs", type=int, default=None)
    tr.add_argument("--ent-coef", type=float, default=None)
    tr.add_argument("--coop-alpha", type=float, default=0.0)
    tr.add_argument("--collision-penalty", type=float, default=0.0)
    tr.add_argument("--no-popart", action="store_true")
    tr.add_argument("--ctde-critic", action="store_true")
    tr.add_argument("--no-downstream", action="store_true")
    tr.add_argument("--domain-rand", action="store_true")
    tr.add_argument("--sensor-mode", default="none", choices=("none", "realistic_100m"))
    tr.add_argument("--init-mark", type=Path, default=None)
    tr.add_argument("--snap-cache", type=Path, default=None)
    tr.add_argument("--until-s", type=int, default=None)
    tr.add_argument("--workers", type=int, default=8)
    tr.add_argument("--backend", default="auto")
    tr.add_argument("--work", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)

    sel = sub.add_parser("select", help="Select best checkpoint on poc_screen using tail-weighted composite score")
    sel.add_argument("--train-dir", type=Path, required=True)
    sel.add_argument("--regime", default="all12")
    sel.add_argument("--split", default="poc_screen")
    sel.add_argument("--marks", type=int, nargs="+", default=[100, 150, 200, 250])
    sel.add_argument("--seed", type=int, default=42)
    sel.add_argument("--tail-weight", type=float, default=0.25)
    sel.add_argument("--workers", type=int, default=8)
    sel.add_argument("--backend", default="auto")
    sel.add_argument("--work", type=Path, required=True)

    ev = sub.add_parser("eval-mark", help="Evaluate a saved FT3 mark")
    ev.add_argument("--mark-dir", type=Path, required=True)
    ev.add_argument("--regime", default="all12")
    ev.add_argument("--split", default="screen")
    ev.add_argument("--allow-locked-test", action="store_true")
    ev.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ev.add_argument("--shield", type=int, default=0)
    ev.add_argument("--fallback", action="store_true")
    ev.add_argument("--record-pet", action="store_true")
    ev.add_argument("--emissions", action="store_true")
    ev.add_argument("--stress", default="none", choices=("none", "demand_plus25", "sensor_drop20", "detector_blackout", "driver_shift"))
    ev.add_argument("--sensor-mode", default="none", choices=("none", "realistic_100m"))
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--until", type=int, default=None)
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--backend", default="auto")
    ev.add_argument("--work", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        ov: dict[str, Any] = {
            "coop_alpha": float(args.coop_alpha),
            "collision_penalty": float(args.collision_penalty),
            "use_popart": not bool(args.no_popart),
            "ctde_critic": bool(args.ctde_critic),
            "include_downstream": not bool(args.no_downstream),
            "domain_rand": bool(args.domain_rand),
            "sensor_mode": str(args.sensor_mode),
        }
        for k, attr in (
            ("episodes_per_update", "per_update"),
            ("critic_warmup_updates", "warmup"),
            ("actor_lr", "actor_lr"),
            ("critic_lr", "critic_lr"),
            ("batch_size", "batch_size"),
            ("target_kl", "target_kl"),
            ("n_epochs", "n_epochs"),
            ("ent_coef", "ent_coef"),
        ):
            val = getattr(args, attr)
            if val is not None:
                ov[k] = val
        train_ft3(
            args.arch, args.regime, args.seed, args.out, args.work,
            train_split=args.train_split, episodes=args.episodes, marks=args.marks,
            workers=args.workers, backend=args.backend, init_mark=args.init_mark,
            snap_cache=args.snap_cache, until_s=args.until_s, overrides=ov,
        )
        return 0

    if args.cmd == "select":
        _, eval_tls = resolve_regime(args.regime)
        select_best_mark(
            args.train_dir, eval_tls, args.split, args.work,
            regime=args.regime, marks=args.marks, select_seed=args.seed,
            workers=args.workers, backend=args.backend, tail_weight=args.tail_weight,
        )
        return 0

    if args.cmd == "eval-mark":
        _, eval_tls = resolve_regime(args.regime)
        s = eval_ft3_mark(
            mark_dir=args.mark_dir, eval_tls=eval_tls, split=args.split, seeds=args.seeds,
            out_dir=args.out, work_dir=args.work, workers=args.workers, regime=args.regime,
            backend=args.backend, shield_max_extra_s=args.shield, fallback=args.fallback,
            record_pet=args.record_pet, record_emissions=args.emissions, stress=args.stress,
            sensor_mode=args.sensor_mode, allow_locked_test=args.allow_locked_test,
            limit=args.limit, until=args.until,
        )
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
