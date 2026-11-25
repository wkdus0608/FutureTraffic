"""EQ12FT(추가 탐색) — 공유 신경망에서 짧은 추가 학습(사전 등록 15절, 369절).

13절(EQ12UN)의 곳 구분 없는 PPO(입력 68칸)를 두 갈래로 400판 더 배운다(저장 50·100·200·400판).
  F(이어 배움): B(201301·201329·204822를 빼고 1,500판 배운 신경망)의 학습 상태에서 시작해, 12곳 모두(뺀 곳 포함)로 배운다.
  S(처음부터, 대조): 같은 판 순서·같은 400판을 빈 신경망에서 배운다.
평가는 검증 2일 46조각(50·100·200판은 SUMO 난수 42, 400판은 42~46), 12곳 모두 신경망이 제어한다.
eq12_ppo·eq12_common·eq12_run·eq12_unseen은 고치지 않는다(입력 함수 바꿔 끼우기와 평가는 eq12_unseen 것을 그대로 쓴다).

사용:
  .venv/bin/python src/eq12_finetune.py make-config
  .venv/bin/python src/eq12_finetune.py check --un <eq12_un> --out <dir> --work <dir> --arm F --seed 42
  .venv/bin/python src/eq12_finetune.py train --arm F --seed 42 --un <eq12_un> --out <dir> --work <dir> --workers 8 [--episodes 2 --per-update 2 --marks 2 --until 600]
  .venv/bin/python src/eq12_finetune.py run --un <Drive>/eq12_un --out <Drive>/eq12_ft --work /content/eq12f --shard 0 --workers 8
  .venv/bin/python src/eq12_finetune.py summary --root <eq12_ft> --un <eq12_un> --fixc <eq12_fixc> --final <eq12_final> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_unseen as un  # noqa: E402

CONFIG = PROJECT / "config/eq12_ft_v1.json"
EXPERIMENT = "EQ12FT_V1"
HOLDOUT = list(un.HOLDOUT)                        # 201301·201329·204822
ARMS = ("F", "S")
SEEDS = [42, 43]
SHARD_JOBS = [("F", 42), ("F", 43), ("S", 42), ("S", 43)]
EPISODES = 400
MARKS = [50, 100, 200, 400]
MID_SEEDS = [42]                                  # 50·100·200판 저장은 SUMO 난수 42만
B_EPISODES = 1500
CHECK_EVAL = ("20220813", 3, 42)                  # 평가 경로 점검: 13절 저장 판과 같은지
CHECK_TRAIN = ("20220823", 3, 42)                 # 짧은 학습 판 점검(13절 점검과 같은 조각)
CODE = (*un.CODE, "src/eq12_unseen.py")
SHARDS = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_name(arm: str, seed: int) -> str:
    return f"ft{arm}{int(seed)}"


def policy_name(arm: str, seed: int, mark: int) -> str:
    return f"{arm}{int(seed)}e{int(mark)}"


# ----------------------------------------------------------------------------- 설정
def make_config() -> dict:
    uc = un.config()
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 15절(추가 탐색, 공유 신경망에서 짧은 추가 학습)",
           "holdout": HOLDOUT, "arms": list(ARMS), "seeds": SEEDS, "shard_jobs": SHARD_JOBS, "episodes": EPISODES, "marks": MARKS, "mid_seeds": MID_SEEDS,
           "start": {"arm": "B", "models": {str(s): un.model_name("B", s) for s in SEEDS}, "episodes": B_EPISODES},
           "network": uc["network"], "ppo": uc["ppo"], "reward_scale": uc["reward_scale"], "episode_max_seconds": uc["episode_max_seconds"], "max_discarded": uc["max_discarded"],
           "scale": uc["scale"], "judge": uc["judge"], "check": {"eval": list(CHECK_EVAL), "train": list(CHECK_TRAIN)},
           "un_config_sha256": _sha(un.CONFIG), "p2_config_sha256": _sha(pp.CONFIG), "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12FT 설정이 아닙니다.")
    if _sha(un.CONFIG) != cfg["un_config_sha256"] or _sha(pp.CONFIG) != cfg["p2_config_sha256"]:
        raise SystemExit("EQ12UN·EQ12P2 설정이 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if cfg["episodes"] != EPISODES or cfg["marks"] != MARKS or cfg["shard_jobs"] != [list(x) for x in SHARD_JOBS] or cfg["holdout"] != HOLDOUT:
        raise SystemExit("갈래·학습 설정이 코드와 다릅니다.")
    return cfg


# ----------------------------------------------------------------------------- B의 학습 상태(F의 출발점)
def b_state(un_root: Path, seed: int) -> tuple[dict, dict]:
    """B 1,500판 학습 상태(행위자·평가자·최적화기·갱신 횟수). 체크포인트 해시·판 수와, 그 행위자가 13절 평가에 쓴 1,500판 저장과 같은지 본다."""
    import torch
    d = Path(un_root) / "train" / un.model_name("B", seed)
    meta = json.loads((d / "checkpoint.json").read_text())
    if _sha(d / "checkpoint.pt") != meta["sha256"]:
        raise ValueError(f"B 체크포인트 해시가 다릅니다: {d}")
    p = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
    ident = p["identity"]
    if p.get("kind") != pp.KIND or ident.get("arm") != "B" or int(p["seed"]) != int(seed) or p["state"]["episodes"] != B_EPISODES or ident.get("hold") != HOLDOUT:
        raise ValueError(f"B 1,500판 학습 상태가 아닙니다: {d}")
    mark = pp.load_mark(d / "marks" / f"e{B_EPISODES}")
    scale = un.scale_of(un.config())
    probe = pp.Learner(seed, scale, ident["settings"])
    probe.restore(p["learner"])
    w = pp.weights_of(probe.actor)
    same = set(w) == set(mark) and all(np.array_equal(np.asarray(w[k], np.float32), mark[k]) for k in mark)
    if not same:
        raise ValueError("B 체크포인트의 행위자가 1,500판 저장과 다릅니다.")
    info = {"checkpoint_sha256": meta["sha256"], "mark_sha256": _sha(d / "marks" / f"e{B_EPISODES}" / "model.npz"), "updates": int(p["learner"]["updates"]), "episodes": B_EPISODES}
    return p["learner"], info


# ----------------------------------------------------------------------------- 학습(eq12_unseen.train과 같은 고리, 출발점·뺀 곳만 다름)
def train(arm: str, seed: int, un_root: Path, out: Path, work: Path, workers: int, cfg: dict, *, episodes: int | None = None, per_update: int | None = None,
          marks: list[int] | None = None, until_s: int | None = None) -> dict:
    p2c = pp.config()
    settings = {**cfg["ppo"], **({"episodes_per_update": int(per_update)} if per_update else {})}
    budget = int(episodes or cfg["episodes"])
    marks = [int(m) for m in (marks or cfg["marks"])]
    seed_dir = Path(out) / "train" / model_name(arm, seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    start = None
    if arm == "F":
        payload, start = b_state(un_root, seed)
    identity = {"experiment": EXPERIMENT, "arm": arm, "hold": [], "seed": int(seed), "network": cfg["network"], "settings": settings, "episodes": budget, "marks": marks,
                "input": "68칸(곳 구분 없음)", "until_s": until_s, "start": start}
    scale = un.scale_of(cfg)
    make = lambda: pp.Learner(seed, scale, settings)  # noqa: E731
    loaded = pp.load_checkpoint(seed_dir, seed, identity, make)
    if loaded is None:
        learner = make()
        if arm == "F":
            learner.restore(payload)
        state = {"episodes": 0, "decisions": 0, "discarded": [], "history": [], "log": [], "saved_marks": [], "mark_hours": {}, "seconds": 0.0}
        pp.save_checkpoint(seed_dir, learner, state, identity)
    else:
        learner, state = loaded

    def status(finished: bool = False) -> dict:
        recent = [h["network_mean_delay_s"] for h in state["history"][-24:] if h.get("network_mean_delay_s") is not None]
        rep = {"arm": arm, "seed": seed, "finished": finished, "episodes": state["episodes"], "budget": budget, "decisions": state["decisions"], "discarded": len(state["discarded"]),
               "recent_network_s": statistics.fmean(recent) if recent else None, "hours": state["seconds"] / 3600, "saved_marks": state["saved_marks"], "mark_hours": state["mark_hours"],
               "start": start, "last": state["log"][-1] if state["log"] else {}, "updated_unix": time.time()}
        pp._write_json(seed_dir / "status.json", rep)
        return rep

    status()
    if state["episodes"] < budget:
        with rd.pool_of(workers) as pool:
            while state["episodes"] < budget:
                started = time.monotonic()
                nxt = min([m for m in marks if m > state["episodes"]] or [budget])
                n = min(int(settings["episodes_per_update"]), budget - state["episodes"], nxt - state["episodes"])
                raw = pp.actor_bytes(learner.actor)
                jobs = []
                for b in range(n):
                    idx = state["episodes"] + b
                    j = pp.episode_job(p2c, seed, idx, raw, Path(work) / model_name(arm, seed), settings)
                    j.update(scale=scale, hold=[], name=f"{model_name(arm, seed)}_e{idx}_{j['sid']}", rng_seed=pp._h("eq12ft", arm, seed, idx),
                             reward_scale=float(cfg["reward_scale"]), max_seconds=float(cfg["episode_max_seconds"]))
                    if until_s is not None:
                        j["until"] = int(j["handover"]) + int(until_s)
                    jobs.append(j)
                results = list(pool.map(un.episode_worker, jobs))
                bad = [r for r in results if not r["ok"]]
                if bad:
                    raise RuntimeError(f"{model_name(arm, seed)} 판 {bad[0]['name']} 실패: {bad[0]['errors']}")
                keep = []
                for job, r in zip(jobs, results):
                    state["episodes"] += 1
                    if r["status"] == "discard":
                        state["discarded"].append({"episode": job["episode"], "sid": job["sid"], "seed": job["seed"], "reason": r.get("reason")})
                        if len(state["discarded"]) > int(cfg["max_discarded"]):
                            raise RuntimeError(f"버린 판이 {cfg['max_discarded']}개를 넘었습니다.")
                        continue
                    keep.append(r)
                    m = r["metrics"]
                    state["decisions"] += sum(m["choices"].values())
                    state["history"].append({"episode": job["episode"], "sid": job["sid"], "seed": job["seed"], "pass": job["pass"], "seconds": round(r["seconds"], 1),
                                             **{k: m[k] for k in ("network_mean_delay_s", "vehicles", "collisions_total", "place_collisions", "min_green_violations")},
                                             "choices": sum(m["choices"].values()), "holdout_choices": {x: m["choices"].get(x, 0) for x in HOLDOUT},
                                             "switches": sum(m["switches"].values()), "places_mean_delay_s": m["places_mean_delay_s"]})
                learn0 = time.monotonic()
                info = learner.absorb(keep)
                state["log"].append({"episodes": state["episodes"], "learn_seconds": round(time.monotonic() - learn0, 1), "round_seconds": round(time.monotonic() - started, 1), **info})
                state["seconds"] += time.monotonic() - started
                for mark in marks:
                    if state["episodes"] >= mark and mark not in state["saved_marks"]:
                        pp.save_mark(seed_dir / "marks" / f"e{mark}", learner.actor, {"experiment": EXPERIMENT, "arm": arm, "seed": seed, "episodes": state["episodes"], "start": start,
                                                                                     "network": cfg["network"], "settings": settings, "input": "68칸(곳 구분 없음)"})
                        state["saved_marks"].append(mark)
                        state["mark_hours"][str(mark)] = state["seconds"] / 3600
                pp.save_checkpoint(seed_dir, learner, state, identity)
                now = status()
                print(f"{model_name(arm, seed)}: {state['episodes']}/{budget}판, 최근 도로망 {now['recent_network_s']}, 버림 {len(state['discarded'])}, "
                      f"한 바퀴 {state['log'][-1]['round_seconds']}초, 학습 {info.get('decisions')}판단 kl {info.get('approx_kl')}", flush=True)
    finished = state["episodes"] >= budget
    if finished:
        pp._write_json(seed_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return status(finished)


# ----------------------------------------------------------------------------- 평가(신경망만, 12곳 모두 제어; 판 실행은 eq12_unseen.eval_job)
def eval_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    for arm, seed in cfg["shard_jobs"]:
        for mark in cfg["marks"]:
            seeds = cfg["judge"]["seeds"] if mark == cfg["marks"][-1] else cfg["mid_seeds"]
            for d, h in cfg["judge"]["windows"]:
                d, h = str(d), int(h)
                for s in seeds:
                    pol = policy_name(arm, seed, mark)
                    rows.append({"name": f"{d}_{h:02d}_{pol}_{s}", "date": d, "hour": h, "seed": int(s), "policy": pol, "arm": arm, "train_seed": int(seed), "mark": int(mark),
                                 "handover": er.handover_of(d, h), "out": str(out), "work": str(work)})
    return rows


# ----------------------------------------------------------------------------- 점검
def check(un_root: Path, out: Path, work: Path, arm: str, seed: int) -> dict:
    """(1) F: B 1,500판 학습 상태가 맞고 행위자 = 저장 (2) 평가 경로: B 1,500판 저장을 이 코드로 돈 0813 3시 판 = 13절 저장 판
    (3) 짧은 학습 판(900초): 12곳 모두 판단·경험, 학습기 갱신(F는 바로 행위자 갱신)."""
    import eq12_run as er
    cfg = config()
    out, work = Path(out), Path(work)
    rep: dict = {"arm": arm, "seed": int(seed)}
    if arm == "F":
        payload, info = b_state(un_root, seed)
        rep["b_state"] = info
    d, h, s = CHECK_EVAL
    name = f"{d}_{h:02d}_{un.model_name('B', seed)}_{s}"
    local = work / "b_mark"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(Path(un_root) / "train" / un.model_name("B", seed) / "marks" / f"e{B_EPISODES}", local)
    job = {"name": name, "date": d, "hour": h, "seed": s, "policy": un.model_name("B", seed), "arm": "B", "train_seed": int(seed), "handover": er.handover_of(d, h),
           "out": str(work / "check_eval"), "work": str(work / "check_eval_work"), "model": str(local)}
    un.eval_job(job)
    mine, saved = rd._load(work / "check_eval" / "runs" / f"{name}.json.gz"), rd._load(Path(un_root) / "runs" / f"{name}.json.gz")
    rep["eval_equals_un"] = bool(mine["network"] == saved["network"] and mine["places"] == saved["places"] and mine["signals"] == saved["signals"] and mine["model"] == saved["model"])
    rep["eval_network"] = {"mine": mine["network"]["mean_delay_s"], "saved": saved["network"]["mean_delay_s"]}
    scale = un.scale_of(cfg)
    learner = pp.Learner(seed, scale, cfg["ppo"])
    if arm == "F":
        learner.restore(payload)
    d, h, s = CHECK_TRAIN
    ho = er.handover_of(d, h)
    tj = pp.episode_job(pp.config(), seed, 0, pp.actor_bytes(learner.actor), work / "check_train", cfg["ppo"])
    tj.update(date=d, hour=h, seed=s, handover=ho, name=f"check_train_{arm}{seed}_{d}_{h:02d}", until=ho + 900, scale=scale, hold=[],
              rng_seed=pp._h("eq12ft", "check", arm, seed), reward_scale=float(cfg["reward_scale"]), max_seconds=float(cfg["episode_max_seconds"]))
    with rd.pool_of(1) as pool:
        got = pool.submit(un.episode_worker, tj).result()
    if not got["ok"] or got["status"] != "ok":
        rep.update(ok=False, train_error=got.get("errors") or got.get("reason"))
        return rep
    m = got["metrics"]
    rep["places_with_choices"] = len(got["traj"])
    rep["holdout_choices"] = {x: m["choices"].get(x, 0) for x in HOLDOUT}
    rep["choices_match"] = all(m["choices"].get(x, 0) == m["choice_points"].get(x, 0) for x in ec.TLS)
    rep["obs_cells"] = int(next(iter(got["traj"].values()))["obs"].shape[1])
    info1 = learner.absorb([got])
    if arm == "S":
        learner.updates = int(cfg["ppo"]["critic_warmup_updates"])       # 점검만: 빈 신경망도 행위자 갱신을 한 번
        info1 = learner.absorb([got])
    rep["learner"] = {k: info1.get(k) for k in ("decisions", "actor_updated", "approx_kl", "value_loss", "warmup")}
    rep["ok"] = bool(rep["eval_equals_un"] and rep["places_with_choices"] == len(ec.TLS) and all(v > 0 for v in rep["holdout_choices"].values()) and rep["choices_match"]
                     and rep["obs_cells"] == ec.OBS_SIZE and info1.get("actor_updated") and np.isfinite(info1["approx_kl"]))
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행(조각 = 갈래 × 난수 하나)
def run(un_root: Path, out: Path, work: Path, shard: int, workers: int) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    arm, seed = cfg["shard_jobs"][shard]
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        pp._write_json(status, {"phase": "check", "arm": arm, "seed": seed, "done": False, "ok": True})
        rep = check(un_root, out / "check" / f"shard{shard}", work / "check", arm, seed)
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        pp._write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
        return 1
    pp._write_json(status, {"phase": "train", "arm": arm, "seed": seed, "done": False, "ok": True})
    st = train(arm, seed, un_root, out, work / "train", workers, cfg)
    if not st["finished"]:
        pp._write_json(status, {"phase": "train", "done": True, "ok": False, "failed": 1})
        return 1
    local = {}
    for mark in cfg["marks"]:
        dest = work / "model" / f"e{mark}"
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(out / "train" / model_name(arm, seed) / "marks" / f"e{mark}", dest)
        pp.load_mark(dest)
        local[mark] = dest
    mine = [j for j in eval_jobs(cfg, out, work / "eval") if (j["arm"], j["train_seed"]) == (arm, seed)]
    todo = [{**j, "model": str(local[j["mark"]])} for j in mine if not (out / "runs" / f"{j['name']}.json.gz").exists()]
    done, failed = len(mine) - len(todo), 0
    pp._write_json(status, {"phase": "eval", "jobs": len(mine), "finished": done, "failed": 0, "done": not todo, "ok": True})
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(un.eval_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"평가 끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"평가 실패 {futs[f]['name']}: {e!r}", flush=True)
            pp._write_json(status, {"phase": "eval", "jobs": len(mine), "finished": done, "failed": failed, "done": False, "ok": failed == 0})
    pp._write_json(status, {"phase": "done", "jobs": len(mine), "finished": done, "failed": failed, "done": True, "ok": failed == 0})
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def vs_seen(g: dict) -> str:
    lo, hi = g["t95"]
    return "F가 짧음" if lo > 0 else ("본 쪽이 짧음" if hi < 0 else "본 것과 구분 안 됨")


def vs_scratch(g: dict) -> str:
    lo, hi = g["t95"]
    return "출발점 몫 있음" if lo > 0 else ("처음부터가 짧음" if hi < 0 else "구분 안 됨")


def overall(verdict: dict, network_f_minus_a: dict) -> dict:
    if not all(v["beats_fixc"] for v in verdict.values()):
        return {"word": "이 길이의 추가 학습으로는 부족", "next": "원인(입력·학습 길이)을 진단하고 사용자와 정한다."}
    if network_f_minus_a["t95"][1] >= 0:
        return {"word": "짧은 추가 학습으로 따라잡음", "next": "같은 방법을 새 교차로 3곳(14절)에 쓸지 사용자와 정한다."}
    return {"word": "고정신호는 넘지만 본 것에는 못 미침", "next": "더 긴 추가 학습·입력 바꾸기 중 사용자와 정한다."}


def summary(root: Path, un_root: Path, fixc_root: Path, final_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    paths = {j["name"]: Path(root) / "runs" / f"{j['name']}.json.gz" for j in eval_jobs(cfg, Path(root), Path("/tmp"))}
    for d, h in cfg["judge"]["windows"]:
        w = f"{d}_{int(h):02d}"
        for s in cfg["judge"]["seeds"]:
            paths[f"{w}_fixc_{s}"] = Path(fixc_root) / "runs" / f"{w}_fixc_{s}.json.gz"
            paths[f"{w}_m2_{s}"] = Path(final_root) / "runs" / f"{w}_m2_{s}.json.gz"
            for a in ("A", "B"):
                for t in cfg["seeds"]:
                    n = f"{w}_{un.model_name(a, t)}_{s}"
                    paths[n] = Path(un_root) / "runs" / f"{n}.json.gz"
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))       # 정책 → 조각 → SUMO 난수 → 판
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))][int(s)].append(r)
    groups = {"fixc": ["fixc"], "m2": ["m2"], "A": [un.model_name("A", t) for t in cfg["seeds"]], "B": [un.model_name("B", t) for t in cfg["seeds"]]}
    for mark in cfg["marks"]:
        for arm in ARMS:
            groups[f"{arm}@{mark}"] = [policy_name(arm, t, mark) for t in cfg["seeds"]]
    windows = [(str(d), int(h)) for d, h in cfg["judge"]["windows"]]

    def sub(g: str, seeds: list[int]) -> dict | None:
        out_ = {}
        for wnd in windows:
            rs = [r for p in groups[g] for s in seeds for r in by[p][wnd].get(int(s), [])]
            if len(rs) != len(groups[g]) * len(seeds):
                return None
            out_[wnd] = rs
        return out_

    rep: dict = {"experiment": EXPERIMENT, "holdout": HOLDOUT, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "marks": {}}
    places = [*ec.TLS, "network"]
    for mark in cfg["marks"]:
        seeds = cfg["judge"]["seeds"] if mark == cfg["marks"][-1] else cfg["mid_seeds"]
        s_ = {g: sub(g, seeds) for g in ("fixc", "m2", "A", "B", f"F@{mark}", f"S@{mark}")}
        if any(v is None for v in s_.values()):
            rep["marks"][str(mark)] = None
            continue
        F, S = s_[f"F@{mark}"], s_[f"S@{mark}"]
        rows = {}
        for x in places:
            get = im._net if x == "network" else im._place(x)
            row = {k: im._paired(v, s_["fixc"], get) for k, v in (("F", F), ("S", S), ("A", s_["A"]), ("B", s_["B"]), ("m2", s_["m2"]))}
            row.update(F_minus_A=im._paired(F, s_["A"], get), F_minus_S=im._paired(F, S, get), F_minus_B=im._paired(F, s_["B"], get), S_minus_A=im._paired(S, s_["A"], get))
            row["fixc_s"] = row["F"]["b_s"]
            row["per_model"] = {policy_name(a, t, mark): im._paired({wnd: [r for s in seeds for r in by[policy_name(a, t, mark)][wnd][int(s)]] for wnd in windows}, s_["fixc"], get)["a_s"]
                                for a in ARMS for t in cfg["seeds"]}
            row["held_out"] = x in HOLDOUT
            rows[x] = row
        block = {"seeds": seeds, "rows": rows}
        block["verdict"] = {x: {"beats_fixc": bool(rows[x]["F"]["t95"][0] > 0), "F_minus_fixc": rows[x]["F"]["gain_s"], "F_minus_fixc_t95": rows[x]["F"]["t95"],
                                "F_minus_A": rows[x]["F_minus_A"]["gain_s"], "F_minus_A_t95": rows[x]["F_minus_A"]["t95"], "vs_seen": vs_seen(rows[x]["F_minus_A"]),
                                "F_minus_S": rows[x]["F_minus_S"]["gain_s"], "F_minus_S_t95": rows[x]["F_minus_S"]["t95"], "vs_scratch": vs_scratch(rows[x]["F_minus_S"]),
                                "S_beats_fixc": bool(rows[x]["S"]["t95"][0] > 0)} for x in HOLDOUT}
        def rule_cut(g: str, x: str) -> float | None:
            rs = [r for v in s_[g].values() for r in v]
            if not all(x in r["signals"] for r in rs):      # 고정신호 판에는 신호 판단 기록이 없다(370절 정정)
                return None
            return statistics.fmean(r["signals"][x].get("rule_vehicle", 0) + r["signals"][x].get("rule_ped", 0) for r in rs)

        block["safety"] = {g: {"place_collisions": sum(sum(r["place_collisions"].values()) for v in s_[g].values() for r in v),
                               "collisions_total": sum(r.get("collisions_total") or 0 for v in s_[g].values() for r in v),
                               "min_green_violations": sum(sum(sg.get("min_green_violations", 0) for sg in r["signals"].values()) for v in s_[g].values() for r in v),
                               "rule_cut_holdout": {x: rule_cut(g, x) for x in HOLDOUT}}
                           for g in ("fixc", "A", "B", f"F@{mark}", f"S@{mark}")}
        rep["marks"][str(mark)] = block
    last = rep["marks"].get(str(cfg["marks"][-1]))
    if last:
        rep["verdict"] = last["verdict"]
        rep["reading"] = overall(last["verdict"], last["rows"]["network"]["F_minus_A"])
        rep["first_beats_fixc"] = {x: next((int(m) for m in cfg["marks"] if rep["marks"].get(str(m)) and rep["marks"][str(m)]["verdict"][x]["beats_fixc"]), None) for x in HOLDOUT}
    rep["training"] = {}
    for a, t in cfg["shard_jobs"]:
        st = Path(root) / "train" / model_name(a, t) / "status.json"
        rep["training"][model_name(a, t)] = json.loads(st.read_text()) if st.exists() else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "ft_summary.json", rep)
    (out / "ft_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 공유 신경망에서 짧은 추가 학습(뺀 곳 {', '.join(rep['holdout'])}, 판 {rep['runs']}/{rep['expected_runs']}, 검증 2일, 추가 탐색)", "",
         "F = B(3곳 안 보고 1,500판)에서 12곳 모두로 더 배움, S = 같은 판을 빈 신경망에서. A·B = 13절(1,500판). 저장마다 신경망 2개 평균, 50·100·200판은 SUMO 난수 42, 400판은 42~46. 괄호는 고정신호 대비.", ""]
    marks = [m for m, b in rep["marks"].items() if b]
    if not marks:
        return "\n".join(L) + "(판이 모자람)\n"
    L += ["| 곳 | 고정신호 | A(다 봄) | B(안 봄) | " + " | ".join(f"F {m}판" for m in marks) + " | " + " | ".join(f"S {m}판" for m in marks) + " |",
          "|---|---:|---:|---:|" + "---:|" * (2 * len(marks))]
    for x in [*ec.TLS, "network"]:
        b0 = rep["marks"][marks[-1]]["rows"][x]
        cells = [f"{rep['marks'][m]['rows'][x]['F']['a_s']:.2f} ({rep['marks'][m]['rows'][x]['F']['pct']:+.1f}%)" for m in marks]
        cells += [f"{rep['marks'][m]['rows'][x]['S']['a_s']:.2f} ({rep['marks'][m]['rows'][x]['S']['pct']:+.1f}%)" for m in marks]
        L.append(f"| {'도로망' if x == 'network' else x}{' **(뺀 곳)**' if b0['held_out'] else ''} | {b0['fixc_s']:.2f} | {b0['A']['a_s']:.2f} ({b0['A']['pct']:+.1f}%) | {b0['B']['a_s']:.2f} ({b0['B']['pct']:+.1f}%) | " + " | ".join(cells) + " |")
    if rep.get("verdict"):
        L += ["", f"## 뺀 곳 판정({marks[-1]}판, SUMO 난수 5개)"]
        f = lambda g, t: f"{g:+.2f} [{t[0]:+.2f}, {t[1]:+.2f}]"  # noqa: E731
        for x, v in rep["verdict"].items():
            L.append(f"- {x}: F − 고정신호 {f(v['F_minus_fixc'], v['F_minus_fixc_t95'])} → {'고정신호보다 짧음' if v['beats_fixc'] else '고정신호보다 짧다고 못 함'}; "
                     f"F − A {f(v['F_minus_A'], v['F_minus_A_t95'])} → {v['vs_seen']}; F − S {f(v['F_minus_S'], v['F_minus_S_t95'])} → {v['vs_scratch']}; 처음 고정신호보다 짧아진 저장 {rep['first_beats_fixc'][x]}")
        nw = rep["marks"][marks[-1]]["rows"]["network"]
        L += [f"- 도로망: F − A {f(nw['F_minus_A']['gain_s'], nw['F_minus_A']['t95'])}, F − S {f(nw['F_minus_S']['gain_s'], nw['F_minus_S']['t95'])}, F − B {f(nw['F_minus_B']['gain_s'], nw['F_minus_B']['t95'])}",
              "", f"**읽기: {rep['reading']['word']}.** {rep['reading']['next']}"]
        L += ["", "신경망별 도로망: " + ", ".join(f"{k} {v:.2f}" for k, v in nw["per_model"].items()),
              "충돌(교차로 안·도로망)·최소 녹색 위반: " + ", ".join(f"{g} {v['place_collisions']}·{v['collisions_total']}·{v['min_green_violations']}" for g, v in rep["marks"][marks[-1]]["safety"].items())]
    hours = {k: (v or {}).get("mark_hours") for k, v in rep["training"].items()}
    L += ["", "저장까지 학습 시간(시간): " + "; ".join(f"{k} " + ", ".join(f"{m}판 {h:.1f}" for m, h in (v or {}).items()) for k, v in hours.items())]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    c = sub.add_parser("check")
    c.add_argument("--un", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--arm", default="F", choices=ARMS)
    c.add_argument("--seed", type=int, default=42)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--un", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--episodes", type=int)
    t.add_argument("--per-update", type=int)
    t.add_argument("--marks", type=int, nargs="*")
    t.add_argument("--until", type=int)
    r = sub.add_parser("run")
    r.add_argument("--un", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--un", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--final", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config()
        print(json.dumps({"shard_jobs": cfg["shard_jobs"], "episodes": cfg["episodes"], "marks": cfg["marks"], "eval_runs": len(eval_jobs(cfg, Path("/tmp"), Path("/tmp")))}, ensure_ascii=False))
        return 0
    if a.cmd == "check":
        rep = check(a.un, a.out, a.work, a.arm, a.seed)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep.get("ok") else 1
    if a.cmd == "train":
        st = train(a.arm, a.seed, a.un, a.out, a.work, a.workers, config(), episodes=a.episodes, per_update=a.per_update, marks=a.marks, until_s=a.until)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "run":
        return run(a.un, a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.un, a.fixc, a.final, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
