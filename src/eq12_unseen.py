"""EQ12UN(추가 탐색) — 처음 보는 교차로(사전 등록 13절, 362절).

방법 2와 같은 PPO에서 곳 구분 12칸만 뺀 신경망(입력 = 그 교차로 68칸)을 두 갈래로 배운다.
  A(다 봄): 12곳 모두 제어·학습.  B(일부 안 봄): 201301·201329·204822는 학습 판에서 실제 신호 그대로(신경망이 손대지 않음), 그 곳 경험은 학습에 없음.
평가는 1,500판 저장을 검증 2일 230판에서, 12곳 모두 신경망이 제어한다(B도). 뺀 3곳에서 B가 고정신호보다 짧은지, B − A가 얼마인지 본다.
eq12_ppo·eq12_common·eq12_run은 고치지 않는다(실행할 때만 입력 함수·신호를 바꿔 끼운다).

사용:
  .venv/bin/python src/eq12_unseen.py make-config
  .venv/bin/python src/eq12_unseen.py check --im <eq12_im> --out <dir> --work <dir> --arm B
  .venv/bin/python src/eq12_unseen.py train --arm B --seed 42 --out <dir> --work <dir> --workers 8 [--episodes 4 --per-update 2 --warmup 1 --marks 4]
  .venv/bin/python src/eq12_unseen.py run --im <Drive>/eq12_im --out <Drive>/eq12_un --work /content/eq12u --shard 0 --workers 8
  .venv/bin/python src/eq12_unseen.py summary --root <eq12_un> --fixc <eq12_fixc> --teach <eq12_teach> --final <eq12_final> --out <dir>
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402

CONFIG = PROJECT / "config/eq12_un_v1.json"
EXPERIMENT = "EQ12UN_V1"
KIND = "EQ12UN_PPO_V1"
HOLDOUT = ["201301", "201329", "204822"]
ARMS = {"A": [], "B": HOLDOUT}
SEEDS = [42, 43]
SHARD_JOBS = [("A", 42), ("A", 43), ("B", 42), ("B", 43)]
EPISODES = 1500
MARKS = [500, 1000, 1500]
CODE = ("src/eq12_ppo.py", "src/eq12_common.py", "src/eq12_run.py", "src/eq12_round.py", "src/eq12_imit.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")
SHARDS = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_name(arm: str, seed: int) -> str:
    return f"un{arm}{int(seed)}"


# ----------------------------------------------------------------------------- 설정
def make_config() -> dict:
    p2c = pp.config()
    fixc = json.loads((PROJECT / "config/eq12_fixc_v1.json").read_text())
    for x in HOLDOUT:
        if x not in ec.TLS:
            raise SystemExit(f"뺄 곳이 12곳에 없습니다: {x}")
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 13절(추가 탐색, 처음 보는 교차로)",
           "arms": ARMS, "seeds": SEEDS, "shard_jobs": SHARD_JOBS, "episodes": EPISODES, "marks": MARKS, "network": p2c["network"], "ppo": p2c["ppo"],
           "reward_scale": p2c["training"]["reward_scale"], "episode_max_seconds": p2c["training"]["episode_max_seconds"], "max_discarded": p2c["training"]["max_discarded"],
           "scale": {"source": "EQ12P2 입력 눈금의 앞 68칸(곳 구분 12칸 뺌)", "mean": p2c["scale"]["mean"][:ec.OBS_SIZE], "std": p2c["scale"]["std"][:ec.OBS_SIZE],
                     "p2_obs_sha256": p2c["scale"]["obs_sha256"]},
           "judge": {"source": "config/eq12_fixc_v1.json judge(EQ12FIXC·EQ12TEACH·EQ12FINAL과 같은 판)", "windows": fixc["judge"]["windows"], "seeds": fixc["judge"]["seeds"]},
           "p2_config_sha256": _sha(pp.CONFIG), "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12UN 설정이 아닙니다.")
    if _sha(pp.CONFIG) != cfg["p2_config_sha256"]:
        raise SystemExit("EQ12P2 설정이 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if cfg["arms"] != ARMS or cfg["episodes"] != EPISODES or cfg["marks"] != MARKS:
        raise SystemExit("갈래·학습 설정이 코드와 다릅니다.")
    return cfg


def scale_of(cfg: dict) -> dict:
    return {"mean": np.asarray(cfg["scale"]["mean"], np.float32), "std": np.asarray(cfg["scale"]["std"], np.float32)}


# ----------------------------------------------------------------------------- 실행할 때만 바꿔 끼우기
def z_noid(sig, t: int, allowed) -> np.ndarray:
    """곳 구분 칸 없는 입력(그 교차로 68칸)."""
    return np.asarray(sig.obs(t, allowed), np.float32)


@contextlib.contextmanager
def noid():
    """eq12_ppo의 학습 운전(Sampler)·판 끝 입력(end_obs)이 쓰는 입력 함수를 68칸으로 바꾼다."""
    orig = pp.z_of
    pp.z_of = z_noid
    try:
        yield
    finally:
        pp.z_of = orig


@contextlib.contextmanager
def held(hold: set[str]):
    """뺀 곳의 신호는 넘겨받지 않는다(실제 신호 그대로, 판단·전환 없음). er.run_window가 만드는 신호를 바꿔 끼운다."""
    orig = ec.Signal

    class HeldSignal(orig):
        def tick(self, conn, t):
            if self.lay.tls in hold:
                return
            super().tick(conn, t)

    ec.Signal = HeldSignal
    try:
        yield
    finally:
        ec.Signal = orig


def episode_worker(job: dict) -> dict:
    with noid(), held(set(job["hold"])):
        return pp.episode_worker(job)


# ----------------------------------------------------------------------------- 학습(eq12_ppo.train과 같은 고리, 입력·뺀 곳만 다름)
def train(arm: str, seed: int, out: Path, work: Path, workers: int, cfg: dict, *, episodes: int | None = None, per_update: int | None = None,
          warmup: int | None = None, marks: list[int] | None = None, until_s: int | None = None) -> dict:
    p2c = pp.config()
    settings = {**cfg["ppo"], **({"episodes_per_update": int(per_update)} if per_update else {}), **({"critic_warmup_updates": int(warmup)} if warmup is not None else {})}
    budget = int(episodes or cfg["episodes"])
    marks = [int(m) for m in (marks or cfg["marks"])]
    hold = list(cfg["arms"][arm])
    seed_dir = Path(out) / "train" / model_name(arm, seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    identity = {"experiment": EXPERIMENT, "arm": arm, "hold": hold, "seed": int(seed), "network": cfg["network"], "settings": settings, "episodes": budget, "marks": marks,
                "input": "68칸(곳 구분 없음)", "until_s": until_s}
    scale = scale_of(cfg)
    make = lambda: pp.Learner(seed, scale, settings)  # noqa: E731
    loaded = pp.load_checkpoint(seed_dir, seed, identity, make)
    if loaded is None:
        learner = make()
        state = {"episodes": 0, "decisions": 0, "discarded": [], "history": [], "log": [], "saved_marks": [], "seconds": 0.0}
        pp.save_checkpoint(seed_dir, learner, state, identity)
    else:
        learner, state = loaded

    def status(finished: bool = False) -> dict:
        recent = [h["network_mean_delay_s"] for h in state["history"][-24:] if h.get("network_mean_delay_s") is not None]
        rep = {"arm": arm, "seed": seed, "finished": finished, "episodes": state["episodes"], "budget": budget, "decisions": state["decisions"], "discarded": len(state["discarded"]),
               "recent_network_s": statistics.fmean(recent) if recent else None, "hours": state["seconds"] / 3600, "saved_marks": state["saved_marks"],
               "last": state["log"][-1] if state["log"] else {}, "updated_unix": time.time()}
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
                    j = pp.episode_job(p2c, seed, state["episodes"] + b, raw, Path(work) / model_name(arm, seed), settings)
                    j.update(scale=scale, hold=hold, name=f"{model_name(arm, seed)}_e{state['episodes'] + b}_{j['sid']}",
                             rng_seed=pp._h("eq12un", arm, seed, state["episodes"] + b), reward_scale=float(cfg["reward_scale"]), max_seconds=float(cfg["episode_max_seconds"]))
                    if until_s is not None:
                        j["until"] = int(j["handover"]) + int(until_s)
                    jobs.append(j)
                results = list(pool.map(episode_worker, jobs))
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
                    leaked = [x for x in hold if x in r["traj"] or r["metrics"]["switches"].get(x, 0) or r["metrics"]["choice_points"].get(x, 0)]
                    if leaked:
                        raise RuntimeError(f"뺀 곳 {leaked}에서 판단·전환·경험이 생겼습니다.")
                    keep.append(r)
                    m = r["metrics"]
                    state["decisions"] += sum(m["choices"].values())
                    state["history"].append({"episode": job["episode"], "sid": job["sid"], "seed": job["seed"], "pass": job["pass"], "seconds": round(r["seconds"], 1),
                                             **{k: m[k] for k in ("network_mean_delay_s", "vehicles", "collisions_total", "place_collisions", "min_green_violations")},
                                             "choices": sum(m["choices"].values()), "switches": sum(m["switches"].values()), "places_mean_delay_s": m["places_mean_delay_s"]})
                learn0 = time.monotonic()
                info = learner.absorb(keep)
                state["log"].append({"episodes": state["episodes"], "learn_seconds": round(time.monotonic() - learn0, 1), "round_seconds": round(time.monotonic() - started, 1), **info})
                state["seconds"] += time.monotonic() - started
                for mark in marks:
                    if state["episodes"] >= mark and mark not in state["saved_marks"]:
                        pp.save_mark(seed_dir / "marks" / f"e{mark}", learner.actor, {"experiment": EXPERIMENT, "arm": arm, "hold": hold, "seed": seed, "episodes": state["episodes"],
                                                                                     "network": cfg["network"], "settings": settings, "input": "68칸(곳 구분 없음)"})
                        state["saved_marks"].append(mark)
                pp.save_checkpoint(seed_dir, learner, state, identity)
                now = status()
                print(f"{model_name(arm, seed)}: {state['episodes']}/{budget}판, 최근 도로망 {now['recent_network_s']}, 버림 {len(state['discarded'])}, "
                      f"한 바퀴 {state['log'][-1]['round_seconds']}초, 학습 {info.get('decisions')}판단 kl {info.get('approx_kl')}", flush=True)
    finished = state["episodes"] >= budget
    if finished:
        pp._write_json(seed_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return status(finished)


# ----------------------------------------------------------------------------- 평가(신경망만, 12곳 모두 제어)
class Greedy:
    def __init__(self, w: dict):
        self.w = w
        self.stats = Counter()

    def __call__(self, sig, t, allowed):
        choice = im.pick(pp.scores(self.w, z_noid(sig, t, allowed)), sorted(allowed), int(sig.cur))
        self.stats["decisions"] += 1
        self.stats["keep"] += choice == sig.cur
        return choice


def eval_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    for arm, seed in cfg["shard_jobs"]:
        for d, h in cfg["judge"]["windows"]:
            d, h = str(d), int(h)
            for s in cfg["judge"]["seeds"]:
                rows.append({"name": f"{d}_{h:02d}_{model_name(arm, seed)}_{s}", "date": d, "hour": h, "seed": int(s), "policy": model_name(arm, seed), "arm": arm, "train_seed": int(seed),
                             "handover": er.handover_of(d, h), "out": str(out), "work": str(work)})
    return rows


def eval_job(job: dict) -> dict:
    import eq12_run as er
    w = pp.load_mark(Path(job["model"]))
    if w["w1"].shape[1] != ec.OBS_SIZE:
        raise ValueError(f"입력 {w['w1'].shape[1]}칸 신경망입니다(68칸이어야 함).")
    seats = {}

    def make(x):
        seats[x] = Greedy(w)
        return seats[x]
    r = er.run_window(job, make)
    r["model"] = {"arm": job["arm"], "train_seed": job["train_seed"], "model_sha256": _sha(Path(job["model"]) / "model.npz")}
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": r["seconds"]}


# ----------------------------------------------------------------------------- 점검
def check(im_root: Path, out: Path, work: Path, arm: str, workers: int) -> dict:
    """밤 조각: (1) 고정신호·IM 판 = EQ12IM 저장 판, (2) 12곳을 모두 '넘겨받지 않음'으로 돈 판 = 저장 고정신호 판, (3) 짧은 학습 판(이 갈래)에서 뺀 곳은
    판단·전환·경험이 없고 나머지는 판단 수가 맞으며, 68칸 학습기가 한 번 돈다."""
    import eq12_run as er
    cfg = config()
    d, h, s = "20220823", 3, 42
    name = f"{d}_{h:02d}"
    ho = er.handover_of(d, h)
    out, work = Path(out), Path(work)
    rep: dict = {"window": name, "arm": arm}
    local = work / "im_models"
    local.mkdir(parents=True, exist_ok=True)
    for x in ec.TLS:
        p = im.model_path(Path(im_root) / "models", x, 42)
        shutil.copy2(p, local / p.name)
    same = {}
    for pol in ("fixc", "im42"):
        job = {"name": f"{name}_{pol}_{s}", "date": d, "hour": h, "seed": s, "handover": ho, "out": str(out / "check"), "work": str(work / "check"),
               "policy": "fixc" if pol == "fixc" else "im", "model_seed": 42, "models": str(local)}
        im.run_job(job)
        mine, saved = rd._load(out / "check" / "runs" / f"{job['name']}.json.gz"), rd._load(Path(im_root) / "runs" / f"{job['name']}.json.gz")
        same[pol] = mine["network"] == saved["network"] and mine["places"] == saved["places"] and mine["signals"] == saved["signals"]
    saved_fixc = rd._load(Path(im_root) / "runs" / f"{name}_fixc_{s}.json.gz")
    with held(set(ec.TLS)):
        r = er.run_window({"name": f"{name}_heldall_{s}", "date": d, "hour": h, "seed": s, "handover": ho, "work": str(work / "check"), "policy": "held_all"},
                          lambda x: (lambda sig, t, allowed: allowed[0]))
    same["held_all_equals_fixc"] = r["network"] == saved_fixc["network"] and r["places"] == saved_fixc["places"]
    rep["same"] = same
    hold = list(cfg["arms"][arm])
    learner = pp.Learner(42, scale_of(cfg), cfg["ppo"])
    job = pp.episode_job(pp.config(), 42, 0, pp.actor_bytes(learner.actor), work / "check_train", cfg["ppo"])
    job.update(date=d, hour=h, seed=s, handover=ho, name=f"check_train_{arm}_{name}", until=ho + 900, scale=scale_of(cfg), hold=hold)
    with rd.pool_of(1) as pool:
        got = pool.submit(episode_worker, job).result()
    if not got["ok"] or got["status"] != "ok":
        rep.update(ok=False, train_error=got.get("errors") or got.get("reason"))
        return rep
    m = got["metrics"]
    rep["held_clean"] = {x: (x not in got["traj"] and m["switches"].get(x, 0) == 0 and m["choice_points"].get(x, 0) == 0) for x in hold}
    rep["choices_match"] = {x: m["choices"][x] == m["choice_points"][x] for x in ec.TLS if x not in hold}
    rep["places_with_choices"] = len(got["traj"])
    rep["obs_cells"] = int(next(iter(got["traj"].values()))["obs"].shape[1])
    info = learner.absorb([got])
    learner.updates = int(cfg["ppo"]["critic_warmup_updates"])          # 점검만: 행위자 갱신도 한 번
    info2 = learner.absorb([got])
    rep["learner"] = {k: info2.get(k) for k in ("decisions", "actor_updated", "approx_kl", "value_loss")}
    rep["ok"] = bool(all(same.values()) and all(rep["held_clean"].values()) and all(rep["choices_match"].values()) and rep["places_with_choices"] == 12 - len(hold)
                     and rep["obs_cells"] == ec.OBS_SIZE and info2.get("actor_updated") and np.isfinite(info2["approx_kl"]))
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행(조각 = 갈래 × 난수 하나)
def run(im_root: Path, out: Path, work: Path, shard: int, workers: int) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    arm, seed = cfg["shard_jobs"][shard]
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        pp._write_json(status, {"phase": "check", "arm": arm, "seed": seed, "done": False, "ok": True})
        rep = check(im_root, out / "check" / f"shard{shard}", work / "check", arm, workers)
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        pp._write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
        return 1
    pp._write_json(status, {"phase": "train", "arm": arm, "seed": seed, "done": False, "ok": True})
    st = train(arm, seed, out, work / "train", workers, cfg)
    if not st["finished"]:
        pp._write_json(status, {"phase": "train", "done": True, "ok": False, "failed": 1})
        return 1
    src = out / "train" / model_name(arm, seed) / "marks" / f"e{cfg['marks'][-1]}"
    dest = work / "model"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
    pp.load_mark(dest)
    mine = [j for j in eval_jobs(cfg, out, work / "eval") if (j["arm"], j["train_seed"]) == (arm, seed)]
    todo = [{**j, "model": str(dest)} for j in mine if not (out / "runs" / f"{j['name']}.json.gz").exists()]
    done, failed = len(mine) - len(todo), 0
    pp._write_json(status, {"phase": "eval", "jobs": len(mine), "finished": done, "failed": 0, "done": not todo, "ok": True})
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(eval_job, j): j for j in todo}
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
def summary(root: Path, fixc_root: Path, teach_root: Path, final_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    paths = {j["name"]: Path(root) / "runs" / f"{j['name']}.json.gz" for j in eval_jobs(cfg, Path(root), Path("/tmp"))}
    for d, h in cfg["judge"]["windows"]:
        for s in cfg["judge"]["seeds"]:
            w = f"{d}_{int(h):02d}"
            paths[f"{w}_fixc_{s}"] = Path(fixc_root) / "runs" / f"{w}_fixc_{s}.json.gz"
            paths[f"{w}_teacher_{s}"] = Path(teach_root) / "runs" / f"{w}_teacher_{s}.json.gz"
            for p in ("m1", "m2"):
                paths[f"{w}_{p}_{s}"] = Path(final_root) / "runs" / f"{w}_{p}_{s}.json.gz"
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    models = [model_name(a, s) for a, s in cfg["shard_jobs"]]
    by = defaultdict(lambda: defaultdict(list))
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
        if p.startswith("un"):
            by[f"un{p[2]}"][(d, int(h))].append(r)                  # 갈래 묶음(난수 2개 × SUMO 난수 5개)
    pols = ["fixc", "teacher", "m1", "m2", "unA", "unB"]
    need = {"fixc": 5, "teacher": 5, "m1": 5, "m2": 5, "unA": 10, "unB": 10}
    full = sorted(w for w in by["fixc"] if all(len(by[p].get(w, [])) == need[p] for p in pols))
    sub = {p: {w: by[p][w] for w in full} for p in [*pols, *models]}
    rep: dict = {"experiment": EXPERIMENT, "holdout": cfg["arms"]["B"], "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    if full:
        rows = {}
        for x in [*ec.TLS, "network"]:
            get = im._net if x == "network" else im._place(x)
            row = {p: im._paired(sub[p], sub["fixc"], get) for p in ("teacher", "m1", "m2", "unA", "unB")}
            row["B_minus_A"] = im._paired(sub["unB"], sub["unA"], get)
            row["A_minus_m2"] = im._paired(sub["unA"], sub["m2"], get)
            row["fixc_s"] = row["unA"]["b_s"]
            row["per_model"] = {mm: im._paired(sub[mm], sub["fixc"], get)["a_s"] for mm in models}
            row["held_out"] = x in cfg["arms"]["B"]
            rows[x] = row
        rep["rows"] = rows
        verdict = {}
        for x in cfg["arms"]["B"]:
            b, g = rows[x]["unB"], rows[x]["B_minus_A"]
            verdict[x] = {"beats_fixc": bool(b["t95"][0] > 0), "B_minus_A_s": g["gain_s"], "t95": g["t95"],
                          "vs_seen": "구분 안 됨" if g["t95"][0] <= 0 <= g["t95"][1] else ("안 본 쪽이 짧음" if g["t95"][0] > 0 else "본 쪽이 짧음")}
        rep["verdict"] = verdict
        rep["safety"] = {p: {"place_collisions": sum(sum(r["place_collisions"].values()) for v in sub[p].values() for r in v),
                             "collisions_total": sum(r.get("collisions_total") or 0 for v in sub[p].values() for r in v),
                             "min_green_violations": sum(sum(s.get("min_green_violations", 0) for s in r["signals"].values()) for v in sub[p].values() for r in v)}
                         for p in ("fixc", "m2", "unA", "unB")}
    rep["training"] = {}
    for a, s in cfg["shard_jobs"]:
        st = Path(root) / "train" / model_name(a, s) / "status.json"
        rep["training"][model_name(a, s)] = json.loads(st.read_text()) if st.exists() else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "un_summary.json", rep)
    (out / "un_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 처음 보는 교차로(뺀 곳 {', '.join(rep['holdout'])}, 판 {rep['runs']}/{rep['expected_runs']}, 검증 2일 {rep['windows']}조각, 추가 탐색)", "",
         "A = 곳 구분 없는 PPO, 12곳 모두 보고 배움. B = 같은 PPO, 뺀 3곳은 학습에서 빼고(실제 신호), 평가에서는 12곳 모두 제어. A·B는 난수 2개 × SUMO 난수 5개 평균. + = 앞쪽이 짧음.", ""]
    if not rep.get("rows"):
        return "\n".join(L) + "(판이 모자람)\n"
    L += ["| 곳 | 고정신호 | 방법 2(곳 구분 있음) | A(다 봄) | B(뺀 곳 안 봄) | B − A [t95] | A − 방법 2 [t95] |", "|---|---:|---:|---:|---:|---:|---:|"]
    for x, v in rep["rows"].items():
        mark = " **(뺀 곳)**" if v["held_out"] else ""
        a, b, m2, g, c = v["unA"], v["unB"], v["m2"], v["B_minus_A"], v["A_minus_m2"]
        L.append(f"| {'도로망' if x == 'network' else x}{mark} | {v['fixc_s']:.2f} | {m2['a_s']:.2f} ({m2['pct']:+.1f}%) | {a['a_s']:.2f} ({a['pct']:+.1f}%) | {b['a_s']:.2f} ({b['pct']:+.1f}%) | "
                 f"{g['gain_s']:+.2f} [{g['t95'][0]:+.2f}, {g['t95'][1]:+.2f}] | {c['gain_s']:+.2f} [{c['t95'][0]:+.2f}, {c['t95'][1]:+.2f}] |")
    L += ["", "## 뺀 곳 판정"]
    for x, v in rep["verdict"].items():
        b = rep["rows"][x]["unB"]
        L.append(f"- {x}: B − 고정신호 {b['gain_s']:+.2f} [{b['t95'][0]:+.2f}, {b['t95'][1]:+.2f}] → {'고정신호보다 짧음' if v['beats_fixc'] else '고정신호보다 짧다고 못 함'}; "
                 f"B − A {v['B_minus_A_s']:+.2f} [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}] → {v['vs_seen']}")
    L += ["", "신경망별 도로망(난수별): " + ", ".join(f"{k} {v:.2f}" for k, v in rep["rows"]["network"]["per_model"].items()),
          "충돌(교차로 안·도로망)·최소 녹색 위반: " + ", ".join(f"{p} {v['place_collisions']}·{v['collisions_total']}·{v['min_green_violations']}" for p, v in rep["safety"].items())]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    c = sub.add_parser("check")
    c.add_argument("--im", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--arm", default="B", choices=sorted(ARMS))
    c.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=sorted(ARMS))
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--episodes", type=int)
    t.add_argument("--per-update", type=int)
    t.add_argument("--warmup", type=int)
    t.add_argument("--marks", type=int, nargs="*")
    t.add_argument("--until", type=int)
    r = sub.add_parser("run")
    r.add_argument("--im", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--teach", type=Path, required=True)
    s.add_argument("--final", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config()
        print(json.dumps({"arms": cfg["arms"], "shard_jobs": cfg["shard_jobs"], "judge_runs_per_model": len(cfg["judge"]["windows"]) * len(cfg["judge"]["seeds"])}, ensure_ascii=False))
        return 0
    if a.cmd == "check":
        rep = check(a.im, a.out, a.work, a.arm, a.workers)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep.get("ok") else 1
    if a.cmd == "train":
        st = train(a.arm, a.seed, a.out, a.work, a.workers, config(), episodes=a.episodes, per_update=a.per_update, warmup=a.warmup, marks=a.marks, until_s=a.until)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "run":
        return run(a.im, a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.fixc, a.teach, a.final, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
