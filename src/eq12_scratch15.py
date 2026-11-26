"""EQ12S15(추가 탐색) — 15곳 지도에서 처음부터 학습(사전 등록 16절, 374절).

14절(EQ12N13 V2)의 15곳 지도(새 신호 204817·203037·cluster_634204_634264, 같은 규칙·고정 계획·옆길 만든 차)에서
13절 A와 같은 곳 구분 없는 공유 PPO(입력 68칸, 64-64, 같은 PPO 설정·보상·입력 눈금·판 순서)를 빈 신경망에서 600판 배운다.
신경망은 난수 42·43 두 개, 저장은 100·200·300·400·500·600판. 평가는 검증 2일 46조각, 15곳 모두 신경망이 제어한다.
모든 저장은 SUMO 난수 42, 600판은 43·44도 돈다. 견줄 판은 14절 저장 판(15곳 고정 'fixed', 다시 배우지 않은 C·H).
eq12_ppo·eq12_common·eq12_run·eq12_unseen·eq12_new13은 고치지 않는다(15곳 바꿔 끼우기는 eq12_new13.install, 학습 판은 eq12_unseen.episode_worker).

조각(Colab 런타임 하나씩, 3개):
  0·1 = 신경망 42·43 학습(점검: 짧은 학습 판) → 600판 저장의 SUMO 난수 43·44 평가
  2 = 두 신경망의 저장이 생기는 대로 SUMO 난수 42 평가(점검: 평가 경로 = 14절 저장 판) → 요약

사용:
  .venv/bin/python src/eq12_scratch15.py make-config
  .venv/bin/python src/eq12_scratch15.py check-train --work <dir>
  .venv/bin/python src/eq12_scratch15.py check-eval --un <eq12_un> --n13 <eq12_n13v2> --work <dir>
  .venv/bin/python src/eq12_scratch15.py train --seed 42 --out <dir> --work <dir> --workers 8 [--episodes 2 --per-update 2 --marks 2 --until 600]
  .venv/bin/python src/eq12_scratch15.py run --un <Drive>/eq12_un --n13 <Drive>/eq12_n13v2 --out <Drive>/eq12_s15 --work /content/eq12s --shard 0 --workers 8
  .venv/bin/python src/eq12_scratch15.py summary --root <eq12_s15> --n13 <eq12_n13v2> --fixc <eq12_fixc> --out <dir>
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
import eq12_new13 as n13  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_unseen as un  # noqa: E402

CONFIG = PROJECT / "config/eq12_s15_v1.json"
EXPERIMENT = "EQ12S15_V1"
SEEDS = [42, 43]
EPISODES = 600
MARKS = [100, 200, 300, 400, 500, 600]
MID_SEEDS = [42]                                  # 판 수 곡선은 SUMO 난수 42
JUDGE_SEEDS = [42, 43, 44]                        # 600판 = 14절과 같은 난수 3개
NEAR_S = 1.0                                      # 알맞은 판 수: 600판이 짧은 정도 점추정 ≤ 1.0초(+ t95 하한 ≤ 0)
GAP_S = 10.0                                      # 보조 나눔 gap10(373절과 같은 규칙)
SHARDS = 3                                        # 11/26 사용자: 런타임 3개(375절)
CHECK_EVAL = ("20220813", 3, 42, "unA42")         # 평가 경로 점검: 14절 C 저장 판과 같은지
CHECK_TRAIN = ("20220823", 3, 42)                 # 짧은 학습 판 점검(13·15절 점검과 같은 조각)
CODE = (*un.CODE, "src/eq12_unseen.py", "src/eq12_new13.py")
SALT = "eq12s15"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_name(seed: int) -> str:
    return f"s15n{int(seed)}"


def policy_name(seed: int, mark: int) -> str:
    return f"S{int(seed)}e{int(mark)}"


def shard_role(shard: int) -> tuple[str, int | None]:
    """조각 → (일, 신경망 난수). 0·1 = 신경망 42·43 학습(+600판 추가 난수 평가), 2 = 두 신경망 저장 평가(난수 42)."""
    if not 0 <= shard < SHARDS:
        raise ValueError(f"조각은 0~{SHARDS - 1}입니다: {shard}")
    return ("train", SEEDS[shard]) if shard < 2 else ("eval", None)


# ----------------------------------------------------------------------------- 설정
def make_config() -> dict:
    uc = un.config()
    nc = n13.config()
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 16절(추가 탐색, 15곳 지도에서 처음부터 학습)",
           "seeds": SEEDS, "episodes": EPISODES, "marks": MARKS, "mid_seeds": MID_SEEDS, "near_s": NEAR_S, "gap_s": GAP_S, "shards": SHARDS,
           "tls": [*nc["places"]], "network": uc["network"], "ppo": uc["ppo"], "reward_scale": uc["reward_scale"], "episode_max_seconds": uc["episode_max_seconds"],
           "max_discarded": uc["max_discarded"], "scale": uc["scale"],
           "judge": {"source": "config/eq12_n13_v2.json judge(14절과 같은 46조각·난수 3개)", "windows": nc["judge"]["windows"], "seeds": JUDGE_SEEDS},
           "compare": {"fixed": "14절 'fixed'(15곳 모두 고정)", "no_retrain": n13.MODELS, "f12": "EQ12FIXC 'fixc'(12곳 지도, 보조 나눔에만)"},
           "check": {"eval": list(CHECK_EVAL), "train": list(CHECK_TRAIN)},
           "un_config_sha256": _sha(un.CONFIG), "n13_config_sha256": _sha(n13.CONFIG), "net_sha256": nc["net"]["net_sha256"], "p2_config_sha256": _sha(pp.CONFIG),
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    if nc["judge"]["seeds"] != JUDGE_SEEDS:
        raise SystemExit("14절 평가 난수가 다릅니다.")
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12S15 설정이 아닙니다.")
    if _sha(un.CONFIG) != cfg["un_config_sha256"] or _sha(n13.CONFIG) != cfg["n13_config_sha256"] or _sha(pp.CONFIG) != cfg["p2_config_sha256"]:
        raise SystemExit("EQ12UN·EQ12N13·EQ12P2 설정이 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if cfg["episodes"] != EPISODES or cfg["marks"] != MARKS or cfg["seeds"] != SEEDS or cfg["judge"]["seeds"] != JUDGE_SEEDS:
        raise SystemExit("학습·평가 설정이 코드와 다릅니다.")
    return cfg


# ----------------------------------------------------------------------------- 학습(eq12_finetune.train의 S 갈래와 같은 고리, 지도만 15곳)
def episode_worker(job: dict) -> dict:
    """일꾼(spawn)에서 15곳 지도로 바꾼 뒤 13절 학습 판(68칸 입력, 뺀 곳 없음)을 돈다."""
    n13.install()
    return un.episode_worker(job)


def train(seed: int, out: Path, work: Path, workers: int, cfg: dict, *, episodes: int | None = None, per_update: int | None = None,
          marks: list[int] | None = None, until_s: int | None = None) -> dict:
    n13.install()
    if list(ec.TLS)[-3:] != n13.NEW or len(ec.TLS) != 15:
        raise RuntimeError("15곳 지도로 바뀌지 않았습니다.")
    p2c = pp.config()
    settings = {**cfg["ppo"], **({"episodes_per_update": int(per_update)} if per_update else {})}
    budget = int(episodes or cfg["episodes"])
    marks = [int(m) for m in (marks or cfg["marks"])]
    seed_dir = Path(out) / "train" / model_name(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    identity = {"experiment": EXPERIMENT, "seed": int(seed), "network": cfg["network"], "settings": settings, "episodes": budget, "marks": marks,
                "input": "68칸(곳 구분 없음)", "tls": list(ec.TLS), "net_sha256": cfg["net_sha256"], "until_s": until_s}
    scale = un.scale_of(cfg)
    make = lambda: pp.Learner(seed, scale, settings)  # noqa: E731
    loaded = pp.load_checkpoint(seed_dir, seed, identity, make)
    if loaded is None:
        learner = make()
        state = {"episodes": 0, "decisions": 0, "discarded": [], "history": [], "log": [], "saved_marks": [], "mark_hours": {}, "seconds": 0.0}
        pp.save_checkpoint(seed_dir, learner, state, identity)
    else:
        learner, state = loaded

    def status(finished: bool = False) -> dict:
        recent = [h["network_mean_delay_s"] for h in state["history"][-24:] if h.get("network_mean_delay_s") is not None]
        rep = {"seed": seed, "finished": finished, "episodes": state["episodes"], "budget": budget, "decisions": state["decisions"], "discarded": len(state["discarded"]),
               "recent_network_s": statistics.fmean(recent) if recent else None, "hours": state["seconds"] / 3600, "saved_marks": state["saved_marks"], "mark_hours": state["mark_hours"],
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
                    idx = state["episodes"] + b
                    j = pp.episode_job(p2c, seed, idx, raw, Path(work) / model_name(seed), settings)
                    j.update(scale=scale, hold=[], name=f"{model_name(seed)}_e{idx}_{j['sid']}", rng_seed=pp._h(SALT, seed, idx),
                             reward_scale=float(cfg["reward_scale"]), max_seconds=float(cfg["episode_max_seconds"]))
                    if until_s is not None:
                        j["until"] = int(j["handover"]) + int(until_s)
                    jobs.append(j)
                results = list(pool.map(episode_worker, jobs))
                bad = [r for r in results if not r["ok"]]
                if bad:
                    raise RuntimeError(f"{model_name(seed)} 판 {bad[0]['name']} 실패: {bad[0]['errors']}")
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
                                             "choices": sum(m["choices"].values()), "new_choices": {x: m["choices"].get(x, 0) for x in n13.NEW},
                                             "switches": sum(m["switches"].values()), "places_mean_delay_s": m["places_mean_delay_s"]})
                learn0 = time.monotonic()
                info = learner.absorb(keep)
                state["log"].append({"episodes": state["episodes"], "learn_seconds": round(time.monotonic() - learn0, 1), "round_seconds": round(time.monotonic() - started, 1), **info})
                state["seconds"] += time.monotonic() - started
                for mark in marks:
                    if state["episodes"] >= mark and mark not in state["saved_marks"]:
                        pp.save_mark(seed_dir / "marks" / f"e{mark}", learner.actor, {"experiment": EXPERIMENT, "seed": seed, "episodes": state["episodes"], "network": cfg["network"],
                                                                                     "settings": settings, "input": "68칸(곳 구분 없음)", "tls": list(ec.TLS)})
                        state["saved_marks"].append(mark)
                        state["mark_hours"][str(mark)] = state["seconds"] / 3600
                pp.save_checkpoint(seed_dir, learner, state, identity)
                now = status()
                print(f"{model_name(seed)}: {state['episodes']}/{budget}판, 최근 도로망 {now['recent_network_s']}, 버림 {len(state['discarded'])}, "
                      f"한 바퀴 {state['log'][-1]['round_seconds']}초, 학습 {info.get('decisions')}판단 kl {info.get('approx_kl')}", flush=True)
    finished = state["episodes"] >= budget
    if finished:
        pp._write_json(seed_dir / "history.json", {"history": state["history"], "log": state["log"], "discarded": state["discarded"]})
    return status(finished)


# ----------------------------------------------------------------------------- 평가(신경망만, 15곳 모두 제어; 14절 C 판과 같은 경로)
def eval_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    for k, seed in enumerate(cfg["seeds"]):
        for mark in cfg["marks"]:
            seeds = cfg["judge"]["seeds"] if mark == cfg["marks"][-1] else cfg["mid_seeds"]
            for d, h in cfg["judge"]["windows"]:
                d, h = str(d), int(h)
                for s in seeds:
                    pol = policy_name(seed, mark)
                    shard = k if (mark == cfg["marks"][-1] and int(s) not in cfg["mid_seeds"]) else 2         # 600판 추가 난수는 학습 조각이 학습 뒤에
                    rows.append({"name": f"{d}_{h:02d}_{pol}_{s}", "date": d, "hour": h, "seed": int(s), "policy": pol, "train_seed": int(seed), "mark": int(mark),
                                 "handover": er.handover_of(d, h), "out": str(out), "work": str(work), "shard": shard})
    return rows


def eval_job(job: dict) -> dict:
    """14절 eq12_new13.eval_job의 C(15곳 모두 신경망)와 같은 실행. 기록만 이 실험 것으로 적는다."""
    import eq12_run as er
    n13.install()
    t0 = time.time()
    w = pp.load_mark(Path(job["model"]))
    if w["w1"].shape[1] != ec.OBS_SIZE:
        raise ValueError(f"입력 {w['w1'].shape[1]}칸 신경망입니다(68칸이어야 함).")
    seats = {}

    def make(x):
        seats[x] = un.Greedy(w)
        return seats[x]
    with un.held(set()):
        r = er.run_window(job, make)
    r["model"] = {"name": job["policy"], "train_seed": job.get("train_seed"), "mark": job.get("mark"), "model_sha256": _sha(Path(job["model"]) / "model.npz")}
    r["mode"] = "c"
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    r["s15"] = {"experiment": EXPERIMENT, "net_sha256": n13.config()["net"]["net_sha256"], "tls": list(ec.TLS)}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- 점검
def check_train(work: Path) -> dict:
    """15곳 지도 짧은 학습 판(900초): 15곳 모두 판단·경험, 판단 수 = 판단 기회, 입력 68칸, 학습기가 행위자까지 한 번 갱신."""
    import eq12_run as er
    n13.install()
    cfg = config()
    work = Path(work)
    scale = un.scale_of(cfg)
    learner = pp.Learner(42, scale, cfg["ppo"])
    d, h, s = CHECK_TRAIN
    ho = er.handover_of(d, h)
    tj = pp.episode_job(pp.config(), 42, 0, pp.actor_bytes(learner.actor), work / "check_train", cfg["ppo"])
    tj.update(date=d, hour=h, seed=s, handover=ho, name=f"check_train_s15_{d}_{h:02d}", until=ho + 900, scale=scale, hold=[],
              rng_seed=pp._h(SALT, "check"), reward_scale=float(cfg["reward_scale"]), max_seconds=float(cfg["episode_max_seconds"]))
    rep: dict = {"kind": "train", "tls": list(ec.TLS)}
    with rd.pool_of(1) as pool:
        got = pool.submit(episode_worker, tj).result()
    if not got["ok"] or got["status"] != "ok":
        rep.update(ok=False, train_error=got.get("errors") or got.get("reason"))
        return rep
    m = got["metrics"]
    rep["places_with_choices"] = sorted(got["traj"])
    rep["new_choices"] = {x: m["choices"].get(x, 0) for x in n13.NEW}
    rep["choices_match"] = all(m["choices"].get(x, 0) == m["choice_points"].get(x, 0) for x in ec.TLS)
    rep["obs_cells"] = int(next(iter(got["traj"].values()))["obs"].shape[1])
    rep["network_mean_delay_s"] = m["network_mean_delay_s"]
    rep["min_green_violations"] = m["min_green_violations"]
    learner.absorb([got])
    learner.updates = int(cfg["ppo"]["critic_warmup_updates"])          # 점검만: 빈 신경망도 행위자 갱신을 한 번
    info = learner.absorb([got])
    rep["learner"] = {k: info.get(k) for k in ("decisions", "actor_updated", "approx_kl", "value_loss")}
    rep["ok"] = bool(len(ec.TLS) == 15 and set(rep["places_with_choices"]) == set(ec.TLS) and all(v > 0 for v in rep["new_choices"].values()) and rep["choices_match"]
                     and rep["obs_cells"] == ec.OBS_SIZE and rep["min_green_violations"] == 0 and info.get("actor_updated") and np.isfinite(info["approx_kl"]))
    return rep


def check_eval(un_root: Path, n13_root: Path, work: Path) -> dict:
    """이 코드로 EQ12UN unA42 1,500판 저장을 0813 3시(난수 42) 15곳 모두 제어로 돈 판 = 14절 저장 판(C)."""
    import eq12_run as er
    d, h, s, m = CHECK_EVAL
    work = Path(work)
    local = work / "un_mark"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(Path(un_root) / "train" / m / "marks" / f"e{n13.MARK}", local)
    name = f"{d}_{h:02d}_{m}c_{s}"
    job = {"name": name, "date": d, "hour": h, "seed": s, "policy": f"{m}c", "handover": er.handover_of(d, h), "out": str(work / "check_eval"),
           "work": str(work / "check_eval_work"), "model": str(local)}
    with rd.pool_of(1) as pool:                                          # 본 실행과 같이 일꾼 프로세스에서
        pool.submit(eval_job, job).result()
    mine, saved = rd._load(work / "check_eval" / "runs" / f"{name}.json.gz"), rd._load(Path(n13_root) / "runs" / f"{name}.json.gz")
    same = {k: mine[k] == saved[k] for k in ("network", "places", "signals", "place_collisions")}
    same["model_sha256"] = mine["model"]["model_sha256"] == saved["model"]["model_sha256"]
    rep = {"kind": "eval", "window": name, "same": same, "network": {"mine": mine["network"]["mean_delay_s"], "saved": saved["network"]["mean_delay_s"]}, "tls": mine["s15"]["tls"]}
    rep["ok"] = bool(all(same.values()) and len(rep["tls"]) == 15)
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행
def _mark_dir(out: Path, seed: int, mark: int) -> Path:
    return Path(out) / "train" / model_name(seed) / "marks" / f"e{mark}"


def _try_mark(out: Path, work: Path, seed: int, mark: int) -> Path | None:
    """저장이 Drive에 있고 해시가 맞으면 로컬로 복사해 돌려준다. 아직 없거나 동기화 중이면 None(다른 런타임이 쓰는 중일 수 있음)."""
    src = _mark_dir(out, seed, mark)
    dest = Path(work) / "model" / f"{model_name(seed)}_e{mark}"
    if not ((src / "manifest.json").exists() and (src / "model.npz").exists()):
        return None
    try:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest)
        pp.load_mark(dest)
        return dest
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(time.strftime("%H:%M"), f"{model_name(seed)} {mark}판 저장 읽기 실패, 다시 기다림: {e!r}", flush=True)
        return None


def _train_episodes(out: Path, seed: int):
    try:
        return json.loads((Path(out) / "train" / model_name(seed) / "status.json").read_text()).get("episodes")
    except (OSError, json.JSONDecodeError):
        return None


def _pool_eval(jobs: list[dict], workers: int, status: Path, extra: dict, have) -> int:
    failed = 0
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(eval_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
                print(f"평가 끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"평가 실패 {futs[f]['name']}: {e!r}", flush=True)
            pp._write_json(status, {**extra, "phase": "eval", "finished": have(), "failed": failed, "done": False, "ok": failed == 0})
    return failed


def run(un_root: Path, n13_root: Path, out: Path, work: Path, shard: int, workers: int, wait_s: int = 300) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    role, seed = shard_role(shard)
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        pp._write_json(status, {"phase": "check", "role": role, "seed": seed, "done": False, "ok": True})
        rep = check_train(work / "check") if role == "train" else check_eval(un_root, n13_root, work / "check")
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        pp._write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
        return 1
    mine = [j for j in eval_jobs(cfg, out, work / "eval") if j["shard"] == shard]
    have = lambda: sum((out / "runs" / f"{j['name']}.json.gz").exists() for j in mine)  # noqa: E731
    extra = {"role": role, "seed": seed, "jobs": len(mine)}
    failed = 0
    if role == "train":
        pp._write_json(status, {**extra, "phase": "train", "finished": have(), "done": False, "ok": True})
        st = train(seed, out, work / "train", workers, cfg)
        if not st["finished"]:
            pp._write_json(status, {**extra, "phase": "train", "done": True, "ok": False, "failed": 1})
            return 1
    # 저장(신경망 × 판 수)마다: 저장 순서대로 보되, 먼저 생긴 저장부터 평가한다. 없으면 기다린다.
    pending = sorted({(j["mark"], j["train_seed"]) for j in mine if not (out / "runs" / f"{j['name']}.json.gz").exists()})
    while pending:
        ready = {k: local for k in pending if (local := _try_mark(out, work, k[1], k[0])) is not None}      # 생긴 저장은 한꺼번에(일꾼을 놀리지 않게)
        if not ready:
            mark, s = pending[0]
            eps = {model_name(t): _train_episodes(out, t) for t in sorted({t for _, t in pending})}
            pp._write_json(status, {**extra, "phase": "wait_mark", "mark": mark, "model": model_name(s), "train_episodes": eps, "finished": have(), "done": False, "ok": True})
            print(time.strftime("%H:%M"), f"저장을 기다립니다(다음 {model_name(s)} {mark}판, 학습 {eps})", flush=True)
            time.sleep(wait_s)
            continue
        todo = [{**j, "model": str(ready[(j["mark"], j["train_seed"])])} for j in mine
                if (j["mark"], j["train_seed"]) in ready and not (out / "runs" / f"{j['name']}.json.gz").exists()]
        print(time.strftime("%H:%M"), "평가 시작:", ", ".join(f"{model_name(s)} {m}판" for m, s in sorted(ready)), f"{len(todo)}판", flush=True)
        failed += _pool_eval(todo, workers, status, extra, have)
        pending = [k for k in pending if k not in ready]
    left = len(mine) - have()
    pp._write_json(status, {**extra, "phase": "done", "finished": len(mine) - left, "failed": failed, "done": True, "ok": failed == 0 and left == 0})
    return 0 if failed == 0 and left == 0 else 1


# ----------------------------------------------------------------------------- 판정 말
def beats(g: dict) -> bool:
    return bool(g["t95"][0] > 0)


def vs_fixed(g: dict) -> str:
    return "고정보다 짧음" if g["t95"][0] > 0 else ("고정보다 김" if g["t95"][1] < 0 else "구분 안 됨")


def near_final(gap: dict) -> bool:
    """gap = 짝 비교(600판, 그 저장): + = 600판이 짧음. t95 하한 ≤ 0이고 점추정 ≤ NEAR_S면 '600판 수준'."""
    return bool(gap["t95"][0] <= 0 and gap["gain_s"] <= NEAR_S)


def sweet_spot(marks: list[int], vs_fix: dict, gap: dict) -> dict:
    final = marks[-1]
    still = bool(gap[marks[-2]]["t95"][0] > 0) if len(marks) > 1 else False
    note = "600판에서도 아직 좋아지는 중(알맞은 판 수가 600판보다 클 수 있음)" if still else None
    if not beats(vs_fix[final]):
        return {"mark": None, "word": "600판까지는 고정신호를 못 넘음", "still_improving": still, "note": note}
    for m in marks:
        if beats(vs_fix[m]) and (m == final or near_final(gap[m])):
            return {"mark": m, "word": f"{m}판", "still_improving": still, "note": note}
    return {"mark": final, "word": f"{final}판", "still_improving": still, "note": note}       # 닿지 않음(600판은 위에서 걸림)


def reading(g600: dict) -> dict:
    if beats(g600):
        return {"word": "15곳 지도에서 다시 배우면 고정신호를 넘음", "next": "알맞은 판 수와 그 학습 시간을 확장성 결론에 쓴다."}
    return {"word": "600판 다시 학습으로는 부족", "next": "원인(막힘 조각·입력·학습 길이)을 진단하고 사용자와 정한다."}


# ----------------------------------------------------------------------------- 요약
def summary(root: Path, n13_root: Path, fixc_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    marks, final = cfg["marks"], cfg["marks"][-1]
    windows = [(str(d), int(h)) for d, h in cfg["judge"]["windows"]]
    paths = {j["name"]: Path(root) / "runs" / f"{j['name']}.json.gz" for j in eval_jobs(cfg, Path(root), Path("/tmp"))}
    for d, h in windows:
        w = f"{d}_{h:02d}"
        for s in cfg["judge"]["seeds"]:
            paths[f"{w}_fixed_{s}"] = Path(n13_root) / "runs" / f"{w}_fixed_{s}.json.gz"
            paths[f"{w}_fixc_{s}"] = Path(fixc_root) / "runs" / f"{w}_fixc_{s}.json.gz"
            for m in cfg["compare"]["no_retrain"]:
                for mode in ("c", "h"):
                    paths[f"{w}_{m}{mode}_{s}"] = Path(n13_root) / "runs" / f"{w}_{m}{mode}_{s}.json.gz"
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
    nr = cfg["compare"]["no_retrain"]
    groups = {"fixed": ["fixed"], "f12": ["fixc"], "C": [f"{m}c" for m in nr], "H": [f"{m}h" for m in nr]}
    for mark in marks:
        groups[f"S@{mark}"] = [policy_name(t, mark) for t in cfg["seeds"]]

    def sub(g: str, seeds: list[int], pols: list[str] | None = None) -> dict | None:
        res = {}
        for wnd in windows:
            rs = [r for p in (pols or groups[g]) for s in seeds for r in by[p][wnd].get(int(s), [])]
            if len(rs) != len(pols or groups[g]) * len(seeds):
                return None
            res[wnd] = rs
        return res

    places = [*cfg["tls"], "network"]
    get_of = lambda x: im._net if x == "network" else im._place(x)  # noqa: E731
    rep: dict = {"experiment": EXPERIMENT, "new": n13.NEW, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "curve": {}}
    mid = cfg["mid_seeds"]
    fixed_mid, final_mid = sub("fixed", mid), sub(f"S@{final}", mid)
    for mark in marks:
        s_ = sub(f"S@{mark}", mid)
        if s_ is None or fixed_mid is None:
            rep["curve"][str(mark)] = None
            continue
        rows = {}
        for x in places:
            get = get_of(x)
            row = {"vs_fixed": im._paired(s_, fixed_mid, get)}
            if final_mid is not None and mark != final:
                row["final_minus"] = im._paired(final_mid, s_, get)          # + = 600판이 짧음
            row["per_model"] = {policy_name(t, mark): im._paired(sub("", mid, [policy_name(t, mark)]), fixed_mid, get)["a_s"] for t in cfg["seeds"]}
            rows[x] = row
        rs = [r for v in s_.values() for r in v]
        rep["curve"][str(mark)] = {"seeds": mid, "rows": rows, "safety": {"place_collisions": sum(sum(r["place_collisions"].values()) for r in rs),
                                                                          "new_place_collisions": sum(r["place_collisions"].get(x, 0) for r in rs for x in n13.NEW),
                                                                          "collisions_total": sum(r.get("collisions_total") or 0 for r in rs),
                                                                          "min_green_violations": sum(sum(sg.get("min_green_violations", 0) for sg in r["signals"].values()) for r in rs)}}
    if all(rep["curve"].get(str(m)) for m in marks) and final_mid is not None:
        net = {m: rep["curve"][str(m)]["rows"]["network"] for m in marks}
        rep["sweet_spot"] = sweet_spot(marks, {m: net[m]["vs_fixed"] for m in marks}, {m: net[m].get("final_minus") for m in marks})
    js = cfg["judge"]["seeds"]
    S3, F3, C3, H3 = sub(f"S@{final}", js), sub("fixed", js), sub("C", js), sub("H", js)
    if all(v is not None for v in (S3, F3, C3, H3)):
        rows = {}
        for x in places:
            get = get_of(x)
            rows[x] = {"vs_fixed": im._paired(S3, F3, get), "vs_no_retrain_C": im._paired(S3, C3, get), "vs_no_retrain_H": im._paired(S3, H3, get),
                       "C_vs_fixed": im._paired(C3, F3, get), "per_model": {policy_name(t, final): im._paired(sub("", js, [policy_name(t, final)]), F3, get)["a_s"] for t in cfg["seeds"]}}
        block: dict = {"seeds": js, "rows": rows, "verdict": {x: vs_fixed(rows[x]["vs_fixed"]) for x in places}, "reading": reading(rows["network"]["vs_fixed"])}
        F12 = sub("f12", js)
        if F12 is not None:
            net_mean = lambda d_, w: statistics.fmean(r["network"]["mean_delay_s"] for r in d_[w])  # noqa: E731
            quiet = [w for w in windows if net_mean(F3, w) - net_mean(F12, w) <= cfg["gap_s"]]
            block["gap10"] = {}
            for part, ws in (("quiet", quiet), ("jam", [w for w in windows if w not in quiet])):
                cut = lambda d_: {w: d_[w] for w in ws}  # noqa: E731
                block["gap10"][part] = {"windows": len(ws), **{x: {"vs_fixed": im._paired(cut(S3), cut(F3), get_of(x)), "vs_no_retrain_C": im._paired(cut(S3), cut(C3), get_of(x))}
                                                               for x in ("network", *n13.NEW)}}
        def safety(d_):
            rs = [r for v in d_.values() for r in v]
            return {"place_collisions": sum(sum(r["place_collisions"].values()) for r in rs), "new_place_collisions": sum(r["place_collisions"].get(x, 0) for r in rs for x in n13.NEW),
                    "collisions_total": sum(r.get("collisions_total") or 0 for r in rs),
                    "min_green_violations": sum(sum(sg.get("min_green_violations", 0) for sg in r["signals"].values()) for r in rs)}
        block["safety"] = {"S": safety(S3), "fixed": safety(F3), "C": safety(C3), "H": safety(H3)}
        rep["final"] = block
    rep["training"] = {}
    for t in cfg["seeds"]:
        st = Path(root) / "train" / model_name(t) / "status.json"
        rep["training"][model_name(t)] = json.loads(st.read_text()) if st.exists() else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "s15_summary.json", rep)
    (out / "s15_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    f = lambda g: f"{g['gain_s']:+.2f} [{g['t95'][0]:+.2f}, {g['t95'][1]:+.2f}]"  # noqa: E731
    L = [f"# {rep['experiment']} 15곳 지도에서 처음부터 학습(판 {rep['runs']}/{rep['expected_runs']}, 검증 2일, 추가 탐색)", "",
         "S = 15곳 지도에서 빈 신경망으로 배운 곳 구분 없는 PPO(신경망 2개 평균). 고정 = 15곳 모두 고정(14절 저장 판). C = 다시 배우지 않은 신경망(14절, EQ12UN 4개). + = 앞쪽이 짧음.", ""]
    marks = [m for m, b in rep["curve"].items() if b]
    if marks:
        L += ["## 판 수 곡선(SUMO 난수 42)", "", "| 곳 | 고정 | " + " | ".join(f"{m}판" for m in marks) + " |", "|---|---:|" + "---:|" * len(marks)]
        for x in [*rep["curve"][marks[0]]["rows"]]:
            b0 = rep["curve"][marks[0]]["rows"][x]["vs_fixed"]
            cells = [f"{rep['curve'][m]['rows'][x]['vs_fixed']['a_s']:.2f} ({rep['curve'][m]['rows'][x]['vs_fixed']['pct']:+.1f}%)" for m in marks]
            name = "**도로망**" if x == "network" else (f"**새 곳 {x}**" if x in rep["new"] else x)
            L.append(f"| {name} | {b0['b_s']:.2f} | " + " | ".join(cells) + " |")
        L += ["", "도로망 S − 고정 [t95]: " + "; ".join(f"{m}판 {f(rep['curve'][m]['rows']['network']['vs_fixed'])}" for m in marks)]
        if all("final_minus" in rep["curve"][m]["rows"]["network"] for m in marks[:-1]):
            L.append("도로망 600판이 짧은 정도 [t95]: " + "; ".join(f"{m}판 {f(rep['curve'][m]['rows']['network']['final_minus'])}" for m in marks[:-1]))
        L.append("안전(교차로 안 충돌·새 곳 충돌·도로망 충돌·최소 녹색 위반): " + "; ".join(
            f"{m}판 {s['place_collisions']}·{s['new_place_collisions']}·{s['collisions_total']}·{s['min_green_violations']}" for m in marks for s in [rep["curve"][m]["safety"]]))
    if rep.get("sweet_spot"):
        sp = rep["sweet_spot"]
        L += ["", f"**알맞은 판 수: {sp['word']}**" + (f" — {sp['note']}" if sp.get("note") else "")]
    if rep.get("final"):
        b = rep["final"]
        L += ["", "## 600판(SUMO 난수 42·43·44)", "", "| 곳 | 고정 | 다시 안 배운 C | S 600판 | S − 고정 [t95] | S − C [t95] | 읽기 |", "|---|---:|---:|---:|---:|---:|---|"]
        for x, v in b["rows"].items():
            name = "**도로망**" if x == "network" else (f"**새 곳 {x}**" if x in rep["new"] else x)
            L.append(f"| {name} | {v['vs_fixed']['b_s']:.2f} | {v['vs_no_retrain_C']['b_s']:.2f} | {v['vs_fixed']['a_s']:.2f} ({v['vs_fixed']['pct']:+.1f}%) | "
                     f"{f(v['vs_fixed'])} | {f(v['vs_no_retrain_C'])} | {b['verdict'][x]} |")
        L += ["", f"**읽기: {b['reading']['word']}.** {b['reading']['next']}", "",
              "신경망별 도로망: " + ", ".join(f"{k} {v:.2f}" for k, v in b["rows"]["network"]["per_model"].items()),
              "안전(교차로 안 충돌·새 곳 충돌·도로망 충돌·최소 녹색 위반): " + ", ".join(
                  f"{g} {s['place_collisions']}·{s['new_place_collisions']}·{s['collisions_total']}·{s['min_green_violations']}" for g, s in b["safety"].items())]
        if b.get("gap10"):
            L += ["", "보조 나눔 gap10(15곳 고정 − 12곳 고정 ≤ 10초 = 안 막힘, 판정 아님): " + "; ".join(
                f"{part} {v['windows']}조각 도로망 S − 고정 {f(v['network']['vs_fixed'])}, S − C {f(v['network']['vs_no_retrain_C'])}" for part, v in b["gap10"].items())]
    hours = {k: (v or {}).get("mark_hours") or {} for k, v in rep["training"].items()}
    L += ["", "저장까지 학습 시간(시간): " + "; ".join(f"{k} " + ", ".join(f"{m}판 {h:.1f}" for m, h in v.items()) for k, v in hours.items()),
          "버린 학습 판: " + ", ".join(f"{k} {(v or {}).get('discarded')}" for k, v in rep["training"].items())]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    c = sub.add_parser("check-train")
    c.add_argument("--work", type=Path, required=True)
    e = sub.add_parser("check-eval")
    e.add_argument("--un", type=Path, required=True)
    e.add_argument("--n13", type=Path, required=True)
    e.add_argument("--work", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--episodes", type=int)
    t.add_argument("--per-update", type=int)
    t.add_argument("--marks", type=int, nargs="*")
    t.add_argument("--until", type=int)
    r = sub.add_parser("run")
    r.add_argument("--un", type=Path, required=True)
    r.add_argument("--n13", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--n13", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config()
        jobs = eval_jobs(cfg, Path("/tmp"), Path("/tmp"))
        print(json.dumps({"episodes": cfg["episodes"], "marks": cfg["marks"], "seeds": cfg["seeds"], "eval_runs": len(jobs),
                          "per_shard": {k: sum(j["shard"] == k for j in jobs) for k in range(SHARDS)}}, ensure_ascii=False))
        return 0
    if a.cmd in ("check-train", "check-eval"):
        rep = check_train(a.work) if a.cmd == "check-train" else check_eval(a.un, a.n13, a.work)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep.get("ok") else 1
    if a.cmd == "train":
        st = train(a.seed, a.out, a.work, a.workers, config(), episodes=a.episodes, per_update=a.per_update, marks=a.marks, until_s=a.until)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "run":
        return run(a.un, a.n13, a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.n13, a.fixc, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
