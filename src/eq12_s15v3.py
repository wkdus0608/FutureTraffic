"""EQ12S15 V3(추가 탐색) — 고친 15곳 지도(EQ12N15 V3)에서 처음부터 학습(사전 등록 17절, 381절).

16절(EQ12S15)과 같은 학습·평가·판정이고, 지도만 V3다(eq12_n15v3: 새 3곳 고정 계획을 이웃 실제 신호와 연동, 큰길 → 옆길 꺾는 쌍둥이 차를 뺌,
횡단보도 최대 대기 등은 새 계획에서 같은 정의로 다시 잼). 견줄 판은 V3 15곳 고정(이 실험에서 새로 돎, 46조각 × SUMO 난수 3)이다.
다시 배우지 않은 신경망(C·H)은 V3에서 돌리지 않는다.
  - 신경망 2개(난수 42·43), 각 600판, 100판마다 저장. 학습 판 순서·난수는 16절과 같다(SALT 같음) — 바뀐 것은 지도뿐.
  - 평가: 검증 2일 46조각, 15곳 모두 신경망. 모든 저장은 SUMO 난수 42, 600판은 43·44도.
  - 알맞은 판 수·전체 읽기 규칙은 16절과 같다(eq12_scratch15.sweet_spot·reading).
eq12_ppo·eq12_common·eq12_run·eq12_unseen·eq12_new13·eq12_scratch15는 고치지 않는다.

조각(Colab 런타임 하나씩, 3개):
  0·1 = 신경망 42·43 학습(점검: 짧은 학습 판) → 600판 저장의 SUMO 난수 43·44 평가
  2 = V3 15곳 고정 138판 → 두 신경망 저장이 생기는 대로 SUMO 난수 42 평가(점검: V3 신호·차·규칙, 신경망 평가 경로) → 요약

사용:
  .venv/bin/python src/eq12_s15v3.py make-config
  .venv/bin/python src/eq12_s15v3.py check-train --work <dir>
  .venv/bin/python src/eq12_s15v3.py check-eval --work <dir>
  .venv/bin/python src/eq12_s15v3.py train --seed 42 --out <dir> --work <dir> --workers 8 [--episodes 2 --per-update 2 --marks 2 --until 600]
  .venv/bin/python src/eq12_s15v3.py run --out <Drive>/eq12_s15v3 --work /content/eq12v --shard 0 --workers 8
  .venv/bin/python src/eq12_s15v3.py summary --root <eq12_s15v3> --fixc <eq12_fixc> --out <dir>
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
import eq12_n15v3 as v3  # noqa: E402
import eq12_new13 as n13  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_scratch15 as s15  # noqa: E402
import eq12_unseen as un  # noqa: E402

CONFIG = PROJECT / "config/eq12_s15v3_v1.json"
EXPERIMENT = "EQ12S15V3_V1"
SEEDS = [42, 43]
EPISODES = 600
MARKS = [100, 200, 300, 400, 500, 600]
MID_SEEDS = [42]
JUDGE_SEEDS = [42, 43, 44]
SHARDS = 3
FIXED = "v3fixed"
CHECK_EVAL = ("20220813", 3, 42, 600)             # V3 고정 판 600초: 새 곳 신호 = V3 계획(1초), 꺾는 차 없음, 규칙 V3
CHECK_TRAIN = ("20220823", 3, 42)                 # 16절과 같은 짧은 학습 판
CODE = (*s15.CODE, "src/eq12_scratch15.py", "src/eq12_n15v3.py")
SALT = s15.SALT                                   # 16절과 같은 학습 판 순서·난수


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_name(seed: int) -> str:
    return f"s15v3n{int(seed)}"


def policy_name(seed: int, mark: int) -> str:
    return f"V{int(seed)}e{int(mark)}"


def shard_role(shard: int) -> tuple[str, int | None]:
    if not 0 <= shard < SHARDS:
        raise ValueError(f"조각은 0~{SHARDS - 1}입니다: {shard}")
    return ("train", SEEDS[shard]) if shard < 2 else ("eval", None)


# ----------------------------------------------------------------------------- 설정
def make_config() -> dict:
    uc = un.config()
    nc = n13.config()
    vc = v3.config()
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 17절(추가 탐색, 고친 15곳 지도 V3에서 처음부터 학습)",
           "seeds": SEEDS, "episodes": EPISODES, "marks": MARKS, "mid_seeds": MID_SEEDS, "near_s": s15.NEAR_S, "shards": SHARDS,
           "tls": [*nc["places"]], "network": uc["network"], "ppo": uc["ppo"], "reward_scale": uc["reward_scale"], "episode_max_seconds": uc["episode_max_seconds"],
           "max_discarded": uc["max_discarded"], "scale": uc["scale"],
           "judge": {"source": "config/eq12_n13_v2.json judge(14·16절과 같은 46조각·난수 3개)", "windows": nc["judge"]["windows"], "seeds": JUDGE_SEEDS},
           "compare": {"fixed": f"V3 15곳 모두 고정('{FIXED}', 이 실험에서 돎)", "f12": "EQ12FIXC 'fixc'(12곳 지도, 보조)"},
           "check": {"eval": list(CHECK_EVAL), "train": list(CHECK_TRAIN)},
           "un_config_sha256": _sha(un.CONFIG), "n13_config_sha256": _sha(n13.CONFIG), "n15v3_config_sha256": _sha(v3.CONFIG), "s15_config_sha256": _sha(s15.CONFIG),
           "net_sha256": nc["net"]["net_sha256"], "p2_config_sha256": _sha(pp.CONFIG), "v3_neighbors": {t: p["neighbor"] for t, p in vc["places"].items()},
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    if nc["judge"]["seeds"] != JUDGE_SEEDS:
        raise SystemExit("14절 평가 난수가 다릅니다.")
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12S15 V3 설정이 아닙니다.")
    for key, p in (("un_config_sha256", un.CONFIG), ("n13_config_sha256", n13.CONFIG), ("n15v3_config_sha256", v3.CONFIG), ("p2_config_sha256", pp.CONFIG)):
        if _sha(p) != cfg[key]:
            raise SystemExit(f"{p.name}가 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if cfg["episodes"] != EPISODES or cfg["marks"] != MARKS or cfg["seeds"] != SEEDS or cfg["judge"]["seeds"] != JUDGE_SEEDS:
        raise SystemExit("학습·평가 설정이 코드와 다릅니다.")
    return cfg


# ----------------------------------------------------------------------------- 학습(16절과 같은 고리, 지도만 V3)
def episode_worker(job: dict) -> dict:
    """일꾼(spawn)에서 V3 15곳 지도로 바꾼 뒤 13절 학습 판(68칸 입력, 뺀 곳 없음)을 돈다."""
    v3.install()
    return un.episode_worker(job)


def _assert_v3() -> None:
    if not v3.installed() or list(ec.TLS)[-3:] != n13.NEW or len(ec.TLS) != 15:
        raise RuntimeError("V3 15곳 지도로 바뀌지 않았습니다.")


def train(seed: int, out: Path, work: Path, workers: int, cfg: dict, *, episodes: int | None = None, per_update: int | None = None,
          marks: list[int] | None = None, until_s: int | None = None) -> dict:
    v3.install()
    _assert_v3()
    p2c = pp.config()
    settings = {**cfg["ppo"], **({"episodes_per_update": int(per_update)} if per_update else {})}
    budget = int(episodes or cfg["episodes"])
    marks = [int(m) for m in (marks or cfg["marks"])]
    seed_dir = Path(out) / "train" / model_name(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    identity = {"experiment": EXPERIMENT, "seed": int(seed), "network": cfg["network"], "settings": settings, "episodes": budget, "marks": marks,
                "input": "68칸(곳 구분 없음)", "tls": list(ec.TLS), "net_sha256": cfg["net_sha256"], "n15v3_config_sha256": cfg["n15v3_config_sha256"], "until_s": until_s}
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


# ----------------------------------------------------------------------------- 평가
def eval_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    """V3 고정 138판(조각 2) + 신경망 저장 736판(16절과 같은 나눔)."""
    import eq12_run as er
    rows = []
    for d, h in cfg["judge"]["windows"]:
        d, h = str(d), int(h)
        for s in cfg["judge"]["seeds"]:
            rows.append({"name": f"{d}_{h:02d}_{FIXED}_{s}", "date": d, "hour": h, "seed": int(s), "policy": FIXED, "train_seed": None, "mark": None,
                         "handover": er.handover_of(d, h), "out": str(out), "work": str(work), "shard": 2})
    for k, seed in enumerate(cfg["seeds"]):
        for mark in cfg["marks"]:
            seeds = cfg["judge"]["seeds"] if mark == cfg["marks"][-1] else cfg["mid_seeds"]
            for d, h in cfg["judge"]["windows"]:
                d, h = str(d), int(h)
                for s in seeds:
                    pol = policy_name(seed, mark)
                    shard = k if (mark == cfg["marks"][-1] and int(s) not in cfg["mid_seeds"]) else 2
                    rows.append({"name": f"{d}_{h:02d}_{pol}_{s}", "date": d, "hour": h, "seed": int(s), "policy": pol, "train_seed": int(seed), "mark": int(mark),
                                 "handover": er.handover_of(d, h), "out": str(out), "work": str(work), "shard": shard})
    return rows


def eval_job(job: dict) -> dict:
    """V3 지도에서 고정(policy = v3fixed) 또는 신경망(15곳 모두 제어) 판 하나. 결과에 V3 확인 기록을 남긴다."""
    import eq12_run as er
    v3.install()
    _assert_v3()
    t0 = time.time()
    seats = {}
    if job["policy"] == FIXED:
        r = er.run_window(job, None)
        r["mode"] = "f"
    else:
        w = pp.load_mark(Path(job["model"]))
        if w["w1"].shape[1] != ec.OBS_SIZE:
            raise ValueError(f"입력 {w['w1'].shape[1]}칸 신경망입니다(68칸이어야 함).")

        def make(x):
            seats[x] = un.Greedy(w)
            return seats[x]
        with un.held(set()):
            r = er.run_window(job, make)
        r["model"] = {"name": job["policy"], "train_seed": job.get("train_seed"), "mark": job.get("mark"), "model_sha256": _sha(Path(job["model"]) / "model.npz")}
        r["mode"] = "c"
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    r["s15v3"] = {"experiment": EXPERIMENT, "net_sha256": n13.config()["net"]["net_sha256"], "n15v3_config_sha256": _sha(v3.CONFIG), "tls": list(ec.TLS),
                  "crosswalk_max_wait_s": {t: [c["max_wait_s"] for c in ec.rules_all()[t]["crosswalks"].values()] for t in n13.NEW},
                  "turn_twins_left": sum(v[0].startswith(tuple(v3.turn_prefix(t) for t in n13.NEW)) for v in n13.synthetic(job["date"]))}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- 점검
def check_train(work: Path) -> dict:
    """V3 15곳 짧은 학습 판(900초): 15곳 모두 판단·경험, 판단 수 = 판단 기회, 입력 68칸, 학습기 갱신, 꺾는 차 없음."""
    import eq12_run as er
    v3.install()
    cfg = config()
    work = Path(work)
    scale = un.scale_of(cfg)
    learner = pp.Learner(42, scale, cfg["ppo"])
    d, h, s = CHECK_TRAIN
    ho = er.handover_of(d, h)
    tj = pp.episode_job(pp.config(), 42, 0, pp.actor_bytes(learner.actor), work / "check_train", cfg["ppo"])
    tj.update(date=d, hour=h, seed=s, handover=ho, name=f"check_train_s15v3_{d}_{h:02d}", until=ho + 900, scale=scale, hold=[],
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
    rep["turn_twins_left"] = sum(v[0].startswith(tuple(v3.turn_prefix(t) for t in n13.NEW)) for v in n13.synthetic(d))
    learner.absorb([got])
    learner.updates = int(cfg["ppo"]["critic_warmup_updates"])
    info = learner.absorb([got])
    rep["learner"] = {k: info.get(k) for k in ("decisions", "actor_updated", "approx_kl", "value_loss")}
    rep["ok"] = bool(len(ec.TLS) == 15 and v3.installed() and set(rep["places_with_choices"]) == set(ec.TLS) and all(v > 0 for v in rep["new_choices"].values())
                     and rep["choices_match"] and rep["obs_cells"] == ec.OBS_SIZE and rep["min_green_violations"] == 0 and rep["turn_twins_left"] == 0
                     and info.get("actor_updated") and np.isfinite(info["approx_kl"]))
    return rep


def check_eval_worker(work: str) -> dict:
    """일꾼 하나에서: (1) V3 고정 판 600초 — 새 곳 신호 = V3 연동 계획(1초 단위 100%), 조각 차 파일에 꺾는 쌍둥이 차 없음·옆길 차 있음,
    규칙(횡단보도 최대 대기)이 V3 값, (2) 빈 신경망 저장으로 신경망 평가 판 600초 — 15곳 모두 넘겨받아 판단, 최소 녹색 위반 0."""
    import xml.etree.ElementTree as ET

    import eq12_run as er
    import network_rl as nr
    import network_signals as ns
    v3.install()
    _assert_v3()
    cfg = config()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    d, h, s, secs = CHECK_EVAL
    ho = er.handover_of(d, h)
    origin = int(h) * 3600 - nr.WARMUP_S
    rep: dict = {"kind": "eval", "tls": list(ec.TLS)}
    progs, info = ns.day_programs(d)
    plans = {t: [st for dur, st in progs[t] for _ in range(dur)] for t in n13.NEW}
    rep["program_source"] = {t: info[t]["source"] for t in n13.NEW}
    rf = work / "routes_check.rou.xml"
    n, _ = nr.window_routes(n13.demand_path(d), origin, nr.WARMUP_S + nr.CONTROL_S, rf, None)
    ids = [v.get("id") for v in ET.parse(rf).getroot().iter("vehicle")]
    rep["routes"] = {"vehicles": n, "side": {t: sum(i.startswith(f"{n13.PREFIX}{k}s") for i in ids) for k, t in enumerate(n13.NEW)},
                     "turn_twins": sum(i.startswith(tuple(v3.turn_prefix(t) for t in n13.NEW)) for i in ids)}
    vc = v3.config()
    used = {t: [w for _, w, _ in ec.layout(t).crosswalks] for t in n13.NEW}                     # 신경망 규칙이 실제로 쓰는 값
    rep["crosswalk_max_wait_s"] = used
    rep["crosswalks_v3"] = all(used[t] == [float(c["max_wait_s"]) for c in vc["places"][t]["rules"]["crosswalks"].values()] for t in n13.NEW)
    store: list = []
    job = {"name": f"{d}_{h:02d}_chk_fixed_{s}", "date": d, "hour": int(h), "seed": s, "handover": ho, "work": str(work / "w"), "policy": FIXED, "until": ho + secs}
    with n13.recording(store):
        r = er.run_window(job, None)
    rep["fixed"] = {"seconds": len(store), "plan_match": {x: sum(st[x] == plans[x][origin + t - 1] for t, st in store) / max(1, len(store)) for x in n13.NEW},
                    "new_places": {x: {k: r["places"][x][k] for k in ("vehicles", "mean_delay_s")} for x in n13.NEW}, "network": (r.get("network") or {}).get("mean_delay_s")}
    learner = pp.Learner(42, un.scale_of(cfg), cfg["ppo"])
    mark = work / "blank_mark"
    shutil.rmtree(mark, ignore_errors=True)
    pp.save_mark(mark, learner.actor, {"experiment": EXPERIMENT, "check": "빈 신경망"})
    seats = {}
    w = pp.load_mark(mark)

    def make(x):
        seats[x] = un.Greedy(w)
        return seats[x]
    nj = {**job, "name": f"{d}_{h:02d}_chk_nn_{s}", "policy": "chk_nn"}
    with un.held(set()):
        rn = er.run_window(nj, make)
    rep["nn"] = {"taken_over": {x: (rn["signals"].get(x) or {}).get("taken_over") for x in ec.TLS},
                 "new_decisions": {x: (rn["signals"].get(x) or {}).get("decisions", 0) for x in n13.NEW},
                 "min_green_violations": sum(sg.get("min_green_violations", 0) for sg in rn["signals"].values()), "network": (rn.get("network") or {}).get("mean_delay_s")}
    rep["ok"] = bool(len(rep["tls"]) == 15 and all(v == 1.0 for v in rep["fixed"]["plan_match"].values()) and rep["routes"]["turn_twins"] == 0
                     and all(v > 0 for v in rep["routes"]["side"].values()) and rep["crosswalks_v3"]
                     and all(rep["fixed"]["new_places"][x]["vehicles"] > 0 for x in n13.NEW)
                     and all(v == 1 for v in rep["nn"]["taken_over"].values()) and all(v > 0 for v in rep["nn"]["new_decisions"].values())
                     and rep["nn"]["min_green_violations"] == 0 and all("V3" in rep["program_source"][t] for t in n13.NEW))
    return rep


def check_eval(work: Path) -> dict:
    with rd.pool_of(1) as pool:
        return pool.submit(check_eval_worker, str(work)).result()


# ----------------------------------------------------------------------------- Colab 조각 실행
def _mark_dir(out: Path, seed: int, mark: int) -> Path:
    return Path(out) / "train" / model_name(seed) / "marks" / f"e{mark}"


def _try_mark(out: Path, work: Path, seed: int, mark: int) -> Path | None:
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


def _pool_eval(jobs: list[dict], workers: int, status: Path, extra: dict, have, phase: str = "eval") -> int:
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
            pp._write_json(status, {**extra, "phase": phase, "finished": have(), "failed": failed, "done": False, "ok": failed == 0})
    return failed


def run(out: Path, work: Path, shard: int, workers: int, wait_s: int = 300) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    role, seed = shard_role(shard)
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        pp._write_json(status, {"phase": "check", "role": role, "seed": seed, "done": False, "ok": True})
        rep = check_train(work / "check") if role == "train" else check_eval(work / "check")
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        pp._write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
        return 1
    mine = [j for j in eval_jobs(cfg, out, work / "eval") if j["shard"] == shard]
    done = lambda j: (out / "runs" / f"{j['name']}.json.gz").exists()  # noqa: E731
    have = lambda: sum(done(j) for j in mine)  # noqa: E731
    extra = {"role": role, "seed": seed, "jobs": len(mine)}
    failed = 0
    if role == "train":
        pp._write_json(status, {**extra, "phase": "train", "finished": have(), "done": False, "ok": True})
        st = train(seed, out, work / "train", workers, cfg)
        if not st["finished"]:
            pp._write_json(status, {**extra, "phase": "train", "done": True, "ok": False, "failed": 1})
            return 1
    else:
        todo = [j for j in mine if j["policy"] == FIXED and not done(j)]                # 저장을 기다리는 동안 V3 고정 판부터
        if todo:
            print(time.strftime("%H:%M"), f"V3 고정 판 {len(todo)}판 시작", flush=True)
            failed += _pool_eval(todo, workers, status, extra, have, phase="fixed")
    pending = sorted({(j["mark"], j["train_seed"]) for j in mine if j["policy"] != FIXED and not done(j)})
    while pending:
        ready = {k: local for k in pending if (local := _try_mark(out, work, k[1], k[0])) is not None}
        if not ready:
            mark, s = pending[0]
            eps = {model_name(t): _train_episodes(out, t) for t in sorted({t for _, t in pending})}
            pp._write_json(status, {**extra, "phase": "wait_mark", "mark": mark, "model": model_name(s), "train_episodes": eps, "finished": have(), "failed": failed, "done": False, "ok": failed == 0})
            print(time.strftime("%H:%M"), f"저장을 기다립니다(다음 {model_name(s)} {mark}판, 학습 {eps})", flush=True)
            time.sleep(wait_s)
            continue
        todo = [{**j, "model": str(ready[(j["mark"], j["train_seed"])])} for j in mine
                if j["policy"] != FIXED and (j["mark"], j["train_seed"]) in ready and not done(j)]
        print(time.strftime("%H:%M"), "평가 시작:", ", ".join(f"{model_name(s)} {m}판" for m, s in sorted(ready)), f"{len(todo)}판", flush=True)
        failed += _pool_eval(todo, workers, status, extra, have)
        pending = [k for k in pending if k not in ready]
    left = len(mine) - have()
    pp._write_json(status, {**extra, "phase": "done", "finished": len(mine) - left, "failed": failed, "done": True, "ok": failed == 0 and left == 0})
    return 0 if failed == 0 and left == 0 else 1


# ----------------------------------------------------------------------------- 요약
def summary(root: Path, fixc_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    marks, final = cfg["marks"], cfg["marks"][-1]
    windows = [(str(d), int(h)) for d, h in cfg["judge"]["windows"]]
    paths = {j["name"]: Path(root) / "runs" / f"{j['name']}.json.gz" for j in eval_jobs(cfg, Path(root), Path("/tmp"))}
    for d, h in windows:
        for s in cfg["judge"]["seeds"]:
            paths[f"{d}_{h:02d}_fixc_{s}"] = Path(fixc_root) / "runs" / f"{d}_{h:02d}_fixc_{s}.json.gz"
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    bad = [n for n, r in runs.items() if "fixc" not in n and ((r.get("s15v3") or {}).get("turn_twins_left") != 0 or len((r.get("s15v3") or {}).get("tls", [])) != 15)]
    if bad:
        raise SystemExit(f"V3 기록이 맞지 않는 판: {bad[:5]}")
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))][int(s)].append(r)
    groups = {"fixed": [FIXED], "f12": ["fixc"]}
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

    def safety(d_):
        rs = [r for v in d_.values() for r in v]
        return {"place_collisions": sum(sum(r["place_collisions"].values()) for r in rs), "new_place_collisions": sum(r["place_collisions"].get(x, 0) for r in rs for x in n13.NEW),
                "collisions_total": sum(r.get("collisions_total") or 0 for r in rs),
                "min_green_violations": sum(sum(sg.get("min_green_violations", 0) for sg in r["signals"].values()) for r in rs)}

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
                row["final_minus"] = im._paired(final_mid, s_, get)
            row["per_model"] = {policy_name(t, mark): im._paired(sub("", mid, [policy_name(t, mark)]), fixed_mid, get)["a_s"] for t in cfg["seeds"]}
            rows[x] = row
        rep["curve"][str(mark)] = {"seeds": mid, "rows": rows, "safety": safety(s_)}
    if all(rep["curve"].get(str(m)) for m in marks) and final_mid is not None:
        net = {m: rep["curve"][str(m)]["rows"]["network"] for m in marks}
        rep["sweet_spot"] = s15.sweet_spot(marks, {m: net[m]["vs_fixed"] for m in marks}, {m: net[m].get("final_minus") for m in marks})
    js = cfg["judge"]["seeds"]
    S3, F3, F12 = sub(f"S@{final}", js), sub("fixed", js), sub("f12", js)
    if F3 is not None and F12 is not None:
        rep["map"] = {"v3fixed_vs_f12": im._paired(F3, F12, im._net), "safety_fixed": safety(F3), "safety_f12": safety(F12)}
    if S3 is not None and F3 is not None:
        rows = {}
        for x in places:
            get = get_of(x)
            rows[x] = {"vs_fixed": im._paired(S3, F3, get),
                       "per_model": {policy_name(t, final): im._paired(sub("", js, [policy_name(t, final)]), F3, get)["a_s"] for t in cfg["seeds"]}}
            if F12 is not None and x in F12[windows[0]][0]["places"] | {"network": 0}:
                rows[x]["vs_f12"] = im._paired(S3, F12, get)
        rep["final"] = {"seeds": js, "rows": rows, "verdict": {x: s15.vs_fixed(rows[x]["vs_fixed"]) for x in places},
                        "reading": s15.reading(rows["network"]["vs_fixed"]), "safety": {"S": safety(S3), "fixed": safety(F3)}}
    rep["training"] = {}
    for t in cfg["seeds"]:
        st = Path(root) / "train" / model_name(t) / "status.json"
        rep["training"][model_name(t)] = json.loads(st.read_text()) if st.exists() else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "s15v3_summary.json", rep)
    (out / "s15v3_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    f = lambda g: f"{g['gain_s']:+.2f} [{g['t95'][0]:+.2f}, {g['t95'][1]:+.2f}]"  # noqa: E731
    name = lambda x: "**도로망**" if x == "network" else (f"**새 곳 {x}**" if x in rep["new"] else x)  # noqa: E731
    L = [f"# {rep['experiment']} 고친 15곳 지도(V3)에서 처음부터 학습(판 {rep['runs']}/{rep['expected_runs']}, 검증 2일, 추가 탐색)", "",
         "S = V3 15곳 지도에서 빈 신경망으로 배운 곳 구분 없는 PPO(신경망 2개 평균). 고정 = V3 15곳 모두 고정(새 3곳 = 이웃 연동 계획). + = 앞쪽이 짧음.", ""]
    if rep.get("map"):
        m = rep["map"]
        L += [f"지도 값(고정끼리, SUMO 난수 42·43·44): V3 15곳 고정 {m['v3fixed_vs_f12']['a_s']:.2f}초, 12곳 고정 {m['v3fixed_vs_f12']['b_s']:.2f}초, "
              f"V3 − 12곳 {-m['v3fixed_vs_f12']['gain_s']:+.2f}초 [{-m['v3fixed_vs_f12']['t95'][1]:+.2f}, {-m['v3fixed_vs_f12']['t95'][0]:+.2f}] ({m['v3fixed_vs_f12']['pct']:+.1f}%)", ""]
    marks = [m for m, b in rep["curve"].items() if b]
    if marks:
        L += ["## 판 수 곡선(SUMO 난수 42)", "", "| 곳 | 고정 | " + " | ".join(f"{m}판" for m in marks) + " |", "|---|---:|" + "---:|" * len(marks)]
        for x in [*rep["curve"][marks[0]]["rows"]]:
            b0 = rep["curve"][marks[0]]["rows"][x]["vs_fixed"]
            cells = [f"{rep['curve'][m]['rows'][x]['vs_fixed']['a_s']:.2f} ({rep['curve'][m]['rows'][x]['vs_fixed']['pct']:+.1f}%)" for m in marks]
            L.append(f"| {name(x)} | {b0['b_s']:.2f} | " + " | ".join(cells) + " |")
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
        L += ["", "## 600판(SUMO 난수 42·43·44)", "", "| 곳 | V3 고정 | S 600판 | S − 고정 [t95] | 읽기 |", "|---|---:|---:|---:|---|"]
        for x, v in b["rows"].items():
            L.append(f"| {name(x)} | {v['vs_fixed']['b_s']:.2f} | {v['vs_fixed']['a_s']:.2f} ({v['vs_fixed']['pct']:+.1f}%) | {f(v['vs_fixed'])} | {b['verdict'][x]} |")
        L += ["", f"**읽기: {b['reading']['word']}.** {b['reading']['next']}", "",
              "신경망별 도로망: " + ", ".join(f"{k} {v:.2f}" for k, v in b["rows"]["network"]["per_model"].items()),
              "안전(교차로 안 충돌·새 곳 충돌·도로망 충돌·최소 녹색 위반): " + ", ".join(
                  f"{g} {s['place_collisions']}·{s['new_place_collisions']}·{s['collisions_total']}·{s['min_green_violations']}" for g, s in b["safety"].items())]
        if "vs_f12" in b["rows"]["network"]:
            g = b["rows"]["network"]["vs_f12"]
            L.append(f"보조: S 600판 − 12곳 고정 = {-g['gain_s']:+.2f}초 [{-g['t95'][1]:+.2f}, {-g['t95'][0]:+.2f}] ({g['pct']:+.1f}%)")
    hours = {k: (v or {}).get("mark_hours") or {} for k, v in rep["training"].items()}
    L += ["", "저장까지 학습 시간(시간): " + "; ".join(f"{k} " + ", ".join(f"{m}판 {h:.1f}" for m, h in v.items()) for k, v in hours.items()),
          "버린 학습 판: " + ", ".join(f"{k} {(v or {}).get('discarded')}" for k, v in rep["training"].items())]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    c = sub.add_parser("check-train")
    c.add_argument("--work", type=Path, required=True)
    e = sub.add_parser("check-eval")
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
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config()
        jobs = eval_jobs(cfg, Path("/tmp"), Path("/tmp"))
        print(json.dumps({"episodes": cfg["episodes"], "marks": cfg["marks"], "seeds": cfg["seeds"], "eval_runs": len(jobs),
                          "per_shard": {k: sum(j["shard"] == k for j in jobs) for k in range(SHARDS)}, "neighbors": cfg["v3_neighbors"]}, ensure_ascii=False))
        return 0
    if a.cmd in ("check-train", "check-eval"):
        rep = check_train(a.work) if a.cmd == "check-train" else check_eval(a.work)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep.get("ok") else 1
    if a.cmd == "train":
        st = train(a.seed, a.out, a.work, a.workers, config(), episodes=a.episodes, per_update=a.per_update, marks=a.marks, until_s=a.until)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "run":
        return run(a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.fixc, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
