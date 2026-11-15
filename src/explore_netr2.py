"""[추가 탐색] NETR2 — 12개 지도 204822 라운드 1, 도로망 라벨(사전 등록 results/explore/netr2_20261111/사전등록.md).

NR1(R3W + NETR1 채택 학생 net_s10, 석천사거리)이 12개 지도 자료 11일을 운전하고 204822는 그날 실제 신호로 도는 동안,
204822 녹색마다 한 번 '그 녹색을 −10·−5·0·+5·+10초 바꾸고 한 주기 안 다음 녹색이 거꾸로 받기'를 모두 300초 굴려
판단 하나의 도로망 지연 효과를 라벨로 만든다 → 204822 학생(net·via 라벨 × 비율 5·10·20%)을 NR1 위에 더한다 →
거르기 2일에서 상위 2개 → 검증 2일 46조각 × seed 5개에서 NETR1의 NR1(저장 값)과 짝 비교로 판정한다.
이웃 10곳은 모든 판에서 실제 신호다. SUMO와 맞닿는 부품은 explore_netr2_core.py. 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netr2.py make-config
  python src/explore_netr2.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --out <dir> --work /content/nr2c [--stored] --workers 8
  python src/explore_netr2.py round --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --out <Drive>/explore_netr2 --work /content/nr2 --shard 0 --shards 4 --workers 8
  python src/explore_netr2.py judge --root <Drive>/explore_netr2 --netr1 <Drive>/explore_netr1 --net12 <Drive>/explore_net12 --nn12 <Drive>/explore_nn12 --joint2 <Drive>/explore_joint2 --out <Drive>/explore_netr2/judge
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_net12 as a12  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2_core as core  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_nn3r2 as r2  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETR2_V1"
CONFIG = ROOT / "config/explore_netr2_v1.json"
PREREG = ROOT / "results/explore/netr2_20261111/사전등록.md"
SOURCES = ("src/explore_netr2.py", "src/explore_netr2_core.py", "config/explore_netr2_v1.json", "results/explore/netr2_20261111/사전등록.md", *r1.SOURCES)
SCREEN_DATES = r1.SCREEN_DATES
DRIVER_SEEDS = r1.DRIVER_SEEDS
NR1 = {"name": "NR1", "netr1_candidate": "net_s10"}          # NETR1 판정의 채택 후보(사전 등록 1절)
ROLLOUT = {"salt": "NETR2_POINTS", "fraction": 1.0, "last_start_s": 3290, "horizon_s": 300, "marks": [60, 150, 300], "trace_main": [0, 5, 300], "check_mark": 0, "gap_mark": 300,
           "restore_check": {"tolerance": 1e-6, "min_points": 1000, "max_mismatch_rate": 0.08}, "max_failed_rollout_fraction": 0.02, "max_backlog_jobs": 400}
LABEL = {"mark": 300, "weight": 25.0}
LABELS = ("net", "via")
SHARES = (0.05, 0.10, 0.20)
FINALISTS = 2
RULES = {"adopt_gain_s": 0.2}
SCREEN_SEED = r1.SCREEN_SEED
SCREEN_CLIP_S = r1.SCREEN_CLIP_S
BASELINE = NR1["name"]
CHECK = {"data_windows": [["20220811", 8], ["20220812", 17]], "points": 6, "screen_window": ["20220823", 8], "recheck": {"window": ["20220813", 22], "seed": 42}, "random_window": ["20220928", 8]}
CORRECTION = {"number": 1, "date": "2026-11-11", "earlier_code": "ebb4dac712494883ae05a3551ec73d0bf83d6e5037d11f4e60463e0087a48c2f",
              "why": "거르기 날짜 20220823 18시에 NN12 이름표에 없는 204822 상태가 한 번 나와 18·19시 거르기 판이 시작할 때 멈췄다. 그 상태가 걸리는 판단 지점만 조정을 내지 않게 고쳤다. "
                     "끝난 자료 253판·거르기 판에는 그런 상태가 없어 같은 행동이므로 그대로 쓴다(사전 등록 11절)."}
EARLIER = (CORRECTION["earlier_code"],)


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def data_windows() -> list[dict]:
    """NETR1과 같은 자료 11일 × 23시(운전 모델 42·43·44 돌려 쓰기). SUMO seed만 새 해시."""
    return [{**row, "eval_seed": ac.seed32("NETR2_SUMO", row["sid"]) % 100000 + 1000} for row in r1.data_windows()]


def make_config() -> dict:
    nn12cfg = n12.config()
    rows, screen = data_windows(), r1.screen_windows()
    dates = sorted({r["date"] for r in rows})
    if set(dates) & set(n12.DATES) or set(dates) & set(SCREEN_DATES) or len(screen) != 46:
        raise ValueError("자료·거르기·검증 날짜가 겹치거나 거르기 조각이 46개가 아닙니다.")
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 296·299·300절, results/explore/netr2_20261111/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr1_config_sha256": w.file_hash(r1.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "dates": {"data": dates, "screen": list(SCREEN_DATES), "validation": list(n12.DATES)},
           "nr1": NR1, "shift": {"shifts": list(core.SHIFTS), "window_s": list(core.WINDOW_S), "lookahead": core.LOOKAHEAD, "min_absorb_s": core.MIN_ABSORB_S, "settle_s": core.SETTLE_S, "band_quantiles": [0.05, 0.95], "input_size": core.INPUT_SIZE},
           "data_windows": rows, "screen_windows": screen, "screen_seed": SCREEN_SEED, "screen_clip_s": SCREEN_CLIP_S, "rollout": ROLLOUT, "label": LABEL, "labels": list(LABELS), "shares": list(SHARES), "finalists": FINALISTS, "rules": RULES,
           "training": dict(r1.config()["training"]), "check": CHECK, "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 204822 라운드 1번(도로망 라벨, 녹색 길이 ±10초 안 조정), 석천사거리는 NR1, 이웃 10곳은 실제 신호."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows), "screen_windows": len(screen), "dates": dates}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETR2 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr1_config_sha256", r1.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETR2 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def drivers(n3_root: Path, netr1_root: Path) -> tuple[dict, dict]:
    """NR1 난수별 (N5 폴더, [R3W 학생 3개 + NETR1 학생]). NETR1 판정이 net_s10 채택이고 학생 해시가 NETR1 기록과 같아야 한다."""
    judge = w.read(Path(netr1_root) / "judge" / "judge.json")
    if judge.get("experiment") != r1.EXPERIMENT or judge.get("status") != "done" or judge.get("winner") != NR1["netr1_candidate"] or not judge.get("reading", {}).get("adopted"):
        raise ValueError("NETR1 판정이 net_s10 채택이 아닙니다.")
    models, stacks = r1.drivers(Path(n3_root))
    students = Path(netr1_root) / "students"
    stacked = r1.candidate_stacks(students, NR1["netr1_candidate"], stacks)
    label, _ = r1.parse_candidate(NR1["netr1_candidate"])
    saved = {(s["label"], int(s["seed"])): s["model_sha256"] for s in w.read(students / "done.json")["students"]}
    for seed in stacked:
        folder = students / label / f"seed_{seed}"
        if nn.model_identity(folder) != saved[(label, int(seed))]:
            raise ValueError(f"NETR1 학생 해시가 기록과 다릅니다: {folder}")
    return models, stacked


# ----------------------------------------------------------------------------- 후보(순수 계산)
def candidate_name(label: str, share: float) -> str:
    return f"{label}_s{int(round(share * 100)):02d}"


def parse_candidate(name: str) -> tuple[str, float]:
    label, share = name.split("_s")
    if label not in LABELS:
        raise ValueError(f"라벨은 {LABELS} 중 하나: {name}")
    return label, int(share) / 100.0


def candidates(cfg: dict) -> list[str]:
    return [candidate_name(lab, s) for lab in cfg["labels"] for s in cfg["shares"]]


def finalists(scores: dict[str, float], count: int) -> list[str]:
    return sorted(scores, key=lambda n: (-round(scores[n], 9), parse_candidate(n)[1], n))[:count]


def shift_students(students: Path, name: str, seeds) -> dict[int, list]:
    """후보 이름 → 난수별 [학생 폴더, 문턱]."""
    label, share = parse_candidate(name)
    out = {}
    for seed in seeds:
        folder = Path(students) / label / f"seed_{seed}"
        out[int(seed)] = [str(folder), float(w.read(folder / "manifest.json")["training"]["taus"][f"{share:.2f}"])]
    return out


# ----------------------------------------------------------------------------- 라벨(순수 계산)
def collided(r: dict) -> bool:
    return bool(int(r["collisions_in_204820"]) or int(r["collisions_204822"]))


def point_row(point: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """지점 하나 → 표. 비용은 라벨별 조정 5칸, 허용 밖은 nan.
    복원 불일치·굴림 실패·못 돌려받음은 지점을 뺀다. 석천사거리·204822 교차로 안 충돌이 난 후보는 그 후보만 빼고(맥 점검: 황색에 지나는 차와
    다음 녹색 차가 부딪히는 SUMO 충돌이 시각을 옮긴 일부 후보에서만 났다), 0초 굴림에서 충돌이 나거나 남은 후보가 0초뿐이면 지점을 뺀다."""
    if not point.get("restore_check", {}).get("ok"):
        return None, "restore_mismatch"
    z = np.asarray(point["z"], np.float32)
    if z.shape != (core.INPUT_SIZE,) or not np.isfinite(z).all():
        raise ValueError(f"입력이 올바르지 않습니다: {point.get('state')}")
    options = sorted(int(s) for s in point["options"])
    if len(options) < 2 or 0 not in options or sorted(int(k) for k in point["rollouts"]) != options:
        raise ValueError(f"허용 조정·굴림 후보가 맞지 않습니다: {point.get('state')}")
    rolls = point["rollouts"]
    if any(r is None for r in rolls.values()):
        return None, "rollout_failed"
    if not all(r["absorbed"] for r in rolls.values()):
        return None, "unabsorbed"
    if collided(rolls["0"]):
        return None, "collision_base"
    kept = [s for s in options if not collided(rolls[str(s)])]
    if len(kept) < 2:
        return None, "collision_all"
    costs = {}
    for label in cfg["labels"]:
        row = np.full(core.K, np.nan)
        for s in kept:
            row[core.SHIFTS.index(int(s))] = r1.label_cost(rolls[str(s)]["marks"], label, cfg["label"]["mark"], cfg["label"]["weight"])
        costs[label] = row
    return {"z": z, "allowed": core.option_mask({int(s): None for s in kept}), "g": int(point["g"]), "state": str(point["state"]), "costs": costs, "removed": len(options) - len(kept)}, None


# ----------------------------------------------------------------------------- 자료
def data_identity(models: dict, stacks: dict, seed: int) -> str:
    return r2.data_identity(models[seed], stacks[seed])


def finished_data(target: Path, code: str, identity: str) -> dict | None:
    path = Path(target) / "metrics.json"
    if not path.exists():
        return None
    m = w.read(path)
    rec = m.get("netr2", {})
    if rec.get("code") not in (code, *EARLIER) or rec.get("identity") != identity or rec.get("role") != "data":
        raise ValueError(f"이미 있는 자료 판이 지금 코드·모델과 다릅니다: {path}")
    pt.read_points(target)
    return m


def collect(n3_root: Path, netr1_root: Path, cfg: dict, out: Path, work: Path, shard: int, shards: int, workers: int, *, rows: list[dict] | None = None, limit: int | None = None, executor=None) -> int:
    """자료 판: 이 런타임 몫의 조각을 차례로 돌리고(본 판은 이 프로세스, 굴림은 작업자), 끝난 판은 건너뛴다(NETR1 collect와 같은 틀)."""
    out, work = Path(out), Path(work)
    r = cfg["rollout"]
    models, stacks = drivers(n3_root, netr1_root)
    code = code_fingerprint()
    labels = n12.config()["neighbor_labels"]
    mine = rows if rows is not None else [row for i, row in enumerate(cfg["data_windows"]) if i % shards == shard]
    status_path = out / "status" / f"data_shard{shard}.json"
    rc_cfg = r["restore_check"]
    checked = mismatched = 0
    failed, inflight = [], []
    stopped = False

    def status(final: bool = False):
        done = sum((out / "runs" / row["sid"] / "metrics.json").exists() for row in mine)
        r1.write_status(status_path, done=done, total=len(mine), failed=failed, restore_checked=checked, restore_mismatched=mismatched, inflight=[i["row"]["sid"] for i in inflight], stopped_by_restore_rule=stopped, final=final)

    def harvest():
        nonlocal checked, mismatched
        for item in [i for i in inflight if i["collector"].outstanding() == 0]:
            inflight.remove(item)
            row, col = item["row"], item["collector"]
            target = out / "runs" / row["sid"]
            try:
                rc = col.finish()
                sha = pt.write_points(target, col.points)
                m = item["metrics"]
                m["points_sha256"] = sha
                m["netr2"] = {"code": code, "role": "data", "sid": row["sid"], "driver_seed": row["driver_seed"], "identity": item["identity"], "points": len(col.points), "main_seconds": item["main_seconds"],
                              "stats": item["stats"], "shift": item["shift"], **rc}
                w.write(target / "metrics.json", m)
                checked += rc["checked"]
                mismatched += rc["mismatched"]
                ref.stamp(f"자료 {row['sid']}: 도로망 {m['network']['mean_delay_s']:.2f}초, 지점 {len(col.points)}개(판단 지점 {item['shift'].get('decision_points', 0)}), 불러온 순간 불일치 {rc['mismatched']}/{rc['checked']}"
                          f"(300초 갈라짐 {rc['mismatched_by'].get('300')}, 비용 차이 평균 {rc['divergence']['net_delay_gap_abs_mean']}), 굴림 {rc['rollouts']}·실패 {rc['rollout_failures']}, {(rc['rollout_cpu_seconds'] + item['main_seconds']) / 3600:.2f} CPU-시간")
            except BaseException as error:
                failed.append({"sid": row["sid"], "error": f"{type(error).__name__}: {error}"})
                ref.stamp(f"자료 실패 {row['sid']}: {failed[-1]['error']}")
                col.cleanup()
                if isinstance(error, KeyboardInterrupt):
                    raise
            finally:
                shutil.rmtree(work / row["sid"], ignore_errors=True)
            status()

    def backlog() -> int:
        return sum(i["collector"].outstanding() for i in inflight)

    def wait_some():
        pending = [f for i in inflight for f in i["collector"].futures_list() if not f.done()]
        if pending:
            wait(pending, timeout=30, return_when=FIRST_COMPLETED)

    pool = executor or pt.rollout_pool(workers)
    with pool:
        for row in mine:
            seed = int(row["driver_seed"])
            identity = data_identity(models, stacks, seed)
            target = out / "runs" / row["sid"]
            got = finished_data(target, code, identity)
            if got is not None:
                checked += got["netr2"]["checked"]
                mismatched += got["netr2"]["mismatched"]
                continue
            while backlog() > int(r["max_backlog_jobs"]):
                wait_some()
                harvest()
            total_checked, total_mismatched = r1.restore_totals(out)
            total_checked, total_mismatched = max(total_checked, checked), max(total_mismatched, mismatched)
            if total_checked >= int(rc_cfg["min_points"]) and total_mismatched / total_checked > float(rc_cfg["max_mismatch_rate"]):
                stopped = True
                ref.stamp(f"모든 런타임 합 복원 불일치 {total_mismatched}/{total_checked}가 기준을 넘어 새 판을 시작하지 않습니다.")
                break
            began = time.monotonic()
            folder = work / row["sid"]
            shutil.rmtree(folder, ignore_errors=True)
            run_dir = folder / "main"
            window = {"sid": row["sid"], "date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]), "run_dir": str(run_dir), "origin_s": float(int(row["hour"]) * 3600 - nr.WARMUP_S)}
            collector = core.Collector(pool, cfg, window, folder / "states", n3.policy_spec(models[seed], stacks[seed]), limit=limit)
            job = {"date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]), "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t)] for d, t in stacks[seed]]}
            try:
                extra = core.collect_window(job, collector, labels, run_dir)
                metrics = w.read(run_dir / "metrics.json")
                if metrics.get("collisions_in_204820") or metrics.get("collisions_204822"):
                    ref.stamp(f"자료 본 판 {row['sid']}: 교차로 안 충돌 석천 {metrics.get('collisions_in_204820')}·204822 {metrics.get('collisions_204822')}건(기록만, 지점은 굴림의 충돌 기준으로 거른다)")
                inflight.append({"row": row, "identity": identity, "collector": collector, "metrics": metrics, "stats": extra["stats"], "shift": extra["shift"], "main_seconds": time.monotonic() - began})
            except BaseException as error:
                failed.append({"sid": row["sid"], "error": f"{type(error).__name__}: {error}"})
                ref.stamp(f"본 판 실패 {row['sid']}: {failed[-1]['error']}")
                for future in collector.futures_list():
                    future.cancel()
                wait([f for f in collector.futures_list() if not f.cancelled()])
                collector.cleanup()
                shutil.rmtree(folder, ignore_errors=True)
                focused_eval.QueueFirst = n12.ORIGINAL_SEAT
                if isinstance(error, KeyboardInterrupt):
                    raise
            harvest()
            status()
        while inflight:
            wait_some()
            harvest()
    status(final=True)
    return 0 if not failed and not stopped else (2 if stopped else 1)


def load_points(data: Path, cfg: dict, rows: list[dict] | None = None) -> dict:
    data = Path(data)
    code = code_fingerprint()
    out, skipped, runs = [], Counter(), []
    for row in rows if rows is not None else cfg["data_windows"]:
        target = data / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        rec = m.get("netr2", {})
        if rec.get("code") not in (code, *EARLIER) or rec.get("role") != "data" or rec.get("sid") != row["sid"]:
            raise ValueError(f"자료의 코드·조각이 설정과 다릅니다: {row['sid']}")
        runs.append({"sid": row["sid"], "driver": rec["driver_seed"], "points": rec["points"], "checked": rec["checked"], "mismatched": rec["mismatched"], "mismatched_by": rec["mismatched_by"], "divergence": rec["divergence"],
                     "cpu_seconds": rec["rollout_cpu_seconds"] + rec["main_seconds"], "points_sha256": m["points_sha256"], "network_s": m["network"]["mean_delay_s"], "decision_points": rec["shift"].get("decision_points", 0),
                     "choices": rec["shift"].get("choices", 0), "rollouts": rec["rollouts"]})
        for point in pt.read_points(target):
            got, reason = point_row(point, cfg)
            if got is None:
                skipped[reason] += 1
                continue
            skipped["collision_candidates_removed"] += got.pop("removed")
            out.append({**got, "date": row["date"], "hour": int(row["hour"]), "driver": int(rec["driver_seed"])})
    if not out:
        raise ValueError("쓸 지점이 없습니다.")
    return {"x": np.stack([r["z"] for r in out]).astype(np.float32), "allowed": np.stack([r["allowed"] for r in out]), "base": np.full(len(out), core.BASE, np.int64), "dates": np.asarray([r["date"] for r in out]),
            "hours": np.asarray([r["hour"] for r in out]), "greens": np.asarray([r["g"] for r in out]), "drivers": np.asarray([r["driver"] for r in out]), "states": [r["state"] for r in out],
            "costs": {lab: np.stack([r["costs"][lab] for r in out]) for lab in cfg["labels"]}, "skipped": dict(skipped), "runs": runs, "fingerprint": w.digest({"runs": [[r["sid"], r["points_sha256"]] for r in runs]})}


# ----------------------------------------------------------------------------- 학생
def _student_task(args: tuple) -> dict:
    """라벨 하나 × 난수 하나: 날짜 보류 예측 → 문턱·보류 채점 → 모든 자료로 배포 학생(NETR1 _student_task와 같은 순서, 조정 5칸)."""
    d, label, seed, folder, st, shares = args
    torch.set_num_threads(1)
    started = time.monotonic()
    x, base, allowed, dates, greens = d["x"], d["base"], d["allowed"], d["dates"], d["greens"]
    gains, se = r1.gains_of(d["costs"][label], base, allowed)
    predicted, best = np.zeros(len(x)), np.zeros(len(x), np.int64)
    for date in sorted(set(dates.tolist())):
        held = dates == date
        fold = core.fit_shift(x[~held], base[~held], gains[~held], se[~held], allowed[~held], seed, int(st["epochs_student"]), st)
        best[held], predicted[held] = nn.predicted_best(fold, x[held], base[held], allowed[held])
    taus = {f"{s:.2f}": float(np.quantile(predicted, 1.0 - float(s))) for s in shares}
    scores = {k: r1.heldout_score(best, predicted, base, gains, t) for k, t in taus.items()}
    net = core.fit_shift(x, base, gains, se, allowed, seed, int(st["epochs_student"]), st)
    full_best, full = nn.predicted_best(net, x, base, allowed)
    mask = allowed.copy()
    mask[np.arange(len(base)), base] = False
    by_green = {str(g): {"points": int((greens == g).sum()), "best_gain_positive_share": float((np.where(mask, gains, -np.inf).max(axis=1)[greens == g] > 0).mean()) if (greens == g).any() else None} for g in range(a12.GREENS)}
    info = {"label": label, "taus": taus, "scores": scores, "share_in_sample": {k: float((full >= t).mean()) for k, t in taus.items()}, "points": int(len(x)),
            "best_gain_positive_share": float((np.where(mask, gains, -np.inf).max(axis=1) > 0).mean()), "mean_abs_gain": float(np.abs(gains[mask]).mean()), "by_green": by_green,
            "chosen_shift_counts": {str(core.SHIFTS[k]): int(((full >= taus[f"{0.10:.2f}"]) & (full_best == k)).sum()) for k in range(core.K) if k != core.BASE}, "seconds": time.monotonic() - started}
    meta = {"kind": core.KIND, "candidate": label, "seed": int(seed), "input_size": core.INPUT_SIZE, "shifts": list(core.SHIFTS), "network": list(st["network"]), "dataset_fingerprint": d["fingerprint"],
            "config_sha256": w.file_hash(CONFIG), "source_sha256": w.file_hash(ROOT / "src/explore_netr2.py"), "label_mark": int(LABEL["mark"]), "label_end_weight": float(LABEL["weight"]), "label": label, "training": info}
    sha = nn.save_model(Path(folder), net, meta)
    return {"seed": int(seed), "label": label, "model_sha256": sha, **info}


def learn(data: Path, out: Path, cfg: dict, workers: int, *, rows: list[dict] | None = None) -> dict:
    d = load_points(data, cfg, rows)
    st = cfg["training"]
    out = Path(out)
    payload = {k: d[k] for k in ("x", "base", "allowed", "dates", "greens", "costs", "fingerprint")}
    tasks, done = [], []
    for label in cfg["labels"]:
        for seed in st["seeds"]:
            folder = out / label / f"seed_{seed}"
            if (folder / "manifest.json").exists():
                manifest = w.read(folder / "manifest.json")
                if manifest.get("dataset_fingerprint") != d["fingerprint"]:
                    raise ValueError(f"이미 있는 학생이 다른 자료로 학습됐습니다: {folder}")
                core.load_shift(folder)
                done.append({"seed": int(seed), "label": label, "model_sha256": manifest["model_sha256"], **manifest["training"]})
            else:
                tasks.append((payload, label, seed, str(folder), st, cfg["shares"]))
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=multiprocessing.get_context("spawn"), initializer=ref._worker_init) as pool:
            done += list(pool.map(_student_task, tasks))
    summary = {"points": int(len(d["x"])), "skipped": d["skipped"], "runs": d["runs"], "dataset_fingerprint": d["fingerprint"], "dates": sorted(set(d["dates"].tolist())),
               "students": sorted(done, key=lambda r: (r["label"], r["seed"]))}
    s2e._write(out / "done.json", summary)
    ref.stamp(f"학생 학습 끝: 지점 {summary['points']}, 제외 {d['skipped']}, 학생 {len(done)}개")
    return summary


# ----------------------------------------------------------------------------- 평가 판
def eval_jobs(name: str, models: dict, stacks: dict, students: dict | None, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    """NETR1 eval_jobs(NN12의 N5 조각·seed·모델 돌려 쓰기)에 204822 학생을 더한 판. 도는 함수는 explore_netr2_core.run_job."""
    jobs = r1.eval_jobs(name, models, stacks, windows, seeds, out, work, code, labels)
    for job in jobs:
        job["shift_student"] = None if students is None else students[int(job["model_seed"])]
    return jobs


def run_stage(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    """NETR1 run_stage와 같되, 정정 기록이 그대로 쓰기로 한 이전 코드의 끝난 판도 건너뛴다."""
    from concurrent.futures import as_completed
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    path = r1.stage_status(out, stage, shard)
    todo = [j for j in mine if not n12.finished(j, j["code"], EARLIER)]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    failed = []
    if todo:
        n12.prepare_caches()
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(core.run_job, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                failed_file = Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json")
                if not r["ok"]:
                    failed.append(r)
                    w.write(failed_file, r)
                elif failed_file.exists():
                    failed_file.unlink()                     # 다시 돌려 끝난 판의 이전 실패 기록은 지운다
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판. 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(path, jobs=len(mine), done=True)
    return True


def freeze_record(out: Path) -> None:
    """실험 지문 고정. 이전 코드로 고정된 폴더면(정정 기록) 지금 코드 기록을 따로 고정한다."""
    first = Path(out) / "experiment.json"
    if first.exists() and w.digest(w.read(first)) in EARLIER and code_fingerprint() not in EARLIER:
        s2e._freeze(Path(out) / f"experiment_correction{CORRECTION['number']}.json", {**code_record(), "correction": CORRECTION})
        return
    s2e._freeze(first, code_record())


def screen_jobs(cfg: dict, models: dict, stacks: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    windows, seeds = cfg["screen_windows"], [cfg["screen_seed"]]
    jobs = []
    for name in candidates(cfg):
        jobs += eval_jobs(name, models, stacks, shift_students(students, name, stacks), windows, seeds, Path(out) / "screen", work, code, labels)
    return jobs


def baseline_paths(netr1_root: Path, stage: str, cfg: dict) -> dict:
    """NR1 저장 판(NETR1의 net_s10, 거르기·확인)."""
    sc = n12.config() if stage == "final" else {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    return n12.policy_paths(NR1["netr1_candidate"], sc, Path(netr1_root) / stage)


def selection(cfg: dict, root: Path, netr1_root: Path) -> dict:
    names = candidates(cfg)
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    rows = {name: n12.read_many(n12.policy_paths(name, sc, Path(root) / "screen")) for name in names}
    rows[BASELINE] = n12.read_many(baseline_paths(netr1_root, "screen", cfg))
    expected = len(cfg["screen_windows"])
    missing = {k: expected - len(v) for k, v in rows.items() if len(v) != expected}
    if missing:
        raise FileNotFoundError(f"거르기 판이 덜 끝났습니다: {missing}")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    means = {k: statistics.fmean(v.values()) for k, v in net.items()}
    scores = {n: r1.clipped_gain(net[n], net[BASELINE], float(cfg["screen_clip_s"])) for n in names}
    best = finalists(scores, int(cfg["finalists"]))
    shifted = {n: statistics.fmean((m.get("netr2", {}).get("shift") or {}).get("shifted", 0) for m in rows[n].values()) for n in names}
    return {"means": means, "scores": scores, "finalists": best, "gain_vs_nr1": {n: n12.paired(net[n], net[BASELINE]) for n in names}, "shifted_per_run": shifted}


def final_jobs(cfg: dict, names: list[str], models: dict, stacks: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    ev = cfg["evaluation"]
    jobs = []
    for name in names:
        jobs += eval_jobs(name, models, stacks, shift_students(students, name, stacks), ev["windows"], ev["seeds"], Path(out) / "final", work, code, labels)
    return jobs


def run_round(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    """자료 → 학생 → 거르기 → 확인. 런타임 사이는 Drive의 상태 파일로 맞춘다. 다시 실행하면 끝난 부분은 건너뛴다."""
    n3_root, netr1_root, out, work = Path(n3_root), Path(netr1_root), Path(out), Path(work)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문", every_s)
    freeze_record(out)
    n12.prepare_caches()
    code = collect(n3_root, netr1_root, cfg, out / "data", work / "data", shard, shards, workers)
    if code:
        return code
    r1.write_status(r1.stage_status(out, "data", shard), done=True)
    r1.wait_for([r1.stage_status(out, "data", s) for s in range(shards)], "자료", every_s)
    students = out / "students"
    if shard == 0:
        learn(out / "data", students, cfg, workers)
    r1.wait_for([students / "done.json"], "학생", every_s)
    models, stacks = drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    fp_ = code_fingerprint()
    if not run_stage("screen", screen_jobs(cfg, models, stacks, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    r1.wait_for([r1.stage_status(out, "screen", s) for s in range(shards)], "거르기", every_s)
    chosen = selection(cfg, out, netr1_root)
    ref.stamp(f"거르기 끝. 도로망 평균 {json.dumps({k: round(v, 3) for k, v in chosen['means'].items()}, ensure_ascii=False)} → 확인 후보 {chosen['finalists']}")
    if not run_stage("final", final_jobs(cfg, chosen["finalists"], models, stacks, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임의 확인 끝. 모든 런타임이 끝나면 NETR2_judge를 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def reading_of(pair: dict, rules: dict) -> dict:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if gain >= float(rules["adopt_gain_s"]) and low > 0:
        word, nxt = "채택", "이 정책(NR1 + 204822 학생)을 새 출발점으로 다음 라운드(석천사거리와 204822를 번갈아)를 사용자와 정한다."
    elif low > 0:
        word, nxt = "작은 효과(채택 기준 미달)", "효과는 있으나 +0.2초 미만이다. 조정 폭·자료를 늘릴지 사용자와 정한다."
    elif high < 0:
        word, nxt = "나빠짐", "원인을 진단하고 멈춘다."
    else:
        word, nxt = "구분 안 됨", "라벨·조정 폭·문턱을 진단하고(학생 날짜 보류 점수, 녹색별 여지, net·via 차이) 사용자와 정한다."
    return {"word": word, "adopted": word == "채택", "next": nxt}


def shift_stats(rows: list[dict]) -> dict:
    """204822 조정 기록 합계(판당)."""
    tot = Counter()
    for m in rows:
        sh = (m.get("netr2") or {}).get("shift") or {}
        tot.update({k: v for k, v in sh.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        tot["pending_at_end"] += int(bool(sh.get("pending_at_end")))
    n = max(1, len(rows))
    return {k: v / n for k, v in sorted(tot.items())}


def collect_report(root: Path, netr1_root: Path, net12_root: Path, nn12_root: Path, joint2: Path, cfg: dict) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT}
    done = root / "students" / "done.json"
    if not done.exists():
        return {**report, "status": "before_students"}
    summary = w.read(done)
    runs = summary["runs"]
    gaps = [r["divergence"]["net_delay_gap_abs_mean"] for r in runs if r["divergence"]["net_delay_gap_abs_mean"] is not None]
    report["data"] = {"runs": len(runs), "points": summary["points"], "skipped": summary["skipped"], "restore_checked": sum(r["checked"] for r in runs), "restore_mismatched": sum(r["mismatched"] for r in runs),
                      "diverged_300s": sum(int(r["mismatched_by"].get("300", 0)) for r in runs), "net_delay_gap_abs_mean": statistics.fmean(gaps) if gaps else None, "cpu_hours": sum(r["cpu_seconds"] for r in runs) / 3600,
                      "data_network_s": statistics.fmean(r["network_s"] for r in runs), "decision_points_per_run": statistics.fmean(r["decision_points"] for r in runs), "choices_per_run": statistics.fmean(r["choices"] for r in runs),
                      "rollouts": sum(r["rollouts"] for r in runs)}
    report["students"] = {f"{s['label']}_{s['seed']}": {k: s[k] for k in ("taus", "scores", "share_in_sample", "best_gain_positive_share", "mean_abs_gain", "by_green", "chosen_shift_counts")} for s in summary["students"]}
    try:
        chosen = selection(cfg, root, netr1_root)
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    report["screen"] = chosen
    nn12cfg = n12.config()
    expected = len(nn12cfg["windows"]) * len(nn12cfg["seeds"])
    data = {name: n12.read_many(n12.policy_paths(name, nn12cfg, root / "final")) for name in chosen["finalists"]}
    missing = {k: expected - len(v) for k, v in data.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    data[BASELINE] = n12.read_many(baseline_paths(netr1_root, "final", cfg))
    data["R3W"] = n12.read_many(n12.policy_paths("R3W", nn12cfg, Path(net12_root)))
    data["FIXC"] = n12.read_many(n12.reference_paths("FIXC", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["E"] = n12.read_many(r1.e_paths(nn12cfg, joint2))
    data["J2"] = n12.read_many(a12.j2_paths(nn12cfg, joint2))
    first = chosen["finalists"][0]
    for name, rows in data.items():
        if len(rows) != expected:
            raise ValueError(f"{name}이 {expected}판이 아닙니다: {len(rows)}")
        for key, m in rows.items():
            if m.get("evaluation_fingerprint") != n12.EVALUATION_FP or m.get("network12_fingerprint") != n12.NETWORK_FP:
                raise ValueError(f"평가 지문이 다릅니다: {name} {key}")
            if m["network"]["vehicles"] != data[first][key]["network"]["vehicles"]:
                raise ValueError(f"같은 조각·seed의 도로망 차 수가 다릅니다: {name} {key}")
    fixed = n12.weighted_delay(list(data["FIXC"].values()))
    fixed_net = statistics.fmean(n12.network(m) for m in data["FIXC"].values())
    order = ("FIXC", "E", "J2", "R3W", BASELINE, *chosen["finalists"])
    table = {}
    for name in order:
        rows = list(data[name].values())
        row = n12.summary_row("FIXC", data[name], fixed, nn12cfg)
        row["network_fixc_pct"] = 100.0 * (fixed_net - row["network_mean_s"]) / fixed_net
        if name in chosen["finalists"]:
            row["shift"] = shift_stats(rows)
            row["timetable_mismatch"] = sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in rows)
            row["per_model"] = {str(s): statistics.fmean(n12.network(m) for m in rows if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in rows})}
        table[name] = row
    seg = {name: n12.per_window(data[name], n12.segment) for name in order}
    net = {name: n12.per_window(data[name], n12.network) for name in order}
    via = {name: n12.per_window(data[name], lambda m: m["via_204822"]["mean_delay_s"]) for name in order}
    pairs = {}
    for cand in chosen["finalists"]:
        for other in (BASELINE, "FIXC", "E", "J2"):
            pairs[f"{cand}-{other}"] = {"network": n12.paired(net[cand], net[other]), "segment": n12.paired(seg[cand], seg[other]), "via_204822": n12.paired(via[cand], via[other])}
    pairs[f"{BASELINE}-FIXC"] = {"network": n12.paired(net[BASELINE], net["FIXC"]), "segment": n12.paired(seg[BASELINE], seg["FIXC"]), "via_204822": n12.paired(via[BASELINE], via["FIXC"])}
    winner = min(chosen["finalists"], key=lambda n: (round(table[n]["network_mean_s"], 9), parse_candidate(n)[1], n))
    main = pairs[f"{winner}-{BASELINE}"]["network"]
    bands = {label: statistics.fmean(net[BASELINE][x] - net[winner][x] for x in net[BASELINE] if int(x.split("_")[1]) in hours) for label, hours in n12.BANDS.items()}
    dates = {d: statistics.fmean(net[BASELINE][x] - net[winner][x] for x in net[BASELINE] if x.startswith(d)) for d in n12.DATES}
    return {**report, "status": "done", "table": table, "pairs": pairs, "winner": winner, "bands": bands, "dates": dates, "reading": reading_of(main, cfg["rules"]), "updated_unix": time.time()}


NAMES = {"FIXC": "보정 고정신호(12곳)", "E": "E(석천사거리 예측 제어 + 204822 앞 대기 셈)", "J2": "J2(석천사거리+204822 예측 제어)", "R3W": "R3W(석천사거리 라운드 3)", BASELINE: "NR1(R3W + NETR1 학생)"}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETR2 — 아직 끝나지 않았습니다\n\n상태: {report.get('status')}, 남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    d = report["data"]
    lines = ["# NETR2 — 12개 지도 204822 라운드 1, 도로망 라벨(검증 2일 46조각 × seed 5개)", "",
             f"자료 {d['runs']}판, 판당 204822 판단 지점 {d['decision_points_per_run']:.1f}·고를 수 있는 지점 {d['choices_per_run']:.1f}, 지점 {d['points']}개(제외 {d['skipped']}), 굴림 {d['rollouts']}개, "
             f"불러온 순간 불일치 {d['restore_mismatched']}/{d['restore_checked']}, 300초 뒤 갈라진 지점 {d['diverged_300s']}(비용 차이 평균 {d['net_delay_gap_abs_mean']} 차량·초), {d['cpu_hours']:.1f} CPU-시간.", "",
             "거르기(거르기 2일 46조각 × seed 42, 도로망 지연, +면 후보가 NR1보다 짧음, 순위는 ±5초로 자른 짝 이득)", "", "| 정책 | 도로망 | 후보 − NR1 [t95] | 자른 짝 이득 | 판당 조정 |", "|---|---:|---|---:|---:|"]
    sc = report["screen"]
    for name, mean in sorted(sc["means"].items(), key=lambda kv: kv[1]):
        mark = " (확인)" if name in sc["finalists"] else ""
        g = sc["gain_vs_nr1"].get(name)
        ci = "" if g is None else f"{f(g['mean'])} [{f(g['t95'][0])}, {f(g['t95'][1])}]"
        score = sc["scores"].get(name)
        lines.append(f"| {name}{mark} | {mean:.2f} | {ci} | {'' if score is None else f(score)} | {sc['shifted_per_run'].get(name, 0):.1f} |")
    lines += ["", "확인(검증 2일)", "", "| 제어 | 도로망 지연 | 고정신호 대비 | 구간 지연 | 204822 지나는 차 | 300초 초과(판당) | 못 들어온 차(판당) | 충돌(석천/204822/전체) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["table"].items():
        lines.append(f"| {NAMES.get(name, name)} | {r['network_mean_s']:.2f} | {-r['network_fixc_pct']:+.1f}% | {r['weighted_delay_s']:.2f} | {r['via_204822_mean_s']:.2f} | {r['network_long_per_run']:.1f} | {r['not_inserted_per_run']:.1f} | {r['collisions_204820']}/{r.get('collisions_204822', 0)}/{r['collisions_total']} |")
    lines += ["", "조각 짝 비교(46조각, +면 앞쪽이 짧음)", "", "| 비교 | 도로망 [t95] | 앞선 조각 | 구간 [t95] | 204822 지나는 차 |", "|---|---|---:|---|---:|"]
    for key, p in report["pairs"].items():
        n_, s_ = p["network"], p["segment"]
        lines.append(f"| {key.replace('-', ' − ')} | {f(n_['mean'])} [{f(n_['t95'][0])}, {f(n_['t95'][1])}] | {n_['positive']}/{n_['n']} | {f(s_['mean'])} [{f(s_['t95'][0])}, {f(s_['t95'][1])}] | {f(p['via_204822']['mean'])} |")
    win = report["winner"]
    sh = report["table"][win]["shift"]
    lines += ["", f"| 시간대 | {win} − NR1 도로망 |", "|---|---:|"] + [f"| {k} | {f(v)} |" for k, v in report["bands"].items()]
    lines += ["", f"날짜별 {json.dumps({k: round(v, 2) for k, v in report['dates'].items()})}, 모델별 도로망 {report['table'][win]['per_model']}.",
              f"204822 조정(판당): 판단 지점 {sh.get('decision_points', 0):.1f}, 고를 수 있음 {sh.get('choices', 0):.1f}, 바꿈 {sh.get('shifted', 0):.1f}(" + ", ".join(f"{k} {v:.1f}" for k, v in sh.items() if k.startswith("shift_")) + f"), 받기 {sh.get('absorbed', 0):.1f}, 시간표 어긋남 합 {report['table'][win]['timetable_mismatch']}.",
              "", f"**읽기({win} − NR1 도로망): {report['reading']['word']}.** {report['reading']['next']}", "", "- 12개 지도 검증 2일 개발 평가다. 204822 라운드 1번(도로망 라벨, 실제 미래 하나), 석천사거리는 NR1, 이웃 10곳은 실제 신호."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 실행 전 점검
def check(n3_root: Path, netr1_root: Path, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """(1) 지문 (2) 새 자리 0초 = NN3MAP 경로(NR1) 같은 값 (3) 무작위 조정 판: 시간표 어긋남 0·받기 = 바꿈·규칙 변경 0
    (4) 자료 2판(지점 몇 개): 복원·입력 대조·굴림 실패 0 (5) 작은 학생 → 후보 1판 (6) stored(Colab)면 새 자리 0초 한 판이 NETR1 저장 NR1과 같다."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    report = {}
    # (2)(3) 같은 조각에서 NN3MAP 경로 · 새 자리 0초 · 무작위 조정
    rw = c["random_window"]
    base_jobs = eval_jobs(BASELINE, models, stacks, None, [rw], [cfg["screen_seed"]], work / "same", work / "same_work", "CHECK", labels)
    job = base_jobs[0]
    runs = {"nm": (nm.run_job, {**job, "target": str(work / "same" / "nm"), "work": str(work / "same_work" / "nm")}),
            "zero": (core.run_job, {**job, "target": str(work / "same" / "zero"), "work": str(work / "same_work" / "zero")}),
            "random": (core.run_job, {**job, "target": str(work / "same" / "random"), "work": str(work / "same_work" / "random"), "shift_random": 1, "shift_random_p": 0.5})}
    with n12.pool_of(3) as pool:
        futures = {k: pool.submit(fn, j) for k, (fn, j) in runs.items()}
        got = {k: f.result() for k, f in futures.items()}
    m = {k: w.read(Path(runs[k][1]["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    same = "nm" in m and "zero" in m and nm.same_values(m["nm"], m["zero"]) and m["nm"]["nn12"]["stats"].get("planned") == m["zero"]["nn12"]["stats"].get("planned") \
        and m["nm"]["nn12"]["stats"].get("student_changed") == m["zero"]["nn12"]["stats"].get("student_changed")
    rnd = m.get("random", {})
    rsh = (rnd.get("netr2") or {}).get("shift") or {}
    report["same_path"] = {"ok": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "zero_equals_nm": bool(same),
                           "network": {k: v["network"]["mean_delay_s"] for k, v in m.items()}, "zero_shift": (m.get("zero", {}).get("netr2") or {}).get("shift"),
                           "random_shift": rsh, "random_timetable": {k: rnd.get("nn12", {}).get("stats", {}).get(k) for k in ("timetable_checked", "timetable_mismatch")},
                           "random_rules_changed": sum(rnd.get("guard", {}).get("changed_by_rules", {}).values()) if rnd else None, "seconds": {k: v["seconds"] for k, v in got.items()}}
    # (4) 자료 2판
    by_sid = {r["sid"]: r for r in cfg["data_windows"]}
    rows = [by_sid[f"{d}_{int(h):02d}"] for d, h in c["data_windows"]]
    started = time.monotonic()
    code = collect(n3_root, netr1_root, cfg, work / "data", work / "data_work", 0, 1, workers, rows=rows, limit=int(c["points"]))
    report.update(data_code=code, data_seconds=time.monotonic() - started)
    if code == 0:
        runs_ = [w.read(work / "data" / "runs" / r["sid"] / "metrics.json")["netr2"] for r in rows]
        points = [p for r in rows for p in pt.read_points(work / "data" / "runs" / r["sid"])]
        rolls = [x for p in points for x in p["rollouts"].values() if x is not None]
        gains = []
        for p in points:
            if all(v is not None for v in p["rollouts"].values()):
                b = r1.label_cost(p["rollouts"]["0"]["marks"], "net", LABEL["mark"], LABEL["weight"])
                gains.append({s: round(b - r1.label_cost(v["marks"], "net", LABEL["mark"], LABEL["weight"]), 3) for s, v in p["rollouts"].items() if s != "0"})
        report.update(points=len(points), restore={"checked": sum(r["checked"] for r in runs_), "mismatched": sum(r["mismatched"] for r in runs_), "mismatched_by": {h: sum(int(r["mismatched_by"].get(h, 0)) for r in runs_) for h in ("0", "5", "300")},
                                                    "divergence": [r["divergence"] for r in runs_]},
                      rollout_failures=sum(r["rollout_failures"] for r in runs_), first_failure=next((r["first_failure"] for r in runs_ if r["first_failure"]), None), z_gap_max=max((x["z_gap"] for x in rolls), default=None),
                      absorbed_all=all(x["absorbed"] for x in rolls), rollout_seconds_mean=statistics.fmean(x["seconds"] for x in rolls) if rolls else None, main_seconds=[r["main_seconds"] for r in runs_],
                      counts=[r["counts"] for r in runs_], shift=[r["shift"] for r in runs_], state_mb_max=max(r["state_bytes_max"] for r in runs_) / 1e6, gains_thousand=gains,
                      options_by_green=Counter(f"g{p['g']}:{','.join(sorted(p['options'], key=int))}" for p in points), timetable_mismatch=sum(r["stats"].get("timetable_mismatch", 0) for r in runs_))
        small = {**cfg, "training": {**cfg["training"], "epochs_student": 2}}
        done = learn(work / "data", work / "students", small, workers, rows=rows)
        name = candidate_name("net", 0.20)
        jobs = eval_jobs(name, models, stacks, shift_students(work / "students", name, stacks), [c["screen_window"]], [cfg["screen_seed"]], work / "eval", work / "eval_work", "CHECK", labels)
        got = core.run_job({**jobs[0], "labels": labels})
        mm = w.read(Path(jobs[0]["target"]) / "metrics.json") if got["ok"] else {}
        report.update(students={"points": done["points"], "skipped": done["skipped"], "students": len(done["students"])},
                      candidate_run={"ok": got["ok"], "error": got.get("error"), "network_s": mm.get("network", {}).get("mean_delay_s"), "shift": (mm.get("netr2") or {}).get("shift"),
                                     "timetable_mismatch": mm.get("nn12", {}).get("stats", {}).get("timetable_mismatch"), "rules_changed": sum(mm.get("guard", {}).get("changed_by_rules", {}).values()) if mm else None, "seconds": got["seconds"]})
    if stored:
        rc = c["recheck"]
        nn12cfg = n12.config()
        jobs = [j for j in eval_jobs(BASELINE, models, stacks, None, nn12cfg["windows"], nn12cfg["seeds"], work / "recheck", work / "recheck_work", "CHECK", labels) if j["date"] == rc["window"][0] and j["hour"] == int(rc["window"][1]) and j["eval_seed"] == int(rc["seed"])]
        got = core.run_job({**jobs[0], "labels": labels})
        saved = w.read(baseline_paths(netr1_root, "final", cfg)[(f"{rc['window'][0]}_{int(rc['window'][1]):02d}", int(rc["seed"]))])
        mine = w.read(Path(jobs[0]["target"]) / "metrics.json") if got["ok"] else None
        report["recheck"] = {"ok": got["ok"], "same": bool(mine and nm.same_values(mine, saved) and mine["nn12"]["model_identity"] == saved["nn12"]["model_identity"]), "tag": jobs[0]["tag"],
                             "mine": mine and mine["network"]["mean_delay_s"], "stored": saved["network"]["mean_delay_s"]}
    rs = report.get("restore", {})
    sp = report["same_path"]
    ok = (sp["zero_equals_nm"] and all(sp["ok"].values()) and (sp["random_timetable"].get("timetable_mismatch") or 0) == 0 and (sp["random_shift"].get("shifted") or 0) > 0
          and sp["random_shift"].get("shifted", 0) - sp["random_shift"].get("absorbed", 0) <= 1 and (sp["random_rules_changed"] or 0) == 0
          and report["data_code"] == 0 and report.get("points", 0) > 0 and report.get("rollout_failures", 1) == 0 and rs.get("checked", 0) > 0 and rs.get("mismatched", 1) == 0
          and (report.get("z_gap_max") or 0.0) <= 1e-5 and report.get("absorbed_all") and report.get("candidate_run", {}).get("ok") and (report.get("candidate_run", {}).get("rules_changed") or 0) == 0
          and (report.get("candidate_run", {}).get("timetable_mismatch") or 0) == 0)
    if "recheck" in report:
        ok = ok and report["recheck"]["same"]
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
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("round")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "net12", "nn12", "joint2", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "round":
        return run_round(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr1), Path(args.net12), Path(args.nn12), Path(args.joint2), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
