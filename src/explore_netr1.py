"""[추가 탐색] NETR1 — 12개 지도 석천사거리 라운드 1, 도로망 라벨(사전 등록 results/explore/netr1_20261110/사전등록.md).

R3W(석천사거리 라운드 3 정책, 이웃 11곳 실제 신호)가 12개 지도 자료 11일을 운전하는 동안 표본 판단마다 허용 녹색을 모두 300초 굴려
'판단 하나의 도로망 지연 효과'를 라벨로 만든다 → 계획기 없는 학생(net·thru 라벨 × 비율 3·5·10%)을 R3W 위에 쌓는다 →
거르기 2일에서 상위 2개 → 검증 2일 46조각 × seed 5개에서 NET12A의 R3W와 짝 비교로 판정한다. 이웃은 모든 판에서 실제 신호다.
SUMO와 맞닿는 부품은 explore_netr1_core.py. 잠긴 파일·이전 실험 코드와 결과는 고치지 않고 가져다 쓴다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netr1.py make-config                                   (SUMO 없음: 조각 목록·설정 해시 고정)
  python src/explore_netr1.py check --n3 <Drive>/explore_nn3 --out <dir> --work /content/nr1c [--net12 <Drive>/explore_net12] --workers 8
  python src/explore_netr1.py round --n3 <Drive>/explore_nn3 --out <Drive>/explore_netr1 --work /content/nr1 --shard 0 --shards 4 --workers 8
  python src/explore_netr1.py judge --root <Drive>/explore_netr1 --net12 <Drive>/explore_net12 --nn12 <Drive>/explore_nn12 --joint2 <Drive>/explore_joint2 --out <Drive>/explore_netr1/judge
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_net12 as a12  # noqa: E402
import explore_netr1_core as core  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_nn3r2 as r2  # noqa: E402
import explore_nn3r3 as r3  # noqa: E402
import explore_nn3r4 as r4  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETR1_V1"
CONFIG = ROOT / "config/explore_netr1_v1.json"
PREREG = ROOT / "results/explore/netr1_20261110/사전등록.md"
SOURCES = ("src/explore_netr1.py", "src/explore_netr1_core.py", "config/explore_netr1_v1.json", "results/explore/netr1_20261110/사전등록.md", *a12.SOURCES)
SCREEN_DATES = ("20220820", "20220823")
DRIVER_SEEDS = (42, 43, 44)
ROLLOUT = {"salt": "NETR1_POINTS", "fraction": 0.35, "last_start_s": 3290, "horizon_s": 300, "marks": [60, 150, 300], "trace_main": [0, 5, 300], "check_mark": 0, "gap_mark": 300,
           "restore_check": {"tolerance": 1e-6, "min_points": 1000, "max_mismatch_rate": 0.08}, "max_failed_rollout_fraction": 0.02, "max_backlog_jobs": 400}
LABEL = {"mark": 300, "weight": 25.0}
LABELS = ("net", "thru")
SHARES = (0.03, 0.05, 0.10)
FINALISTS = 2
RULES = {"adopt_gain_s": 0.2}
SCREEN_SEED = 42
SCREEN_CLIP_S = 5.0          # 거르기 순위: 조각별 짝 이득을 ±5초로 자른 평균(확인 판정은 자르지 않음)
BASELINE = "R3W"
CHECK = {"data_windows": [["20220811", 8], ["20220812", 17]], "points": 6, "screen_window": ["20220823", 8], "recheck": {"window": ["20220813", 22], "seed": 42}}
REFERENCE_NAMES = ("FIXC", "P2", "E", "J2", "N5")


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def data_windows() -> list[dict]:
    """자료 11일 × 23시. 운전 모델은 순서대로 42·43·44, SUMO seed는 조각 이름의 해시."""
    rows = []
    for i, (date, hour) in enumerate(x for x in a12.train_windows() if x[0] not in SCREEN_DATES):
        sid = f"{date}_{int(hour):02d}"
        rows.append({"sid": sid, "date": date, "hour": int(hour), "driver_seed": DRIVER_SEEDS[i % len(DRIVER_SEEDS)], "eval_seed": ac.seed32("NETR1_SUMO", sid) % 100000 + 1000})
    return rows


def screen_windows() -> list[list]:
    return [[d, h] for d, h in a12.train_windows() if d in SCREEN_DATES]


def make_config() -> dict:
    nn12cfg = n12.config()
    rows, screen = data_windows(), screen_windows()
    dates = sorted({r["date"] for r in rows})
    if set(dates) & set(n12.DATES) or set(dates) & set(SCREEN_DATES) or len(screen) != 46:
        raise ValueError("자료·거르기·검증 날짜가 겹치거나 거르기 조각이 46개가 아닙니다.")
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 296·297절, results/explore/netr1_20261110/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "nn3r3_config_sha256": w.file_hash(r3.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "net12_config_sha256": w.file_hash(a12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "dates": {"data": dates, "screen": list(SCREEN_DATES), "validation": list(n12.DATES)},
           "data_windows": rows, "screen_windows": screen, "screen_seed": SCREEN_SEED, "screen_clip_s": SCREEN_CLIP_S, "rollout": ROLLOUT, "label": LABEL, "labels": list(LABELS), "shares": list(SHARES), "finalists": FINALISTS, "rules": RULES,
           "training": {**r4.config()["training"]}, "check": CHECK, "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리 라운드 1번(도로망 라벨), 이웃 11곳은 실제 신호."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows), "screen_windows": len(screen), "dates": dates}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETR1 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("nn3r3_config_sha256", r3.CONFIG), ("nn12_config_sha256", n12.CONFIG), ("net12_config_sha256", a12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETR1 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def drivers(n3_root: Path) -> tuple[dict, dict]:
    """R3W 난수별 N5 폴더·학생 목록(NET12A와 같은 해시 대조)."""
    return a12.drivers(Path(n3_root))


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
    """거르기 점수(R3W 대비 자른 짝 이득, 클수록 좋음)가 큰 순(같으면 비율이 작은 쪽, 그다음 이름)."""
    return sorted(scores, key=lambda n: (-round(scores[n], 9), parse_candidate(n)[1], n))[:count]


def clipped_gain(cand: dict[str, float], base: dict[str, float], clip_s: float) -> float:
    """조각별 짝 이득(R3W − 후보, 양수 = 후보가 짧음)을 ±clip_s로 자른 평균. 막힌 조각 하나가 거르기를 좌우하지 않게 한다."""
    if set(cand) != set(base):
        raise ValueError("짝 비교할 두 정책의 조각이 다릅니다.")
    return statistics.fmean(max(-clip_s, min(clip_s, base[k] - cand[k])) for k in base)


def candidate_stacks(students: Path, name: str, stacks: dict[int, list]) -> dict[int, list]:
    """후보 이름 → 난수별 [R3W 학생 3개, 이번 학생]."""
    label, share = parse_candidate(name)
    out = {}
    for seed, stack in stacks.items():
        folder = Path(students) / label / f"seed_{seed}"
        tau = w.read(folder / "manifest.json")["training"]["taus"][f"{share:.2f}"]
        out[int(seed)] = [*[[str(d), float(t)] for d, t in stack], [str(folder), float(tau)]]
    return out


# ----------------------------------------------------------------------------- 라벨(순수 계산)
def label_cost(marks: dict, label: str, mark: int, weight: float) -> float:
    cell = marks[str(int(mark))][label]
    return (float(cell["delay"]) + float(weight) * float(cell["residual"])) / nn.SCALE


def point_row(point: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """지점 하나 → 표. 복원 불일치·굴림 실패·석천사거리 안 충돌은 빼고, 형식이 틀리면 멈춘다. 비용은 라벨별 (녹색 4칸), 허용 밖은 nan."""
    if not point.get("restore_check", {}).get("ok"):
        return None, "restore_mismatch"
    x = np.asarray(point["x"], np.float32)
    if x.shape != (n3.INPUT_SIZE,) or not np.isfinite(x).all():
        raise ValueError(f"입력이 올바르지 않습니다: {point.get('state')}")
    allowed = sorted(int(a) for a in point["allowed"])
    if len(allowed) < 2 or int(point["executed"]) not in allowed or sorted(int(k) for k in point["rollouts"]) != allowed:
        raise ValueError(f"허용 녹색·실행 녹색·굴림 후보가 맞지 않습니다: {point.get('state')}")
    rolls = point["rollouts"]
    if any(r is None for r in rolls.values()):
        return None, "rollout_failed"
    if any(int(r["collisions_in_204820"]) for r in rolls.values()):
        return None, "collision_204820"
    costs = {}
    for label in cfg["labels"]:
        row = np.full(nn.GREENS, np.nan)
        for g, r in rolls.items():
            row[int(g)] = label_cost(r["marks"], label, cfg["label"]["mark"], cfg["label"]["weight"])
        costs[label] = row
    return {"x": x, "allowed": nn.mask_of(allowed), "base": int(point["executed"]), "state": str(point["state"]), "costs": costs}, None


def gains_of(costs: np.ndarray, base: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """같은 미래(하나) 짝 이득 = 기준 비용 − 후보 비용(천 차량·초). 미래가 하나라 표준오차는 0이다."""
    rows = np.arange(len(base))
    diff = costs[rows, base][:, None] - costs
    gains = np.where(allowed, np.nan_to_num(diff), 0.0)
    return gains, np.zeros_like(gains)


def heldout_score(best: np.ndarray, predicted: np.ndarray, base: np.ndarray, gains: np.ndarray, tau: float) -> dict:
    """날짜 보류 예측이 문턱 이상으로 고른 바꿈의 실제 이득(그 지점의 라벨, 천 차량·초)."""
    rows = np.arange(len(base))
    realized = gains[rows, best]
    chosen = predicted >= tau
    return {"changes": int(chosen.sum()), "share": float(chosen.mean()), "gain_per_change": float(realized[chosen].mean()) if chosen.any() else 0.0,
            "gain_per_decision": float(realized[chosen].sum() / len(base)), "win_rate": float((realized[chosen] > 0).mean()) if chosen.any() else 0.0}


# ----------------------------------------------------------------------------- 자료
def data_identity(models: dict, stacks: dict, seed: int) -> str:
    return r2.data_identity(models[seed], stacks[seed])


def finished_data(target: Path, code: str, identity: str) -> dict | None:
    """끝난 자료 판이면 metrics를 돌려준다. 다른 코드·모델의 결과가 있으면 멈춘다(섞이지 않게)."""
    path = Path(target) / "metrics.json"
    if not path.exists():
        return None
    m = w.read(path)
    rec = m.get("netr1", {})
    if rec.get("code") != code or rec.get("identity") != identity or rec.get("role") != "data":
        raise ValueError(f"이미 있는 자료 판이 지금 코드·모델과 다릅니다: {path}")
    pt.read_points(target)
    return m


def write_status(path: Path, **values) -> None:
    s2e._write(path, {**values, "updated_unix": time.time()})


def restore_totals(out: Path) -> tuple[int, int]:
    checked = mismatched = 0
    for path in sorted((Path(out) / "status").glob("data_shard*.json")):
        s = w.read(path)
        checked += int(s.get("restore_checked", 0))
        mismatched += int(s.get("restore_mismatched", 0))
    return checked, mismatched


def collect(n3_root: Path, cfg: dict, out: Path, work: Path, shard: int, shards: int, workers: int, *, rows: list[dict] | None = None, limit: int | None = None, executor=None) -> int:
    """자료 판: 이 런타임 몫의 조각을 차례로 돌리고(본 판은 이 프로세스, 굴림은 작업자), 끝난 판은 건너뛴다."""
    out, work = Path(out), Path(work)
    r = cfg["rollout"]
    models, stacks = drivers(n3_root)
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
        write_status(status_path, done=done, total=len(mine), failed=failed, restore_checked=checked, restore_mismatched=mismatched, inflight=[i["row"]["sid"] for i in inflight], stopped_by_restore_rule=stopped, final=final)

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
                m["netr1"] = {"code": code, "role": "data", "sid": row["sid"], "driver_seed": row["driver_seed"], "identity": item["identity"], "points": len(col.points), "main_seconds": item["main_seconds"], "stats": item["stats"], **rc}
                w.write(target / "metrics.json", m)
                checked += rc["checked"]
                mismatched += rc["mismatched"]
                ref.stamp(f"자료 {row['sid']}: 도로망 {m['network']['mean_delay_s']:.2f}초, 지점 {len(col.points)}개, 불러온 순간 불일치 {rc['mismatched']}/{rc['checked']}(300초 갈라짐 {rc['mismatched_by'].get('300')}, 비용 차이 평균 {rc['divergence']['net_delay_gap_abs_mean']}), 굴림 실패 {rc['rollout_failures']}, {(rc['rollout_cpu_seconds'] + item['main_seconds']) / 3600:.2f} CPU-시간")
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
                checked += got["netr1"]["checked"]
                mismatched += got["netr1"]["mismatched"]
                continue
            while backlog() > int(r["max_backlog_jobs"]):
                wait_some()
                harvest()
            total_checked, total_mismatched = restore_totals(out)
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
                dirty = [k for k in ("collisions_in_204820",) if metrics.get(k)]
                if dirty:
                    ref.stamp(f"자료 본 판 {row['sid']}: 석천사거리 안 충돌 {metrics.get('collisions_in_204820')}건(기록만, 그 판 지점은 굴림의 충돌 기준으로 거른다)")
                inflight.append({"row": row, "identity": identity, "collector": collector, "metrics": metrics, "stats": extra["stats"], "main_seconds": time.monotonic() - began})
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
    """끝난 자료 전체를 표로 읽는다. 지점이 왜 빠졌는지 센다."""
    data = Path(data)
    code = code_fingerprint()
    out, skipped, runs = [], Counter(), []
    for row in rows if rows is not None else cfg["data_windows"]:
        target = data / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        rec = m.get("netr1", {})
        if rec.get("code") != code or rec.get("role") != "data" or rec.get("sid") != row["sid"]:
            raise ValueError(f"자료의 코드·조각이 설정과 다릅니다: {row['sid']}")
        runs.append({"sid": row["sid"], "driver": rec["driver_seed"], "points": rec["points"], "checked": rec["checked"], "mismatched": rec["mismatched"], "mismatched_by": rec["mismatched_by"], "divergence": rec["divergence"],
                     "cpu_seconds": rec["rollout_cpu_seconds"] + rec["main_seconds"], "points_sha256": m["points_sha256"], "network_s": m["network"]["mean_delay_s"]})
        for point in pt.read_points(target):
            got, reason = point_row(point, cfg)
            if got is None:
                skipped[reason] += 1
                continue
            out.append({**got, "date": row["date"], "hour": int(row["hour"]), "driver": int(rec["driver_seed"])})
    if not out:
        raise ValueError("쓸 지점이 없습니다.")
    return {"x": np.stack([r["x"] for r in out]).astype(np.float32), "allowed": np.stack([r["allowed"] for r in out]), "base": np.asarray([r["base"] for r in out], np.int64), "dates": np.asarray([r["date"] for r in out]),
            "hours": np.asarray([r["hour"] for r in out]), "drivers": np.asarray([r["driver"] for r in out]), "states": [r["state"] for r in out],
            "costs": {lab: np.stack([r["costs"][lab] for r in out]) for lab in cfg["labels"]}, "skipped": dict(skipped), "runs": runs, "fingerprint": w.digest({"runs": [[r["sid"], r["points_sha256"]] for r in runs]})}


# ----------------------------------------------------------------------------- 학생
def _student_task(args: tuple) -> dict:
    """라벨 하나 × 난수 하나: 날짜 보류 예측 → 문턱·보류 채점 → 모든 자료로 배포 학생."""
    d, label, seed, folder, st, shares = args
    torch.set_num_threads(1)
    started = time.monotonic()
    x, base, allowed, dates = d["x"], d["base"], d["allowed"], d["dates"]
    gains, se = gains_of(d["costs"][label], base, allowed)
    predicted, best = np.zeros(len(x)), np.zeros(len(x), np.int64)
    for date in sorted(set(dates.tolist())):
        held = dates == date
        fold = nn.fit_gain(x[~held], base[~held], gains[~held], se[~held], allowed[~held], seed, int(st["epochs_student"]), st)
        best[held], predicted[held] = nn.predicted_best(fold, x[held], base[held], allowed[held])
    taus = {f"{s:.2f}": float(np.quantile(predicted, 1.0 - float(s))) for s in shares}
    scores = {k: heldout_score(best, predicted, base, gains, t) for k, t in taus.items()}
    net = nn.fit_gain(x, base, gains, se, allowed, seed, int(st["epochs_student"]), st)
    full = nn.predicted_best(net, x, base, allowed)[1]
    mask = allowed.copy()
    mask[np.arange(len(base)), base] = False
    info = {"label": label, "taus": taus, "scores": scores, "share_in_sample": {k: float((full >= t).mean()) for k, t in taus.items()}, "points": int(len(x)),
            "best_gain_positive_share": float((np.where(mask, gains, -np.inf).max(axis=1) > 0).mean()), "mean_abs_gain": float(np.abs(gains[mask]).mean()), "seconds": time.monotonic() - started}
    meta = {"kind": nn.KIND_GAIN, "world": n3.WORLD, "candidate": label, "seed": int(seed), "input_size": n3.INPUT_SIZE, "network": list(st["network"]), "dataset_fingerprint": d["fingerprint"],
            "config_sha256": w.file_hash(CONFIG), "source_sha256": w.file_hash(ROOT / "src/explore_netr1.py"), "tau": taus[f"{0.05:.2f}"], "label_mark": int(LABEL["mark"]), "label_end_weight": float(LABEL["weight"]), "label": label, "training": info}
    sha = nn.save_model(Path(folder), net, meta)
    return {"seed": int(seed), "label": label, "model_sha256": sha, **info}


def learn(data: Path, out: Path, cfg: dict, workers: int, *, rows: list[dict] | None = None) -> dict:
    """라벨 2개 × 난수 3개의 학생을 만든다. 이미 있으면 같은 자료인지 보고 건너뛴다."""
    d = load_points(data, cfg, rows)
    st = cfg["training"]
    out = Path(out)
    payload = {k: d[k] for k in ("x", "base", "allowed", "dates", "costs", "fingerprint")}
    tasks, done = [], []
    for label in cfg["labels"]:
        for seed in st["seeds"]:
            folder = out / label / f"seed_{seed}"
            if (folder / "manifest.json").exists():
                manifest = w.read(folder / "manifest.json")
                if manifest.get("dataset_fingerprint") != d["fingerprint"]:
                    raise ValueError(f"이미 있는 학생이 다른 자료로 학습됐습니다: {folder}")
                done.append({"seed": int(seed), "label": label, "model_sha256": nn.model_identity(folder), **manifest["training"]})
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
def eval_jobs(name: str, models: dict, stacks: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    """NN3MAP 실행 경로(nm.run_job)로 도는 평가 판. 조각·seed·모델 돌려 쓰기는 NN12의 N5와 같다."""
    nn12cfg = n12.config()
    cfg = {**nn12cfg, "windows": [list(x) for x in windows], "seeds": [int(s) for s in seeds]}
    jobs = []
    for job in n12.plan_jobs("N5", cfg, Path(out) / name, Path(work) / name, models=Path("unused")):
        seed = int(job["model_seed"])
        if nn.model_identity(models[seed]) != job["model_identity"]:
            raise ValueError("N5 모델이 NN12에 고정한 것과 다릅니다.")
        stack = stacks[seed]
        jobs.append({**job, "name": name, "save_inputs": False, "model_dir": str(models[seed]), "stack": [[str(d), float(t)] for d, t in stack], "n5_identity": job["model_identity"],
                     "model_identity": r2.data_identity(models[seed], stack), "labels": labels, "code": code})
    return jobs


def stage_status(out: Path, stage: str, shard: int) -> Path:
    return Path(out) / "status" / f"{stage}_shard{shard}.json"


def run_stage(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int, *, worker=None) -> bool:
    """이 런타임 몫(번호 % 런타임 수)을 돌린다. 끝난 판은 건너뛴다."""
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    path = stage_status(out, stage, shard)
    todo = [j for j in mine if not n12.finished(j, j["code"])]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    failed = []
    if todo:
        worker = worker or nm.run_job
        if worker is nm.run_job:
            n12.prepare_caches()
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(worker, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                if not r["ok"]:
                    failed.append(r)
                    w.write(Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json"), r)
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판. 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    write_status(path, jobs=len(mine), done=True)
    return True


def wait_for(paths: list[Path], label: str, every_s: float = 60.0) -> None:
    n3.wait_for([Path(p) for p in paths], label, every_s)


def screen_jobs(cfg: dict, models: dict, stacks: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    windows, seeds = cfg["screen_windows"], [cfg["screen_seed"]]
    jobs = eval_jobs(BASELINE, models, stacks, windows, seeds, Path(out) / "screen", work, code, labels)
    for name in candidates(cfg):
        jobs += eval_jobs(name, models, candidate_stacks(students, name, stacks), windows, seeds, Path(out) / "screen", work, code, labels)
    return jobs


def screen_rows(cfg: dict, root: Path, names: list[str]) -> dict[str, dict]:
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    return {name: n12.read_many(n12.policy_paths(name, sc, Path(root) / "screen")) for name in names}


def selection(cfg: dict, root: Path) -> dict:
    names = candidates(cfg)
    rows = screen_rows(cfg, root, [BASELINE, *names])
    expected = len(cfg["screen_windows"])
    missing = {k: expected - len(v) for k, v in rows.items() if len(v) != expected}
    if missing:
        raise FileNotFoundError(f"거르기 판이 덜 끝났습니다: {missing}")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    means = {k: statistics.fmean(v.values()) for k, v in net.items()}
    scores = {n: clipped_gain(net[n], net[BASELINE], float(cfg["screen_clip_s"])) for n in names}
    best = finalists(scores, int(cfg["finalists"]))
    return {"means": means, "scores": scores, "finalists": best, "gain_vs_r3w": {n: n12.paired(net[n], net[BASELINE]) for n in names}}


def final_jobs(cfg: dict, names: list[str], models: dict, stacks: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    jobs = []
    ev = cfg["evaluation"]
    for name in names:
        jobs += eval_jobs(name, models, candidate_stacks(students, name, stacks), ev["windows"], ev["seeds"], Path(out) / "final", work, code, labels)
    return jobs


def run_round(n3_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    """자료 → 학생 → 거르기 → 확인. 런타임 사이는 Drive의 상태 파일로 맞춘다. 다시 실행하면 끝난 부분은 건너뛴다."""
    n3_root, out, work = Path(n3_root), Path(out), Path(work)
    if shard != 0:
        wait_for([out / "experiment.json"], "실험 지문", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    n12.prepare_caches()
    code = collect(n3_root, cfg, out / "data", work / "data", shard, shards, workers)
    if code:
        return code
    write_status(stage_status(out, "data", shard), done=True)
    wait_for([stage_status(out, "data", s) for s in range(shards)], "자료", every_s)
    students = out / "students"
    if shard == 0:
        learn(out / "data", students, cfg, workers)
    wait_for([students / "done.json"], "학생", every_s)
    models, stacks = drivers(n3_root)
    labels = n12.config()["neighbor_labels"]
    fp_ = code_fingerprint()
    if not run_stage("screen", screen_jobs(cfg, models, stacks, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    wait_for([stage_status(out, "screen", s) for s in range(shards)], "거르기", every_s)
    chosen = selection(cfg, out)
    ref.stamp(f"거르기 끝. 도로망 평균 {json.dumps({k: round(v, 3) for k, v in chosen['means'].items()}, ensure_ascii=False)} → 확인 후보 {chosen['finalists']}")
    if not run_stage("final", final_jobs(cfg, chosen["finalists"], models, stacks, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임의 확인 끝. 모든 런타임이 끝나면 NETR1_judge를 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def e_paths(nn12cfg: dict, joint2: Path) -> dict:
    out = {}
    for date, hour in nn12cfg["windows"]:
        window = f"{date}_{int(hour):02d}"
        for seed in nn12cfg["seeds"]:
            out[(window, seed)] = Path(joint2) / n12.EVALUATION_FP / "windows" / window / f"e_eval{seed}" / "metrics.json"
    return out


def reading_of(pair: dict, rules: dict) -> dict:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if gain >= float(rules["adopt_gain_s"]) and low > 0:
        word, nxt = "채택", "이 정책을 새 출발점으로 2단계(204822를 같은 라운드 방식으로 추가)를 준비한다."
    elif low > 0:
        word, nxt = "작은 효과(채택 기준 미달)", "효과는 있으나 +0.2초 미만이다. 자료를 늘린 라운드 2와 2단계 중 사용자와 정한다."
    elif high < 0:
        word, nxt = "나빠짐", "원인을 진단하고 멈춘다."
    else:
        word, nxt = "구분 안 됨", "라벨·자료 크기·문턱을 진단하고(학생 날짜 보류 점수, net·thru 차이) 사용자와 정한다."
    return {"word": word, "adopted": word == "채택", "next": nxt}


def collect_report(root: Path, net12_root: Path, nn12_root: Path, joint2: Path, cfg: dict) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT}
    done = root / "students" / "done.json"
    if not done.exists():
        return {**report, "status": "before_students"}
    summary = w.read(done)
    runs = summary["runs"]
    report["data"] = {"runs": len(runs), "points": summary["points"], "skipped": summary["skipped"], "restore_checked": sum(r["checked"] for r in runs), "restore_mismatched": sum(r["mismatched"] for r in runs),
                      "diverged_300s": sum(int(r["mismatched_by"].get("300", 0)) for r in runs), "diverged_5s": sum(int(r["mismatched_by"].get("5", 0)) for r in runs),
                      "net_delay_gap_abs_mean": statistics.fmean(r["divergence"]["net_delay_gap_abs_mean"] for r in runs if r["divergence"]["net_delay_gap_abs_mean"] is not None) if any(r["divergence"]["net_delay_gap_abs_mean"] is not None for r in runs) else None, "cpu_hours": sum(r["cpu_seconds"] for r in runs) / 3600, "data_network_s": statistics.fmean(r["network_s"] for r in runs)}
    report["students"] = {f"{s['label']}_{s['seed']}": {k: s[k] for k in ("taus", "scores", "share_in_sample", "best_gain_positive_share", "mean_abs_gain")} for s in summary["students"]}
    try:
        chosen = selection(cfg, root)
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    report["screen"] = {"means": chosen["means"], "scores": chosen["scores"], "gain_vs_r3w": chosen["gain_vs_r3w"], "finalists": chosen["finalists"]}
    nn12cfg = n12.config()
    expected = len(nn12cfg["windows"]) * len(nn12cfg["seeds"])
    data = {name: n12.read_many(n12.policy_paths(name, nn12cfg, root / "final")) for name in chosen["finalists"]}
    missing = {k: expected - len(v) for k, v in data.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    data[BASELINE] = n12.read_many(n12.policy_paths(BASELINE, nn12cfg, Path(net12_root)))
    data["FIXC"] = n12.read_many(n12.reference_paths("FIXC", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["P2"] = n12.read_many(n12.reference_paths("P2", nn12cfg, joint2, Path("unused"), Path("unused")))
    data["E"] = n12.read_many(e_paths(nn12cfg, joint2))
    data["J2"] = n12.read_many(a12.j2_paths(nn12cfg, joint2))
    data["N5"] = n12.read_many(n12.policy_paths("N5", nn12cfg, Path(nn12_root)))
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
    order = ("FIXC", "P2", "E", "J2", "N5", BASELINE, *chosen["finalists"])
    table = {}
    for name in order:
        rows = list(data[name].values())
        row = n12.summary_row("FIXC", data[name], fixed, nn12cfg)
        row["network_fixc_pct"] = 100.0 * (fixed_net - row["network_mean_s"]) / fixed_net
        if name in (BASELINE, *chosen["finalists"]):
            stats = [m["nn12"]["stats"] for m in rows]
            planned = sum(s.get("planned", 0) for s in stats)
            row.update(decisions_per_run=planned / len(rows), student_changed_share=sum(s.get("student_changed", 0) for s in stats) / max(planned, 1),
                       timetable_mismatch=sum(s.get("timetable_mismatch", 0) for s in stats), seconds_per_run=statistics.fmean(m["nn12"]["job_seconds"] for m in rows),
                       per_model={str(s): statistics.fmean(n12.network(m) for m in rows if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in rows})})
        table[name] = row
    seg = {name: n12.per_window(data[name], n12.segment) for name in order}
    net = {name: n12.per_window(data[name], n12.network) for name in order}
    via = {name: n12.per_window(data[name], lambda m: m["via_204822"]["mean_delay_s"]) for name in order}
    pairs = {}
    for cand in chosen["finalists"]:
        for other in (BASELINE, "FIXC", "E", "J2", "N5"):
            pairs[f"{cand}-{other}"] = {"network": n12.paired(net[cand], net[other]), "segment": n12.paired(seg[cand], seg[other]), "via_204822": n12.paired(via[cand], via[other])}
    pairs[f"{BASELINE}-FIXC"] = {"network": n12.paired(net[BASELINE], net["FIXC"]), "segment": n12.paired(seg[BASELINE], seg["FIXC"]), "via_204822": n12.paired(via[BASELINE], via["FIXC"])}
    winner = min(chosen["finalists"], key=lambda n: (round(table[n]["network_mean_s"], 9), parse_candidate(n)[1], n))
    main = pairs[f"{winner}-{BASELINE}"]["network"]
    bands = {label: statistics.fmean(net[BASELINE][x] - net[winner][x] for x in net[BASELINE] if int(x.split("_")[1]) in hours) for label, hours in n12.BANDS.items()}
    dates = {d: statistics.fmean(net[BASELINE][x] - net[winner][x] for x in net[BASELINE] if x.startswith(d)) for d in n12.DATES}
    return {**report, "status": "done", "table": table, "pairs": pairs, "winner": winner, "bands": bands, "dates": dates, "reading": reading_of(main, cfg["rules"]), "updated_unix": time.time()}


NAMES = {"FIXC": "보정 고정신호(12곳)", "P2": "P2(석천사거리만 예측 제어)", "E": "E(석천사거리 예측 제어 + 204822 앞 대기 셈)", "J2": "J2(석천사거리+204822 예측 제어)", "N5": "N5(석천사거리 흉내)", BASELINE: "R3W(석천사거리 라운드 3 정책)"}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETR1 — 아직 끝나지 않았습니다\n\n상태: {report.get('status')}, 남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    d = report["data"]
    lines = ["# NETR1 — 12개 지도 석천사거리 라운드 1, 도로망 라벨(검증 2일 46조각 × seed 5개)", "",
             f"자료 {d['runs']}판, 지점 {d['points']}개(제외 {d['skipped']}), 불러온 순간 불일치 {d['restore_mismatched']}/{d['restore_checked']}, 본 판과 갈라진 지점 5초 {d['diverged_5s']}·300초 {d['diverged_300s']}(300초 도로망 비용 차이 평균 {d['net_delay_gap_abs_mean']} 차량·초), {d['cpu_hours']:.1f} CPU-시간.", "",
             "거르기(거르기 2일 46조각 × seed 42, 도로망 지연, +면 후보가 R3W보다 짧음, 순위는 ±5초로 자른 짝 이득)", "", "| 정책 | 도로망 | 후보 − R3W [t95] | 자른 짝 이득 |", "|---|---:|---|---:|"]
    sc = report["screen"]

    def with_ci(g: dict | None) -> str:
        return "" if g is None else f"{f(g['mean'])} [{f(g['t95'][0])}, {f(g['t95'][1])}]"
    for name, mean in sorted(sc["means"].items(), key=lambda kv: kv[1]):
        mark = " (확인)" if name in sc["finalists"] else ""
        score = sc["scores"].get(name)
        lines.append(f"| {name}{mark} | {mean:.2f} | {with_ci(sc['gain_vs_r3w'].get(name))} | {'' if score is None else f(score)} |")
    lines += ["", "확인(검증 2일)", "", "| 제어 | 도로망 지연 | 고정신호 대비 | 구간 지연 | 204822 지나는 차 | 300초 초과(판당) | 못 들어온 차(판당) | 충돌(석천/전체) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["table"].items():
        lines.append(f"| {NAMES.get(name, name)} | {r['network_mean_s']:.2f} | {-r['network_fixc_pct']:+.1f}% | {r['weighted_delay_s']:.2f} | {r['via_204822_mean_s']:.2f} | {r['network_long_per_run']:.1f} | {r['not_inserted_per_run']:.1f} | {r['collisions_204820']}/{r['collisions_total']} |")
    lines += ["", "조각 짝 비교(46조각, +면 앞쪽이 짧음)", "", "| 비교 | 도로망 [t95] | 앞선 조각 | 구간 [t95] | 204822 지나는 차 |", "|---|---|---:|---|---:|"]
    for key, p in report["pairs"].items():
        n_, s_ = p["network"], p["segment"]
        lines.append(f"| {key.replace('-', ' − ')} | {f(n_['mean'])} [{f(n_['t95'][0])}, {f(n_['t95'][1])}] | {n_['positive']}/{n_['n']} | {f(s_['mean'])} [{f(s_['t95'][0])}, {f(s_['t95'][1])}] | {f(p['via_204822']['mean'])} |")
    win = report["winner"]
    lines += ["", f"| 시간대 | {win} − R3W 도로망 |", "|---|---:|"] + [f"| {k} | {f(v)} |" for k, v in report["bands"].items()]
    lines += ["", f"날짜별 {json.dumps({k: round(v, 2) for k, v in report['dates'].items()})}, 학생이 바꾼 판단 비율 {report['table'][win]['student_changed_share']:.3f}(R3W {report['table']['R3W']['student_changed_share']:.3f}), 모델별 도로망 {report['table'][win]['per_model']}.",
              "", f"**읽기({win} − R3W 도로망): {report['reading']['word']}.** {report['reading']['next']}", "", "- 12개 지도 검증 2일 개발 평가다. 석천사거리 라운드 1번(도로망 라벨, 실제 미래 하나), 이웃 11곳은 실제 신호."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 실행 전 점검
def check(n3_root: Path, out: Path, work: Path, workers: int, cfg: dict, net12_root: Path | None = None) -> dict:
    """(1) 지문이 NN12와 같다 (2) 자료 2판(지점 몇 개): 복원(5·300초 표)·입력 대조·굴림 실패 0 (3) 그 자료로 학생 → 후보 1판(거르기 조각)
    (4) net12_root가 있으면(Colab) R3W 한 판이 NET12A 저장 값과 같다. 12개 지도는 맥과 Colab의 값이 달라 (4)는 Colab에서만 한다."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    by_sid = {r["sid"]: r for r in cfg["data_windows"]}
    rows = [by_sid[f"{d}_{int(h):02d}"] for d, h in c["data_windows"]]
    started = time.monotonic()
    code = collect(n3_root, cfg, work / "data", work / "data_work", 0, 1, workers, rows=rows, limit=int(c["points"]))
    data_s = time.monotonic() - started
    report = {"data_code": code, "data_seconds": data_s}
    if code == 0:
        runs = [w.read(work / "data" / "runs" / r["sid"] / "metrics.json")["netr1"] for r in rows]
        points = [p for r in rows for p in pt.read_points(work / "data" / "runs" / r["sid"])]
        rolls = [x for p in points for x in p["rollouts"].values() if x is not None]
        gaps = []
        for p in points:
            if all(v is not None for v in p["rollouts"].values()):
                base = label_cost(p["rollouts"][str(p["executed"])]["marks"], "net", LABEL["mark"], LABEL["weight"])
                gaps.append(max(base - label_cost(v["marks"], "net", LABEL["mark"], LABEL["weight"]) for g, v in p["rollouts"].items() if int(g) != p["executed"]))
        report.update(points=len(points), restore={"checked": sum(r["checked"] for r in runs), "mismatched": sum(r["mismatched"] for r in runs), "mismatched_by": {h: sum(int(r["mismatched_by"].get(h, 0)) for r in runs) for h in ("0", "5", "300")}, "divergence": [r["divergence"] for r in runs]},
                      rollout_failures=sum(r["rollout_failures"] for r in runs), first_failure=next((r["first_failure"] for r in runs if r["first_failure"]), None), x_gap_max=max((x["x_gap"] for x in rolls), default=None),
                      rollout_seconds_mean=statistics.fmean(x["seconds"] for x in rolls) if rolls else None, main_seconds=[r["main_seconds"] for r in runs], counts=[r["counts"] for r in runs],
                      state_mb_max=max(r["state_bytes_max"] for r in runs) / 1e6, best_gain_thousand=[round(g, 3) for g in gaps], timetable_mismatch=sum(r["stats"].get("timetable_mismatch", 0) for r in runs),
                      planner_free=True)
        small = {**cfg, "training": {**cfg["training"], "epochs_student": 2}}
        done = learn(work / "data", work / "students", small, workers, rows=rows)
        models, stacks = drivers(n3_root)
        labels = n12.config()["neighbor_labels"]
        name = candidate_name("net", 0.10)
        jobs = eval_jobs(name, models, candidate_stacks(work / "students", name, stacks), [c["screen_window"]], [cfg["screen_seed"]], work / "eval", work / "eval_work", "CHECK", labels)
        got = nm.run_job({**jobs[0], "labels": labels})
        m = w.read(Path(jobs[0]["target"]) / "metrics.json") if got["ok"] else {}
        report.update(students={"points": done["points"], "skipped": done["skipped"], "students": len(done["students"])},
                      candidate_run={"ok": got["ok"], "error": got.get("error"), "network_s": m.get("network", {}).get("mean_delay_s"), "planned": m.get("nn12", {}).get("stats", {}).get("planned"),
                                     "student_changed": m.get("nn12", {}).get("stats", {}).get("student_changed"), "rules_changed": sum(m.get("guard", {}).get("changed_by_rules", {}).values()) if m else None, "seconds": got["seconds"]})
    if net12_root is not None:
        rc = c["recheck"]
        models, stacks = drivers(n3_root)
        labels = n12.config()["neighbor_labels"]
        nn12cfg = n12.config()
        jobs = [j for j in eval_jobs(BASELINE, models, stacks, nn12cfg["windows"], nn12cfg["seeds"], work / "recheck", work / "recheck_work", "CHECK", labels) if j["date"] == rc["window"][0] and j["hour"] == int(rc["window"][1]) and j["eval_seed"] == int(rc["seed"])]
        got = nm.run_job({**jobs[0], "labels": labels})
        stored = w.read(Path(net12_root) / BASELINE / "runs" / jobs[0]["tag"] / "metrics.json")
        mine = w.read(Path(jobs[0]["target"]) / "metrics.json") if got["ok"] else None
        report["recheck"] = {"ok": got["ok"], "same": bool(mine and nm.same_values(mine, stored) and mine["nn12"]["model_identity"] == stored["nn12"]["model_identity"]), "tag": jobs[0]["tag"],
                             "mine": mine and mine["network"]["mean_delay_s"], "stored": stored["network"]["mean_delay_s"]}
    rs = report.get("restore", {})
    ok = (report["data_code"] == 0 and report.get("points", 0) > 0 and report.get("rollout_failures", 1) == 0 and rs.get("checked", 0) > 0 and rs.get("mismatched", 1) == 0
          and (report.get("x_gap_max") or 0.0) <= 1e-5 and report.get("candidate_run", {}).get("ok") and (report.get("candidate_run", {}).get("rules_changed") or 0) == 0)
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
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--net12")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("round")
    for name in ("n3", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "net12", "nn12", "joint2", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.out), Path(args.work), args.workers, cfg, Path(args.net12) if args.net12 else None)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "round":
        return run_round(Path(args.n3), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.net12), Path(args.nn12), Path(args.joint2), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
