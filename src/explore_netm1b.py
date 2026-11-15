"""[추가 탐색] NETM1B — 방법 1 마지막 단계: 흉내 정책(IM) 위 되돌려 굴리기 라운드 1(사전 등록 results/explore/netm1b_20261115/사전등록.md).

IM(석천사거리 NR1 + NETM1A 흉내 학생 3곳)이 운전하는 동안 3곳 판단 지점마다 허용 조정을 모두 300초 굴리고(굴림 중에도 IM이 계속 운전),
도로망 라벨로 곳마다 'IM 선택 대비 이득' 학생을 배운다. 실행 때는 IM이 고른 조정보다 예측 이득이 문턱 이상인 다른 조정이 있을 때만 바꾼다.
단계: 점검 → 자료 → 학생 → 거르기 → 확인 → 판정(IM 저장 판과 짝 비교). 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_netm1b.py make-config --netm1 <Drive>/explore_netm1
  python src/explore_netm1b.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --netm1 <Drive>/explore_netm1 --out <dir> --work <dir> [--stored] --workers 8
  python src/explore_netm1b.py round --n3 <…> --netr1 <…> --netm1 <…> --out <Drive>/explore_netm1b --work /content/nm1b --shard 0 --shards 4 --workers 8
  python src/explore_netm1b.py judge --root <…> --netr1 <…> --netm1 <…> --netp1 <Drive>/explore_netp1 --out <…/judge>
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
import explore_netm1 as m1  # noqa: E402
import explore_netm1b_core as core  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETM1B_V1"
CONFIG = ROOT / "config/explore_netm1b_v1.json"
PREREG = ROOT / "results/explore/netm1b_20261115/사전등록.md"
SOURCES = ("src/explore_netm1b.py", "src/explore_netm1b_core.py", "config/explore_netm1b_v1.json", "results/explore/netm1b_20261115/사전등록.md", *m1.SOURCES)
TARGETS, SHORT = core.TARGETS, core.SHORT
ROLLOUT = {"salt": "NETM1B_POINTS", "fraction": 1.0, "last_start_s": 3290, "horizon_s": 300, "marks": [60, 150, 300], "trace_main": [0, 5, 300], "check_mark": 0, "gap_mark": 300,
           "restore_check": {"tolerance": 1e-6, "min_points": 1000, "max_mismatch_rate": 0.08}, "max_failed_rollout_fraction": 0.02, "max_backlog_jobs": 400}
LABEL = {"mark": 300, "weight": 25.0}
LABELS = ("net", "via")
SHARES = (0.05, 0.10, 0.20)
FINALISTS = 2
RULES = {"adopt_gain_s": 0.2}
GRIDLOCK = {"not_inserted_at_least": 20, "unstable_window": "20220928_08"}      # 막힌 판(기록), 흔들리는 조각(270절, 참고값만)
BASELINE = "IM"
CHECK = {"same_window": ["20220928", 8], "seed": 42, "data_windows": [["20220811", 8], ["20220812", 17]], "points_per_target": 3, "screen_window": ["20220823", 8]}
EARLIER: tuple[str, ...] = ()


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def im_record(netm1_root: Path) -> dict:
    """NETM1A 판정이 끝났고 흉내 학생 9개(곳 3 × 난수 3)의 해시가 판정 기록과 같아야 한다."""
    root = Path(netm1_root)
    judge = w.read(root / "judge" / "judge.json")
    if judge.get("experiment") != m1.EXPERIMENT or judge.get("status") != "done":
        raise ValueError("NETM1A 판정이 끝나지 않았습니다.")
    done = w.read(root / "students" / "done.json")
    out: dict[str, dict[str, str]] = {}
    for s in done["students"]:
        folder = root / "students" / SHORT[s["tls"]] / f"seed_{s['seed']}"
        if w.file_hash(folder / "model.pt") != s["model_sha256"]:
            raise ValueError(f"흉내 학생 파일 해시가 기록과 다릅니다: {folder}")
        out.setdefault(s["tls"], {})[str(s["seed"])] = s["model_sha256"]
    if sorted(out) != sorted(TARGETS) or any(sorted(v) != ["42", "43", "44"] for v in out.values()):
        raise ValueError("흉내 학생이 곳 3 × 난수 3이 아닙니다.")
    return {"students": out, "netm1a_reading": judge["reading"], "netm1a_pairs": {k: v["network"] for k, v in judge["pairs"].items()}}


def make_config(netm1_root: Path) -> dict:
    nn12cfg = n12.config()
    rows, screen = x2.data_windows(), r1.screen_windows()
    if rows != m1.config()["data_windows"] or screen != m1.config()["screen_windows"]:
        raise ValueError("자료·거르기 조각이 NETM1A와 다릅니다.")
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 313~315절, results/explore/netm1b_20261115/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netm1_config_sha256": w.file_hash(m1.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "targets": list(TARGETS), "nr1": x2.NR1, "im": im_record(netm1_root),
           "data_windows": rows, "screen_windows": screen, "screen_seed": r1.SCREEN_SEED, "screen_clip_s": r1.SCREEN_CLIP_S, "rollout": ROLLOUT, "label": LABEL, "labels": list(LABELS), "shares": list(SHARES),
           "finalists": FINALISTS, "rules": RULES, "gridlock": GRIDLOCK, "training": dict(r1.config()["training"]), "check": CHECK,
           "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1, 대상 3곳은 NETM1A 흉내 학생(IM) + 라운드 1 학생(확실할 때만 IM과 다르게), 나머지 이웃은 실제 신호."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows), "screen_windows": len(screen), "im": cfg["im"]["students"]}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETM1B 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netm1_config_sha256", m1.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETM1B 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def im_folders(netm1_root: Path, cfg: dict) -> dict[int, dict[str, list]]:
    """운전 모델 난수 → {곳: [흉내 학생 폴더, 해시]}(설정에 고정한 해시와 대조)."""
    out: dict[int, dict[str, list]] = {}
    for tls, by_seed in cfg["im"]["students"].items():
        for seed, sha in by_seed.items():
            folder = Path(netm1_root) / "students" / SHORT[tls] / f"seed_{seed}"
            manifest = w.read(folder / "manifest.json")
            if manifest.get("kind") != m1.KIND_IM or manifest["model_sha256"] != sha or w.file_hash(folder / "model.pt") != sha:
                raise ValueError(f"흉내 학생이 설정에 고정한 것과 다릅니다: {folder}")
            out.setdefault(int(seed), {})[tls] = [str(folder), sha]
    return out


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


def round_students(students: Path, name: str, seeds) -> dict[int, dict[str, list]]:
    """후보 이름 → 난수별 {곳: [학생 폴더, 해시, 문턱]}."""
    label, share = parse_candidate(name)
    out = {}
    for seed in seeds:
        out[int(seed)] = {}
        for tls in TARGETS:
            folder = Path(students) / SHORT[tls] / label / f"seed_{seed}"
            manifest = w.read(folder / "manifest.json")
            out[int(seed)][tls] = [str(folder), manifest["model_sha256"], float(manifest["training"]["taus"][f"{share:.2f}"])]
    return out


# ----------------------------------------------------------------------------- 라벨(순수 계산)
def collided(r: dict) -> bool:
    return bool(int(r["collisions_in_204820"]) or int(r["collisions_tls"]))


def point_row(point: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """지점 하나 → 표. 기준 = IM 선택(본 판이 실행한 조정). 비용은 라벨별 조정 5칸, 허용 밖은 nan. 빼는 규칙은 NETR2와 같다."""
    if not point.get("restore_check", {}).get("ok"):
        return None, "restore_mismatch"
    z = np.asarray(point["z"], np.float32)
    if z.shape != (core.INPUT_SIZE,) or not np.isfinite(z).all():
        raise ValueError(f"입력이 올바르지 않습니다: {point.get('state')}")
    options = sorted(int(s) for s in point["options"])
    base = int(point["executed"])
    if len(options) < 2 or base not in options or sorted(int(k) for k in point["rollouts"]) != options or int(point["im"]) != base:
        raise ValueError(f"허용 조정·실행 조정·굴림 후보가 맞지 않습니다: {point.get('state')}")
    rolls = point["rollouts"]
    if any(r is None for r in rolls.values()):
        return None, "rollout_failed"
    if not all(r["absorbed"] for r in rolls.values()):
        return None, "unabsorbed"
    if collided(rolls[str(base)]):
        return None, "collision_base"
    kept = [s for s in options if not collided(rolls[str(s)])]
    if len(kept) < 2:
        return None, "collision_all"
    costs = {}
    for label in cfg["labels"]:
        row = np.full(c2.K, np.nan)
        for s in kept:
            row[c2.SHIFTS.index(int(s))] = r1.label_cost(rolls[str(s)]["marks"], label, cfg["label"]["mark"], cfg["label"]["weight"])
        costs[label] = row
    return {"z": z, "allowed": c2.option_mask({int(s): None for s in kept}), "base": c2.SHIFTS.index(base), "g": int(point["g"]), "state": str(point["state"]), "costs": costs, "removed": len(options) - len(kept)}, None


# ----------------------------------------------------------------------------- 자료
def data_identity(models: dict, stacks: dict, ims: dict, seed: int) -> str:
    return "|".join([x2.data_identity(models, stacks, seed), *(ims[seed][t][1] for t in TARGETS)])


def finished_data(target: Path, code: str, identity: str) -> dict | None:
    path = Path(target) / "metrics.json"
    if not path.exists():
        return None
    m = w.read(path)
    rec = m.get("netm1b", {})
    if rec.get("code") not in (code, *EARLIER) or rec.get("identity") != identity or rec.get("role") != "data":
        raise ValueError(f"이미 있는 자료 판이 지금 코드·모델과 다릅니다: {path}")
    pt.read_points(target)
    return m


def collect(n3_root: Path, netr1_root: Path, netm1_root: Path, cfg: dict, out: Path, work: Path, shard: int, shards: int, workers: int, *, rows: list[dict] | None = None, limit: int | None = None, executor=None) -> int:
    """자료 판: 이 런타임 몫의 조각을 차례로 돌리고(본 판은 이 프로세스, 굴림은 작업자), 끝난 판은 건너뛴다(NETR2 collect와 같은 틀)."""
    out, work = Path(out), Path(work)
    r = cfg["rollout"]
    models, stacks = x2.drivers(n3_root, netr1_root)
    ims = im_folders(netm1_root, cfg)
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
                m["netm1b"] = {"code": code, "role": "data", "sid": row["sid"], "driver_seed": row["driver_seed"], "identity": item["identity"], "points": len(col.points), "main_seconds": item["main_seconds"],
                               "stats": item["stats"], "group": item["group"], **rc}
                w.write(target / "metrics.json", m)
                checked += rc["checked"]
                mismatched += rc["mismatched"]
                dv = rc["divergence"]
                ref.stamp(f"자료 {row['sid']}: 도로망 {m['network']['mean_delay_s']:.2f}초(못 들어온 차 {m['network'].get('not_inserted')}), 지점 {len(col.points)}개 {json.dumps({SHORT[t]: c.get('points', 0) for t, c in rc['by_tls'].items()})}, "
                          f"불러온 순간 불일치 {rc['mismatched']}/{rc['checked']}(300초 갈라짐 {rc['mismatched_by'].get('300')}, 판단 같음 {dv.get('trail_same_points')}/{dv.get('trail_points')}), 굴림 {rc['rollouts']}·실패 {rc['rollout_failures']}, "
                          f"{(rc['rollout_cpu_seconds'] + item['main_seconds']) / 3600:.2f} CPU-시간")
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
            identity = data_identity(models, stacks, ims, seed)
            target = out / "runs" / row["sid"]
            got = finished_data(target, code, identity)
            if got is not None:
                checked += got["netm1b"]["checked"]
                mismatched += got["netm1b"]["mismatched"]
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
            collector = core.Collector(pool, cfg, window, folder / "states", n3.policy_spec(models[seed], stacks[seed]), limit=limit, labels=labels, ims=ims[seed])
            job = {"date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]), "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]),
                   "stack": [[str(d), float(t)] for d, t in stacks[seed]], "ims": ims[seed]}
            try:
                extra = core.collect_window(job, collector, labels, run_dir)
                metrics = w.read(run_dir / "metrics.json")
                inflight.append({"row": row, "identity": identity, "collector": collector, "metrics": metrics, "stats": extra["stats"], "group": extra["group"], "main_seconds": time.monotonic() - began})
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
    """자료 → 곳별 표. {곳: {x, base, allowed, dates, greens, costs, states}}, 빼낸 지점(곳별), 판 기록."""
    data = Path(data)
    code = code_fingerprint()
    acc = {t: [] for t in TARGETS}
    skipped = {t: Counter() for t in TARGETS}
    runs = []
    for row in rows if rows is not None else cfg["data_windows"]:
        target = data / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        rec = m.get("netm1b", {})
        if rec.get("code") not in (code, *EARLIER) or rec.get("role") != "data" or rec.get("sid") != row["sid"]:
            raise ValueError(f"자료의 코드·조각이 설정과 다릅니다: {row['sid']}")
        dv = rec["divergence"]
        runs.append({"sid": row["sid"], "driver": rec["driver_seed"], "points": rec["points"], "checked": rec["checked"], "mismatched": rec["mismatched"], "mismatched_by": rec["mismatched_by"], "divergence": dv,
                     "cpu_seconds": rec["rollout_cpu_seconds"] + rec["main_seconds"], "points_sha256": m["points_sha256"], "network_s": m["network"]["mean_delay_s"], "not_inserted": m["network"].get("not_inserted", 0),
                     "by_tls": rec["by_tls"], "rollouts": rec["rollouts"], "group_log": rec["group"]["log"]})
        for point in pt.read_points(target):
            got, reason = point_row(point, cfg)
            tls = point["tls"]
            if got is None:
                skipped[tls][reason] += 1
                continue
            skipped[tls]["collision_candidates_removed"] += got.pop("removed")
            acc[tls].append({**got, "date": row["date"], "hour": int(row["hour"]), "driver": int(rec["driver_seed"])})
    sets = {}
    for tls, out in acc.items():
        if not out:
            raise ValueError(f"{tls}에 쓸 지점이 없습니다.")
        sets[tls] = {"x": np.stack([r["z"] for r in out]).astype(np.float32), "allowed": np.stack([r["allowed"] for r in out]), "base": np.asarray([r["base"] for r in out], np.int64),
                     "dates": np.asarray([r["date"] for r in out]), "hours": np.asarray([r["hour"] for r in out]), "greens": np.asarray([r["g"] for r in out]), "states": [r["state"] for r in out],
                     "costs": {lab: np.stack([r["costs"][lab] for r in out]) for lab in cfg["labels"]}}
    fingerprint = w.digest({"runs": [[r["sid"], r["points_sha256"]] for r in runs]})
    return {"sets": sets, "skipped": {t: dict(c) for t, c in skipped.items()}, "runs": runs, "fingerprint": fingerprint}


# ----------------------------------------------------------------------------- 학생
def _student_task(args: tuple) -> dict:
    """곳 하나 × 라벨 하나 × 난수 하나: 날짜 보류 예측 → 문턱·보류 채점 → 모든 자료로 배포 학생(NETR2 _student_task와 같은 순서, 기준 = IM 선택)."""
    d, tls, label, seed, folder, st, shares, fingerprint = args
    torch.set_num_threads(1)
    started = time.monotonic()
    x, base, allowed, dates, greens = d["x"], d["base"], d["allowed"], d["dates"], d["greens"]
    gains, se = r1.gains_of(d["costs"][label], base, allowed)
    predicted, best = np.zeros(len(x)), np.zeros(len(x), np.int64)
    folds = sorted(set(dates.tolist()))
    if len(folds) >= 2:
        for date in folds:
            held = dates == date
            fold = c2.fit_shift(x[~held], base[~held], gains[~held], se[~held], allowed[~held], seed, int(st["epochs_student"]), st)
            best[held], predicted[held] = nn.predicted_best(fold, x[held], base[held], allowed[held])
    else:                       # 날짜가 하나뿐(점검의 작은 자료에서만, 본 자료는 11일): 보류할 날이 없어 같은 자료 예측으로 문턱을 정한다
        fold = c2.fit_shift(x, base, gains, se, allowed, seed, int(st["epochs_student"]), st)
        best, predicted = nn.predicted_best(fold, x, base, allowed)
    taus = {f"{s:.2f}": float(np.quantile(predicted, 1.0 - float(s))) for s in shares}
    scores = {k: r1.heldout_score(best, predicted, base, gains, t) for k, t in taus.items()}
    net = c2.fit_shift(x, base, gains, se, allowed, seed, int(st["epochs_student"]), st)
    full_best, full = nn.predicted_best(net, x, base, allowed)
    mask = allowed.copy()
    mask[np.arange(len(base)), base] = False
    top = np.where(mask, gains, -np.inf).max(axis=1)
    by_green = {str(g): {"points": int((greens == g).sum()), "best_gain_positive_share": float((top[greens == g] > 0).mean()) if (greens == g).any() else None} for g in range(a12.GREENS)}
    info = {"tls": tls, "label": label, "heldout_dates": len(folds), "taus": taus, "scores": scores, "share_in_sample": {k: float((full >= t).mean()) for k, t in taus.items()}, "points": int(len(x)),
            "im_shift_counts": {str(c2.SHIFTS[k]): int((base == k).sum()) for k in range(c2.K)}, "best_gain_positive_share": float((top > 0).mean()), "mean_abs_gain": float(np.abs(gains[mask]).mean()),
            "by_green": by_green, "chosen_shift_counts": {str(c2.SHIFTS[k]): int(((full >= taus[f"{0.10:.2f}"]) & (full_best == k)).sum()) for k in range(c2.K)}, "seconds": time.monotonic() - started}
    meta = {"kind": core.KIND, "tls": tls, "candidate": label, "seed": int(seed), "input_size": core.INPUT_SIZE, "shifts": list(c2.SHIFTS), "network": list(st["network"]), "dataset_fingerprint": fingerprint,
            "config_sha256": w.file_hash(CONFIG), "source_sha256": w.file_hash(ROOT / "src/explore_netm1b.py"), "label_mark": int(LABEL["mark"]), "label_end_weight": float(LABEL["weight"]), "label": label, "base": "IM", "training": info}
    sha = nn.save_model(Path(folder), net, meta)
    return {"seed": int(seed), "model_sha256": sha, **info}


def learn(data: Path, out: Path, cfg: dict, workers: int, *, rows: list[dict] | None = None) -> dict:
    d = load_points(data, cfg, rows)
    st = cfg["training"]
    out = Path(out)
    tasks, done = [], []
    for tls in TARGETS:
        payload = {k: d["sets"][tls][k] for k in ("x", "base", "allowed", "dates", "greens", "costs")}
        for label in cfg["labels"]:
            for seed in st["seeds"]:
                folder = out / SHORT[tls] / label / f"seed_{seed}"
                if (folder / "manifest.json").exists():
                    manifest = w.read(folder / "manifest.json")
                    if manifest.get("dataset_fingerprint") != d["fingerprint"]:
                        raise ValueError(f"이미 있는 학생이 다른 자료로 학습됐습니다: {folder}")
                    core.load_round(folder)
                    done.append({"seed": int(seed), "model_sha256": manifest["model_sha256"], **manifest["training"]})
                else:
                    tasks.append((payload, tls, label, int(seed), str(folder), st, cfg["shares"], d["fingerprint"]))
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=multiprocessing.get_context("spawn"), initializer=ref._worker_init) as pool:
            done += list(pool.map(_student_task, tasks))
    summary = {"points": {t: int(len(d["sets"][t]["x"])) for t in TARGETS}, "skipped": d["skipped"], "runs": d["runs"], "dataset_fingerprint": d["fingerprint"],
               "dates": sorted(set(np.concatenate([d["sets"][t]["dates"] for t in TARGETS]).tolist())), "students": sorted(done, key=lambda r: (r["tls"], r["label"], r["seed"]))}
    s2e._write(out / "done.json", summary)
    ref.stamp(f"학생 학습 끝: 지점 {summary['points']}, 학생 {len(done)}개")
    return summary


# ----------------------------------------------------------------------------- 평가 판
def eval_jobs(name: str, models: dict, stacks: dict, ims: dict, rounds: dict | None, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    """NETR2 eval_jobs(NN12의 N5 조각·seed·모델 돌려 쓰기)에 세 곳 IM(+ 라운드 학생)을 더한 판. 도는 함수는 explore_netm1b_core.run_job."""
    jobs = x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels)
    for job in jobs:
        seed = int(job["model_seed"])
        job.pop("shift_student", None)
        job["ims"] = ims[seed]
        job["rounds"] = None if rounds is None else rounds[seed]
        parts = [job["model_identity"], *(ims[seed][t][1] for t in TARGETS)]
        if rounds is not None:
            parts += [f"{rounds[seed][t][1]}@{rounds[seed][t][2]:.9g}" for t in TARGETS]
        job["model_identity"] = "|".join(parts)
    return jobs


def run_stage(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    """이 런타임 몫(번호 % 런타임 수)을 돌린다. 끝난 판은 건너뛰고, 다시 돌려 끝난 판의 이전 실패 기록은 지운다."""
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
                    failed_file.unlink()
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판(첫 오류: {failed[0].get('error')}). 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(path, jobs=len(mine), done=True)
    return True


def screen_jobs(cfg: dict, models: dict, stacks: dict, ims: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    jobs = []
    for name in candidates(cfg):
        jobs += eval_jobs(name, models, stacks, ims, round_students(students, name, stacks), cfg["screen_windows"], [cfg["screen_seed"]], Path(out) / "screen", work, code, labels)
    return jobs


def stored_paths(name: str, stage: str, cfg: dict, netm1_root: Path) -> dict:
    """NETM1A 저장 판(IM·TEACH, 거르기·확인)."""
    sc = n12.config() if stage == "final" else {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    return n12.policy_paths(name, sc, Path(netm1_root) / stage)


def selection(cfg: dict, root: Path, netm1_root: Path, netr1_root: Path | None = None) -> dict:
    names = candidates(cfg)
    sc = {**n12.config(), "windows": cfg["screen_windows"], "seeds": [cfg["screen_seed"]]}
    rows = {name: n12.read_many(n12.policy_paths(name, sc, Path(root) / "screen")) for name in names}
    rows[BASELINE] = n12.read_many(stored_paths(BASELINE, "screen", cfg, netm1_root))
    expected = len(cfg["screen_windows"])
    missing = {k: expected - len(v) for k, v in rows.items() if len(v) != expected}
    if missing:
        raise FileNotFoundError(f"거르기 판이 덜 끝났습니다: {missing}")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    means = {k: statistics.fmean(v.values()) for k, v in net.items()}
    scores = {n: r1.clipped_gain(net[n], net[BASELINE], float(cfg["screen_clip_s"])) for n in names}
    best = finalists(scores, int(cfg["finalists"]))
    deviated = {n: {SHORT[t]: statistics.fmean(((m.get("netm1b") or {}).get("log") or {}).get(f"{SHORT[t]}_deviated", 0) for m in rows[n].values()) for t in TARGETS} for n in names}
    out = {"means": means, "scores": scores, "finalists": best, "gain_vs_im": {n: n12.paired(net[n], net[BASELINE]) for n in names}, "deviated_per_run": deviated,
           "gridlock_runs": {k: gridlock_runs(v, cfg) for k, v in rows.items()}}
    if netr1_root is not None:
        nr1 = n12.per_window(n12.read_many(x2.baseline_paths(netr1_root, "screen", x2.config())), n12.network)
        out["gain_vs_nr1"] = {n: n12.paired(net[n], nr1) for n in [*names, BASELINE]}
    return out


def final_jobs(cfg: dict, names: list[str], models: dict, stacks: dict, ims: dict, students: Path, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    ev = cfg["evaluation"]
    jobs = []
    for name in names:
        jobs += eval_jobs(name, models, stacks, ims, round_students(students, name, stacks), ev["windows"], ev["seeds"], Path(out) / "final", work, code, labels)
    return jobs


def run_round(n3_root: Path, netr1_root: Path, netm1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    """자료 → 학생 → 거르기 → 확인. 런타임 사이는 Drive의 상태 파일로 맞춘다. 다시 실행하면 끝난 부분은 건너뛴다."""
    n3_root, netr1_root, netm1_root, out, work = Path(n3_root), Path(netr1_root), Path(netm1_root), Path(out), Path(work)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    n12.prepare_caches()
    code = collect(n3_root, netr1_root, netm1_root, cfg, out / "data", work / "data", shard, shards, workers)
    if code:
        return code
    r1.write_status(r1.stage_status(out, "data", shard), done=True)
    r1.wait_for([r1.stage_status(out, "data", s) for s in range(shards)], "자료", every_s)
    students = out / "students"
    if shard == 0 and not (students / "done.json").exists():
        learn(out / "data", students, cfg, workers)
    r1.wait_for([students / "done.json"], "학생", every_s)
    models, stacks = x2.drivers(n3_root, netr1_root)
    ims = im_folders(netm1_root, cfg)
    labels = n12.config()["neighbor_labels"]
    fp_ = code_fingerprint()
    if not run_stage("screen", screen_jobs(cfg, models, stacks, ims, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    r1.wait_for([r1.stage_status(out, "screen", s) for s in range(shards)], "거르기", every_s)
    chosen = selection(cfg, out, netm1_root)
    ref.stamp(f"거르기 끝. 도로망 평균 {json.dumps({k: round(v, 3) for k, v in chosen['means'].items()}, ensure_ascii=False)} → 확인 후보 {chosen['finalists']}")
    if not run_stage("final", final_jobs(cfg, chosen["finalists"], models, stacks, ims, students, out, work / "eval", fp_, labels), out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임의 확인 끝. 모든 런타임이 끝나면 NETM1B_judge를 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def reading_of(pair: dict, rules: dict) -> dict:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if gain >= float(rules["adopt_gain_s"]) and low > 0:
        word, nxt = "채택", "방법 1 최종 = IM + 라운드 1 학생. 방법 비교를 다시 적고, 라운드 2를 할지 사용자와 정한다(사전 등록 8절)."
    elif low > 0:
        word, nxt = "작은 효과(채택 기준 미달)", "미채택, 방법 1 최종 = IM. 확신 기회·바꿈 구성을 진단한다(사전 등록 8절)."
    elif high < 0:
        word, nxt = "나빠짐", "미채택, 방법 1 최종 = IM. 원인을 진단하고 멈춘다(사전 등록 8절)."
    else:
        word, nxt = "구분 안 됨", "미채택, 방법 1 최종 = IM. 라벨·자료를 진단한다(사전 등록 8절)."
    return {"word": word, "adopted": word == "채택", "next": nxt}


def gridlock_runs(rows: dict, cfg: dict) -> list[list]:
    """못 들어온 차가 기준 이상인 판(막힌 판): [조각, seed, 못 들어온 차]."""
    limit = int(cfg["gridlock"]["not_inserted_at_least"])
    return sorted([[k[0], int(k[1]), int(m["network"].get("not_inserted", 0))] for k, m in rows.items() if int(m["network"].get("not_inserted", 0)) >= limit])


def group_stats(rows: list[dict]) -> dict:
    """세 곳 조정 기록 합계(판당): 곳별 바꿈·받기·IM과 다른 선택."""
    tot = Counter()
    for m in rows:
        g = m.get("netm1b") or {}
        for tls, s in (g.get("per_target") or {}).items():
            tot.update({f"{SHORT[tls]}_{k}": v for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        tot.update({k: v for k, v in (g.get("log") or {}).items() if isinstance(v, (int, float))})
    n = max(1, len(rows))
    return {k: v / n for k, v in sorted(tot.items())}


def netp1_paths(netp1_root: Path) -> tuple[str, dict]:
    judge = w.read(Path(netp1_root) / "judge" / "judge.json")
    if judge.get("status") != "done":
        raise ValueError("NETP1 판정이 끝나지 않았습니다.")
    return judge["winner"], n12.policy_paths(judge["winner"], n12.config(), Path(netp1_root) / "train" / "final")


def collect_report(root: Path, netr1_root: Path, netm1_root: Path, netp1_root: Path | None, cfg: dict) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT, "targets": list(TARGETS)}
    done = root / "students" / "done.json"
    if not done.exists():
        return {**report, "status": "before_students"}
    summary = w.read(done)
    runs = summary["runs"]
    gaps = [r["divergence"]["net_delay_gap_abs_mean"] for r in runs if r["divergence"]["net_delay_gap_abs_mean"] is not None]
    limit = int(cfg["gridlock"]["not_inserted_at_least"])
    report["data"] = {"runs": len(runs), "points": summary["points"], "skipped": summary["skipped"], "restore_checked": sum(r["checked"] for r in runs), "restore_mismatched": sum(r["mismatched"] for r in runs),
                      "diverged_300s": sum(int(r["mismatched_by"].get("300", 0)) for r in runs), "net_delay_gap_abs_mean": statistics.fmean(gaps) if gaps else None,
                      "trail_points": sum(int(r["divergence"].get("trail_points") or 0) for r in runs), "trail_same_points": sum(int(r["divergence"].get("trail_same_points") or 0) for r in runs),
                      "cpu_hours": sum(r["cpu_seconds"] for r in runs) / 3600, "data_network_s": statistics.fmean(r["network_s"] for r in runs), "rollouts": sum(r["rollouts"] for r in runs),
                      "gridlock_runs": sorted([r["sid"], int(r["not_inserted"])] for r in runs if int(r["not_inserted"]) >= limit)}
    report["students"] = {f"{SHORT[s['tls']]}/{s['label']}/{s['seed']}": {k: s[k] for k in ("taus", "scores", "share_in_sample", "best_gain_positive_share", "mean_abs_gain", "im_shift_counts", "chosen_shift_counts")} for s in summary["students"]}
    try:
        chosen = selection(cfg, root, netm1_root, netr1_root)
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    report["screen"] = chosen
    fc = n12.config()
    expected = len(fc["windows"]) * len(fc["seeds"])
    data = {name: n12.read_many(n12.policy_paths(name, fc, root / "final")) for name in chosen["finalists"]}
    missing = {k: expected - len(v) for k, v in data.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    data["IM"] = n12.read_many(stored_paths("IM", "final", cfg, netm1_root))
    data["TEACH"] = n12.read_many(stored_paths("TEACH", "final", cfg, netm1_root))
    data["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config()))
    if netp1_root is not None:
        report["netp1_winner"], paths = netp1_paths(netp1_root)
        data["NETP1"] = n12.read_many(paths)
    first = chosen["finalists"][0]
    for name, rows in data.items():
        if len(rows) != expected:
            raise ValueError(f"{name}이 {expected}판이 아닙니다: {len(rows)}")
        for key, m in rows.items():
            if m.get("evaluation_fingerprint") != n12.EVALUATION_FP or m.get("network12_fingerprint") != n12.NETWORK_FP:
                raise ValueError(f"평가 지문이 다릅니다: {name} {key}")
            if m["network"]["vehicles"] != data[first][key]["network"]["vehicles"]:
                raise ValueError(f"같은 조각·seed의 도로망 차 수가 다릅니다: {name} {key}")
    net = {k: n12.per_window(v, n12.network) for k, v in data.items()}
    seg = {k: n12.per_window(v, n12.segment) for k, v in data.items()}
    table = {}
    for name, rows in data.items():
        vals = list(rows.values())
        table[name] = {"network_s": statistics.fmean(n12.network(m) for m in vals), "segment_s": n12.weighted_delay(vals), "not_inserted_per_run": statistics.fmean(m["network"].get("not_inserted", 0) for m in vals),
                       "gridlock_runs": gridlock_runs(rows, cfg), "collisions": {"204820": sum(m.get("collisions_in_204820", 0) for m in vals), "total": sum(m.get("collisions_total", 0) for m in vals)},
                       "timetable_mismatch": sum(m.get("nn12", {}).get("stats", {}).get("timetable_mismatch", 0) for m in vals)}
        if name in chosen["finalists"]:
            table[name]["group"] = group_stats(vals)
            table[name]["per_model"] = {str(s): statistics.fmean(n12.network(m) for m in vals if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in vals})}
    winner = min(chosen["finalists"], key=lambda n: (round(table[n]["network_s"], 9), parse_candidate(n)[1], n))
    main = n12.paired(net[winner], net["IM"])
    reading = reading_of(main, cfg["rules"])
    method1 = winner if reading["adopted"] else "IM"
    unstable = cfg["gridlock"]["unstable_window"]
    pairs = {}
    names = [(winner, "IM"), *((n, "IM") for n in chosen["finalists"] if n != winner), (winner, "NR1"), (winner, "TEACH"), ("IM", "NR1"), ("TEACH", "NR1")]
    if "NETP1" in data:
        names += [(winner, "NETP1"), ("NETP1", "IM"), ("NETP1", "NR1")]
    for a, b in dict.fromkeys(names):
        pairs[f"{a}-{b}"] = {"network": n12.paired(net[a], net[b]), "segment": n12.paired(seg[a], seg[b]), "network_without_unstable": n12.paired(net[a], net[b], drop=unstable)}
    method = {"final": method1, "vs_nr1": n12.paired(net[method1], net["NR1"]), "vs_teach": n12.paired(net[method1], net["TEACH"])}
    if "NETP1" in data:
        method["netp1_minus_method1"] = n12.paired(net["NETP1"], net[method1])
    bands = {label: statistics.fmean(net["IM"][x] - net[winner][x] for x in net["IM"] if int(x.split("_")[1]) in hours) for label, hours in n12.BANDS.items()}
    dates = {d: statistics.fmean(net["IM"][x] - net[winner][x] for x in net["IM"] if x.startswith(d)) for d in n12.DATES}
    unstable_values = {k: v.get(unstable) for k, v in net.items()}
    return {**report, "status": "done", "table": table, "pairs": pairs, "winner": winner, "main": main, "reading": reading, "method1": method, "bands_vs_im": bands, "dates_vs_im": dates,
            "unstable_window": {"window": unstable, "network_s": unstable_values}, "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETM1B — 아직 끝나지 않았습니다\n\n상태: {report.get('status')}, 남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    ci = lambda p: f"{f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}]"  # noqa: E731
    d = report["data"]
    lines = ["# NETM1B — 방법 1 마지막 단계(IM 위 라운드 1), 대상 " + ", ".join(report["targets"]), "",
             f"자료 {d['runs']}판, 지점 {d['points']}, 굴림 {d['rollouts']}, 불러온 순간 불일치 {d['restore_mismatched']}/{d['restore_checked']}, 300초 뒤 갈라진 지점 {d['diverged_300s']}, "
             f"300초 판단 같음 {d['trail_same_points']}/{d['trail_points']}, {d['cpu_hours']:.1f} CPU-시간, 자료 본 판 도로망 {d['data_network_s']:.2f}초, 자료 막힌 판 {len(d['gridlock_runs'])}.", "",
             "거르기(0820·0823 46조각 × seed 42, +면 후보가 IM보다 짧음, 순위는 ±5초로 자른 짝 이득)", "", "| 정책 | 도로망 | − IM [t95] | 자른 점수 | 막힌 판 |", "|---|---:|---|---:|---:|"]
    sc = report["screen"]
    for name, mean in sorted(sc["means"].items(), key=lambda kv: kv[1]):
        mark = " (확인)" if name in sc["finalists"] else ""
        g = sc["gain_vs_im"].get(name)
        lines.append(f"| {name}{mark} | {mean:.2f} | {'' if g is None else ci(g)} | {'' if name not in sc['scores'] else f(sc['scores'][name])} | {len(sc['gridlock_runs'].get(name, []))} |")
    lines += ["", "확인(검증 2일 46조각 × seed 5)", "", "| 정책 | 도로망 | 석천 구간 | 못 들어온 차(판당) | 막힌 판 | 충돌(석천/전체) |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in report["table"].items():
        lines.append(f"| {name} | {r['network_s']:.2f} | {r['segment_s']:.2f} | {r['not_inserted_per_run']:.1f} | {len(r['gridlock_runs'])} | {r['collisions']['204820']}/{r['collisions']['total']} |")
    lines += ["", f"조각 짝 비교(+면 앞쪽이 짧음, 마지막 칸은 {report['unstable_window']['window']}을 뺀 참고값)", "", "| 비교 | 도로망 [t95] | 앞선 조각 | 석천 구간 | 참고 |", "|---|---|---:|---:|---|"]
    for key, p in report["pairs"].items():
        n_ = p["network"]
        lines.append(f"| {key.replace('-', ' − ')} | {ci(n_)} | {n_['positive']}/{n_['n']} | {f(p['segment']['mean'])} | {ci(p['network_without_unstable'])} |")
    win = report["winner"]
    lines += ["", f"| 시간대 | {win} − IM 도로망(+면 {win}이 짧음) |", "|---|---:|"] + [f"| {k} | {f(v)} |" for k, v in report["bands_vs_im"].items()]
    g = report["table"][win].get("group", {})
    lines += ["", "판당 IM과 다르게 고른 수: " + ", ".join(f"{SHORT[t]} {g.get(SHORT[t] + '_deviated', 0):.1f}/{g.get(SHORT[t] + '_decisions', 0):.1f}" for t in report["targets"]) + ".",
              f"{report['unstable_window']['window']} 조각 도로망: " + ", ".join(f"{k} {v:.2f}" for k, v in report["unstable_window"]["network_s"].items() if v is not None) + ".",
              "", f"**라운드 판정({win} − IM 도로망): {report['reading']['word']}.** {report['reading']['next']}",
              f"방법 1 최종 = {report['method1']['final']}: − NR1 {ci(report['method1']['vs_nr1'])}, − TEACH {ci(report['method1']['vs_teach'])}"
              + (f", NETP1 − 방법 1 {ci(report['method1']['netp1_minus_method1'])}" if "netp1_minus_method1" in report["method1"] else "") + ".",
              "", "- 12개 지도 검증 2일 개발 평가다. 라벨은 실제 미래 하나·300초. 0928 8시를 뺀 값은 참고값이고 판정은 46조각 그대로다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 실행 전 점검
def check(n3_root: Path, netr1_root: Path, netm1_root: Path, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """(1) 지문 (2) 새 자리 IM = NETM1A IM 경로(같은 조각·seed·모델, 같은 값) (3) 자료 2판(곳마다 지점 몇 개): 복원·입력·IM 선택 대조, 굴림 실패 0, 300초 판단 대조
    (4) 작은 학생 → 후보 1판 (5) stored(Colab)면 새 자리 IM 판이 NETM1A 저장 IM 판과 같다."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = x2.drivers(n3_root, netr1_root)
    ims = im_folders(netm1_root, cfg)
    labels = n12.config()["neighbor_labels"]
    report: dict = {}
    full = (n12.config()["windows"], n12.config()["seeds"])
    pick = lambda jobs: m1.check_job(c["same_window"], c["seed"], jobs)  # noqa: E731
    # (2) 같은 조각: NETM1A IM 경로 · 새 자리 IM
    old = pick(m1.eval_jobs("IM", models, stacks, *full, work / "same_old", work / "same_old_work", "CHECK", labels, Path(netm1_root) / "students"))
    new = pick(eval_jobs("IM", models, stacks, ims, None, *full, work / "same_new", work / "same_new_work", "CHECK", labels))
    with n12.pool_of(2) as pool:
        futures = {"old": pool.submit(m1.job_worker, old), "new": pool.submit(core.run_job, new)}
        got = {k: f.result() for k, f in futures.items()}
    mm = {k: w.read(Path((old if k == "old" else new)["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    same = False
    if "old" in mm and "new" in mm:
        old_log = dict(mm["old"]["netm1"]["log"])
        new_log = {k: v for k, v in mm["new"]["netm1b"]["log"].items() if not k.endswith("_deviated") and k != "multi_ticks"}
        same = bool(nm.same_values(mm["old"], mm["new"]) and old_log == new_log and mm["old"]["nn12"]["model_identity"] == mm["new"]["nn12"]["model_identity"])
    report["same_path"] = {"ok": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "new_equals_netm1a": bool(same),
                           "network": {k: v["network"]["mean_delay_s"] for k, v in mm.items()}, "model_seed": new["model_seed"], "seconds": {k: v["seconds"] for k, v in got.items()},
                           "new_log": (mm.get("new", {}).get("netm1b") or {}).get("log"), "timetable_mismatch": mm.get("new", {}).get("nn12", {}).get("stats", {}).get("timetable_mismatch")}
    if stored:
        saved = w.read(stored_paths("IM", "final", cfg, netm1_root)[(f"{c['same_window'][0]}_{int(c['same_window'][1]):02d}", int(c["seed"]))])
        report["same_path"]["new_equals_stored"] = bool("new" in mm and nm.same_values(mm["new"], saved) and saved["nn12"]["model_identity"] == mm["new"]["nn12"]["model_identity"])
        report["same_path"]["stored"] = {"network": saved["network"]["mean_delay_s"], "model_seed": saved["nn12"].get("model_seed")}
    # (3) 자료 2판
    by_sid = {r["sid"]: r for r in cfg["data_windows"]}
    rows = [by_sid[f"{d}_{int(h):02d}"] for d, h in c["data_windows"]]
    started = time.monotonic()
    code = collect(n3_root, netr1_root, netm1_root, cfg, work / "data", work / "data_work", 0, 1, workers, rows=rows, limit=int(c["points_per_target"]))
    report.update(data_code=code, data_seconds=time.monotonic() - started)
    if code == 0:
        recs = [w.read(work / "data" / "runs" / r["sid"] / "metrics.json")["netm1b"] for r in rows]
        points = [p for r in rows for p in pt.read_points(work / "data" / "runs" / r["sid"])]
        rolls = [x for p in points for x in p["rollouts"].values() if x is not None]
        gains = []
        for p in points:
            if all(v is not None for v in p["rollouts"].values()):
                b = r1.label_cost(p["rollouts"][str(p["executed"])]["marks"], "net", LABEL["mark"], LABEL["weight"])
                gains.append({"tls": SHORT[p["tls"]], "im": p["executed"], **{s: round(b - r1.label_cost(v["marks"], "net", LABEL["mark"], LABEL["weight"]), 3) for s, v in p["rollouts"].items()}})
        report.update(points=len(points), points_by_tls=Counter(SHORT[p["tls"]] for p in points),
                      restore={"checked": sum(r["checked"] for r in recs), "mismatched": sum(r["mismatched"] for r in recs), "mismatched_by": {h: sum(int(r["mismatched_by"].get(h, 0)) for r in recs) for h in ("0", "5", "300")},
                               "divergence": [r["divergence"] for r in recs]},
                      trail={"points": sum(int(r["divergence"].get("trail_points") or 0) for r in recs), "same": sum(int(r["divergence"].get("trail_same_points") or 0) for r in recs)},
                      rollout_failures=sum(r["rollout_failures"] for r in recs), first_failure=next((r["first_failure"] for r in recs if r["first_failure"]), None), z_gap_max=max((x["z_gap"] for x in rolls), default=None),
                      absorbed_all=all(x["absorbed"] for x in rolls), rollout_seconds_mean=statistics.fmean(x["seconds"] for x in rolls) if rolls else None, main_seconds=[r["main_seconds"] for r in recs],
                      counts=[r["counts"] for r in recs], by_tls=[r["by_tls"] for r in recs], state_mb_max=max(r["state_bytes_max"] for r in recs) / 1e6, gains_thousand=gains,
                      timetable_mismatch=sum(r["stats"].get("timetable_mismatch", 0) for r in recs))
        small = {**cfg, "training": {**cfg["training"], "epochs_student": 2}}
        done = learn(work / "data", work / "students", small, workers, rows=rows)
        name = candidate_name("net", 0.20)
        jobs = eval_jobs(name, models, stacks, ims, round_students(work / "students", name, stacks), [c["screen_window"]], [cfg["screen_seed"]], work / "eval", work / "eval_work", "CHECK", labels)
        got = core.run_job(jobs[0])
        m = w.read(Path(jobs[0]["target"]) / "metrics.json") if got["ok"] else {}
        report.update(students={"points": done["points"], "skipped": done["skipped"], "students": len(done["students"])},
                      candidate_run={"ok": got["ok"], "error": got.get("error"), "network_s": m.get("network", {}).get("mean_delay_s"), "log": (m.get("netm1b") or {}).get("log"),
                                     "timetable_mismatch": m.get("nn12", {}).get("stats", {}).get("timetable_mismatch"), "rules_changed": sum(m.get("guard", {}).get("changed_by_rules", {}).values()) if m else None, "seconds": got["seconds"]})
    rs = report.get("restore", {})
    sp = report["same_path"]
    cr = report.get("candidate_run", {})
    ok = (sp["new_equals_netm1a"] and all(sp["ok"].values()) and (sp.get("timetable_mismatch") or 0) == 0
          and report["data_code"] == 0 and report.get("points", 0) > 0 and len(report.get("points_by_tls", {})) == len(TARGETS) and report.get("rollout_failures", 1) == 0
          and rs.get("checked", 0) > 0 and rs.get("mismatched", 1) == 0 and (report.get("z_gap_max") or 0.0) <= 1e-5 and report.get("absorbed_all")
          and report.get("trail", {}).get("points", 0) > 0 and (report.get("timetable_mismatch") or 0) == 0
          and cr.get("ok") and (cr.get("rules_changed") or 0) == 0 and (cr.get("timetable_mismatch") or 0) == 0)
    if stored:
        ok = ok and sp.get("new_equals_stored", False)
    report["ok"] = bool(ok)
    s2e._write(out / "check.json", w.plain(report))
    shutil.rmtree(work, ignore_errors=True)
    return report


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("--netm1", required=True)
    p = sub.add_parser("check")
    for name in ("n3", "netr1", "netm1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("round")
    for name in ("n3", "netr1", "netm1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "netm1", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--netp1")
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(Path(args.netm1)), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.netr1), Path(args.netm1), Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "round":
        return run_round(Path(args.n3), Path(args.netr1), Path(args.netm1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr1), Path(args.netm1), Path(args.netp1) if args.netp1 else None, cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
