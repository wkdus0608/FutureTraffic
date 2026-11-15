"""[추가 탐색] NETH0 — 12개 지도 이웃 10곳의 여지 재기(0단계, 3곳 고르기; 사전 등록 results/explore/neth0_20261112/사전등록.md).

NR1(석천사거리: R3W + NETR1 채택 학생 net_s10)이 12개 지도 자료 11일을 운전하고 이웃 11곳이 모두 실제 신호로 도는 동안,
이웃 10곳(204822 제외) 각각의 녹색 판단 지점 25%에서 'NETR2와 같은 −10~+10초 조정'을 모두 300초 굴려 판단 하나의 도로망 지연 효과를 라벨로 만든다.
204822는 NETR2 자료를 같은 규칙으로 뽑아 쓴다. 곳마다 날짜 보류 학생의 확신 이득(H10, 천 차량·초/판)으로 여지를 재고, 상위 3곳을 고른다.
학습·판정 실험이 아니다(정책을 바꾸지 않는다). SUMO와 맞닿는 부품은 explore_neth0_core.py. 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_neth0.py make-config
  python src/explore_neth0.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --netr2 <Drive>/explore_netr2 --out <dir> --work /content/nh0c [--stored] --workers 8
  python src/explore_neth0.py collect --n3 <…> --netr1 <…> --out <Drive>/explore_neth0 --work /content/nh0 --shard 0 --shards 4 --workers 8
  python src/explore_neth0.py judge --root <Drive>/explore_neth0 --netr2 <Drive>/explore_netr2 --out <Drive>/explore_neth0/judge --workers 8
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
import explore_netr1 as r1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_neth0_core as core  # noqa: E402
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

EXPERIMENT = "NETH0_V1"
CONFIG = ROOT / "config/explore_neth0_v1.json"
PREREG = ROOT / "results/explore/neth0_20261112/사전등록.md"
SOURCES = ("src/explore_neth0.py", "src/explore_neth0_core.py", "config/explore_neth0_v1.json", "results/explore/neth0_20261112/사전등록.md", *x2.SOURCES)
ROLLOUT = {**x2.ROLLOUT, "salt": "NETH0_POINTS", "fraction": 0.25}
LABEL = dict(x2.LABEL)
LABELS = ("net", "via")
SHARES = (0.05, 0.10, 0.20)
MAIN_SHARE = 0.10
PICK = 3
BANDS = {"새벽 1~6": range(1, 7), "아침 7~9": range(7, 10), "낮 10~15": range(10, 16), "저녁 16~18": range(16, 19), "밤 19~23": range(19, 24)}
CHECK = {"data_windows": [["20220811", 8], ["20220812", 17]], "points": 12, "random_window": ["20220928", 8], "random_seed": 42}


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def make_config() -> dict:
    rows = x2.data_windows()                         # NETR2와 같은 조각·운전 모델·SUMO seed(본 판이 NETR2 자료 판과 같은 궤적)
    dates = sorted({r["date"] for r in rows})
    targets = core.targets_of(dates[0])
    for d in dates:
        if core.targets_of(d) != targets:
            raise ValueError(f"날짜마다 이웃 목록이 다릅니다: {d}")
    if len(targets) != 10 or core.REFERENCE in targets:
        raise ValueError(f"대상이 10곳이 아닙니다: {targets}")
    netr2 = x2.config()
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 296·302·303절, results/explore/neth0_20261112/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "dates": {"data": dates}, "targets": targets, "reference": core.REFERENCE,
           "nr1": x2.NR1, "shift": netr2["shift"], "data_windows": rows, "rollout": ROLLOUT, "label": LABEL, "labels": list(LABELS), "shares": list(SHARES), "main_share": MAIN_SHARE, "pick": PICK,
           "training": dict(netr2["training"]), "bands": {k: list(v) for k, v in BANDS.items()}, "check": CHECK,
           "reporting": "여지 재기(0단계)다. 정책은 NR1, 본 판에서 이웃 11곳은 실제 신호, 굴림의 첫 판단만 X를 바꾼다. 점수는 25% 표본 학생의 날짜 보류 확신 이득이며 곳끼리 견주는 값이다."}
    if [r["sid"] for r in rows] != [r["sid"] for r in netr2["data_windows"]] or [r["eval_seed"] for r in rows] != [r["eval_seed"] for r in netr2["data_windows"]]:
        raise ValueError("자료 조각·SUMO seed가 NETR2 설정과 다릅니다.")
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "data_windows": len(rows), "targets": targets}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETH0 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETH0 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def drivers(n3_root: Path, netr1_root: Path) -> tuple[dict, dict]:
    """NR1 난수별 (N5 폴더, [R3W 학생 3개 + NETR1 학생]). NETR2와 같은 대조."""
    return x2.drivers(n3_root, netr1_root)


# ----------------------------------------------------------------------------- 지점 표(순수 계산)
def collided(r: dict) -> bool:
    return bool(int(r["collisions_in_204820"]) or int(r["collisions_tls"]))


def point_row(point: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """지점 하나 → 표(NETR2 point_row와 같은 규칙, 충돌은 석천사거리·X 교차로 안)."""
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
    return {"z": z, "allowed": c2.option_mask({int(s): None for s in kept}), "g": int(point["g"]), "state": str(point["state"]), "costs": costs, "removed": len(options) - len(kept)}, None


def reference_sampled(sid: str, elapsed_s: float, cfg: dict) -> bool:
    """204822 지점을 NETH0과 같은 해시 규칙으로 뽑는가(NETR2 자료는 고를 수 있는 지점 전부)."""
    r = cfg["rollout"]
    return c1_sampled(f"{r['salt']}|{core.REFERENCE}", sid, elapsed_s, r["fraction"])


def c1_sampled(salt: str, sid: str, elapsed_s: float, fraction: float) -> bool:
    import explore_netr1_core as c1
    return c1.sampled(salt, sid, elapsed_s, fraction)


def _empty() -> dict:
    return {"rows": [], "skipped": Counter(), "choices": [], "runs": 0}


def _dataset(acc: dict, cfg: dict) -> dict | None:
    rows = acc["rows"]
    if not rows:
        return None
    return {"x": np.stack([r["z"] for r in rows]).astype(np.float32), "allowed": np.stack([r["allowed"] for r in rows]), "base": np.full(len(rows), core.BASE, np.int64),
            "dates": np.asarray([r["date"] for r in rows]), "hours": np.asarray([r["hour"] for r in rows]), "greens": np.asarray([r["g"] for r in rows]),
            "costs": {lab: np.stack([r["costs"][lab] for r in rows]) for lab in cfg["labels"]}, "skipped": dict(acc["skipped"]), "choices_per_run": float(np.mean(acc["choices"])) if acc["choices"] else 0.0,
            "runs": acc["runs"], "points": len(rows)}


def load_points(data: Path, cfg: dict, rows: list[dict] | None = None) -> tuple[dict, dict]:
    """NETH0 자료 → 대상 X마다 표. 판 기록도 돌려준다."""
    data = Path(data)
    code = code_fingerprint()
    acc = {t: _empty() for t in cfg["targets"]}
    runs = []
    for row in rows if rows is not None else cfg["data_windows"]:
        target = data / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        rec = m.get("neth0", {})
        if rec.get("code") != code or rec.get("role") != "data" or rec.get("sid") != row["sid"]:
            raise ValueError(f"자료의 코드·조각이 설정과 다릅니다: {row['sid']}")
        runs.append({"sid": row["sid"], "network_s": m["network"]["mean_delay_s"], "points": rec["points"], "checked": rec["checked"], "mismatched": rec["mismatched"], "mismatched_by": rec["mismatched_by"],
                     "divergence": rec["divergence"], "cpu_seconds": rec["rollout_cpu_seconds"] + rec["main_seconds"], "rollouts": rec["rollouts"], "rollout_failures": rec["rollout_failures"], "by_tls": rec["by_tls"],
                     "timetable_mismatch": rec["stats"].get("timetable_mismatch", 0), "via": {t: v for t, v in rec.get("via_vehicles", {}).items()}})
        for t in cfg["targets"]:
            acc[t]["runs"] += 1
            acc[t]["choices"].append(int(rec["by_tls"].get(t, {}).get("choices", 0)))
        for point in pt.read_points(target):
            got, reason = point_row(point, cfg)
            t = point["tls"]
            if got is None:
                acc[t]["skipped"][reason] += 1
                continue
            acc[t]["skipped"]["collision_candidates_removed"] += got.pop("removed")
            acc[t]["rows"].append({**got, "date": row["date"], "hour": int(row["hour"])})
    return {t: _dataset(a, cfg) for t, a in acc.items()}, {"runs": runs}


def load_reference(netr2_data: Path, cfg: dict, rows: list[dict] | None = None) -> tuple[dict | None, dict | None, dict]:
    """NETR2 자료(204822, 고를 수 있는 지점 전부) → (같은 25% 규칙 표, 전부 표, 판별 도로망 지연)."""
    netr2_cfg = x2.config()
    sampled, full = _empty(), _empty()
    network = {}
    for row in rows if rows is not None else cfg["data_windows"]:
        target = Path(netr2_data) / "runs" / row["sid"]
        m = w.read(target / "metrics.json")
        rec = m.get("netr2", {})
        if rec.get("role") != "data" or rec.get("sid") != row["sid"]:
            raise ValueError(f"NETR2 자료 조각이 다릅니다: {row['sid']}")
        network[row["sid"]] = m["network"]["mean_delay_s"]
        for acc in (sampled, full):
            acc["runs"] += 1
            acc["choices"].append(int(rec["shift"].get("choices", 0)))
        for point in pt.read_points(target):
            keep = reference_sampled(row["sid"], float(point["elapsed_s"]), cfg)
            got, reason = x2.point_row(point, netr2_cfg)
            for acc, use in ((full, True), (sampled, keep)):
                if not use:
                    continue
                if got is None:
                    acc["skipped"][reason] += 1
                    continue
                acc["skipped"]["collision_candidates_removed"] += got["removed"]
                acc["rows"].append({**{k: v for k, v in got.items() if k != "removed"}, "date": row["date"], "hour": int(row["hour"])})
    return _dataset(sampled, cfg), _dataset(full, cfg), network


# ----------------------------------------------------------------------------- 여지 점수
def _score_task(args: tuple) -> dict:
    """곳 하나 × 라벨 하나 × 난수 하나: 날짜 보류(11겹) 학생 → 문턱별 확신 이득(판당), 시간대·녹색별(주 문턱)."""
    name, label, seed, d, st, shares, main_share, bands = args
    torch.set_num_threads(1)
    started = time.monotonic()
    x, base, allowed, dates = d["x"], d["base"], d["allowed"], d["dates"]
    gains, se = r1.gains_of(d["costs"][label], base, allowed)
    predicted, best = np.zeros(len(x)), np.zeros(len(x), np.int64)
    for date in sorted(set(dates.tolist())):
        held = dates == date
        fold = c2.fit_shift(x[~held], base[~held], gains[~held], se[~held], allowed[~held], seed, int(st["epochs_student"]), st)
        best[held], predicted[held] = nn.predicted_best(fold, x[held], base[held], allowed[held])
    per_run = float(d["choices_per_run"])
    rows = np.arange(len(base))
    realized = gains[rows, best]
    out = {"name": name, "label": label, "seed": int(seed), "points": int(len(x)), "choices_per_run": per_run, "shares": {}}
    for s in shares:
        tau = float(np.quantile(predicted, 1.0 - float(s)))
        sc = r1.heldout_score(best, predicted, base, gains, tau)
        out["shares"][f"{s:.2f}"] = {**sc, "per_run_k": sc["gain_per_decision"] * per_run}
    tau = float(np.quantile(predicted, 1.0 - float(main_share)))
    chosen = predicted >= tau
    out["by_band"] = {k: float(realized[chosen & np.isin(d["hours"], list(v))].sum() / len(x) * per_run) for k, v in bands.items()}
    out["by_green"] = {str(g): float(realized[chosen & (d["greens"] == g)].sum() / len(x) * per_run) for g in range(4)}
    out["chosen_shift_counts"] = {str(core.SHIFTS[k]): int((chosen & (best == k)).sum()) for k in range(core.K) if k != core.BASE}
    mask = allowed.copy()
    mask[rows, base] = False
    out["oracle_per_run_k"] = float(np.where(mask, gains, -np.inf).max(axis=1).clip(min=0).mean() * per_run)
    out["seconds"] = time.monotonic() - started
    return out


def scores(sets: dict[str, dict | None], cfg: dict, workers: int) -> dict:
    """곳마다 H(문턱별)·via H10·시간대·녹색별·라벨 상한. 세 난수 평균과 난수별 값."""
    st = cfg["training"]
    tasks = []
    for name, d in sets.items():
        if d is None:
            continue
        payload = {k: d[k] for k in ("x", "base", "allowed", "dates", "hours", "greens", "costs", "choices_per_run")}
        for label in cfg["labels"]:
            for seed in st["seeds"]:
                tasks.append((name, label, int(seed), payload, st, cfg["shares"], float(cfg["main_share"]), cfg["bands"]))
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=multiprocessing.get_context("spawn"), initializer=ref._worker_init) as pool:
        done = list(pool.map(_score_task, tasks))
    out = {}
    main = f"{float(cfg['main_share']):.2f}"
    for name, d in sets.items():
        if d is None:
            out[name] = {"points": 0, "H10": None}
            continue
        mine = {lab: sorted([r for r in done if r["name"] == name and r["label"] == lab], key=lambda r: r["seed"]) for lab in cfg["labels"]}
        net = mine["net"]
        row = {"points": d["points"], "runs": d["runs"], "choices_per_run": d["choices_per_run"], "skipped": d["skipped"]}
        for s in cfg["shares"]:
            k = f"{float(s):.2f}"
            row[f"H{int(round(float(s) * 100)):02d}"] = statistics.fmean(r["shares"][k]["per_run_k"] for r in net)
        row["H10_by_seed"] = [r["shares"][main]["per_run_k"] for r in net]
        row["H10_spread"] = max(row["H10_by_seed"]) - min(row["H10_by_seed"])
        row["win_rate10"] = statistics.fmean(r["shares"][main]["win_rate"] for r in net)
        row["via_H10"] = statistics.fmean(r["shares"][main]["per_run_k"] for r in mine["via"]) if "via" in mine else None
        row["oracle"] = statistics.fmean(r["oracle_per_run_k"] for r in net)
        row["by_band"] = {b: statistics.fmean(r["by_band"][b] for r in net) for b in cfg["bands"]}
        row["by_green"] = {g: statistics.fmean(r["by_green"][g] for r in net) for g in ("0", "1", "2", "3")}
        row["chosen_shift_counts"] = {s: sum(r["chosen_shift_counts"][s] for r in net) for s in net[0]["chosen_shift_counts"]}
        out[name] = row
    return out


def pick(table: dict[str, dict], count: int) -> dict:
    """H10 상위 count곳(같으면 H05가 큰 쪽). H10 ≤ 0은 여지 없음. 3·4위 차가 난수 범위보다 작으면 구분 약함."""
    have = {k: v for k, v in table.items() if v.get("H10") is not None}
    order = sorted(have, key=lambda k: (-round(have[k]["H10"], 9), -round(have[k].get("H05", 0.0), 9), k))
    positive = [k for k in order if have[k]["H10"] > 0]
    chosen = positive[:count]
    weak = None
    if len(order) > count and len(chosen) == count:
        a, b = have[order[count - 1]], have[order[count]]
        weak = bool(a["H10"] - b["H10"] < max(a["H10_spread"], b["H10_spread"]))
    return {"order": order, "positive": positive, "chosen": chosen, "enough": len(chosen) == count, "edge_weak": weak}


# ----------------------------------------------------------------------------- 자료
def finished_data(target: Path, code: str, identity: str) -> dict | None:
    path = Path(target) / "metrics.json"
    if not path.exists():
        return None
    m = w.read(path)
    rec = m.get("neth0", {})
    if rec.get("code") != code or rec.get("identity") != identity or rec.get("role") != "data":
        raise ValueError(f"이미 있는 자료 판이 지금 코드·모델과 다릅니다: {path}")
    pt.read_points(target)
    return m


def via_counts(run_dir: Path, targets: list[str]) -> dict[str, int]:
    """본 판 차량 파일에서 X를 지나는 차 수(제어 60분 출발 예정과 상관없이 파일 전체)."""
    import explore_netr1_core as c1
    path = Path(run_dir) / c1.ROUTE_NAME
    return {t: len(core._via(str(path), path.stat().st_mtime, t)) for t in targets}


def collect(n3_root: Path, netr1_root: Path, cfg: dict, out: Path, work: Path, shard: int, shards: int, workers: int, *, rows: list[dict] | None = None, limit: int | None = None) -> int:
    """자료 판: 이 런타임 몫의 조각을 차례로 돌리고(본 판은 이 프로세스, 굴림은 작업자), 끝난 판은 건너뛴다(NETR2 collect와 같은 틀)."""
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
                m["neth0"] = {"code": code, "role": "data", "sid": row["sid"], "driver_seed": row["driver_seed"], "identity": item["identity"], "points": len(col.points), "main_seconds": item["main_seconds"],
                              "stats": item["stats"], "shift": item["shift"], "via_vehicles": item["via"], **rc}
                w.write(target / "metrics.json", m)
                checked += rc["checked"]
                mismatched += rc["mismatched"]
                ref.stamp(f"자료 {row['sid']}: 도로망 {m['network']['mean_delay_s']:.2f}초, 지점 {len(col.points)}개, 불러온 순간 불일치 {rc['mismatched']}/{rc['checked']}"
                          f"(300초 갈라짐 {rc['mismatched_by'].get('300')}), 굴림 {rc['rollouts']}·실패 {rc['rollout_failures']}, {(rc['rollout_cpu_seconds'] + item['main_seconds']) / 3600:.2f} CPU-시간")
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

    with pt.rollout_pool(workers) as pool:
        for row in mine:
            seed = int(row["driver_seed"])
            identity = x2.data_identity(models, stacks, seed)
            target = out / "runs" / row["sid"]
            got = finished_data(target, code, identity)
            if got is not None:
                checked += got["neth0"]["checked"]
                mismatched += got["neth0"]["mismatched"]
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
            collector = core.Collector(pool, cfg, window, folder / "states", n3.policy_spec(models[seed], stacks[seed]), limit=limit, labels=labels)
            job = {"date": row["date"], "hour": int(row["hour"]), "eval_seed": int(row["eval_seed"]), "model_dir": str(models[seed]), "n5_identity": nn.model_identity(models[seed]), "stack": [[str(d), float(t)] for d, t in stacks[seed]]}
            try:
                extra = core.collect_window(job, collector, labels, run_dir, cfg["targets"])
                metrics = w.read(run_dir / "metrics.json")
                inflight.append({"row": row, "identity": identity, "collector": collector, "metrics": metrics, "stats": extra["stats"], "shift": extra["shift"], "via": via_counts(run_dir, cfg["targets"]),
                                 "main_seconds": time.monotonic() - began})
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


def run_collect(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    out = Path(out)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    n12.prepare_caches()
    code = collect(Path(n3_root), Path(netr1_root), cfg, out / "data", Path(work) / "data", shard, shards, workers)
    if code == 0:
        r1.write_status(r1.stage_status(out, "data", shard), done=True)
        ref.stamp("이 런타임의 자료 끝. 네 조각이 모두 끝나면 NETH0_judge를 실행하세요.")
    return code


# ----------------------------------------------------------------------------- 판정(점수·선택)
def collect_report(root: Path, netr2_root: Path, cfg: dict, workers: int) -> dict:
    root = Path(root)
    report = {"experiment": EXPERIMENT}
    missing = [r["sid"] for r in cfg["data_windows"] if not (root / "data" / "runs" / r["sid"] / "metrics.json").exists()]
    if missing:
        return {**report, "status": "incomplete", "missing": {"data_runs": len(missing), "first": missing[:5]}}
    sets, info = load_points(root / "data", cfg)
    ref25, ref_full, ref_network = load_reference(Path(netr2_root) / "data", cfg)
    runs = info["runs"]
    same_main = sum(abs(r["network_s"] - ref_network[r["sid"]]) < 1e-9 for r in runs)
    gaps = [r["divergence"]["net_delay_gap_abs_mean"] for r in runs if r["divergence"]["net_delay_gap_abs_mean"] is not None]
    report["data"] = {"runs": len(runs), "points": sum(r["points"] for r in runs), "rollouts": sum(r["rollouts"] for r in runs), "rollout_failures": sum(r["rollout_failures"] for r in runs),
                      "restore_checked": sum(r["checked"] for r in runs), "restore_mismatched": sum(r["mismatched"] for r in runs), "diverged_300s": sum(int(r["mismatched_by"].get("300", 0)) for r in runs),
                      "net_delay_gap_abs_mean": statistics.fmean(gaps) if gaps else None, "cpu_hours": sum(r["cpu_seconds"] for r in runs) / 3600, "network_s": statistics.fmean(r["network_s"] for r in runs),
                      "timetable_mismatch": sum(r["timetable_mismatch"] for r in runs), "main_same_as_netr2": same_main,
                      "via_per_run": {t: statistics.fmean(r["via"].get(t, 0) for r in runs) for t in cfg["targets"]}}
    named = {**sets, core.REFERENCE: ref25}
    table = scores(named, cfg, workers)
    table_full = scores({f"{core.REFERENCE}_full": ref_full}, cfg, workers)
    chosen = pick(table, int(cfg["pick"]))
    return {**report, "status": "done", "table": table, "reference_full": table_full[f"{core.REFERENCE}_full"], "pick": chosen, "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETH0 — 아직 끝나지 않았습니다\n\n상태: {report.get('status')}, 남은 것: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    d, p, tab = report["data"], report["pick"], report["table"]
    f2 = lambda x: "—" if x is None else f"{x:+.2f}"  # noqa: E731
    lines = ["# NETH0 — 이웃 여지 재기(0단계, 자료 11일 253판, 표본 25%)", "",
             f"자료 {d['runs']}판, 지점 {d['points']}개, 굴림 {d['rollouts']}개(실패 {d['rollout_failures']}), 불러온 순간 불일치 {d['restore_mismatched']}/{d['restore_checked']}, 300초 뒤 갈라진 지점 {d['diverged_300s']}, "
             f"204822 시간표 어긋남 {d['timetable_mismatch']}, 본 판 도로망 지연 평균 {d['network_s']:.2f}초(NETR2 자료 판과 같은 판 {d['main_same_as_netr2']}/{d['runs']}), {d['cpu_hours']:.1f} CPU-시간.", "",
             "H = 날짜 보류 학생이 확신한 바꿈의 실제 라벨 이득(천 차량·초/판, 클수록 여지 큼). 순위는 H10(문턱 10%).", "",
             "| 순위 | 곳 | H10 | 난수별 H10 | H05 | H20 | via H10 | 승률 | 라벨 상한 | 판당 고를 수 있는 지점 | 쓴 지점 | 지나는 차/판 |", "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, name in enumerate(p["order"], 1):
        r = tab[name]
        mark = " **(선택)**" if name in p["chosen"] else ""
        via = d["via_per_run"].get(name)
        lines.append(f"| {i} | {name}{mark} | {f2(r['H10'])} | {', '.join(f'{v:+.2f}' for v in r['H10_by_seed'])} | {f2(r['H05'])} | {f2(r['H20'])} | {f2(r['via_H10'])} | {r['win_rate10']:.2f} | {r['oracle']:.1f} | "
                     f"{r['choices_per_run']:.1f} | {r['points']} | {'—' if via is None else f'{via:.0f}'} |")
    full = report["reference_full"]
    lines += ["", f"204822를 NETR2 자료 전부(100%)로 낸 값(참고): H10 {f2(full['H10'])}, H05 {f2(full['H05'])}(25%와의 차는 학생이 쓰는 자료 양 때문이다).", "",
              "| 곳 | " + " | ".join(report["table"][p["order"][0]]["by_band"]) + " |", "|---|" + "---:|" * len(report["table"][p["order"][0]]["by_band"])]
    for name in p["order"]:
        lines.append(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in tab[name]["by_band"].values()) + " |")
    if p["enough"]:
        word = f"**선택: {', '.join(p['chosen'])}.**" + (" 3·4위 차가 난수 범위보다 작다(구분 약함)." if p["edge_weak"] else "")
        nxt = "이 3곳으로 방법 1(한 곳씩 라운드)과 방법 2(교차로별 보상 PPO)를 준비해 같은 심판으로 견준다."
    else:
        word = f"**여지 있는 곳이 {len(p['positive'])}곳뿐이다({', '.join(p['positive']) or '없음'}).**"
        nxt = "여지 있는 곳만으로 할지, 조정 폭을 넓힐지 사용자와 정한다."
    lines += ["", f"{word} {nxt}", "", "- 여지 재기다(정책·판정 아님). 25% 표본 학생의 점수라 곳끼리 견주는 값이고 크기는 전부일 때보다 작다. 실제 한 시간 효과는 SUMO 평가로만 안다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 실행 전 점검
def run_seat(job: dict, run_dir: Path, labels: dict, targets: list[str], chooser=None) -> dict:
    """점검용 한 판(상태 저장·수집 없음): 대상 10곳이 모두 0초(chooser 없음)이거나 무작위 조정."""
    import explore_joint2 as ej
    w.configure()
    torch.set_num_threads(1)
    shutil.rmtree(run_dir, ignore_errors=True)
    Path(run_dir).mkdir(parents=True)
    try:
        extra = core.collect_window(job, None, labels, Path(run_dir), targets, chooser=chooser)
        m = w.read(Path(run_dir) / "metrics.json")
        return {"ok": True, "metrics": m, "stats": extra["stats"], "shift": extra["shift"], "applied": extra["applied"]}
    except BaseException as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    finally:
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT
        _ = ej


def _seat_worker(args: tuple) -> dict:
    job, run_dir, labels, targets, random_seed = args
    chooser = core.RandomShifts(random_seed, 0.5) if random_seed is not None else None
    return run_seat(job, Path(run_dir), labels, targets, chooser)


def check(n3_root: Path, netr1_root: Path, netr2_root: Path, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """(1) 지문 (2) 새 자리 0초 = NN3MAP 경로(NR1) 같은 값 (3) 무작위 조정 판(10곳): 받기 = 바꿈·규칙 변경 0·204822 시간표 어긋남 0
    (4) 자료 2판(지점 몇 개): 복원·입력 대조·굴림 실패 0 (5) 점수 계산 한 번(값은 뜻 없음) (6) stored(Colab)면 자료 본 판 = NETR2 자료 판(도로망 지연)."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    report = {}
    # (2)(3)
    rw = c["random_window"]
    job = x2.eval_jobs(x2.BASELINE, models, stacks, None, [rw], [x2.SCREEN_SEED], work / "same", work / "same_work", "CHECK", labels)[0]
    with n12.pool_of(3) as pool:
        f_nm = pool.submit(nm.run_job, {**job, "target": str(work / "same" / "nm"), "work": str(work / "same_work" / "nm")})
        f_zero = pool.submit(_seat_worker, (job, str(work / "same" / "zero"), labels, cfg["targets"], None))
        f_rand = pool.submit(_seat_worker, (job, str(work / "same" / "random"), labels, cfg["targets"], int(c["random_seed"])))
        got_nm, zero, rand = f_nm.result(), f_zero.result(), f_rand.result()
    m_nm = w.read(work / "same" / "nm" / "metrics.json") if got_nm["ok"] else None
    same = bool(m_nm and zero["ok"] and nm.same_values(m_nm, zero["metrics"]) and m_nm["nn12"]["stats"].get("planned") == zero["stats"].get("planned")
                and m_nm["nn12"]["stats"].get("student_changed") == zero["stats"].get("student_changed"))
    rsh = rand.get("shift", {}) if rand["ok"] else {}
    unabsorbed = {t: s.get("shifted", 0) - s.get("absorbed", 0) for t, s in rsh.items()}
    report["same_path"] = {"ok": {"nm": got_nm["ok"], "zero": zero["ok"], "random": rand["ok"]}, "errors": {k: v.get("error") for k, v in (("nm", got_nm), ("zero", zero), ("random", rand)) if not v["ok"]},
                           "zero_equals_nm": same, "network": {"nm": m_nm and m_nm["network"]["mean_delay_s"], "zero": zero.get("metrics", {}).get("network", {}).get("mean_delay_s"), "random": rand.get("metrics", {}).get("network", {}).get("mean_delay_s")},
                           "zero_shift": zero.get("shift"), "random_shifted": {t: s.get("shifted", 0) for t, s in rsh.items()}, "random_unabsorbed": unabsorbed,
                           "random_timetable": {k: rand.get("stats", {}).get(k) for k in ("timetable_checked", "timetable_mismatch")},
                           "random_rules_changed": sum(rand["metrics"].get("guard", {}).get("changed_by_rules", {}).values()) if rand["ok"] else None,
                           "random_collisions": {k: rand["metrics"].get(k) for k in ("collisions_total", "collisions_in_204820")} if rand["ok"] else None}
    # (4)
    by_sid = {r["sid"]: r for r in cfg["data_windows"]}
    rows = [by_sid[f"{d}_{int(h):02d}"] for d, h in c["data_windows"]]
    started = time.monotonic()
    small = {**cfg, "rollout": {**cfg["rollout"], "fraction": 1.0}}       # 점검은 지점을 빨리 모으려고 모든 지점에서 뽑고 limit으로 자른다
    code = collect(n3_root, netr1_root, small, work / "data", work / "data_work", 0, 1, workers, rows=rows, limit=int(c["points"]))
    report.update(data_code=code, data_seconds=time.monotonic() - started)
    if code == 0:
        recs = [w.read(work / "data" / "runs" / r["sid"] / "metrics.json") for r in rows]
        runs_ = [m["neth0"] for m in recs]
        points = [p for r in rows for p in pt.read_points(work / "data" / "runs" / r["sid"])]
        rolls = [x for p in points for x in p["rollouts"].values() if x is not None]
        gains = []
        for p in points:
            if all(v is not None for v in p["rollouts"].values()):
                b = r1.label_cost(p["rollouts"]["0"]["marks"], "net", LABEL["mark"], LABEL["weight"])
                gains.append({"tls": p["tls"], **{s: round(b - r1.label_cost(v["marks"], "net", LABEL["mark"], LABEL["weight"]), 3) for s, v in p["rollouts"].items() if s != "0"}})
        report.update(points=len(points), points_by_tls=Counter(p["tls"] for p in points), restore={"checked": sum(r["checked"] for r in runs_), "mismatched": sum(r["mismatched"] for r in runs_),
                                                                                                    "mismatched_by": {h: sum(int(r["mismatched_by"].get(h, 0)) for r in runs_) for h in ("0", "5", "300")}, "divergence": [r["divergence"] for r in runs_]},
                      rollout_failures=sum(r["rollout_failures"] for r in runs_), first_failure=next((r["first_failure"] for r in runs_ if r["first_failure"]), None), z_gap_max=max((x["z_gap"] for x in rolls), default=None),
                      absorbed_all=all(x["absorbed"] for x in rolls), rollout_seconds_mean=statistics.fmean(x["seconds"] for x in rolls) if rolls else None, main_seconds=[r["main_seconds"] for r in runs_],
                      by_tls=[r["by_tls"] for r in runs_], state_mb_max=max(r["state_bytes_max"] for r in runs_) / 1e6, gains_thousand=gains, timetable_mismatch=sum(r["stats"].get("timetable_mismatch", 0) for r in runs_),
                      main_network={r["sid"]: m["network"]["mean_delay_s"] for r, m in zip(rows, recs)})
        # (5) 점수 한 번(작은 자료라 값은 뜻 없음) — 지점이 있는 곳만, 날짜 2개
        sets, _ = load_points(work / "data", small, rows)
        ref25, _, ref_net = load_reference(Path(netr2_root) / "data", small, rows)
        quick = {k: v for k, v in {**sets, core.REFERENCE: ref25}.items() if v is not None and len(set(v["dates"].tolist())) >= 2}
        tiny = {**cfg, "training": {**cfg["training"], "epochs_student": 2, "seeds": [42]}}
        sc = scores(quick, tiny, workers) if quick else {}
        report["score_smoke"] = {k: {"points": v["points"], "H10": v["H10"]} for k, v in sc.items()}
        report["reference_points"] = None if ref25 is None else ref25["points"]
        if stored:
            report["main_vs_netr2"] = {sid: {"neth0": report["main_network"][sid], "netr2": ref_net[sid], "same": abs(report["main_network"][sid] - ref_net[sid]) < 1e-9} for sid in report["main_network"]}
    rs = report.get("restore", {})
    sp = report["same_path"]
    ok = (sp["zero_equals_nm"] and all(sp["ok"].values()) and (sp["random_timetable"].get("timetable_mismatch") or 0) == 0 and sum(sp["random_shifted"].values()) > 0
          and all(v <= 1 for v in sp["random_unabsorbed"].values()) and (sp["random_rules_changed"] or 0) == 0
          and report["data_code"] == 0 and report.get("points", 0) > 0 and report.get("rollout_failures", 1) == 0 and rs.get("checked", 0) > 0 and rs.get("mismatched", 1) == 0
          and (report.get("z_gap_max") or 0.0) <= 1e-5 and report.get("absorbed_all") and (report.get("timetable_mismatch") or 0) == 0 and len(report.get("score_smoke", {})) > 0)
    # 본 판 = NETR2 자료 판은 멈춤 조건이 아니다(사전 등록 4절: 다르면 그 수를 적고 204822 값을 '같은 날짜·시간 다른 궤적'으로 읽는다).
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
    for name in ("n3", "netr1", "netr2", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("collect")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr2", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.netr1), Path(args.netr2), Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "collect":
        return run_collect(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr2), cfg, args.workers)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
