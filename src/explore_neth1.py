"""[추가 탐색] NETH1 — 이웃 신호 여지(천장) 재기: 행동 범위·대상 곳을 넓힌 선생님(사전 등록 results/explore/neth1_20261117/사전등록.md).

석천사거리는 NR1(학습 없음). 학습 없이 NETM1A 선생님(예측 제어)만 쓴다. 변형:
  W20    3곳, ±20초, 주기 유지(다음 녹색이 돌려받음)        FREE20 3곳, ±20초, 돌려받기 없음(주기·옵셋이 바뀜)
  ALL10  이웃 11곳, ±10초, 주기 유지                          ALLF20 이웃 11곳, ±20초, 돌려받기 없음
  KEEP10 3곳, ±10초, 주기 유지 = NETM1A TEACH(점검에서만 씀)
판정은 저장된 NETM1A TEACH 확인 판(같은 판)과 짝 비교한다(여지 H = 변형 − TEACH). 이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_neth1.py make-config
  python src/explore_neth1.py check --n3 <Drive>/explore_nn3 --netr1 <Drive>/explore_netr1 --netm1 <Drive>/explore_netm1 --out <dir> --work <dir> [--stored] --workers 8
  python src/explore_neth1.py run --n3 <…> --netr1 <…> --out <Drive>/explore_neth1 --work /content/nh1 --shard 0 --shards 4 --workers 8
  python src/explore_neth1.py judge --root <…> --netr1 <…> --netm1 <…> --out <…/judge>
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import as_completed
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3map as nm  # noqa: E402
import explore_pred as ep  # noqa: E402
import explore_weight as w  # noqa: E402
import focused_eval  # noqa: E402
import network_eval as ne  # noqa: E402
import network_rl as nr  # noqa: E402
from focused_data import environment_fingerprint  # noqa: E402

EXPERIMENT = "NETH1_V1"
CONFIG = ROOT / "config/explore_neth1_v1.json"
PREREG = ROOT / "results/explore/neth1_20261117/사전등록.md"
SOURCES = ("src/explore_neth1.py", "config/explore_neth1_v1.json", "results/explore/neth1_20261117/사전등록.md", *m1.SOURCES)
THREE = m1.TARGETS
REFERENCE = h0.REFERENCE                       # "204822"
SHIFTS10 = (-10, -5, 0, 5, 10)
SHIFTS20 = (-20, -15, -10, -5, 0, 5, 10, 15, 20)
VARIANTS = {
    "KEEP10": {"targets": "three", "shifts": SHIFTS10, "extra_s": 10.0, "window_s": (10.0, 15.0), "free": False},
    "W20": {"targets": "three", "shifts": SHIFTS20, "extra_s": 20.0, "window_s": (20.0, 25.0), "free": False},
    "FREE20": {"targets": "three", "shifts": SHIFTS20, "extra_s": 20.0, "window_s": (20.0, 25.0), "free": True},
    "ALL10": {"targets": "all", "shifts": SHIFTS10, "extra_s": 10.0, "window_s": (10.0, 15.0), "free": False},
    "ALLF20": {"targets": "all", "shifts": SHIFTS20, "extra_s": 20.0, "window_s": (20.0, 25.0), "free": True},
}
FINAL_NAMES = ("W20", "FREE20", "ALL10", "ALLF20")
AXES = {"FREE20-W20": ("FREE20", "W20"), "ALL10-TEACH": ("ALL10", "TEACH"), "ALLF20-FREE20": ("ALLF20", "FREE20")}
RULES = {"headroom_s": 0.5}
FIXED_NETWORK_S = 93.97                        # 보정 고정신호, 같은 검증 판 도로망 평균(299절). 고정신호 대비 %는 단순 계산
UNSTABLE = "20220928_08"                       # 흔들리는 조각(270·318절), 빼고 본 값은 참고
CHECK = {"window": ["20220928", 8], "seed": 42}
LOOKAHEAD, MIN_ABSORB_S, SETTLE_S, EPS = c2.LOOKAHEAD, c2.MIN_ABSORB_S, c2.SETTLE_S, c2.EPS
EARLIER: tuple[str, ...] = ()


# ----------------------------------------------------------------------------- 조정 규칙(순수 계산)
def band_x(b: dict, g: int, original: float, extra_s: float) -> tuple[float, float]:
    """c2.band와 같되 위쪽 한도의 여유를 변형마다(10초 또는 20초)."""
    return min(float(b["min"][g]), float(original)), max(float(b["max"][g]) + float(extra_s), float(original))


def options_x(var: dict, b: dict, g: int, length: float, remaining: float, ahead: list[tuple[int, float, float]]) -> dict[int, int | None]:
    """조정(초) → 받는 녹색 위치(ahead 안 번호). 돌려받기 없는 변형은 모두 None. ±10초·여유 10초·돌려받기 있음이면 c2.shift_options와 같다(시험)."""
    out: dict[int, int | None] = {0: None}
    lo, hi = band_x(b, g, length, var["extra_s"])
    for s in var["shifts"]:
        if s == 0 or remaining + s < 1.0 or not lo - EPS <= length + s <= hi + EPS:
            continue
        if var["free"]:
            out[s] = None
            continue
        for k, (gk, lk, end) in enumerate(ahead[:LOOKAHEAD]):
            lo2, hi2 = band_x(b, gk, lk, var["extra_s"])
            if lo2 - EPS <= lk - s <= hi2 + EPS and lk - s >= MIN_ABSORB_S - EPS:
                if end <= SETTLE_S + EPS:
                    out[s] = k
                break
    return dict(sorted(out.items()))


def shift_tail(tt: list, origin_s: float, end: float, s: int, green: str) -> int:
    """돌려받기 없는 조정: 지금 녹색의 원래 끝(SUMO 시각 end) 뒤 시간표 전체를 s초 민다(+면 그동안 지금 녹색). 표 칸은 c2.write_segments와 같다.
    s < 0이면 하루 끝 |s|칸은 원래 값으로 남는다(자정 뒤, 대조하지 않음). 옮긴 칸 수를 돌려준다."""
    e = int(round(float(origin_s) + float(end))) - int(c2.SEGMENT_INDEX_LAG_S)
    n = len(tt)
    if e >= n or s == 0:
        return 0
    if s > 0:
        tt[e + s:] = tt[e:n - s] if e + s < n else []
        tt[e:min(n, e + s)] = [green] * (min(n, e + s) - e)
    else:
        k = -int(s)
        tt[e - k:n - k] = tt[e:n]
    return n - e


def tick_x(ctl, conn, now: float, tls: str, var: dict, labelled: bool) -> c2.Decision | None:
    """c2.ShiftControl.tick·h0.TlsShift.tick과 같은 순서이고, 판단 시점·조정 칸·한도만 변형을 따른다(KEEP10이면 같은 판단, 시험)."""
    if ctl.durations is None:
        ctl.setup(conn)
    idx = int(conn.trafficlight.getPhase(tls))
    if ctl.pending is not None:
        if idx == ctl.pending["phase"]:
            rest = float(ctl.pending["end"]) - float(now)
            if rest < 1.0 - EPS:
                raise RuntimeError(f"{tls} 받는 녹색의 끝을 맞출 시간이 없습니다: 남은 {rest}초")
            conn.trafficlight.setPhaseDuration(tls, rest)
            ctl.log["absorbed"] += 1
            ctl.pending = None
        elif idx > ctl.pending["phase"]:
            raise RuntimeError(f"{tls} 받는 녹색을 지나쳤습니다.")
        else:
            return None
    g = ctl.green_of[idx]
    if g is None or idx in ctl.decided:
        return None
    nxt = float(conn.trafficlight.getNextSwitch(tls))
    r = round(nxt - float(now), 6)
    lo_w, hi_w = var["window_s"]
    if not lo_w < r <= hi_w + EPS:
        return None
    ctl.decided.add(idx)
    spent = float(now) - ctl.phase_start[idx] if idx in ctl.phase_start else float(conn.trafficlight.getSpentDuration(tls))
    length = round(spent + r, 6)
    ahead, positions = [], []
    k, until = idx + 1, r
    while len(ahead) < LOOKAHEAD and k + 1 < len(ctl.states):
        if ctl.green_of[k] is not None or ctl.green_of[k + 1] is None:
            ctl.log["irregular"] += 1
            break
        until += ctl.durations[k] + ctl.durations[k + 1]
        ahead.append((ctl.green_of[k + 1], ctl.durations[k + 1], round(until, 6)))
        positions.append(k + 1)
        k += 2
    opts = options_x(var, ctl.b, g, length, r, ahead)
    if labelled:
        last = idx if var["free"] or not positions else positions[-1]
        if any(ctl.states[j] not in ctl.labels for j in range(idx, last + 1)):
            opts = {0: None}
            ctl.log["unlabeled_skipped"] += 1
    ctl.log["decision_points"] += 1
    ctl.log["choices"] += int(len(opts) >= 2)
    return c2.Decision(idx=idx, g=g, r=r, length=length, end=float(now) + r, now=float(now), ahead=ahead, positions=positions, options=opts, free=bool(var["free"]))


def apply_free(ctl, conn, now: float, d: c2.Decision, s: int, tls: str, timetable: list | None) -> None:
    """돌려받기 없는 조정: 지금 녹색만 r + s초로, 뒤는 프로그램 그대로(주기·옵셋이 s초 밀림). 204822면 시간표 꼬리도 민다."""
    if s not in d.options:
        raise ValueError(f"{tls} 허용되지 않은 조정입니다: {s}")
    conn.trafficlight.setPhaseDuration(tls, d.r + s)
    if timetable is not None:
        ctl.log["timetable_moved"] += shift_tail(timetable, ctl.origin_s, d.end, s, ctl.labels[ctl.states[d.idx]])
    ctl.log["shifted"] += 1
    ctl.log[f"shift_{s:+d}"] += 1
    ctl.log[f"green{d.g}_shifted"] += 1
    ctl.log["drift_s"] += int(s)
    ctl.log["max_abs_drift_s"] = max(int(ctl.log["max_abs_drift_s"]), abs(int(ctl.log["drift_s"])))
    ctl.applied.append({"t": float(now), "g": int(d.g), "shift": int(s), "length": d.length, "free": True})


class WideShift204822(c2.ShiftControl):
    """204822 조정기(시간표를 바꿔 석천사거리 TM4도 바뀐 계획을 봄), 변형 규칙."""

    def __init__(self, date: str, origin_s: float, labels: dict, var: dict):
        super().__init__(date, origin_s, labels)
        self.var = var

    def tick(self, conn, now: float):
        return tick_x(self, conn, now, REFERENCE, self.var, labelled=True)

    def apply(self, conn, now: float, d, s: int) -> None:
        if s != 0 and getattr(d, "free", False):
            apply_free(self, conn, now, d, s, REFERENCE, self.tt)
        else:
            super().apply(conn, now, d, s)


class WideShiftX(h0.TlsShift):
    """204822가 아닌 곳의 조정기(시간표 없음), 변형 규칙."""

    def __init__(self, tls: str, b: dict, var: dict, origin_s: float = 0.0):
        super().__init__(tls, b)
        self.var, self.origin_s = var, float(origin_s)

    def tick(self, conn, now: float):
        return tick_x(self, conn, now, self.tls, self.var, labelled=False)

    def apply(self, conn, now: float, d, s: int) -> None:
        if s != 0 and getattr(d, "free", False):
            apply_free(self, conn, now, d, s, self.tls, None)
        else:
            super().apply(conn, now, d, s)


# ----------------------------------------------------------------------------- 선생님(NETM1A와 같은 셈, 돌려받기 없는 펼침만 더함)
def line_x(d: c2.Decision, s: int, durations: list[float], states: list[str], horizon: int) -> list[tuple[str, float]]:
    """m1.timeline과 같되, 돌려받기 없는 조정이면 받는 녹색 없이 뒤를 프로그램 그대로 펼친다(돌려받기 있으면 m1.timeline과 같음, 시험)."""
    now = d.now
    target = None if (s == 0 or getattr(d, "free", False)) else d.positions[d.options[s]]
    segs = [(now - (d.length - d.r), d.end + s, d.idx)]
    t, k = d.end + s, d.idx + 1
    while t < now + horizon and k < len(states):
        if target is not None and k == target:
            end = d.end + sum(durations[j] for j in range(d.idx + 1, target + 1))
        else:
            end = t + durations[k]
        segs.append((t, end, k))
        t, k = end, k + 1
    out, j = [], 0
    for i in range(horizon):
        tau = now + i
        while j + 1 < len(segs) and tau >= segs[j][1] - 1e-9:
            j += 1
        a, _, k = segs[j]
        out.append((states[k], a))
    return out


class WideTeacher(m1.ShiftTeacher):
    """NETM1A 선생님 그대로, 펼침만 line_x."""

    def choose(self, conn, now: float, d, durations: list[float], states: list[str]):
        started = time.perf_counter()
        lay = self.lay
        q0, arrivals = self._scan(conn, now, count=True)
        if self.route_file is not None:
            edges = m1.route_edges(str(self.route_file), Path(self.route_file).stat().st_mtime)
            pairs = {(f, t): lay["group_of_link"][i] for i, (_, f, t) in lay["links"].items()}
            for v in conn.simulation.getPendingVehicles():
                route = edges.get(v)
                if not route or route[0] not in lay["zone"]:
                    continue
                m = next((pairs[(a, b)] for a, b in zip(route, route[1:]) if (a, b) in pairs), None)
                if m is not None:
                    q0[m] += 1
        for (approach, m), r in ep.entry_rates(self._entries, now, self._first).items():
            for k in range(math.ceil(lay["travel"][approach]), m1.HORIZON_S):
                arrivals[k][m] += r
        costs = {int(s): m1.plan_cost(q0, arrivals, line_x(d, int(s), durations, states, m1.HORIZON_S), now, self.rates_of) for s in d.options}
        s = m1.best_shift(costs)
        took = time.perf_counter() - started
        self.log["decisions"] += 1
        self.log["seconds"] += took
        self.log["max_ms"] = max(self.log["max_ms"], int(took * 1000))
        return s, costs


# ----------------------------------------------------------------------------- 대상 곳들(SUMO에 붙음)
def targets_of(variant: str, date: str) -> tuple[str, ...]:
    return THREE if VARIANTS[variant]["targets"] == "three" else tuple(h0.neighbor_ids(date))


class TeacherPlaces:
    """곳마다 변형 조정기 + 선생님. m1.M1Seat가 부르는 attach·act·controls·summary를 갖춘다(입력·학생 없음)."""

    def __init__(self, variant: str, date: str, origin_s: float, labels: dict):
        self.variant, self.var = variant, VARIANTS[variant]
        self.targets = targets_of(variant, date)
        self.controls, self.teachers = {}, {}
        for tls in self.targets:
            if tls == REFERENCE:
                self.controls[tls] = WideShift204822(date, origin_s, labels, self.var)
            else:
                self.controls[tls] = WideShiftX(tls, h0.TlsShift.for_date(tls, date).b, self.var, origin_s)
        self.log = Counter()

    def attach(self, core, route_file: Path | None) -> None:
        if REFERENCE in self.controls:
            self.controls[REFERENCE].attach(core)
        self.teachers = {tls: WideTeacher(tls, route_file) for tls in self.targets}

    def act(self, conn, now: float, x) -> bool:
        changed = False
        for tls in self.targets:
            ctl, teacher = self.controls[tls], self.teachers[tls]
            d = ctl.tick(conn, now)
            m1.drop_short_targets(ctl, d)
            if d is None or len(d.options) < 2:
                teacher.observe(conn, now)
                continue
            s, _ = teacher.choose(conn, now, d, ctl.durations, ctl.states)
            ctl.apply(conn, now, d, s)
            changed |= bool(s != 0 and tls == REFERENCE)
            self.log["decisions"] += 1
            self.log["shifted"] += int(s != 0)
        return changed

    def summary(self) -> dict:
        out = {tls: ctl.summary() for tls, ctl in self.controls.items()}
        for tls, t_ in self.teachers.items():
            out[tls]["teacher"] = dict(t_.log)
        return {"variant": self.variant, "per_target": out, "log": dict(self.log)}


# ----------------------------------------------------------------------------- 설정
def code_record() -> dict:
    return {"experiment": EXPERIMENT, "sources": {name: w.file_hash(ROOT / name) for name in dict.fromkeys(SOURCES)}, "evaluation_fingerprint": ne.evaluation_fingerprint(), "network12_fingerprint": nr._code_fingerprint(), "environment_fingerprint": environment_fingerprint()}


def code_fingerprint() -> str:
    return w.digest(code_record())


def make_config() -> dict:
    nn12cfg = n12.config()
    cfg = {"experiment": EXPERIMENT, "design": "PROJECT_PROGRESS.md 318·320절, results/explore/neth1_20261117/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG),
           "lock_sha256": w.file_hash(ac.CONFIG), "netr2_config_sha256": w.file_hash(x2.CONFIG), "nn12_config_sha256": w.file_hash(n12.CONFIG), "netm1_config_sha256": w.file_hash(m1.CONFIG),
           "fingerprints": {"evaluation": n12.EVALUATION_FP, "network12": n12.NETWORK_FP, "environment": n12.ENVIRONMENT_FP}, "three": list(THREE), "nr1": x2.NR1,
           "variants": VARIANTS, "final_names": list(FINAL_NAMES), "teacher": {"horizon_s": m1.HORIZON_S, "terminal_s": m1.TERMINAL_S, "startup_s": m1.STARTUP_S, "entry_window_s": ep.ENTRY_WINDOW_S, "zone_m": h0.ZONE_M},
           "rules": RULES, "fixed_network_s": FIXED_NETWORK_S, "unstable_window": UNSTABLE, "check": CHECK,
           "evaluation": {"windows": nn12cfg["windows"], "seeds": nn12cfg["seeds"], "rotation": "NN12와 같음"},
           "reporting": "12개 지도 검증 2일 개발 평가다. 석천사거리는 NR1, 대상 곳은 선생님(예측 제어, 그 곳 대기만 봄), 나머지 이웃은 실제 신호. 값은 선생님 기준 여지다."}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG)}


def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("NETH1 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("netr2_config_sha256", x2.CONFIG), ("nn12_config_sha256", n12.CONFIG), ("netm1_config_sha256", m1.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"NETH1 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


# ----------------------------------------------------------------------------- 판
def job_worker(job: dict) -> dict:
    """한 판: 변형(job['name'])의 선생님들이 NR1과 함께 돈다."""
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        places = TeacherPlaces(job["name"], job["date"], float(int(job["hour"]) * 3600 - nr.WARMUP_S), job["labels"])
        extra = m1.run_one(job, work, places, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": False, "stats": extra["stats"]}
        metrics["neth1"] = extra["places"]
        target.mkdir(parents=True, exist_ok=True)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


def eval_jobs(name: str, models: dict, stacks: dict, windows: list, seeds: list, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    if name not in VARIANTS:
        raise ValueError(f"모르는 변형: {name}")
    return x2.eval_jobs(name, models, stacks, None, windows, seeds, out, work, code, labels)


def final_jobs(cfg: dict, models: dict, stacks: dict, out: Path, work: Path, code: str, labels: dict) -> list[dict]:
    """변형마다 230판. 변형을 번갈아 늘어놓아 조각마다 느린 11곳 변형이 고르게 간다."""
    ev = cfg["evaluation"]
    per = [eval_jobs(name, models, stacks, ev["windows"], ev["seeds"], Path(out) / "final", Path(work) / "final", code, labels) for name in cfg["final_names"]]
    return [j for group in zip(*per) for j in group]


def run_jobs(stage: str, jobs: list[dict], out: Path, shard: int, shards: int, workers: int) -> bool:
    mine = [j for i, j in enumerate(jobs) if i % shards == shard]
    todo = [j for j in mine if not n12.finished(j, j["code"], EARLIER)]
    ref.stamp(f"{stage}: 이 런타임 {len(mine)}판 중 새로 {len(todo)}판")
    failed = []
    if todo:
        n12.prepare_caches()
        with n12.pool_of(workers) as pool:
            futures = {pool.submit(job_worker, j): j for j in todo}
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                if not r["ok"]:
                    failed.append(r)
                    w.write(Path(futures[future]["target"]).with_name(r["tag"] + ".failed.json"), r)
                if k % 10 == 0 or k == len(todo):
                    ref.stamp(f"  {stage} {k}/{len(todo)} 끝, 실패 {len(failed)}, 마지막 {r['tag']} {r['seconds']:.0f}초")
                    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=False, finished=k + len(mine) - len(todo), failed=len(failed))
    if failed:
        ref.stamp(f"{stage}: 실패 {len(failed)}판(첫 오류: {failed[0].get('error')}). 다시 실행하면 끝난 판은 건너뜁니다.")
        return False
    r1.write_status(r1.stage_status(out, stage, shard), jobs=len(mine), done=True, finished=len(mine), failed=0)
    return True


def run_all(n3_root: Path, netr1_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int, cfg: dict, *, every_s: float = 60.0) -> int:
    out, work = Path(out), Path(work)
    if shard != 0:
        r1.wait_for([out / "experiment.json"], "실험 지문(조각 0 점검 뒤)", every_s)
    s2e._freeze(out / "experiment.json", code_record())
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    jobs = final_jobs(cfg, models, stacks, out, work, code_fingerprint(), labels)
    if not run_jobs("final", jobs, out, shard, shards, workers):
        return 1
    ref.stamp("이 런타임 끝. 네 조각이 모두 끝나면 판정 노트북을 실행하세요.")
    return 0


# ----------------------------------------------------------------------------- 판정
def place_stats(rows: dict) -> dict:
    """곳별 판당 평균(판단·바꿈·조정 칸·못 돌려받음·밀린 시간·선생님 시간)."""
    tot: dict[str, Counter] = {}
    for m in rows.values():
        for tls, s in m["neth1"]["per_target"].items():
            c = tot.setdefault(tls, Counter())
            for k, v in s.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    c[k] += v
            c["pending_at_end"] += int(bool(s.get("pending_at_end")))
            for k, v in (s.get("teacher") or {}).items():
                c[f"teacher_{k}"] += v
            c["max_abs_drift_s_max"] = max(c["max_abs_drift_s_max"], s.get("max_abs_drift_s", 0))
    n = max(1, len(rows))
    return {tls: {k: (v if k == "max_abs_drift_s_max" else v / n) for k, v in sorted(c.items())} for tls, c in sorted(tot.items())}


def word_of(pair: dict, rules: dict) -> str:
    gain, low, high = pair["mean"], pair["t95"][0], pair["t95"][1]
    if low > 0 and gain >= float(rules["headroom_s"]):
        return "여지 있음"
    if low > 0:
        return "작은 여지"
    if high < 0:
        return "나빠짐"
    return "구분 안 됨"


def overall_of(words: dict, pairs: dict) -> dict:
    big = [k for k, v in words.items() if v == "여지 있음"]
    small = [k for k, v in words.items() if v == "작은 여지"]
    if big:
        best = max(big, key=lambda k: pairs[f"{k}-TEACH"]["network"]["mean"])
        return {"word": "여지 있음", "best": best, "next": f"{best}의 행동 범위·대상으로 방법 1(선생님 → 흉내 → 라운드)을 다시 준비할지 사용자와 정한다."}
    if small:
        best = max(small, key=lambda k: pairs[f"{k}-TEACH"]["network"]["mean"])
        return {"word": "작은 여지", "best": best, "next": "넓혀도 얻을 몫이 작다. 그 값을 보고 계속할지 사용자와 정한다."}
    return {"word": "넓혀도 여지 없음(선생님 기준)", "best": None, "next": "이웃 녹색 길이 조정의 여지가 지금 범위와 비슷하다. 다른 방향을 사용자와 정한다."}


def collect_report(root: Path, netr1_root: Path, netm1_root: Path, cfg: dict) -> dict:
    root = Path(root)
    fc = n12.config()
    report = {"experiment": EXPERIMENT, "variants": {k: VARIANTS[k] for k in cfg["final_names"]}}
    rows = {name: n12.read_many(n12.policy_paths(name, fc, root / "final")) for name in cfg["final_names"]}
    rows["TEACH"] = n12.read_many(n12.policy_paths("TEACH", fc, Path(netm1_root) / "final"))
    rows["NR1"] = n12.read_many(x2.baseline_paths(netr1_root, "final", x2.config()))
    expected = len(fc["windows"]) * len(fc["seeds"])
    missing = {k: expected - len(v) for k, v in rows.items() if len(v) != expected}
    if missing:
        return {**report, "status": "incomplete", "missing": missing}
    for name in cfg["final_names"]:
        for key, m in rows[name].items():
            if m["nn12"]["model_identity"] != rows["TEACH"][key]["nn12"]["model_identity"]:
                raise ValueError(f"{name} {key} 운전 모델이 저장 TEACH 판과 다릅니다.")
    net = {k: n12.per_window(v, n12.network) for k, v in rows.items()}
    seg = {k: n12.per_window(v, n12.segment) for k, v in rows.items()}
    via = {k: n12.per_window(v, lambda m: m["via_204822"]["mean_delay_s"]) for k, v in rows.items()}
    fixed = float(cfg["fixed_network_s"])
    report["table"] = {k: {"network_s": statistics.fmean(n12.network(m) for m in v.values()), "vs_fixed_pct": 100.0 * (statistics.fmean(n12.network(m) for m in v.values()) - fixed) / fixed,
                           "segment_s": statistics.fmean(n12.segment(m) for m in v.values()), "via_204822_s": statistics.fmean(m["via_204822"]["mean_delay_s"] for m in v.values()),
                           "collisions": {"204820": sum(m.get("collisions_in_204820", 0) for m in v.values()), "204822": sum(m.get("collisions_204822", 0) for m in v.values()), "total": sum(m.get("collisions_total", 0) for m in v.values())},
                           "rules_changed": sum(sum(m.get("guard", {}).get("changed_by_rules", {}).values()) for m in v.values()),
                           "timetable_mismatch": sum(m["nn12"]["stats"].get("timetable_mismatch", 0) for m in v.values()),
                           "seconds_per_run": statistics.fmean(m["nn12"]["job_seconds"] for m in v.values()) if "job_seconds" in next(iter(v.values()))["nn12"] else None}
                       for k, v in rows.items()}
    pairs = {}
    for name in cfg["final_names"]:
        pairs[f"{name}-TEACH"] = {"network": n12.paired(net[name], net["TEACH"]), "network_drop_unstable": n12.paired(net[name], net["TEACH"], drop=UNSTABLE),
                                  "segment": n12.paired(seg[name], seg["TEACH"]), "via_204822": n12.paired(via[name], via["TEACH"])}
        pairs[f"{name}-NR1"] = {"network": n12.paired(net[name], net["NR1"]), "network_drop_unstable": n12.paired(net[name], net["NR1"], drop=UNSTABLE)}
    pairs["TEACH-NR1"] = {"network": n12.paired(net["TEACH"], net["NR1"]), "network_drop_unstable": n12.paired(net["TEACH"], net["NR1"], drop=UNSTABLE)}
    for label, (a, b) in AXES.items():
        pairs[label] = {"network": n12.paired(net[a], net[b]), "network_drop_unstable": n12.paired(net[a], net[b], drop=UNSTABLE)}
    report["pairs"] = pairs
    report["unstable"] = {k: net[k][UNSTABLE] for k in net}
    report["bands"] = {label: {k: statistics.fmean(net["TEACH"][x] - net[k][x] for x in net["TEACH"] if int(x.split("_")[1]) in hours) for k in cfg["final_names"]} for label, hours in n12.BANDS.items()}
    report["per_model"] = {k: {str(s): statistics.fmean(n12.network(m) for m in v.values() if m["nn12"]["model_seed"] == s) for s in sorted({m["nn12"]["model_seed"] for m in v.values()})} for k, v in rows.items()}
    report["places"] = {k: place_stats(rows[k]) for k in cfg["final_names"]}
    words = {name: word_of(pairs[f"{name}-TEACH"]["network"], cfg["rules"]) for name in cfg["final_names"]}
    report["reading"] = {"per_variant": words, **overall_of(words, pairs)}
    return {**report, "status": "done", "updated_unix": time.time()}


def render(report: dict) -> str:
    if report.get("status") != "done":
        return f"# NETH1 — 아직 끝나지 않았습니다\n\n남은 판: {json.dumps(report.get('missing'), ensure_ascii=False)}\n"
    f = lambda x: f"{x:+.2f}"  # noqa: E731
    t = report["table"]
    lines = ["# NETH1 — 이웃 신호 여지 재기(선생님 기준)", "", "검증 2일 46조각 × seed 5, 도로망 지연(초). 여지 = 변형 − TEACH, +면 변형이 짧음.", "",
             "| 정책 | 도로망 | 고정신호 대비 | − TEACH [t95] | 앞선 조각 | − NR1 | 읽기 |", "|---|---:|---:|---|---:|---:|---|"]
    for k in ("NR1", "TEACH", *report["variants"]):
        row = t[k]
        if k in report["variants"]:
            p = report["pairs"][f"{k}-TEACH"]["network"]
            q = report["pairs"][f"{k}-NR1"]["network"]
            cells = f"{f(p['mean'])} [{f(p['t95'][0])}, {f(p['t95'][1])}] | {p['positive']}/{p['n']} | {f(q['mean'])} | {report['reading']['per_variant'][k]}"
        elif k == "TEACH":
            q = report["pairs"]["TEACH-NR1"]["network"]
            cells = f" | | {f(q['mean'])} | 기준"
        else:
            cells = " | | | "
        lines.append(f"| {k} | {row['network_s']:.2f} | {row['vs_fixed_pct']:+.1f}% | {cells} |")
    lines += ["", "축별(참고): " + ", ".join(f"{k.replace('-', ' − ')} {f(report['pairs'][k]['network']['mean'])} [{f(report['pairs'][k]['network']['t95'][0])}, {f(report['pairs'][k]['network']['t95'][1])}]" for k in AXES),
              "0928 8시를 뺀 여지(참고): " + ", ".join(f"{k} {f(report['pairs'][f'{k}-TEACH']['network_drop_unstable']['mean'])}" for k in report["variants"]),
              "", f"**읽기: {report['reading']['word']}" + (f" (가장 큰 변형 {report['reading']['best']})" if report["reading"]["best"] else "") + f".** {report['reading']['next']}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- 실행 전 점검
def check(n3_root: Path, netr1_root: Path, netm1_root: Path | None, out: Path, work: Path, workers: int, cfg: dict, stored: bool = False) -> dict:
    """(1) 지문 (2) 점검 판에서 KEEP10 = NETM1A 코드 TEACH(같은 컴퓨터), stored면 저장 NETM1A TEACH 판과도 같음 (3) 네 변형 한 판씩:
    204822 시간표 어긋남 0·규칙 변경 0·돌려받기 변형은 곳마다 못 돌려받음 ≤ 1·바꿈 > 0."""
    out, work = Path(out), Path(work)
    if ne.evaluation_fingerprint() != n12.EVALUATION_FP or nr._code_fingerprint() != n12.NETWORK_FP or environment_fingerprint() != n12.ENVIRONMENT_FP:
        raise ValueError("12개 지도·평가·환경 지문이 기존 기준 실행과 다릅니다.")
    shutil.rmtree(work, ignore_errors=True)
    n12.prepare_caches()
    c = cfg["check"]
    models, stacks = x2.drivers(n3_root, netr1_root)
    labels = n12.config()["neighbor_labels"]
    full = (n12.config()["windows"], n12.config()["seeds"])
    pick = functools.partial(m1.check_job, c["window"], c["seed"])
    jobs = {"TEACH_old": (m1.job_worker, pick(m1.eval_jobs("TEACH", models, stacks, *full, work / "runs", work / "work", "CHECK", labels)))}
    for name in ("KEEP10", *cfg["final_names"]):
        jobs[name] = (job_worker, pick(eval_jobs(name, models, stacks, *full, work / "runs", work / "work", "CHECK", labels)))
    with n12.pool_of(max(1, min(workers, len(jobs)))) as pool:
        futures = {k: pool.submit(fn, j) for k, (fn, j) in jobs.items()}
        got = {k: f.result() for k, f in futures.items()}
    m = {k: w.read(Path(jobs[k][1]["target"]) / "metrics.json") for k in got if got[k]["ok"]}
    report: dict = {"ok_runs": {k: v["ok"] for k, v in got.items()}, "errors": {k: v.get("error") for k, v in got.items() if not v["ok"]}, "seconds": {k: v["seconds"] for k, v in got.items()},
                    "network": {k: v["network"]["mean_delay_s"] for k, v in m.items()}}
    same = "TEACH_old" in m and "KEEP10" in m and nm.same_values(m["TEACH_old"], m["KEEP10"])
    if same:
        old, new = m["TEACH_old"]["netm1"]["per_target"], m["KEEP10"]["neth1"]["per_target"]
        same = all({k: v for k, v in old[t].items() if k != "teacher"} == {k: v for k, v in new[t].items() if k != "teacher"} for t in THREE)
    report["keep10_equals_teach"] = bool(same)
    if stored:
        key = (f"{c['window'][0]}_{int(c['window'][1]):02d}", int(c["seed"]))
        saved = w.read(n12.policy_paths("TEACH", n12.config(), Path(netm1_root) / "final")[key])
        report["keep10_equals_stored"] = bool("KEEP10" in m and nm.same_values(m["KEEP10"], saved) and m["KEEP10"]["nn12"]["model_identity"] == saved["nn12"]["model_identity"])
        report["stored_network"] = saved["network"]["mean_delay_s"]
    variants = {}
    ok_variants = True
    for name in ("KEEP10", *cfg["final_names"]):
        if name not in m:
            ok_variants = False
            continue
        mm = m[name]
        per = mm["neth1"]["per_target"]
        free = VARIANTS[name]["free"]
        unabsorbed = {t: (0 if free else p.get("shifted", 0) - p.get("absorbed", 0)) for t, p in per.items()}
        info = {"targets": len(per), "shifted": {t: p.get("shifted", 0) for t, p in per.items()}, "decisions": {t: p.get("decision_points", 0) for t, p in per.items()},
                "unabsorbed": unabsorbed, "drift_s": {t: p.get("drift_s", 0) for t, p in per.items()} if free else None,
                "timetable": {k: mm["nn12"]["stats"].get(k) for k in ("timetable_checked", "timetable_mismatch", "timetable_past_midnight")},
                "rules_changed": sum(mm.get("guard", {}).get("changed_by_rules", {}).values()),
                "teacher_ms_mean": {t: 1000.0 * p["teacher"].get("seconds", 0.0) / max(1, p["teacher"].get("decisions", 0)) for t, p in per.items()},
                "teacher_ms_max": {t: p["teacher"].get("max_ms", 0) for t, p in per.items()}}
        want = len(THREE) if VARIANTS[name]["targets"] == "three" else 11
        info["ok"] = bool(len(per) == want and (info["timetable"]["timetable_mismatch"] or 0) == 0 and (info["timetable"]["timetable_checked"] or 0) > 0 and info["rules_changed"] == 0
                          and all(v <= 1 for v in unabsorbed.values()) and sum(info["shifted"].values()) > 0)
        ok_variants &= info["ok"]
        variants[name] = info
    report["variants"] = variants
    ok = all(report["ok_runs"].values()) and report["keep10_equals_teach"] and ok_variants
    if stored:
        ok = ok and report["keep10_equals_stored"]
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
    p.add_argument("--netm1")
    p.add_argument("--stored", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("run")
    for name in ("n3", "netr1", "out", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    for name in ("root", "netr1", "netm1", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    w.configure()
    torch.set_num_threads(1)
    if args.cmd == "make-config":
        print(json.dumps(make_config(), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        if args.stored and not args.netm1:
            parser.error("--stored에는 --netm1이 필요합니다.")
        report = check(Path(args.n3), Path(args.netr1), Path(args.netm1) if args.netm1 else None, Path(args.out), Path(args.work), args.workers, cfg, args.stored)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "run":
        return run_all(Path(args.n3), Path(args.netr1), Path(args.out), Path(args.work), args.shard, args.shards, args.workers, cfg)
    report = collect_report(Path(args.root), Path(args.netr1), Path(args.netm1), cfg)
    s2e._write(Path(args.out) / "judge.json", w.plain(report))
    (Path(args.out) / "summary.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
