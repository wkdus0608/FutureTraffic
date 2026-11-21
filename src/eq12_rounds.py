"""EQ12RK(추가 탐색) — 방법 1 여러 라운드(사전 등록 11절, 355절). 라운드 k는 기준 정책 B(k−1) 위에 라운드 학생을 하나 더 얹는다.

B(k−1) = 흉내 학생(난수 42) → 라운드 1 학생(R05, EQ12R1) → … → 라운드 k−1의 채택 학생. 학생마다 바로 앞 단계의 선택보다
확신할 때만 바꾼다(eq12_round.round_pick). 자료·굴림·이름표·학생 설정은 EQ12R1(eq12_round)과 같고, 바뀌는 것은 기준 정책뿐이다.
eq12_round·eq12_common·eq12_run은 고치지 않는다(EQ12P2·EQ12FINAL 설정이 지문을 확인함). 필요한 부분만 기준 정책을 바꿔 옮겼다.

Drive 구조: eq12_rk/round_<k>/{check,data,runs,models/<M|P>,status,summary,logs}, round_<k>/decision.json.

사용:
  .venv/bin/python src/eq12_rounds.py make-config --r1 <eq12_r1>
  .venv/bin/python src/eq12_rounds.py next --rk <eq12_rk> --r1 <eq12_r1>                       (다음 라운드 번호 또는 멈춤)
  .venv/bin/python src/eq12_rounds.py check --round 2 --im <eq12_im> --r1 <eq12_r1> --rk <eq12_rk> --out <dir> --work <dir>
  .venv/bin/python src/eq12_rounds.py run --round auto --im … --r1 … --rk <Drive>/eq12_rk --work /content/eq12k --shard 0 --shards 4 --workers 8
  .venv/bin/python src/eq12_rounds.py summary --round 2 --im … --r1 … --rk … --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import shutil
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
import eq12_round as rd  # noqa: E402

CONFIG = PROJECT / "config/eq12_rk_v1.json"
EXPERIMENT = "EQ12RK_V1"
KIND = "EQ12RK_ROUND_V1"
THRESHOLDS = {"R03": 0.03, "R05": 0.05, "R10": 0.10}
MODES = ("M", "P")                     # M = 이번 라운드 자료만, P = 앞 라운드 자료 + 이번 라운드 자료
FIRST_ROUND, MAX_ROUND = 2, 5
ADOPT = {"min_gain_s": 0.2}
R1_THRESHOLD = "R05"
CODE = ("src/eq12_common.py", "src/eq12_run.py", "src/eq12_round.py", "src/eq12_imit.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")
INPUTS = im.INPUTS
N = im.N_GREENS


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=float))
    tmp.replace(path)


# ----------------------------------------------------------------------------- 설정
def make_config(r1_root: Path) -> dict:
    r1c = rd.config()
    r1s = json.loads((Path(r1_root) / "summary" / "r1_summary.json").read_text())
    if not (r1s["decision"]["adopted"] and r1s["decision"]["method1_final"] == R1_THRESHOLD):
        raise SystemExit(f"EQ12R1 결정이 {R1_THRESHOLD} 채택이 아닙니다: {r1s['decision']}")
    done = rd.check_models(Path(r1_root) / "models")
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 11절(추가 탐색, 방법 1 여러 라운드)",
           "base": r1c["base"], "round1": {"threshold": R1_THRESHOLD, "models_sha256": {k: v for k, v in done["models_sha256"].items() if not k.startswith("holdout/")},
                                            "decision": r1s["decision"]},
           "rollout": {k: v for k, v in r1c["rollout"].items() if k != "salt"}, "salt_of_round": "eq12r<k>",
           "training": r1c["training"], "holdout": r1c["holdout"], "thresholds": THRESHOLDS, "modes": list(MODES), "adopt": ADOPT,
           "rounds": {"first": FIRST_ROUND, "max": MAX_ROUND},
           "data": r1c["data"], "screen": r1c["screen"],
           "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()}, "code_sha256": {c: _sha(PROJECT / c) for c in CODE},
           "r1_config_sha256": _sha(rd.CONFIG), "im_config_sha256": _sha(im.CONFIG)}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12RK 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if _sha(rd.CONFIG) != cfg["r1_config_sha256"] or _sha(im.CONFIG) != cfg["im_config_sha256"]:
        raise SystemExit("EQ12R1·EQ12IM 설정이 바뀌었습니다.")
    return cfg


def rollout_cfg(cfg: dict, k: int) -> dict:
    """eq12_round의 Collector가 읽는 모양({rollout: …, salt}). 라운드마다 다른 소금."""
    return {**cfg, "rollout": {**cfg["rollout"], "salt": f"eq12r{int(k)}"}}


def round_dir(rk_root: Path, k: int) -> Path:
    return Path(rk_root) / f"round_{int(k)}"


def cand_name(k: int, mode: str, thr: str) -> str:
    return f"r{int(k)}{mode}{thr}"


def candidates(cfg: dict, k: int) -> list[tuple[str, str, str]]:
    return [(cand_name(k, m, t), m, t) for m in cfg["modes"] for t in cfg["thresholds"]]


# ----------------------------------------------------------------------------- 라운드 결정과 다음 라운드
def decision_of(rk_root: Path, r1_root: Path, k: int) -> dict | None:
    """라운드 k의 결정(라운드 1은 EQ12R1 요약). 없으면 None."""
    if int(k) == 1:
        s = json.loads((Path(r1_root) / "summary" / "r1_summary.json").read_text())["decision"]
        return {"round": 1, "adopted": bool(s["adopted"]), "best": s["best"], "mode": None, "threshold": s["best"], "gain_s": s["gain_s"], "t95": s["t95"]}
    p = round_dir(rk_root, k) / "decision.json"
    return json.loads(p.read_text()) if p.exists() else None


def next_round(rk_root: Path, r1_root: Path, cfg: dict) -> dict:
    """{'round': k} = 지금 돌릴 라운드, 또는 {'stop': 이유, 'final_round': j}. 앞 라운드가 채택되지 않았으면 멈춘다."""
    k = 1
    while True:
        d = decision_of(rk_root, r1_root, k)
        if d is None:
            return {"round": k}
        if not d["adopted"]:
            return {"stop": f"라운드 {k} 미채택", "final_round": k - 1}
        if k >= int(cfg["rounds"]["max"]):
            return {"stop": f"라운드 {k}까지(최대) 끝", "final_round": k}
        k += 1


# ----------------------------------------------------------------------------- 기준 정책 B(k−1)(흉내 학생 → 라운드 학생들)
def chain_spec(cfg: dict, im_root: Path, r1_root: Path, rk_root: Path, upto: int) -> dict:
    """라운드 1~upto의 채택 학생 목록(파일 위치와 문턱). Drive 경로 그대로(일꾼은 local_chain으로 복사본을 씀)."""
    levels = [{"round": 1, "models": str(Path(r1_root) / "models"), "threshold": R1_THRESHOLD, "name": R1_THRESHOLD}]
    for j in range(2, int(upto) + 1):
        d = decision_of(rk_root, r1_root, j)
        if d is None or not d["adopted"]:
            raise SystemExit(f"라운드 {j}가 채택되지 않아 기준 정책에 넣을 수 없습니다: {d}")
        levels.append({"round": j, "models": str(round_dir(rk_root, j) / "models" / d["mode"]), "threshold": d["threshold"], "name": d["best"]})
    return {"im": str(Path(im_root) / "models"), "levels": levels}


def local_chain(spec: dict, cfg: dict, work: Path) -> dict:
    """기준 정책 파일을 런타임 안으로 복사하고 해시를 대조한다(IM은 설정, 라운드 1은 설정, 라운드 j≥2는 그 폴더의 done.json)."""
    dest = Path(work) / "chain"
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "im").mkdir(parents=True)
    for x in ec.TLS:
        name = im.model_path(Path("."), x, rd.BASE_SEED).name
        shutil.copy2(Path(spec["im"]) / name, dest / "im" / name)
        if _sha(dest / "im" / name) != cfg["base"]["models_sha256"][x]:
            raise SystemExit(f"IM 학생 해시가 다릅니다: {name}")
    levels = []
    for lv in spec["levels"]:
        d = dest / f"round_{lv['round']}"
        d.mkdir()
        src = Path(lv["models"])
        want = cfg["round1"]["models_sha256"] if lv["round"] == 1 else {k: v for k, v in json.loads((src / "done.json").read_text())["models_sha256"].items() if not k.startswith("holdout/")}
        for name, h in want.items():
            shutil.copy2(src / name, d / name)
            if _sha(d / name) != h:
                raise SystemExit(f"라운드 {lv['round']} 학생 해시가 다릅니다: {name}")
        levels.append({**lv, "models": str(d)})
    return {"im": str(dest / "im"), "levels": levels}


_WEIGHTS: dict = {}


def chain_weights(spec: dict) -> dict:
    """{'im': {곳: w}, 'levels': [({곳: [w, w, w]}, {곳: τ}), …]}. 일꾼 안에서 한 번만 읽는다."""
    key = json.dumps(spec, sort_keys=True)
    if key not in _WEIGHTS:
        seeds = rd.TRAINING["seeds"]
        imw = {x: im.load_model(Path(spec["im"]) / im.model_path(Path("."), x, rd.BASE_SEED).name) for x in ec.TLS}     # spec['im'] = 모델 12개가 든 폴더
        levels = []
        for lv in spec["levels"]:
            ws = {x: [rd.load_round(Path(lv["models"]) / f"{x}_s{s}.npz") for s in seeds] for x in ec.TLS}
            tau = json.loads((Path(lv["models"]) / "tau.json").read_text())
            levels.append((ws, {x: float(tau[x][lv["threshold"]]) for x in ec.TLS}))
        _WEIGHTS[key] = {"im": imw, "levels": levels}
    return _WEIGHTS[key]


class ChainStudent:
    """chooser 자리. 흉내 학생의 선택 b0 → 라운드 학생마다 b(j) = round_pick(이득(b(j−1)), b(j−1), τj). 신경망만."""

    def __init__(self, im_w: dict, levels: list[tuple[list[dict], float]]):
        self.im_w, self.levels = im_w, levels
        self.stats = Counter()

    def choose(self, z: np.ndarray, allowed, cur: int) -> int:
        allowed = sorted(int(a) for a in allowed)
        b = im.pick(im.scores(self.im_w, z), allowed, int(cur))
        for ws, tau in self.levels:
            g = rd.ensemble_gains(ws, z, [b])[0]
            b, _ = rd.round_pick(g, allowed, b, tau)
        return int(b)

    def __call__(self, sig, t, allowed):
        z = sig.obs(t, allowed)
        c = self.choose(z, allowed, int(sig.cur))
        b0 = im.pick(im.scores(self.im_w, z), sorted(allowed), int(sig.cur))
        self.stats["decisions"] += 1
        self.stats["changed"] += c != b0
        self.stats["keep"] += c == sig.cur
        return c


def students(spec: dict) -> dict[str, ChainStudent]:
    w = chain_weights(spec)
    return {x: ChainStudent(w["im"][x], [(ws[x], tau[x]) for ws, tau in w["levels"]]) for x in ec.TLS}


def chain_choose_batch(spec: dict, x: str, obs: np.ndarray, allowed: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """저장 자료 점들의 기준 선택(P 자료의 앞 라운드 점을 지금 기준 정책으로 다시 계산)."""
    st = students(spec)[x]
    return np.array([st.choose(obs[i], np.flatnonzero(allowed[i]).tolist(), int(cur[i])) for i in range(len(obs))], np.int64)


# ----------------------------------------------------------------------------- 수집(eq12_round과 같고 기준 정책만 B(k−1))
class ChainCollector(rd.Collector):
    def __init__(self, pool, job: dict, cfg: dict, spec: dict, state_dir: Path, limit: int | None = None):
        super().__init__(pool, job, cfg, None, state_dir, limit)
        self.spec = spec
        self.chain = students(spec)

    def after_meter(self, conn, meter, t: int) -> None:
        """eq12_round.Collector.after_meter와 같다. 표본 점의 기준 선택만 B(k−1)이고, 굴림은 rollout_chain이다."""
        raw = getattr(conn, "_conn", conn)
        if self.zone is None:
            self.zone = rd.ZoneCost(meter)
        else:
            self.zone.update(meter)
        for k in self.marks.pop(int(t), []):
            p = self.points[k]
            p["main_delay"] = {x: self.zone.cum[x] - p["cum0"][x] for x in ec.TLS}
            p["main_jam"] = rd.jam_of(meter)
            del p["cum0"]
        ho = float(self.job["handover"])
        if t < ho:
            return
        if len(self.signals) < len(ec.TLS) or any(s.cur is None for s in self.signals.values()):
            self.counts["before_all_taken_over"] += 1
            return
        deciding = []
        for x in ec.TLS:
            opts = rd.peek(self.signals.get(x), t)
            if opts is not None:
                self.counts["decisions"] += 1
                if len(opts) >= 2:
                    deciding.append((x, opts))
        elapsed = t - ho
        chosen = []
        for x, opts in deciding:
            c = self.by_tls[x]
            c["choices"] += 1
            if not rd.sampled(self.r["salt"], x, self.job["sid"], elapsed, self.r["fraction"]):
                continue
            c["sampled"] += 1
            if elapsed > float(self.r["last_start_s"]):
                c["late_skipped"] += 1
                continue
            if self.limit is not None and c["points"] >= self.limit:
                continue
            c["points"] += 1
            chosen.append((x, opts))
        if not chosen:
            return
        files = self._files(Path(self.job["run_dir"]))
        stem = self.state_dir / f"s{self.snapshots:04d}"
        self.snapshots += 1
        raw.simulation.saveState(str(stem.with_suffix(".xml")))
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        pts = []
        for x, opts in chosen:
            sig = self.signals[x]
            z = sig.obs(t, opts)
            b = self.chain[x].choose(z, opts, int(sig.cur))
            pts.append({"tls": x, "options": opts, "im": int(b), "cur": int(sig.cur), "z": z.tolist()})
        snap = {"t0": int(t), "handover": ho, "origin": float(self.job["origin"]), "meter": rd.meter_state(meter),
                "signals": {x: rd.signal_state(s) for x, s in self.signals.items()}, "tls": {x: raw.trafficlight.getRedYellowGreenState(x) for x in ec.TLS},
                "points": pts, "deciding": [x for x, _ in deciding]}
        stem.with_suffix(".pkl").write_bytes(pickle.dumps(snap))
        H = int(self.r["horizon_s"])
        base_job = {"stem": str(stem), "files": str(files), "eval_seed": int(self.job["seed"]), "horizon_s": H, "spec": self.spec,
                    "tolerance": float(self.r["restore_tolerance"])}
        for p in pts:
            k = len(self.points)
            self.points.append({**p, "t0": int(t), "elapsed": float(elapsed), "stem": stem.name, "cum0": dict(self.zone.cum), "rollouts": {}})
            self.marks[int(t) + H].append(k)
            for a in p["options"]:
                self.futures.append((k, int(a), self.pool.submit(rollout_chain, {**base_job, "tls": p["tls"], "candidate": int(a)})))
        self.counts["points"] += len(pts)
        self.counts["rollouts"] += sum(len(p["options"]) for p in pts)


def rollout_chain(job: dict) -> dict:
    """eq12_round.rollout과 같다. 그 뒤 운전과 저장 선택 대조가 B(k−1)이다."""
    import os
    import tempfile
    started = time.monotonic()
    env = None
    fd, coll = tempfile.mkstemp(prefix="eq12k_coll_", suffix=".xml")
    os.close(fd)
    try:
        env, raw, meter, lays, snap = rd.restore({**job, "collisions": coll})
        t0, H, tls = int(snap["t0"]), int(job["horizon_s"]), str(job["tls"])
        chain = students(job["spec"])
        trail: list = []
        signals = {}
        for x in ec.TLS:
            chooser = rd.FirstChoice(chain[x], t0, int(job["candidate"]) if x == tls else None)
            sig = rd.TrailSignal(lays[x], snap["handover"], chooser, meter, snap["origin"])
            for k, v in snap["signals"][x].items():
                setattr(sig, k, v)
            sig.trail = trail
            signals[x] = sig
        if any(s.cur is None for s in signals.values()):
            raise ValueError("저장 상태에 아직 넘겨받지 않은 곳이 있습니다.")
        point = next(p for p in snap["points"] if p["tls"] == tls)
        options = rd.peek(signals[tls], t0)
        if options != point["options"]:
            raise ValueError(f"복원 뒤 {tls} 허용 {options}이 저장 {point['options']}과 다릅니다.")
        z = signals[tls].obs(t0, options)
        gap = float(np.max(np.abs(z - np.asarray(point["z"], np.float32))))
        if gap > float(job["tolerance"]):
            raise ValueError(f"복원 뒤 {tls} 입력 68칸이 저장과 다릅니다(최대 차이 {gap:.3g}).")
        b = chain[tls].choose(z, options, int(signals[tls].cur))
        if b != int(point["im"]):
            raise ValueError(f"복원 뒤 {tls} 기준 선택 {b}이 저장 {point['im']}과 다릅니다.")
        zone = rd.ZoneCost(meter)
        for s in signals.values():
            s.tick(raw, t0)
        if not signals[tls].chooser.used:
            raise ValueError(f"{tls}: 굴림 첫 판단에서 후보가 쓰이지 않았습니다.")
        for _ in range(H):
            raw.simulationStep()
            t = int(round(raw.simulation.getTime()))
            meter.tick(raw, t)
            zone.update(meter)
            if t >= t0 + H:
                break
            for s in signals.values():
                s.tick(raw, t)
        jam = rd.jam_of(meter)
        env.close()
        env = None
        import eq12_run as er
        col = er.place_collisions(Path(coll), lays, t0)
        return {"ok": True, "candidate": int(job["candidate"]), "delay": dict(zone.cum), "jam": jam, "z_gap": gap, "collisions": col,
                "trail": trail, "seconds": time.monotonic() - started}
    except BaseException as error:  # noqa: BLE001
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        Path(coll).unlink(missing_ok=True)


def collect_job(job: dict, pool, cfg: dict, limit: int | None = None) -> dict:
    """자료 판 하나: B(k−1) 운전 + 표본 굴림 → <out>/data/<sid>.npz, <out>/runs/<name>.json.gz."""
    import eq12_run as er
    run_dir = Path(job["work"]) / job["name"]
    job = {**job, "run_dir": str(run_dir)}
    state_dir = Path(job["work"]) / f"{job['name']}_states"
    shutil.rmtree(state_dir, ignore_errors=True)
    col = ChainCollector(pool, job, cfg, job["spec"], state_dir, limit)
    seats = students(job["spec"])
    started = time.time()
    with rd.collecting(col):
        r = er.run_window(job, lambda x: seats[x])
    main_s = time.time() - started
    info = col.finish()
    r.update(role="data", sid=job["sid"], seat_stats={x: dict(s.stats) for x, s in seats.items()}, collect=info, main_seconds=round(main_s, 1),
             total_seconds=round(time.time() - started, 1), chain=[lv["name"] for lv in job["spec"]["levels"]])
    arrays = rd.points_to_arrays(col.points, cfg)
    r["data_points"] = int(len(arrays["place"]))
    r["restore"] = {"checked": sum("restore" in p for p in col.points), "trail_same": sum(bool(p.get("restore", {}).get("trail_same")) for p in col.points)}
    out = Path(job["out"])
    dest = out / "data" / f"{job['sid']}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(dest)
    r["data_sha256"] = _sha(dest)
    rd._write_run(out / "runs" / f"{job['name']}.json.gz", r)
    return {"name": job["name"], "seconds": r["total_seconds"], "points": r["data_points"], "rollouts": info["rollouts"]}


def data_jobs(cfg: dict, k: int, out: Path, work: Path, spec: dict) -> list[dict]:
    import eq12_run as er
    rows = []
    for w in cfg["data"]["windows"]:
        d, h = str(w["date"]), int(w["hour"])
        rows.append({"name": f"r{k}data_{w['sid']}", "sid": w["sid"], "date": d, "hour": h, "seed": int(w["seed"]), "policy": "chain_collect",
                     "handover": er.handover_of(d, h), "origin": h * 3600 - rd._warmup(), "out": str(out), "work": str(work), "spec": spec})
    return rows


# ----------------------------------------------------------------------------- 학습(M = 이번 자료, P = 앞 라운드 자료 + 이번 자료)
def load_source(data_dir: Path, cfg: dict) -> dict[str, dict]:
    """자료 폴더 → 곳마다 obs·allowed·im(그 자료를 모을 때의 기준 선택)·cost·cur·date."""
    out = rd.load_points(data_dir, cfg)
    return out


def prepare(sources: list[tuple[dict, bool]], spec: dict) -> dict[str, dict]:
    """[(load_source 결과, 기준 선택을 지금 기준 정책으로 다시 계산할지)] → 곳마다 학습 입력(rd.train과 같은 거르기)."""
    prepared = {}
    for x in ec.TLS:
        parts = []
        for pts, recompute in sources:
            d = pts[x]
            if d is None:
                continue
            mask = d["allowed"].astype(bool) & np.isfinite(d["cost"])
            base = chain_choose_batch(spec, x, d["obs"], d["allowed"].astype(bool), d["cur"]) if recompute else d["im"].astype(np.int64)
            ok = mask[np.arange(len(base)), base] & (mask.sum(axis=1) >= 2)
            g = rd.gains_of(d["cost"][ok].astype(np.float64), base[ok], mask[ok])
            parts.append({"x": d["obs"][ok], "base": base[ok], "gains": g, "mask": mask[ok], "date": d["date"][ok], "dropped": int((~ok).sum()),
                          "recomputed_changed": int((base != d["im"]).sum()) if recompute else 0})
        if not parts:
            continue                                    # 그 곳 자료가 없음(시험용 가짜 자료만, 실제 자료는 12곳 모두 있음)
        prepared[x] = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "base", "gains", "mask", "date")}
        prepared[x]["dropped"] = sum(p["dropped"] for p in parts)
        prepared[x]["recomputed_changed"] = sum(p["recomputed_changed"] for p in parts)
        prepared[x]["sources"] = [int(len(p["base"])) for p in parts]
    return prepared


def train_mode(prepared: dict, cfg: dict, out: Path, workers: int, meta: dict) -> dict:
    """eq12_round.train과 같은 학습·문턱 계산(최종 3개 + 날짜 보류 3개 → τ). out/{곳}_s{n}.npz, tau.json, train_report.json, done.json."""
    st = cfg["training"]
    hold = set(cfg["holdout"]["dates"])
    jobs = []
    for x, d in prepared.items():
        keep = ~np.isin(d["date"], list(hold))
        for s in st["seeds"]:
            jobs.append(((x, s, "final"), d["x"], d["base"], d["gains"], s, st))
            jobs.append(((x, s, "holdout"), d["x"][keep], d["base"][keep], d["gains"][keep], s, st))
    fitted = {}
    with rd.pool_of(workers) as pool:
        for f in as_completed([pool.submit(rd._fit_job, j) for j in jobs]):
            key, w, took = f.result()
            fitted[key] = w
    out = Path(out)
    report = {"experiment": EXPERIMENT, **meta, "training": st, "holdout": cfg["holdout"], "places": {}}
    hashes = {}
    for x, d in prepared.items():
        finals = [fitted[(x, s, "final")] for s in st["seeds"]]
        holds = [fitted[(x, s, "holdout")] for s in st["seeds"]]
        for s, w in zip(st["seeds"], finals):
            hashes[f"{x}_s{s}.npz"] = rd.save_round(out / f"{x}_s{s}.npz", w, {"kind": rd.KIND, "tls": x, "seed": s, "role": "final", **meta})
        for s, w in zip(st["seeds"], holds):
            hashes[f"holdout/{x}_s{s}.npz"] = rd.save_round(out / "holdout" / f"{x}_s{s}.npz", w, {"kind": rd.KIND, "tls": x, "seed": s, "role": "holdout", **meta})
        isin = np.isin(d["date"], list(hold))
        rep = {"points": int(len(d["base"])), "sources": d["sources"], "dropped": d["dropped"], "recomputed_changed": d["recomputed_changed"],
               "holdout_points": int(isin.sum())}
        if isin.any():
            gh = rd.ensemble_gains(holds, d["x"][isin], d["base"][isin])
            bo = rd.best_other(gh, d["mask"][isin], d["base"][isin])
            tau = rd.thresholds_of(bo, cfg["thresholds"])
            real = d["gains"][isin]
            arg = np.where(d["mask"][isin] & (np.arange(N)[None, :] != d["base"][isin][:, None]), gh, -np.inf).argmax(axis=1)
            realized = real[np.arange(int(isin.sum())), arg]
            rep["tau"] = tau
            rep["holdout"] = {k: {"changed_share": float((bo >= t).mean()), "realized_gain_mean": float(np.nanmean(realized[bo >= t])) if (bo >= t).any() else None}
                              for k, t in tau.items()}
        else:
            rep["tau"] = {k: math.inf for k in cfg["thresholds"]}
        report["places"][x] = rep
    (out / "tau.json").write_text(json.dumps({x: report["places"][x]["tau"] for x in prepared}, ensure_ascii=False, indent=1))
    hashes["tau.json"] = _sha(out / "tau.json")
    (out / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    (out / "done.json").write_text(json.dumps({"experiment": EXPERIMENT, **meta, "models_sha256": hashes}, ensure_ascii=False, indent=1))
    return report


def train_round(k: int, cfg: dict, this_data: Path, prev_data: Path, spec: dict, out_models: Path, workers: int) -> dict:
    rc = rollout_cfg(cfg, k)
    this = load_source(this_data, rc)
    prev = load_source(prev_data, rc)
    reports = {}
    for mode in cfg["modes"]:
        sources = [(this, False)] if mode == "M" else [(prev, True), (this, False)]
        prepared = prepare(sources, spec)
        reports[mode] = train_mode(prepared, cfg, Path(out_models) / mode, workers, {"round": int(k), "mode": mode})
    return reports


# ----------------------------------------------------------------------------- 거르기
def screen_jobs(cfg: dict, k: int, out: Path, work: Path) -> list[dict]:
    """후보 6개 × 46조각 × SUMO 난수 3. 기준 정책·고정신호 판은 앞 라운드·EQ12IM·EQ12R1 저장 판."""
    import eq12_run as er
    rows = []
    for d, h in cfg["screen"]["windows"]:
        d, h = str(d), int(h)
        for s in cfg["screen"]["seeds"]:
            for name, mode, thr in candidates(cfg, k):
                rows.append({"name": f"{d}_{h:02d}_{name}_{s}", "date": d, "hour": h, "seed": int(s), "policy": name, "mode": mode, "threshold": thr,
                             "handover": er.handover_of(d, h), "out": str(out), "work": str(work)})
    return rows


def screen_job(job: dict) -> dict:
    """후보 = B(k−1) 위에 라운드 k 학생(모드 폴더, 문턱)."""
    import eq12_run as er
    spec = {**job["spec"], "levels": [*job["spec"]["levels"], {"round": job["round"], "models": job["models"], "threshold": job["threshold"], "name": job["policy"]}]}
    seats = students(spec)
    r = er.run_window(job, lambda x: seats[x])
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    r["chain"] = [lv["name"] for lv in spec["levels"]]
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": r["seconds"]}


def base_runs(cfg: dict, k: int, im_root: Path, r1_root: Path, rk_root: Path) -> dict[str, Path]:
    """거르기 비교용: 고정신호(난수 42 EQ12IM, 43·44 EQ12R1)와 기준 정책 B(k−1)(라운드 2는 EQ12R1 R05, 그 뒤는 앞 라운드 채택 후보)."""
    prev = decision_of(rk_root, r1_root, k - 1)
    base_name = prev["best"]
    base_root = Path(r1_root) if k - 1 == 1 else round_dir(rk_root, k - 1)
    paths = {}
    for d, h in cfg["screen"]["windows"]:
        for s in cfg["screen"]["seeds"]:
            w = f"{d}_{int(h):02d}"
            paths[f"{w}_fixc_{s}"] = (Path(im_root) if s == 42 else Path(r1_root)) / "runs" / f"{w}_fixc_{s}.json.gz"
            paths[f"{w}_base_{s}"] = base_root / "runs" / f"{w}_{base_name}_{s}.json.gz"
    return paths


# ----------------------------------------------------------------------------- 점검
def check_job(cfg: dict, k: int, name: str, spec: dict, saved: Path, out: Path, work: Path, pool, limit: int) -> dict:
    """거르기 조각 하나를 수집 장치를 켜고 B(k−1)로 돌려, B(k−1)의 저장 거르기 판과 같은지 + 굴림 복원 확인(EQ12R1 점검과 같음)."""
    import eq12_run as er
    d, h = name.split("_")
    job = {"name": f"check_{name}", "sid": f"check_{name}", "date": d, "hour": int(h), "seed": 42, "policy": "chain_collect",
           "handover": er.handover_of(d, int(h)), "origin": int(h) * 3600 - rd._warmup(), "out": str(out), "work": str(work), "spec": spec}
    got = collect_job(job, pool, rollout_cfg(cfg, k), limit=limit)
    mine = rd._load(Path(out) / "runs" / f"{job['name']}.json.gz")
    old = rd._load(saved)
    z = np.load(Path(out) / "data" / f"{job['sid']}.npz")
    rep = {"round": int(k), "name": name, "same_as_saved": bool(mine["network"] == old["network"] and mine["places"] == old["places"] and mine["signals"] == old["signals"]),
           "network": [mine["network"]["mean_delay_s"], old["network"]["mean_delay_s"]], "points": int(len(z["place"])),
           "rollouts": mine["collect"]["rollouts"], "failures": mine["collect"]["rollout_failures"], "first_failure": mine["collect"]["first_failure"],
           "trail_same": int((z["trail_same"] == 1).sum()), "trail_checked": int((z["trail_same"] >= 0).sum()), **got}
    rep["ok"] = bool(rep["same_as_saved"] and rep["failures"] == 0 and rep["trail_checked"] > 0)
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행(라운드 하나)
def _status(path: Path, **kw) -> None:
    _write_json(path, kw)


def run(k_arg: str, im_root: Path, r1_root: Path, rk_root: Path, work: Path, shard: int, shards: int, workers: int, check_limit: int = 3) -> int:
    cfg = config()
    rk_root, work = Path(rk_root), Path(work)
    nxt = next_round(rk_root, r1_root, cfg)
    if k_arg == "auto":
        if "stop" in nxt:
            print(f"더 돌릴 라운드가 없습니다: {nxt['stop']}(방법 1 여러 라운드 결과 = 라운드 {nxt['final_round']}까지)", flush=True)
            return 0
        k = int(nxt["round"])
    else:
        k = int(k_arg)
        if nxt.get("round") != k:
            raise SystemExit(f"지금 돌릴 라운드는 {nxt}입니다(요청 {k}).")
    if k < FIRST_ROUND:
        raise SystemExit("라운드 1은 EQ12R1입니다.")
    out = round_dir(rk_root, k)
    status = out / "status" / f"shard{shard}.json"
    print(f"라운드 {k} 조각 {shard}", flush=True)
    spec = local_chain(chain_spec(cfg, im_root, r1_root, rk_root, k - 1), cfg, work / f"round_{k}")
    rc = rollout_cfg(cfg, k)
    with rd.pool_of(workers) as pool:
        chk = out / "check" / f"shard{shard}.json"
        if not chk.exists():
            _status(status, round=k, phase="check", done=False, ok=True)
            names = [f"{d}_{int(h):02d}" for d, h in cfg["screen"]["windows"]]
            pick = names[(7 + 11 * shard) % len(names)]
            saved = base_runs(cfg, k, im_root, r1_root, rk_root)[f"{pick}_base_42"]
            rep = check_job(cfg, k, pick, spec, saved, out / "check", work / f"round_{k}" / "check", pool, check_limit)
            _write_json(chk, rep)
            print("점검", json.dumps(rep, ensure_ascii=False), flush=True)
        rep = json.loads(chk.read_text())
        if not rep.get("ok"):
            _status(status, round=k, phase="check", done=True, ok=False, failed=1, check=rep)
            print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False), flush=True)
            return 1
        mine = [j for i, j in enumerate(data_jobs(cfg, k, out, work / f"round_{k}" / "data", spec)) if i % shards == shard]
        todo = [j for j in mine if not (out / "data" / f"{j['sid']}.npz").exists()]
        done = failed = 0
        _status(status, round=k, phase="data", jobs=len(mine), left=len(todo), finished=len(mine) - len(todo), failed=0, done=False, ok=True)
        for j in todo:
            try:
                r = collect_job(j, pool, rc)
                done += 1
                print(f"자료 끝 {r['name']} {r['seconds']}초 점 {r['points']} 굴림 {r['rollouts']}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"자료 실패 {j['name']}: {e!r}", flush=True)
            _status(status, round=k, phase="data", jobs=len(mine), left=len(todo) - done - failed, finished=len(mine) - len(todo) + done, failed=failed, done=False, ok=failed == 0)
        if failed:
            _status(status, round=k, phase="data", jobs=len(mine), failed=failed, done=True, ok=False)
            return 1
    models = out / "models"
    if shard == 0 and not all((models / m / "done.json").exists() for m in cfg["modes"]):
        while not all((out / "data" / f"{w['sid']}.npz").exists() for w in cfg["data"]["windows"]):
            _status(status, round=k, phase="wait-data", done=False, ok=True)
            print(time.strftime("%H:%M"), "다른 조각 자료를 기다리는 중", flush=True)
            time.sleep(120)
        _status(status, round=k, phase="train", done=False, ok=True)
        prev_dir = Path(r1_root) / "data" if k - 1 == 1 else round_dir(rk_root, k - 1) / "data"
        local = {}
        for tag, src in (("this", out / "data"), ("prev", prev_dir)):
            local[tag] = work / f"round_{k}" / f"train_{tag}"
            local[tag].mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(16) as tp:
                list(tp.map(lambda w, s=src, d=local[tag]: shutil.copy2(s / f"{w['sid']}.npz", d / f"{w['sid']}.npz"), cfg["data"]["windows"]))
        tmp = work / f"round_{k}" / "models_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        train_round(k, cfg, local["this"], local["prev"], spec, tmp, workers)
        for m in cfg["modes"]:
            shutil.copytree(tmp / m, models / m, dirs_exist_ok=True)
    while not all((models / m / "done.json").exists() for m in cfg["modes"]):
        _status(status, round=k, phase="wait-models", done=False, ok=True)
        print(time.strftime("%H:%M"), "라운드 학생을 기다리는 중(조각 0이 학습)", flush=True)
        time.sleep(120)
    local_models = work / f"round_{k}" / "models"
    shutil.rmtree(local_models, ignore_errors=True)
    shutil.copytree(models, local_models)
    for m in cfg["modes"]:
        done_m = json.loads((local_models / m / "done.json").read_text())
        for name, h in done_m["models_sha256"].items():
            if _sha(local_models / m / name) != h:
                raise SystemExit(f"라운드 {k} {m} 학생 해시가 다릅니다: {name}")
    jobs = [j for i, j in enumerate(screen_jobs(cfg, k, out, work / f"round_{k}" / "screen")) if i % shards == shard]
    todo = [{**j, "spec": spec, "round": k, "models": str(local_models / j["mode"])} for j in jobs if not (out / "runs" / f"{j['name']}.json.gz").exists()]
    done = failed = 0
    _status(status, round=k, phase="screen", jobs=len(jobs), left=len(todo), finished=len(jobs) - len(todo), failed=0, done=not todo, ok=True)
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(screen_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"거르기 끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"거르기 실패 {futs[f]['name']}: {e!r}", flush=True)
            _status(status, round=k, phase="screen", jobs=len(jobs), left=len(todo) - done - failed, finished=len(jobs) - len(todo) + done, failed=failed,
                    done=done + failed == len(todo), ok=failed == 0)
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약·결정
def summary(k: int, im_root: Path, r1_root: Path, rk_root: Path, out: Path, partial: bool = False, write_decision: bool = True) -> dict:
    cfg = config()
    root = round_dir(rk_root, k)
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in screen_jobs(cfg, k, root, Path("/tmp"))}
    paths.update(base_runs(cfg, k, im_root, r1_root, rk_root))
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    names = [c for c, _, _ in candidates(cfg, k)]
    pols = ["fixc", "base", *names]
    by = {p: defaultdict(list) for p in pols}
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
    ns = len(cfg["screen"]["seeds"])
    full = [w for w in by["base"] if all(len(by[p].get(w, [])) == ns for p in pols)]
    sub = {p: {w: by[p][w] for w in full} for p in pols}
    prev = decision_of(rk_root, r1_root, k - 1)
    rep: dict = {"experiment": EXPERIMENT, "round": int(k), "base": prev["best"], "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    if full:
        rows = {c: {"vs_base": im._paired(sub[c], sub["base"], im._net), "vs_fixc": im._paired(sub[c], sub["fixc"], im._net)} for c in names}
        rows["base"] = {"vs_fixc": im._paired(sub["base"], sub["fixc"], im._net)}
        rep["compare"] = rows
        best = max(names, key=lambda c: rows[c]["vs_base"]["gain_s"])
        b = rows[best]["vs_base"]
        adopted = bool(len(full) == len(cfg["screen"]["windows"]) and b["gain_s"] >= float(cfg["adopt"]["min_gain_s"]) and b["t95"][0] > 0)
        mode, thr = next((m, t) for c, m, t in candidates(cfg, k) if c == best)
        rep["decision"] = {"round": int(k), "best": best, "mode": mode, "threshold": thr, "gain_s": b["gain_s"], "t95": b["t95"], "adopted": adopted,
                           "base": prev["best"], "network_s": rows[best]["vs_fixc"]["a_s"], "complete": len(full) == len(cfg["screen"]["windows"])}
        jam = ("20220823", 8)
        if jam in full:
            rest = {p: {w: v for w, v in sub[p].items() if w != jam} for p in (best, "base")}
            rep["best_without_0823_08"] = im._paired(rest[best], rest["base"], im._net)
        rep["places"] = {x: im._paired(sub[best], sub["base"], im._place(x)) for x in ec.TLS}
        rep["changed_share"] = {c: rd._share([r["seat_stats"].get(x, {}) for v in sub[c].values() for r in v for x in ec.TLS]) for c in names}
        rep["safety"] = {p: {"place_collisions": sum(sum(r["place_collisions"].values()) for v in sub[p].values() for r in v),
                             "min_green_violations": sum(sum(s.get("min_green_violations", 0) for s in r["signals"].values()) for v in sub[p].values() for r in v),
                             "collisions_total": sum(r.get("collisions_total") or 0 for v in sub[p].values() for r in v)} for p in pols}
    tr = {m: (root / "models" / m / "train_report.json") for m in cfg["modes"]}
    rep["training"] = {m: ({x: {kk: v[kk] for kk in ("points", "sources", "dropped", "recomputed_changed", "tau")} for x, v in json.loads(p.read_text())["places"].items()}
                           if p.exists() else None) for m, p in tr.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / f"r{k}_summary.json", rep)
    (out / f"r{k}_summary.md").write_text(markdown(rep))
    if write_decision and rep.get("decision", {}).get("complete") and not missing:
        _write_json(root / "decision.json", rep["decision"])
    return rep


def markdown(rep: dict) -> str:
    k = rep["round"]
    L = [f"# {rep['experiment']} 방법 1 라운드 {k}(기준 정책 = {rep['base']}까지, 판 {rep['runs']}/{rep['expected_runs']}, 거르기 2일 {rep['windows']}조각 × 난수 3, 추가 탐색)", ""]
    if not rep.get("compare"):
        return "\n".join(L) + "(판이 모자람)\n"
    L += ["| 후보 | 도로망 | − 고정신호 | 감소율 | − 기준 정책 [t95] | 짧은 조각 | 흉내 대비 바꾼 비율 |", "|---|---:|---:|---:|---:|---:|---:|"]
    b = rep["compare"]["base"]["vs_fixc"]
    L.append(f"| 기준({rep['base']}) | {b['a_s']:.2f} | {b['gain_s']:+.2f} | {b['pct']:+.1f}% | — | — | — |")
    for c, v in rep["compare"].items():
        if c == "base":
            continue
        f, g = v["vs_fixc"], v["vs_base"]
        L.append(f"| {c} | {f['a_s']:.2f} | {f['gain_s']:+.2f} | {f['pct']:+.1f}% | {g['gain_s']:+.2f} [{g['t95'][0]:+.2f}, {g['t95'][1]:+.2f}] | {g['a_shorter']}/{g['windows']} | "
                 f"{rep['changed_share'][c]['changed_share']:.3f} |")
    d = rep["decision"]
    L += ["", f"고르기: **{d['best']}**(− 기준 {d['gain_s']:+.2f} [{d['t95'][0]:+.2f}, {d['t95'][1]:+.2f}]) → {'채택, 다음 라운드의 기준 정책' if d['adopted'] else '미채택, 여러 라운드 멈춤'}"]
    w = rep.get("best_without_0823_08")
    if w:
        L.append(f"참고(0823 8시 뺌): {w['gain_s']:+.2f} [{w['t95'][0]:+.2f}, {w['t95'][1]:+.2f}]")
    L.append("곳마다(고른 후보 − 기준): " + ", ".join(f"{x} {v['gain_s']:+.2f}" for x, v in rep["places"].items()))
    L.append("충돌(교차로 안·도로망): " + ", ".join(f"{p} {v['place_collisions']}·{v['collisions_total']}" for p, v in rep["safety"].items()))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--r1", type=Path, required=True)
    n = sub.add_parser("next")
    n.add_argument("--rk", type=Path, required=True)
    n.add_argument("--r1", type=Path, required=True)
    for name in ("check", "run", "summary"):
        c = sub.add_parser(name)
        c.add_argument("--round", required=True)
        c.add_argument("--im", type=Path, required=True)
        c.add_argument("--r1", type=Path, required=True)
        c.add_argument("--rk", type=Path, required=True)
        if name == "summary":
            c.add_argument("--out", type=Path, required=True)
            c.add_argument("--partial", action="store_true")
        else:
            c.add_argument("--work", type=Path, required=True)
            c.add_argument("--workers", type=int, default=8 if name == "run" else 4)
        if name == "check":
            c.add_argument("--out", type=Path, required=True)
            c.add_argument("--name", default="20220823_03")
            c.add_argument("--limit", type=int, default=3)
        if name == "run":
            c.add_argument("--shard", type=int, required=True)
            c.add_argument("--shards", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config(a.r1)
        print(json.dumps({"data": len(cfg["data"]["windows"]), "screen": len(cfg["screen"]["windows"]), "candidates": len(cfg["modes"]) * len(cfg["thresholds"])}, ensure_ascii=False))
        return 0
    if a.cmd == "next":
        print(json.dumps(next_round(a.rk, a.r1, config()), ensure_ascii=False))
        return 0
    if a.cmd == "check":
        cfg = config()
        k = int(a.round)
        spec = local_chain(chain_spec(cfg, a.im, a.r1, a.rk, k - 1), cfg, a.work)
        saved = base_runs(cfg, k, a.im, a.r1, a.rk)[f"{a.name}_base_42"]
        with rd.pool_of(a.workers) as pool:
            rep = check_job(cfg, k, a.name, spec, saved, a.out, a.work / "check", pool, a.limit)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0 if rep["ok"] else 1
    if a.cmd == "run":
        return run(a.round, a.im, a.r1, a.rk, a.work, a.shard, a.shards, a.workers)
    rep = summary(int(a.round), a.im, a.r1, a.rk, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
