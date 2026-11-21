"""EQ12FINAL(7단계 최종 확인) — 검증 2일 230판에서 방법 1·2 최종을 고정신호·선생님과 같은 판으로 재고 12행 표·안전을 낸다
(사전 등록 7절 '7단계 세부').

방법 1 최종 = IM 난수 42 + 라운드 학생 R05(350절), 방법 2 최종 = p2s43e1500(352절). 두 방법 판은 EQ12PET 기록기를 켜고 돌아
넘겨받은 뒤 전환마다 PET를 잰다(기록기는 신호 뒤 고리로만 붙인다. eq12_common·eq12_run은 고치지 않는다).
고정신호 = EQ12FIXC 심판 판, 선생님 = EQ12TEACH 심판 판(같은 230판, 같은 측정기).

사용:
  .venv/bin/python src/eq12_final.py make-config --im <eq12_im> --r1 <eq12_r1> --p2 <eq12_p2>
  .venv/bin/python src/eq12_final.py check --im <eq12_im> --r1 <eq12_r1> --p2 <eq12_p2> --out <dir> --work <dir>
  .venv/bin/python src/eq12_final.py run --im … --r1 … --p2 … --out <Drive>/eq12_final --work /content/eq12f --shard 0 --shards 4 --workers 8
  .venv/bin/python src/eq12_final.py summary --root <eq12_final> --fixc <eq12_fixc> --teach <eq12_teach> --out <dir>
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

CONFIG = PROJECT / "config/eq12_final_v1.json"
EXPERIMENT = "EQ12FINAL_V1"
POLICIES = {"m1": "방법 1 최종: IM 난수 42 + 라운드 학생 R05(350절)", "m2": "방법 2 최종: 공유 PPO p2s43e1500(352절)"}
M1_THRESHOLD = "R05"
M2_CANDIDATE = (43, 1500)
CHECK = {"window": ["20220823", 3], "seed": 42}
BLOCKED_S = 10.0                     # EQ12PET와 같은 막힘 정의(끝나는 녹색 차가 겹치는 구역에 10초 이상)
JAM = ("20220928", 8)                # 막힘이 판마다 갈리는 조각(314절), 참고로만 뺀 값을 낸다
CODE = ("src/eq12_common.py", "src/eq12_run.py", "src/eq12_round.py", "src/eq12_imit.py", "src/eq12_ppo.py", "src/eq12_pet.py",
        "src/focused_conflicts.py", "src/focused_intergreen.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")
INPUTS = im.INPUTS
SHARDS = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- 설정
def _m2_mark(p2_root: Path) -> Path:
    s, m = M2_CANDIDATE
    return Path(p2_root) / "train" / f"seed_{s}" / "marks" / f"e{m}"


def make_config(im_root: Path, r1_root: Path, p2_root: Path) -> dict:
    r1c, p2c = rd.config(), pp.config()
    r1s = json.loads((Path(r1_root) / "summary" / "r1_summary.json").read_text())
    p2s = json.loads((Path(p2_root) / "summary" / "p2_summary.json").read_text())
    if not (r1s["decision"]["adopted"] and r1s["decision"]["method1_final"] == M1_THRESHOLD):
        raise SystemExit(f"EQ12R1 요약의 방법 1 최종이 {M1_THRESHOLD}가 아닙니다: {r1s['decision']}")
    if p2s["decision"]["method2_final"] != pp.cand_name(*M2_CANDIDATE):
        raise SystemExit(f"EQ12P2 요약의 방법 2 최종이 {pp.cand_name(*M2_CANDIDATE)}가 아닙니다: {p2s['decision']}")
    rd.base_models(im_root, r1c)
    done = rd.check_models(Path(r1_root) / "models")
    pp.load_mark(_m2_mark(p2_root))
    fixc = json.loads((PROJECT / "config/eq12_fixc_v1.json").read_text())
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md(v1, 7절 '7단계 세부')", "policies": POLICIES,
           "m1": {"base_models_sha256": r1c["base"]["models_sha256"], "round_threshold": M1_THRESHOLD,
                  "round_models_sha256": {k: v for k, v in done["models_sha256"].items() if not k.startswith("holdout/")},
                  "tau_sha256": _sha(Path(r1_root) / "models" / "tau.json"), "r1_decision": r1s["decision"]},
           "m2": {"candidate": pp.cand_name(*M2_CANDIDATE), "model_sha256": _sha(_m2_mark(p2_root) / "model.npz"), "p2_decision": p2s["decision"]},
           "judge": {"source": "config/eq12_fixc_v1.json judge(EQ12FIXC·EQ12TEACH 심판과 같은 판)", "windows": fixc["judge"]["windows"], "seeds": fixc["judge"]["seeds"]},
           "check": CHECK, "blocked_s": BLOCKED_S, "jam_window": list(JAM),
           "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()}, "code_sha256": {c: _sha(PROJECT / c) for c in CODE},
           "r1_config_sha256": _sha(rd.CONFIG), "p2_config_sha256": _sha(pp.CONFIG), "fixc_config_sha256": _sha(PROJECT / "config/eq12_fixc_v1.json"),
           "teach_config_sha256": _sha(PROJECT / "config/eq12_teach_v1.json")}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12FINAL 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    for key, p in (("r1_config_sha256", rd.CONFIG), ("p2_config_sha256", pp.CONFIG), ("fixc_config_sha256", PROJECT / "config/eq12_fixc_v1.json"),
                   ("teach_config_sha256", PROJECT / "config/eq12_teach_v1.json")):
        if _sha(p) != cfg[key]:
            raise SystemExit(f"{Path(p).name}이 바뀌었습니다.")
    return cfg


# ----------------------------------------------------------------------------- 정책(런타임 안 복사본, 해시 확인)
def local_models(cfg: dict, im_root: Path, r1_root: Path, p2_root: Path, work: Path) -> dict:
    """IM 난수 42 학생 12개, 라운드 학생 36개 + 문턱, 방법 2 저장 판을 런타임 안으로 복사하고 해시를 설정과 대조한다."""
    dest = Path(work) / "models"
    (dest / "im" / "models").mkdir(parents=True, exist_ok=True)
    (dest / "r1").mkdir(parents=True, exist_ok=True)
    for x in ec.TLS:
        name = im.model_path(Path("."), x, rd.BASE_SEED).name
        shutil.copy2(Path(im_root) / "models" / name, dest / "im" / "models" / name)
        if _sha(dest / "im" / "models" / name) != cfg["m1"]["base_models_sha256"][x]:
            raise SystemExit(f"IM 학생 해시가 다릅니다: {name}")
    for name, h in cfg["m1"]["round_models_sha256"].items():
        shutil.copy2(Path(r1_root) / "models" / name, dest / "r1" / name)
        if _sha(dest / "r1" / name) != h:
            raise SystemExit(f"라운드 학생 해시가 다릅니다: {name}")
    shutil.copy2(Path(r1_root) / "models" / "tau.json", dest / "r1" / "tau.json")
    if _sha(dest / "r1" / "tau.json") != cfg["m1"]["tau_sha256"]:
        raise SystemExit("문턱 파일 해시가 다릅니다.")
    m2 = dest / "m2"
    shutil.rmtree(m2, ignore_errors=True)
    shutil.copytree(_m2_mark(p2_root), m2)
    if _sha(m2 / "model.npz") != cfg["m2"]["model_sha256"]:
        raise SystemExit("방법 2 저장 판 해시가 다릅니다.")
    pp.load_mark(m2)
    return {"im": str(dest / "im"), "r1": str(dest / "r1"), "m2": str(m2)}


def make_policy(job: dict, seats: dict):
    """job['policy'] = m1 | m2 → make_chooser(곳)."""
    if job["policy"] == "m1":
        r1c = rd.config()
        base = rd.base_models(Path(job["models"]["im"]), r1c)
        ws = {x: [rd.load_round(Path(job["models"]["r1"]) / f"{x}_s{s}.npz") for s in r1c["training"]["seeds"]] for x in ec.TLS}
        tau = json.loads((Path(job["models"]["r1"]) / "tau.json").read_text())

        def make(x):
            seats[x] = rd.RoundStudent(base[x], ws[x], tau[x][M1_THRESHOLD])
            return seats[x]
        return make
    if job["policy"] == "m2":
        w = pp.load_mark(Path(job["models"]["m2"]))

        def make(x):
            seats[x] = pp.Greedy(w)
            return seats[x]
        return make
    raise ValueError(f"정책이 아닙니다: {job['policy']}")


# ----------------------------------------------------------------------------- 전환 PET(EQ12PET 기록기)
@contextlib.contextmanager
def pet_recording(rec):
    """er.run_window이 만드는 신호 중 마지막 곳의 tick 뒤에 기록기를 붙인다(12곳 신호를 모두 적용한 뒤 그 초의 상태를 남김)."""
    orig = ec.Signal
    last = ec.TLS[-1]

    class PetSignal(orig):
        def tick(self, conn, t):
            super().tick(conn, t)
            if self.lay.tls == last:
                rec.tick(conn, t)

    ec.Signal = PetSignal
    try:
        yield
    finally:
        ec.Signal = orig


def pet_rows(events: dict) -> dict:
    """곳 → 전환마다 [전에, 뒤에, 녹색 시작, 끝나는 녹색 먼저 PET 또는 None, 막힘(0·1), 시작하는 녹색 먼저 PET 또는 None]."""
    out = {}
    for x, evs in events.items():
        rows = []
        for e in evs:
            cf, ef = e["pet"]["clearing_first"], e["pet"]["entering_first"]
            blocked = int(cf is not None and (cf["clearing_in_out"][1] - cf["clearing_in_out"][0]) >= BLOCKED_S)
            rows.append([int(e["from"]), int(e["to"]), float(e["green_start"]), None if cf is None else float(cf["pet"]), blocked, None if ef is None else float(ef["pet"])])
        out[x] = rows
    return out


def pet_counts(rows: list) -> dict:
    kept = [r[3] for r in rows if r[3] is not None and not r[4]]
    return {"transitions": len(rows), "with_conflict": len(kept), "blocked": sum(r[4] for r in rows), "blocked_pet_lt_1": sum(1 for r in rows if r[4] and r[3] < 1.0),
            "pet_lt_0": sum(p < 0 for p in kept), "pet_lt_1": sum(p < 1.0 for p in kept), "pet_min": min(kept) if kept else None}


def run_job(job: dict) -> dict:
    import eq12_pet as ep
    import eq12_run as er
    seats: dict = {}
    make = make_policy(job, seats)
    g, radii = ep.geos()
    rec = ep.Recorder(g, radii)
    with pet_recording(rec):
        r = er.run_window(job, make)
    events = {x: ep.analyze(rec, x, job["handover"]) for x in g}
    r["pet_rows"] = pet_rows(events)
    r["pet"] = {x: pet_counts(rows) for x, rows in r["pet_rows"].items()}
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": r["seconds"]}


def jobs(cfg: dict, out: Path, work: Path, models: dict) -> list[dict]:
    import eq12_run as er
    rows = []
    for d, h in cfg["judge"]["windows"]:
        d, h = str(d), int(h)
        ho = er.handover_of(d, h)
        for s in cfg["judge"]["seeds"]:
            for p in POLICIES:
                rows.append({"name": f"{d}_{h:02d}_{p}_{s}", "date": d, "hour": h, "seed": int(s), "policy": p, "handover": ho,
                             "out": str(out), "work": str(work), "models": models})
    return rows


# ----------------------------------------------------------------------------- 점검
def check(cfg: dict, r1_root: Path, p2_root: Path, out: Path, work: Path, models: dict, workers: int) -> dict:
    """밤 조각 하나: 기록기를 켠 방법 1·2 판 = EQ12R1 R05·EQ12P2 p2s43e1500 저장 판(도로망·곳·신호 요약)."""
    import eq12_run as er
    d, h = cfg["check"]["window"]
    s = int(cfg["check"]["seed"])
    name = f"{d}_{int(h):02d}"
    ho = er.handover_of(d, int(h))
    saved = {"m1": Path(r1_root) / "runs" / f"{name}_{M1_THRESHOLD}_{s}.json.gz", "m2": Path(p2_root) / "runs" / f"{name}_{pp.cand_name(*M2_CANDIDATE)}_{s}.json.gz"}
    rep = {"window": name, "seed": s}
    todo = [{"name": f"{name}_{p}_{s}", "date": d, "hour": int(h), "seed": s, "policy": p, "handover": ho, "out": str(out), "work": str(work), "models": models} for p in POLICIES]
    with rd.pool_of(min(workers, len(todo))) as pool:
        list(pool.map(run_job, todo))
    for p in POLICIES:
        mine, old = rd._load(Path(out) / "runs" / f"{name}_{p}_{s}.json.gz"), rd._load(saved[p])
        rep[p] = {"same": bool(mine["network"] == old["network"] and mine["places"] == old["places"] and mine["signals"] == old["signals"]),
                  "network": [mine["network"]["mean_delay_s"], old["network"]["mean_delay_s"]],
                  "transitions": sum(v["transitions"] for v in mine["pet"].values()), "with_conflict": sum(v["with_conflict"] for v in mine["pet"].values()),
                  "pet_lt_1": sum(v["pet_lt_1"] for v in mine["pet"].values()), "seconds": mine["seconds"]}
    rep["ok"] = all(rep[p]["same"] and rep[p]["transitions"] > 0 for p in POLICIES)
    return rep


# ----------------------------------------------------------------------------- Colab 조각 실행
def _status(path: Path, **kw) -> None:
    pp._write_json(path, kw)


def run(im_root: Path, r1_root: Path, p2_root: Path, out: Path, work: Path, shard: int, shards: int, workers: int) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    status = out / "status" / f"shard{shard}.json"
    models = local_models(cfg, im_root, r1_root, p2_root, work)
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        _status(status, phase="check", done=False, ok=True)
        rep = check(cfg, r1_root, p2_root, out / "check" / f"shard{shard}", work / "check", models, workers)
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        _status(status, phase="check", done=True, ok=False, failed=1, check=rep)
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False), flush=True)
        return 1
    mine = [j for k, j in enumerate(jobs(cfg, out, work / "runs", models)) if k % shards == shard]
    todo = [j for j in mine if not (out / "runs" / f"{j['name']}.json.gz").exists()]
    done, failed = len(mine) - len(todo), 0
    _status(status, phase="run", jobs=len(mine), finished=done, failed=0, done=not todo, ok=True)
    print(f"조각 {shard}: 판 {len(mine)}, 남은 판 {len(todo)}", flush=True)
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(run_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"실패 {futs[f]['name']}: {e!r}", flush=True)
            _status(status, phase="run", jobs=len(mine), finished=done, failed=failed, done=done + failed == len(mine), ok=failed == 0)
    _status(status, phase="done", jobs=len(mine), finished=done, failed=failed, done=True, ok=failed == 0)
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _paths(cfg: dict, root: Path, fixc_root: Path, teach_root: Path) -> dict[str, Path]:
    paths = {}
    for d, h in cfg["judge"]["windows"]:
        for s in cfg["judge"]["seeds"]:
            k = f"{d}_{int(h):02d}"
            for p in POLICIES:
                paths[f"{k}_{p}_{s}"] = Path(root) / "runs" / f"{k}_{p}_{s}.json.gz"
            paths[f"{k}_fixc_{s}"] = Path(fixc_root) / "runs" / f"{k}_fixc_{s}.json.gz"
            paths[f"{k}_teacher_{s}"] = Path(teach_root) / "runs" / f"{k}_teacher_{s}.json.gz"
    return paths


def judge_of(p: dict) -> str:
    lo, hi = p["t95"]
    return "방법 2가 낫다" if lo > 0 else ("방법 1이 낫다" if hi < 0 else "구분 안 됨")


def _seg(r: dict) -> tuple:
    w = r.get("window_204820") or {}
    return (w.get("mean_delay_s"), (w.get("mean_delay_s") or 0.0) * (w.get("vehicles") or 0), w.get("vehicles") or 0)


def summary(root: Path, fixc_root: Path, teach_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    paths = _paths(cfg, root, fixc_root, teach_root)
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    pols = ["fixc", "teacher", *POLICIES]
    by = {p: defaultdict(list) for p in pols}
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
    ns = len(cfg["judge"]["seeds"])
    full = sorted(k for k in by["fixc"] if all(len(by[p].get(k, [])) == ns for p in pols))
    sub = {p: {k: by[p][k] for k in full} for p in pols}
    rep: dict = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full), "policies": POLICIES}
    if full:
        rows = {}
        for x in [*ec.TLS, "network"]:
            get = im._net if x == "network" else im._place(x)
            rows[x] = {"m1_vs_fixc": im._paired(sub["m1"], sub["fixc"], get), "m2_vs_fixc": im._paired(sub["m2"], sub["fixc"], get),
                       "teacher_vs_fixc": im._paired(sub["teacher"], sub["fixc"], get), "m2_vs_m1": im._paired(sub["m2"], sub["m1"], get)}
            rows[x]["judge"] = judge_of(rows[x]["m2_vs_m1"])
        rep["rows"] = rows
        rep["decision"] = {"m2_minus_m1_s": rows["network"]["m2_vs_m1"]["gain_s"], "t95": rows["network"]["m2_vs_m1"]["t95"], "judge": rows["network"]["judge"],
                           "windows": len(full), "complete": len(full) == len(cfg["judge"]["windows"])}
        rep["segment_204820"] = {"m1_vs_fixc": im._paired(sub["m1"], sub["fixc"], _seg), "m2_vs_fixc": im._paired(sub["m2"], sub["fixc"], _seg),
                                 "m2_vs_m1": im._paired(sub["m2"], sub["m1"], _seg)}
        jam = tuple(cfg["jam_window"])
        jam = (str(jam[0]), int(jam[1]))
        if jam in full:
            rest = {p: {k: v for k, v in sub[p].items() if k != jam} for p in pols}
            rep["without_jam"] = {"window": list(jam), "m2_vs_m1": im._paired(rest["m2"], rest["m1"], im._net),
                                  "m1_vs_fixc": im._paired(rest["m1"], rest["fixc"], im._net), "m2_vs_fixc": im._paired(rest["m2"], rest["fixc"], im._net)}
        hours = defaultdict(list)
        for k in full:
            m1 = statistics.fmean(r["network"]["mean_delay_s"] for r in sub["m1"][k])
            m2 = statistics.fmean(r["network"]["mean_delay_s"] for r in sub["m2"][k])
            hours[k[1]].append(m1 - m2)
        rep["by_hour_m2_minus_m1"] = {str(h): statistics.fmean(v) for h, v in sorted(hours.items())}
        safety = {}
        for p in pols:
            rs = [r for v in sub[p].values() for r in v]
            per = {}
            for x in ec.TLS:
                sig = [r["signals"].get(x, {}) for r in rs]
                row = {"collisions": sum(r["place_collisions"][x] for r in rs),
                       "min_green_violations": sum(s.get("min_green_violations", 0) for s in sig),
                       "ped_infeasible": sum(s.get("ped_infeasible", 0) for s in sig),
                       "rule_vehicle": sum(s.get("rule_vehicle", 0) for s in sig), "rule_ped": sum(s.get("rule_ped", 0) for s in sig),
                       "rule_max_green": sum(s.get("rule_max_green", 0) for s in sig)}
                if p in POLICIES:
                    pc = [r["pet"][x] for r in rs]
                    row.update({k: sum(c[k] for c in pc) for k in ("transitions", "with_conflict", "blocked", "blocked_pet_lt_1", "pet_lt_0", "pet_lt_1")})
                    mins = [c["pet_min"] for c in pc if c["pet_min"] is not None]
                    row["pet_min"] = min(mins) if mins else None
                per[x] = row
            safety[p] = {"places": per, "collisions_total": sum(r.get("collisions_total") or 0 for r in rs)}
        rep["safety"] = safety
        rep["keep_share"] = {p: pp._keep([r for v in sub[p].values() for r in v]) for p in POLICIES}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "final_summary.json", rep)
    (out / "final_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 7단계 최종 확인(판 {rep['runs']}/{rep['expected_runs']}, 검증 2일 {rep['windows']}조각 × 난수 5)", "",
         "SUMO 시뮬레이션·AI Hub 수요 기준이며, 검증 2일은 이전 실험에서 여러 번 쓴 날짜라 개발 비교다. 양수 = 앞쪽이 짧음.", ""]
    if not rep.get("rows"):
        return "\n".join(L) + "\n(판이 모자람)\n"
    d = rep["decision"]
    L += [f"**주 판정(도로망, 방법 2 − 방법 1): {d['m2_minus_m1_s']:+.2f}초 [{d['t95'][0]:+.2f}, {d['t95'][1]:+.2f}] → {d['judge']}**", ""]
    L += ["## 12행 표(조각 평균 지연, 초; 괄호는 고정신호 대비 감소율)", "",
          "| 곳 | 고정신호 | 선생님(참고) | 방법 1 | 방법 2 | 방법 2 − 방법 1 [t95] | 판정(참고) |", "|---|---:|---:|---:|---:|---:|---|"]
    for x, v in rep["rows"].items():
        f, t, a, b, c = v["m1_vs_fixc"]["b_s"], v["teacher_vs_fixc"], v["m1_vs_fixc"], v["m2_vs_fixc"], v["m2_vs_m1"]
        L.append(f"| {'도로망' if x == 'network' else x} | {f:.2f} | {t['a_s']:.2f} ({t['pct']:+.1f}%) | {a['a_s']:.2f} ({a['pct']:+.1f}%) | {b['a_s']:.2f} ({b['pct']:+.1f}%) | "
                 f"{c['gain_s']:+.2f} [{c['t95'][0]:+.2f}, {c['t95'][1]:+.2f}] | {v['judge']} |")
    n = rep["rows"]["network"]
    L += ["", f"도로망 차 가중: 고정신호 {n['m1_vs_fixc']['b_weighted_s']:.2f}, 선생님 {n['teacher_vs_fixc']['a_weighted_s']:.2f} ({n['teacher_vs_fixc']['pct_weighted']:+.1f}%), "
          f"방법 1 {n['m1_vs_fixc']['a_weighted_s']:.2f} ({n['m1_vs_fixc']['pct_weighted']:+.1f}%), 방법 2 {n['m2_vs_fixc']['a_weighted_s']:.2f} ({n['m2_vs_fixc']['pct_weighted']:+.1f}%)"]
    s = rep["segment_204820"]
    L.append(f"석천 구간: 방법 1 − 고정 {s['m1_vs_fixc']['gain_s']:+.2f}, 방법 2 − 고정 {s['m2_vs_fixc']['gain_s']:+.2f}, 방법 2 − 방법 1 {s['m2_vs_m1']['gain_s']:+.2f} [{s['m2_vs_m1']['t95'][0]:+.2f}, {s['m2_vs_m1']['t95'][1]:+.2f}]")
    w = rep.get("without_jam")
    if w:
        L.append(f"참고({w['window'][0]} {w['window'][1]}시 뺌): 방법 2 − 방법 1 {w['m2_vs_m1']['gain_s']:+.2f} [{w['m2_vs_m1']['t95'][0]:+.2f}, {w['m2_vs_m1']['t95'][1]:+.2f}], "
                 f"방법 1 {w['m1_vs_fixc']['pct']:+.1f}%, 방법 2 {w['m2_vs_fixc']['pct']:+.1f}%")
    L.append("시간대(방법 2 − 방법 1): " + ", ".join(f"{h}시 {v:+.1f}" for h, v in rep["by_hour_m2_minus_m1"].items()))
    L += ["", "## 안전(230판 합)", "", "| 곳 | 충돌 고정·선생님·방법 1·방법 2 | 방법 1 PET<0 / <1 / 막힘 (전환) | 방법 2 PET<0 / <1 / 막힘 (전환) | 보행 불가 1·2 | 최소 녹색 위반 1·2 |", "|---|---|---|---|---|---|"]
    sf = rep["safety"]
    for x in ec.TLS:
        a, b = sf["m1"]["places"][x], sf["m2"]["places"][x]
        L.append(f"| {x} | {sf['fixc']['places'][x]['collisions']}·{sf['teacher']['places'][x]['collisions']}·{a['collisions']}·{b['collisions']} | "
                 f"{a['pet_lt_0']} / {a['pet_lt_1']} / {a['blocked']} ({a['transitions']}) | {b['pet_lt_0']} / {b['pet_lt_1']} / {b['blocked']} ({b['transitions']}) | "
                 f"{a['ped_infeasible']}·{b['ped_infeasible']} | {a['min_green_violations']}·{b['min_green_violations']} |")
    L.append(f"\n도로망 충돌 합: 고정신호 {sf['fixc']['collisions_total']}, 선생님 {sf['teacher']['collisions_total']}, 방법 1 {sf['m1']['collisions_total']}, 방법 2 {sf['m2']['collisions_total']}")
    ks = {p: ("—" if v is None else f"{v:.2f}") for p, v in rep["keep_share"].items()}
    L.append(f"유지 비율(고를 수 있는 판단 중 지금 녹색 유지): 방법 1 {ks['m1']}, 방법 2 {ks['m2']}")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("make-config", "check", "run"):
        c = sub.add_parser(name)
        c.add_argument("--im", type=Path, required=True)
        c.add_argument("--r1", type=Path, required=True)
        c.add_argument("--p2", type=Path, required=True)
        if name != "make-config":
            c.add_argument("--out", type=Path, required=True)
            c.add_argument("--work", type=Path, required=True)
            c.add_argument("--workers", type=int, default=2 if name == "check" else 8)
        if name == "run":
            c.add_argument("--shard", type=int, required=True)
            c.add_argument("--shards", type=int, default=SHARDS)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--teach", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config(a.im, a.r1, a.p2)
        print(json.dumps({"judge_runs_per_policy": len(cfg["judge"]["windows"]) * len(cfg["judge"]["seeds"]), "m2": cfg["m2"]["candidate"]}, ensure_ascii=False))
        return 0
    if a.cmd == "check":
        cfg = config()
        models = local_models(cfg, a.im, a.r1, a.p2, a.work)
        rep = check(cfg, a.r1, a.p2, a.out, a.work / "check", models, a.workers)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0 if rep["ok"] else 1
    if a.cmd == "run":
        return run(a.im, a.r1, a.p2, a.out, a.work, a.shard, a.shards, a.workers)
    rep = summary(a.root, a.fixc, a.teach, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
