"""EQ12TEACH — 4단계 12곳 선생님 + 자료(사전 등록 5절). 12곳 모두 선생님(eq12_teacher, 석천 P0와 같은 예측 제어)이 운전한다.

두 가지를 한 묶음에서 돈다(eq12_run.run_window, 12곳 같은 신호 실행·측정기):
1. 자료(data): 방법 1·2가 함께 쓰는 학습 날짜 11일 × 23시 = 253판(NETR1·NETH0·NETR2와 같은 조각·SUMO 난수, config/explore_netr1_v1.json).
   고를 수 있는 판단(허용 녹색 2개 이상)마다 곳·시각·입력 68칸·허용·지금 녹색·선생님 선택·계획 점수를 남긴다(data/<판>.npz).
   방법 1 흉내 학생(5-1)이 이 자료로 배운다.
2. 선생님 참고(judge): 심판과 같은 검증 2일 46조각 × 난수 42~46 = 230판. 곳마다 선생님 지연을 고정신호(EQ12FIXC 같은 판)와
   조각 짝 비교한다. 판정이 아니라 '흉내의 목표 수준'을 보는 참고다(12행 표에 참고 열로).

사용:
  python src/eq12_teach.py make-config
  python src/eq12_teach.py run --out <Drive>/eq12_teach --work /content/eq12t --shard 0 --shards 4 --workers 8
  python src/eq12_teach.py one --name data_20220811_08 --out <dir> --work <dir> [--until 초]     (맥 점검)
  python src/eq12_teach.py summary --root <Drive>/eq12_teach --fixc <Drive>/eq12_fixc --out <dir> [--partial]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

CONFIG = PROJECT / "config/eq12_teach_v1.json"
EXPERIMENT = "EQ12TEACH_V1"
CODE = ("src/eq12_common.py", "src/eq12_teacher.py", "src/explore_pred.py", "src/eq12_run.py", "src/eq12_teach.py")
INPUTS = {"rules": ec.RULES, "all_red": ec.ALL_RED, "min_green": ec.MIN_GREEN, "vehicle_wait": ec.VEHICLE_WAIT}
BANDS = {"새벽 1~6시": (1, 7), "아침 7~9시": (7, 10), "낮 10~15시": (10, 16), "저녁 16~18시": (16, 19), "밤 19~23시": (19, 24)}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_config() -> dict:
    import eq12_teacher as et
    netr1 = json.loads((PROJECT / "config/explore_netr1_v1.json").read_text())
    fixc = json.loads((PROJECT / "config/eq12_fixc_v1.json").read_text())
    data = [{"sid": r["sid"], "date": r["date"], "hour": int(r["hour"]), "seed": int(r["eval_seed"])} for r in netr1["data_windows"]]
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md(v1, 5절)",
           "data": {"source": "config/explore_netr1_v1.json data_windows(eval_seed = SUMO 난수)", "windows": data},
           "judge": {"source": "config/eq12_fixc_v1.json judge", "windows": fixc["judge"]["windows"], "seeds": fixc["judge"]["seeds"]},
           "teacher": et.PARAMS, "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()},
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE if c != "src/eq12_teach.py"},
           "fixc": {"config_sha256": _sha(PROJECT / "config/eq12_fixc_v1.json"), "runs": "eq12_fixc/runs/<날짜>_<시>_fixc_<난수>.json.gz"}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12TEACH 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다(선생님·측정 코드가 맥 점검 때와 같아야 합니다).")
    return cfg


def jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows, handovers = [], {}

    def ho(d, h):
        if (d, h) not in handovers:
            handovers[(d, h)] = er.handover_of(d, h)
        return handovers[(d, h)]
    for w in cfg["data"]["windows"]:
        rows.append({"name": f"data_{w['sid']}", "role": "data", "sid": w["sid"], "date": w["date"], "hour": int(w["hour"]), "seed": int(w["seed"]),
                     "policy": "teacher", "handover": ho(w["date"], int(w["hour"])), "out": str(out), "work": str(work)})
    for d, h in cfg["judge"]["windows"]:
        for s in cfg["judge"]["seeds"]:
            rows.append({"name": f"{d}_{int(h):02d}_teacher_{s}", "role": "judge", "date": str(d), "hour": int(h), "seed": int(s),
                         "policy": "teacher", "handover": ho(str(d), int(h)), "out": str(out), "work": str(work)})
    return rows


def run_job(job: dict) -> dict:
    import eq12_run as er
    import eq12_teacher as et
    records: dict[str, list] = {}
    teachers: dict[str, et.Teacher] = {}

    def make(x):
        rec = records.setdefault(x, []) if job["role"] == "data" else None
        teachers[x] = et.Teacher(rec)
        return teachers[x]
    r = er.run_window(job, make)
    r.update(role=job["role"], sid=job.get("sid"), teacher={x: t.summary() for x, t in teachers.items()})
    out = Path(job["out"])
    if job["role"] == "data":
        rows = [(ec.TLS.index(x), *row) for x in ec.TLS for row in records.get(x, [])]
        mask = np.zeros((len(rows), 4), dtype=np.uint8)
        for i, row in enumerate(rows):
            mask[i, list(row[3])] = 1
        arrays = {"place": np.array([w[0] for w in rows], dtype=np.int8), "t": np.array([w[1] for w in rows], dtype=np.int32),
                  "obs": np.array([w[2] for w in rows], dtype=np.float32).reshape(len(rows), ec.OBS_SIZE), "allowed": mask,
                  "cur": np.array([w[4] for w in rows], dtype=np.int8), "choice": np.array([w[5] for w in rows], dtype=np.int8),
                  "cost": np.array([w[6] for w in rows], dtype=np.float32)}
        dest = out / "data" / f"{job['name']}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        tmp.replace(dest)
        r["data_rows"] = {x: len(records.get(x, [])) for x in ec.TLS}
        r["data_sha256"] = _sha(dest)
    dest = out / "runs" / f"{job['name']}.json.gz"         # 끝 표시(자료 파일 뒤에 쓴다)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(r, f, ensure_ascii=False)
    tmp.replace(dest)
    return {"name": r["name"], "seconds": r["seconds"]}


def run(out: Path, work: Path, shard: int, shards: int, workers: int) -> int:
    cfg = config()
    todo = [j for k, j in enumerate(jobs(cfg, out, work)) if k % shards == shard and not (out / "runs" / f"{j['name']}.json.gz").exists()]
    status = out / "status" / f"shard{shard}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    print(f"조각 {shard}: 남은 판 {len(todo)}", flush=True)
    status.write_text(json.dumps({"jobs": len(todo), "finished": 0, "failed": 0, "done": not todo}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_job, j): j for j in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"실패 {futs[f]['name']}: {e!r}", flush=True)
            status.write_text(json.dumps({"jobs": len(todo), "finished": done, "failed": failed, "done": done + failed == len(todo)}))
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _load(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _band(h: int) -> str:
    return next(b for b, (a, z) in BANDS.items() if a <= h < z)


def _compare(teach: dict, fixc: dict, get) -> dict:
    """조각마다 난수 평균 → 짝 비교(양수 = 선생님이 짧음). get(판) → (평균 지연, 총 지연, 차 수)."""
    import explore_joint2 as ej
    a, b = defaultdict(list), defaultdict(list)
    tot = {"teacher": [0.0, 0], "fixc": [0.0, 0]}
    for key, r in teach.items():
        m, total, n = get(r)
        f_m, f_total, f_n = get(fixc[key])
        a[key[:2]].append(m)
        b[key[:2]].append(f_m)
        tot["teacher"][0] += total
        tot["teacher"][1] += n
        tot["fixc"][0] += f_total
        tot["fixc"][1] += f_n
    wa = {k: statistics.fmean(v) for k, v in a.items()}
    wb = {k: statistics.fmean(v) for k, v in b.items()}
    p = ej._paired(wa, wb)
    out = {"teacher_window_mean_s": statistics.fmean(wa.values()), "fixc_window_mean_s": statistics.fmean(wb.values()),
           "gain_s": p["mean"], "t95": p["t95"], "windows": p["n"], "windows_teacher_shorter": p["positive"],
           "teacher_vehicle_weighted_s": tot["teacher"][0] / max(1, tot["teacher"][1]), "fixc_vehicle_weighted_s": tot["fixc"][0] / max(1, tot["fixc"][1])}
    out["reduction_pct"] = 100 * (out["teacher_window_mean_s"] - out["fixc_window_mean_s"]) / out["fixc_window_mean_s"]
    out["reduction_weighted_pct"] = 100 * (out["teacher_vehicle_weighted_s"] - out["fixc_vehicle_weighted_s"]) / out["fixc_vehicle_weighted_s"]
    bands = defaultdict(dict)
    for k in wa:
        bands[_band(int(k[1]))][k] = (wa[k], wb[k])
    out["bands"] = {bn: {"gain_s": statistics.fmean(v[1] - v[0] for v in d.values()), "windows": len(d)} for bn, d in bands.items()}
    return out


def summary(root: Path, fixc_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    want = jobs(cfg, root, Path("/tmp"))
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in want}
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(_load, have.values())))
    byname = {j["name"]: j for j in want}
    rep: dict = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(want), "missing": missing[:20], "teacher": cfg["teacher"]}
    # 선생님 참고(심판 판)
    teach = {(byname[n]["date"], byname[n]["hour"], byname[n]["seed"]): r for n, r in runs.items() if byname[n]["role"] == "judge"}
    fixc_paths = {k: fixc_root / "runs" / f"{k[0]}_{k[1]:02d}_fixc_{k[2]}.json.gz" for k in teach}
    absent = [str(p) for p in fixc_paths.values() if not p.exists()]
    if absent:
        raise SystemExit(f"고정신호 판이 없습니다: {absent[:3]}")
    with ThreadPoolExecutor(16) as pool:
        fixc = dict(zip(fixc_paths, pool.map(_load, fixc_paths.values())))
    judge = {"runs": len(teach), "places": {}, "safety": {}}
    if teach:
        for x in ec.TLS:
            judge["places"][x] = _compare(teach, fixc, lambda r, x=x: (r["places"][x]["mean_delay_s"], r["places"][x]["total_delay_s"], r["places"][x]["vehicles"]))
            sig = [r["signals"][x] for r in teach.values()]
            judge["safety"][x] = {"collisions": sum(r["place_collisions"][x] for r in teach.values()),
                                  "fixc_collisions": sum(r["place_collisions"][x] for r in fixc.values()),
                                  "min_green_violations": sum(s.get("min_green_violations", 0) for s in sig), "ped_infeasible": sum(s.get("ped_infeasible", 0) for s in sig),
                                  "rule_vehicle_per_run": statistics.fmean(s.get("rule_vehicle", 0) for s in sig), "rule_ped_per_run": statistics.fmean(s.get("rule_ped", 0) for s in sig),
                                  "switches_per_run": statistics.fmean(sum(v for k, v in s.items() if ">" in k) for s in sig),
                                  "long_delays_per_run": statistics.fmean(r["places"][x]["long_delays"] for r in teach.values()),
                                  "fixc_long_delays_per_run": statistics.fmean(r["places"][x]["long_delays"] for r in fixc.values())}
        judge["network"] = _compare(teach, fixc, lambda r: (r["network"]["mean_delay_s"], r["network"]["total_delay_s"], r["network"]["vehicles"]))
        judge["network"]["collisions_total"] = sum(r.get("collisions_total") or 0 for r in teach.values())
        judge["network"]["fixc_collisions_total"] = sum(r.get("collisions_total") or 0 for r in fixc.values())
        judge["window_204820"] = _compare(teach, fixc, lambda r: (r["window_204820"]["mean_delay_s"], r["window_204820"]["mean_delay_s"] * r["window_204820"]["vehicles"], r["window_204820"]["vehicles"]))
    rep["judge"] = judge
    # 자료
    data = {n: r for n, r in runs.items() if byname[n]["role"] == "data"}
    rows = Counter()
    keep, switch_to, allowed_n = Counter(), defaultdict(Counter), Counter()
    bad = []
    for n, r in data.items():
        f = root / "data" / f"{n}.npz"
        if not f.exists() or _sha(f) != r.get("data_sha256"):
            bad.append(n)
            continue
        z = np.load(f)
        for i, x in enumerate(ec.TLS):
            sel = z["place"] == i
            rows[x] += int(sel.sum())
            keep[x] += int((z["choice"][sel] == z["cur"][sel]).sum())
            allowed_n[x] += int(z["allowed"][sel].sum())
            for g, c in Counter(z["choice"][sel].tolist()).items():
                switch_to[x][int(g)] += c
    rep["data"] = {"runs": len(data), "bad_files": bad, "places": {x: {"decisions": rows[x], "per_run": rows[x] / max(1, len(data)),
                                                                     "keep_share": keep[x] / max(1, rows[x]), "allowed_mean": allowed_n[x] / max(1, rows[x]),
                                                                     "choice": {str(g): switch_to[x][g] for g in sorted(switch_to[x])}} for x in ec.TLS},
                   "decisions_total": sum(rows.values())}
    rep["timing"] = {"seconds_per_run": statistics.fmean(r["seconds"] for r in runs.values()) if runs else None,
                     "teacher_seconds_mean": statistics.fmean(t["seconds_mean"] for r in runs.values() for t in r["teacher"].values()) if runs else None,
                     "teacher_seconds_max": max((t["seconds_max"] for r in runs.values() for t in r["teacher"].values()), default=None)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "teach_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / "teach_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    j = rep["judge"]
    lines = [f"# {rep['experiment']} 12곳 선생님 + 자료(판 {rep['runs']}/{rep['expected_runs']})", ""]
    if j.get("places"):
        lines += [f"## 선생님 참고: 고정신호와 조각 짝 비교(검증 2일, 판 {j['runs']}개, 양수 = 선생님이 짧음, 판정 아님)", "",
                  "| 곳 | 고정신호(초) | 선생님(초) | 감소율 | 줄어든 초 [t95] | 짧은 조각 | 차 가중 감소율 | 충돌(선생님/고정) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for x, v in list(j["places"].items()) + [("도로망", j["network"])]:
            s = j["safety"].get(x, {"collisions": j["network"]["collisions_total"], "fixc_collisions": j["network"]["fixc_collisions_total"]})
            lines.append(f"| {x} | {v['fixc_window_mean_s']:.2f} | {v['teacher_window_mean_s']:.2f} | {v['reduction_pct']:+.1f}% | {v['gain_s']:+.2f} [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}] | "
                         f"{v['windows_teacher_shorter']}/{v['windows']} | {v['reduction_weighted_pct']:+.1f}% | {s['collisions']}/{s['fixc_collisions']} |")
        lines += ["", "시간대별 줄어든 초(도로망): " + ", ".join(f"{b} {v['gain_s']:+.2f}({v['windows']}조각)" for b, v in j["network"]["bands"].items()), ""]
        lines += ["| 곳 | 최소 녹색 위반 | 보행 불가 | 판당 전환 | 판당 차량 규칙 | 판당 보행 규칙 | 판당 300초 초과(선생님/고정) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for x, s in j["safety"].items():
            lines.append(f"| {x} | {s['min_green_violations']} | {s['ped_infeasible']} | {s['switches_per_run']:.1f} | {s['rule_vehicle_per_run']:.1f} | {s['rule_ped_per_run']:.1f} | "
                         f"{s['long_delays_per_run']:.1f}/{s['fixc_long_delays_per_run']:.1f} |")
    d = rep["data"]
    lines += ["", f"## 자료(판 {d['runs']}개, 고를 수 있는 판단 {d['decisions_total']:,}개, 깨진 파일 {len(d['bad_files'])})", "",
              "| 곳 | 판단 | 판당 | 유지 비율 | 허용 평균 | 선택(녹색별) |", "|---|---:|---:|---:|---:|---|"]
    for x, v in d["places"].items():
        lines.append(f"| {x} | {v['decisions']:,} | {v['per_run']:.0f} | {v['keep_share']:.2f} | {v['allowed_mean']:.2f} | {v['choice']} |")
    t = rep["timing"]
    if t["seconds_per_run"]:
        lines += ["", f"판당 {t['seconds_per_run']:.0f}초, 선생님 계획 평균 {t['teacher_seconds_mean'] * 1000:.1f} ms(최대 {t['teacher_seconds_max']:.2f}초)."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-config")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--workers", type=int, default=1)
    o = sub.add_parser("one")
    o.add_argument("--name", required=True)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--work", type=Path, required=True)
    o.add_argument("--until", type=int)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--fixc", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        c = make_config()
        print(json.dumps({"data": len(c["data"]["windows"]), "judge": len(c["judge"]["windows"]) * len(c["judge"]["seeds"])}))
        return 0
    if a.cmd == "run":
        return run(a.out, a.work, a.shard, a.shards, a.workers)
    if a.cmd == "one":
        job = next(j for j in jobs(config(), a.out, a.work) if j["name"] == a.name)
        if a.until:
            job["until"] = a.until
        print(json.dumps(run_job(job), ensure_ascii=False))
        return 0
    rep = summary(a.root, a.fixc, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
