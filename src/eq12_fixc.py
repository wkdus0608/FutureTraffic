"""EQ12FIXC — 3단계 고정신호 곳별 측정(사전 등록 3·7절). 학습 없음, 신호는 실제 운영(보정 고정신호 fixedc) 그대로.

두 가지를 같은 판 묶음에서 잰다(eq12_run.run_window, 12곳 같은 측정기 eq12_common.Meter):
1. 심판 기준(judge): 검증 2일(0928·0813) × 23시 × 난수 42~46 = 230판. 곳마다 고정신호 지연(12행 표의 기준), 도로망.
   저장 FIXC 판(explore_joint2 fixedc_eval*)과 도로망 차 수·평균 지연이 같은지 점검한다(측정기는 차의 움직임을 바꾸지 않아야 함, Colab에서).
2. 차량 최대 누적 대기(wait): 학습·검증 15일(석천 규칙과 같은 날짜) × 23시 × 난수 42 = 345판. 곳마다 '자기 구간 누적 대기'
   (eq12_common 설명)의 99% 값을 5초 단위로 올림(석천 165초를 정한 방법과 같은 분위수 계산, results/claude_audit_20261005/vehicle_wait_threshold.py).
   12곳 모두 이 값으로 정한다(석천도 같은 판·같은 정의, 단독 지도의 165초와 견줘 보고).
겹치는 46판(검증 2일 × 난수 42)은 한 번만 돈다 → 529판.

사용:
  python src/eq12_fixc.py make-config
  python src/eq12_fixc.py run --out <Drive>/eq12_fixc --work /content/eq12f --shard 0 --shards 4 --workers 8
  python src/eq12_fixc.py summary --root <Drive>/eq12_fixc --out <dir> [--joint2 <Drive>/explore_joint2]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

CONFIG = PROJECT / "config/eq12_fixc_v1.json"
EXPERIMENT = "EQ12FIXC_V1"
WAIT_QUANTILE = 0.99
WAIT_STEP_S = 5


def make_config() -> dict:
    import eq12_pet as ep
    import explore_nn12 as n12
    pet, nn = ep.config(), n12.config()
    judge = {"windows": [list(w) for w in nn["windows"]], "seeds": list(nn["seeds"])}
    wait = {"windows": [list(w) for w in pet["windows"]], "seeds": [42]}
    cfg = {"experiment": EXPERIMENT, "judge": judge, "wait": wait,
           "wait_rule": {"quantile": WAIT_QUANTILE, "step_s": WAIT_STEP_S, "definition": "자기 구간 누적 대기 = 그 곳 감지 구간에 들어온 뒤 쌓인 SUMO 누적 대기 + 그 구간에서 출발한 차의 출발 대기(eq12_common)"},
           "rules_sha256": hashlib.sha256(ec.RULES.read_bytes()).hexdigest(), "all_red_sha256": hashlib.sha256(ec.ALL_RED.read_bytes()).hexdigest(),
           "evaluation_fingerprint": n12.EVALUATION_FP, "saved_fixc": "explore_joint2/<평가 지문>/windows/<조각>/fixedc_eval<난수>/metrics.json"}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    for k, p in (("rules_sha256", ec.RULES), ("all_red_sha256", ec.ALL_RED)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != cfg[k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    return cfg


def jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    keys = {}
    for part in ("judge", "wait"):
        for d, h in cfg[part]["windows"]:
            for s in cfg[part]["seeds"]:
                keys.setdefault((str(d), int(h), int(s)), set()).add(part)
    rows, handovers = [], {}
    for (d, h, s), parts in sorted(keys.items()):
        if (d, h) not in handovers:
            handovers[(d, h)] = er.handover_of(d, h)
        rows.append({"name": f"{d}_{h:02d}_fixc_{s}", "date": d, "hour": h, "seed": s, "policy": "fixc", "parts": sorted(parts),
                     "handover": handovers[(d, h)], "out": str(out), "work": str(work)})
    return rows


def run_job(job: dict) -> dict:
    import eq12_run as er
    r = er.run_window(job, None)
    r["parts"] = job["parts"]
    dest = Path(job["out"]) / "runs" / f"{job['name']}.json.gz"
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
def quantile_hist(hist: dict[int, int], q: float) -> float:
    """석천 규칙과 같은 분위수: 정렬한 값의 int(q × n)번째(1초 칸, 칸 값 = 그 초)."""
    n = sum(hist.values())
    k = min(n - 1, int(q * n))
    acc = 0
    for v in sorted(hist):
        acc += hist[v]
        if acc > k:
            return float(v)
    return float(max(hist))


def _load(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def summary(root: Path, out: Path, joint2: Path | None = None) -> dict:
    cfg = config()
    want = jobs(cfg, root, Path("/tmp"))
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in want}
    with ThreadPoolExecutor(16) as pool:
        got = dict(zip(paths, pool.map(lambda p: _load(p) if p.exists() else None, paths.values())))
    runs = {k: v for k, v in got.items() if v is not None}
    rep = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(want), "missing": sorted(set(paths) - set(runs))[:20]}
    # 차량 최대 누적 대기
    wait_runs = [r for r in runs.values() if "wait" in r["parts"]]
    hist = {x: {} for x in ec.TLS}
    for r in wait_runs:
        for x, m in r["places"].items():
            for k, v in m["wait_hist"].items():
                hist[x][int(k)] = hist[x].get(int(k), 0) + v
    rep["wait"] = {"runs": len(wait_runs), "places": {}}
    for x in ec.TLS:
        h = hist[x]
        n = sum(h.values())
        p = {q: quantile_hist(h, q) for q in (0.5, 0.9, 0.95, 0.99, 0.999)} if n else {}
        rep["wait"]["places"][x] = {"vehicles": n, "quantiles_s": p,
                                    "max_cumulative_wait_s": int(math.ceil(p[WAIT_QUANTILE] / WAIT_STEP_S) * WAIT_STEP_S) if n else None}
    # 심판 기준(고정신호 곳별 지연)
    judge = {k: r for k, r in runs.items() if "judge" in r["parts"]}
    rep["judge"] = {"runs": len(judge), "places": {}}
    for x in ec.TLS:
        ms = [r["places"][x] for r in judge.values()]
        veh = sum(m["vehicles"] for m in ms)
        rep["judge"]["places"][x] = {"window_mean_s": statistics.fmean(m["mean_delay_s"] for m in ms) if ms else None,
                                     "vehicle_weighted_s": sum(m["total_delay_s"] for m in ms) / veh if veh else None,
                                     "vehicles_per_run": veh / len(ms) if ms else None,
                                     "unfinished_per_run": statistics.fmean(m["unfinished"] for m in ms) if ms else None,
                                     "collisions": sum(r["place_collisions"][x] for r in judge.values())}
    nets = [r["network"] for r in judge.values() if r.get("network")]
    rep["judge"]["network"] = {"window_mean_s": statistics.fmean(n["mean_delay_s"] for n in nets) if nets else None,
                               "vehicle_weighted_s": sum(n["total_delay_s"] for n in nets) / sum(n["vehicles"] for n in nets) if nets else None}
    rep["seconds_per_run"] = statistics.fmean(r["seconds"] for r in runs.values()) if runs else None
    rep["meter_s_per_run"] = statistics.fmean(r["timing_s"].get("meter_s", 0) for r in runs.values()) if runs else None
    # 저장 FIXC와 같은 판인가(Colab에서만 정확히 같다)
    if joint2 is not None:
        import explore_nn12 as n12
        same = diff = absent = 0
        worst = []
        for k, r in judge.items():
            p = Path(joint2) / n12.EVALUATION_FP / "windows" / f"{r['date']}_{int(r['hour']):02d}" / f"fixedc_eval{r['seed']}" / "metrics.json"
            if not p.exists():
                absent += 1
                continue
            s = json.loads(p.read_text())["network"]
            d = abs(s["mean_delay_s"] - r["network"]["mean_delay_s"])
            if s["vehicles"] == r["network"]["vehicles"] and d < 1e-6:
                same += 1
            else:
                diff += 1
                worst.append((round(d, 4), k))
        rep["saved_fixc_check"] = {"same": same, "different": diff, "absent": absent, "worst": sorted(worst, reverse=True)[:5]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixc_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / "fixc_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    f = lambda v, d=1: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"# {rep['experiment']} 고정신호 곳별 측정(판 {rep['runs']}/{rep['expected_runs']})", ""]
    if rep.get("saved_fixc_check"):
        c = rep["saved_fixc_check"]
        lines += [f"저장 FIXC와 같은 판: 같음 {c['same']}, 다름 {c['different']}, 저장 판 없음 {c['absent']} (다름 상위: {c['worst']})", ""]
    lines += [f"## 차량 최대 누적 대기(자기 구간, 판 {rep['wait']['runs']}개, 99% 값을 5초 단위로 올림; 석천 단독 지도 값 165초)", "",
              "| 곳 | 차 수 | 50% | 90% | 99% | 99.9% | 기준(초) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for x, w in rep["wait"]["places"].items():
        q = w["quantiles_s"]
        lines.append(f"| {x} | {w['vehicles']} | {f(q.get(0.5) if q else None, 0)} | {f(q.get(0.9) if q else None, 0)} | {f(q.get(0.99) if q else None, 0)} | {f(q.get(0.999) if q else None, 0)} | {w['max_cumulative_wait_s']} |")
    lines += ["", f"## 심판 기준: 고정신호 곳별 지연(검증 2일, 판 {rep['judge']['runs']}개)", "",
              "| 곳 | 조각 평균(초) | 차 가중(초) | 판당 차 | 판당 못 마친 차 | 교차로 안 충돌 |", "|---|---:|---:|---:|---:|---:|"]
    for x, m in rep["judge"]["places"].items():
        lines.append(f"| {x} | {f(m['window_mean_s'], 2)} | {f(m['vehicle_weighted_s'], 2)} | {f(m['vehicles_per_run'], 0)} | {f(m['unfinished_per_run'], 1)} | {m['collisions']} |")
    n = rep["judge"]["network"]
    lines += [f"| 도로망 | {f(n['window_mean_s'], 2)} | {f(n['vehicle_weighted_s'], 2)} | | | |", "",
              f"판당 {f(rep['seconds_per_run'])}초(측정기 {f(rep['meter_s_per_run'])}초)."]
    return "\n".join(lines) + "\n"


def write_vehicle_wait(summary_json: Path, out: Path = ec.VEHICLE_WAIT) -> dict:
    """요약(529판 모두 끝, 저장 FIXC와 같음)에서 12곳 차량 최대 누적 대기 설정을 쓴다. 12곳 모두 측정값(석천 포함)."""
    raw = summary_json.read_bytes()
    rep = json.loads(raw)
    assert rep["experiment"] == EXPERIMENT and rep["runs"] == rep["expected_runs"] and not rep["missing"], "판이 다 끝나지 않음"
    chk = rep.get("saved_fixc_check") or {}
    assert chk.get("different") == 0 and chk.get("absent") == 0 and chk.get("same") == len(config()["judge"]["windows"]) * len(config()["judge"]["seeds"]), chk
    places = rep["wait"]["places"]
    assert sorted(places) == sorted(ec.TLS), sorted(places)
    cfg = {"experiment": EXPERIMENT, "source": "eq12_fixc/summary/fixc_summary.json", "source_sha256": hashlib.sha256(raw).hexdigest(),
           "rule": f"자기 구간 누적 대기 {WAIT_QUANTILE:.0%} 값을 {WAIT_STEP_S}초 단위로 올림(15일 × 23시 × 난수 42, 345판, 보정 고정신호)",
           "seokcheon_single_map_s": 165,
           "max_cumulative_wait_s": {x: int(places[x]["max_cumulative_wait_s"]) for x in ec.TLS},
           "quantiles_s": {x: places[x]["quantiles_s"] for x in ec.TLS},
           "vehicles": {x: places[x]["vehicles"] for x in ec.TLS}}
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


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
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--joint2", type=Path)
    v = sub.add_parser("vehicle-wait")
    v.add_argument("--summary", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "make-config":
        c = make_config()
        print(json.dumps({"judge": len(c["judge"]["windows"]) * len(c["judge"]["seeds"]), "wait": len(c["wait"]["windows"]) * len(c["wait"]["seeds"])}))
        return 0
    if a.cmd == "run":
        return run(a.out, a.work, a.shard, a.shards, a.workers)
    if a.cmd == "vehicle-wait":
        print(json.dumps(write_vehicle_wait(a.summary)["max_cumulative_wait_s"], ensure_ascii=False))
        return 0
    rep = summary(a.root, a.out, a.joint2)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
