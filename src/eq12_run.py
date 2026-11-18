"""EQ12 실행기 — 12개 지도 조각 하나를 돌리며 12곳을 같은 측정기(eq12_common.Meter)로 잰다. 모든 정책이 이 실행기를 쓴다.

판 = network_eval.run_window(fixedc)와 같은 길(준비 30분은 모두 실제 신호, 넘겨받은 뒤 60분). 그 위에 1초마다:
- Meter: 12곳 감지 구간의 차(입력·규칙용 지금 상태 + 구간을 지난 차의 곳 지연·자기 구간 누적 대기 기록).
- 정책이 있으면 12곳 모두 eq12_common.Signal(다음 신호 고르기, 같은 운영 규칙)로 넘겨받는다. 정책이 없으면(fixc) 실제 신호 그대로.
기록: 곳마다 지연(평균·합·차 수·이동별·못 마친 차), 자기 구간 누적 대기 분포(1초 칸), 그 곳 교차로 안 충돌, 신호 요약;
도로망(explore_joint2.network_metrics, 이전 실험과 같은 정의)과 석천 구간(network_eval window_204820)도 함께 남긴다.

사용(맥 점검):
  python src/eq12_run.py check --date 20220811 --hour 8 --seed 42 --policy fixc --out <dir>
  python src/eq12_run.py check --date 20220811 --hour 8 --seed 42 --policy cycle --vehicle-wait 165 --out <dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

LONG_DELAY_S = 300
WAIT_HIST_MAX_S = 1800


def place_metrics(records: list[dict], lays: dict) -> dict:
    out = {}
    by = defaultdict(list)
    for r in records:
        by[r["tls"]].append(r)
    for x in lays:
        rows = by.get(x, [])
        d = [r["delay"] for r in rows]
        mv = defaultdict(list)
        for r in rows:
            mv[r["move"]].append(r["delay"])
        out[x] = {"vehicles": len(rows), "mean_delay_s": statistics.fmean(d) if d else 0.0, "total_delay_s": math.fsum(d),
                  "long_delays": sum(v > LONG_DELAY_S for v in d), "unfinished": sum(not r["finished"] for r in rows),
                  "not_inserted": sum(bool(r.get("not_inserted")) for r in rows),
                  "by_move": {k: {"vehicles": len(v), "mean_delay_s": statistics.fmean(v)} for k, v in sorted(mv.items())},
                  "wait_hist": {str(k): v for k, v in sorted(Counter(min(int(r["wait"]), WAIT_HIST_MAX_S) for r in rows).items())},
                  "wait_max_s": max((r["wait"] for r in rows), default=0.0)}
    return out


def place_collisions(path: Path, lays: dict, since: float) -> dict:
    out = dict.fromkeys(lays, 0)
    if not path.exists():
        return out
    prefixes = {x: tuple(f":{n}_" for n in lay.nodes) for x, lay in lays.items()}
    for c in ET.parse(path).getroot().iter("collision"):
        if float(c.get("time", 0)) < since:
            continue
        lane = c.get("lane", "")
        for x, p in prefixes.items():
            if lane.startswith(p):
                out[x] += 1
    return out


def run_window(job: dict, make_chooser=None, vehicle_wait: float | None = None) -> dict:
    """조각 하나. make_chooser(곳) → chooser(sig, t, allowed)가 있으면 12곳 모두 Signal로, 없으면 실제 신호(fixc).
    vehicle_wait를 주면 12곳 모두 그 값을 차량 최대 누적 대기로 쓴다(맥 점검용; 기본은 config/eq12_vehicle_wait_v1.json)."""
    import explore_joint2 as ej
    import focused_sumo
    import network_eval as ne
    import network_rl as nr
    from explore_nn12 import EVALUATION_FP
    run_dir = Path(job["work"]) / job["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    handover = int(job["handover"])
    h1 = handover + nr.CONTROL_S
    origin = job["hour"] * 3600 - nr.WARMUP_S
    lays = ({x: ec.Layout(x, vehicle_max_wait=vehicle_wait) for x in ec.TLS} if vehicle_wait is not None else ec.layouts())
    state: dict = {"records": None}
    original = focused_sumo.make_environment
    until = job.get("until")
    timing = Counter()

    class Stop(Exception):
        pass

    def env_with(**kwargs):
        env = original(**kwargs)
        step = env._sumo_step

        def stepped():
            step()
            t = int(env.sim_step)
            raw = getattr(env.sumo, "_conn", env.sumo)
            if "meter" not in state:
                state["meter"] = ec.Meter(lays, run_dir / "routes.rou.xml", handover, h1)
                if make_chooser is not None:
                    state["signals"] = {x: ec.Signal(lays[x], handover, make_chooser(x), state["meter"], origin) for x in ec.TLS}
            if state["records"] is not None:
                return
            c0 = time.perf_counter()
            state["meter"].tick(raw, t)
            c1 = time.perf_counter()
            for s in state.get("signals", {}).values():
                s.tick(raw, t)
            timing["meter_s"] += c1 - c0
            timing["signals_s"] += time.perf_counter() - c1
            end = h1 if until is None else min(h1, until)
            if t >= end:
                state["records"] = state["meter"].finish(raw, float(t))
                if until is not None:
                    raise Stop

        env._sumo_step = stepped
        return env

    window = {"date": job["date"], "hour": job["hour"], "policy": "fixedc", "eval_seed": job["seed"], "run_dir": str(run_dir),
              "fingerprint": EVALUATION_FP}
    ej.install_metrics()
    focused_sumo.make_environment = env_with
    started = time.time()
    metrics: dict = {}
    try:
        metrics = ne.run_window(window)
    except Stop:
        pass
    finally:
        focused_sumo.make_environment = original
    records = state["records"] or []
    out = {"name": job["name"], "date": job["date"], "hour": job["hour"], "seed": job["seed"], "policy": job["policy"],
           "handover": handover, "until": until, "seconds": round(time.time() - started, 1),
           "timing_s": {k: round(v, 1) for k, v in timing.items()},
           "places": place_metrics(records, lays),
           "place_collisions": place_collisions(run_dir / "collisions.xml", lays, handover),
           "signals": {x: s.summary() for x, s in state.get("signals", {}).items()},
           "vehicle_wait_used": {x: lays[x].vehicle_max_wait for x in ec.TLS},
           "network": metrics.get("network"), "window_204820": metrics.get("window_204820"),
           "collisions_total": metrics.get("collisions_total"), "collisions_where": metrics.get("collisions_where")}
    shutil.rmtree(run_dir, ignore_errors=True)
    return out


def handover_of(date: str, hour: int) -> int:
    import eq12_pet as ep
    return ep.handover_of(date, hour)


def _cycle_with_obs(x):
    """맥 점검: cycle_chooser로 고르되 판단마다 입력 68칸을 만들어 크기·값 범위를 센다."""
    base = ec.cycle_chooser(0)

    def choose(sig, t, allowed):
        z = sig.obs(t, allowed)
        assert z.shape == (ec.OBS_SIZE,) and bool((z == z).all())
        sig.log["obs_calls"] += 1
        sig.log["obs_max_x100"] = max(sig.log.get("obs_max_x100", -10**9), int(round(float(z.max()) * 100)))
        sig.log["obs_min_x100"] = min(sig.log.get("obs_min_x100", 10**9), int(round(float(z.min()) * 100)))
        sig.log["obs_nonzero_cells_max"] = max(sig.log.get("obs_nonzero_cells_max", 0), int((z != 0).sum()))
        return base(sig, t, allowed)
    return choose


def _teacher(x):
    import eq12_teacher as et
    return et.Teacher()


CHOOSERS = {"fixc": None, "cycle": lambda x: ec.cycle_chooser(0), "cycle_obs": _cycle_with_obs, "teacher": _teacher}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--date", default="20220811")
    c.add_argument("--hour", type=int, default=8)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--policy", choices=sorted(CHOOSERS), default="fixc")
    c.add_argument("--vehicle-wait", type=float)
    c.add_argument("--until", type=int)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    job = {"name": f"{a.date}_{a.hour:02d}_{a.policy}_{a.seed}", "date": a.date, "hour": a.hour, "seed": a.seed, "policy": a.policy,
           "handover": handover_of(a.date, a.hour), "work": str(a.out / "work"), "until": a.until}
    r = run_window(job, CHOOSERS[a.policy], a.vehicle_wait)
    (a.out / f"{job['name']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps({k: r[k] for k in ("name", "seconds", "timing_s", "collisions_total")}, ensure_ascii=False))
    print("도로망", r["network"] and round(r["network"]["mean_delay_s"], 2), "석천 구간", r["window_204820"] and round(r["window_204820"]["mean_delay_s"], 2))
    for x, m in r["places"].items():
        print(x, m["vehicles"], round(m["mean_delay_s"], 1), "못 마침", m["unfinished"], "대기 최대", round(m["wait_max_s"]), "충돌", r["place_collisions"][x],
              {k: v for k, v in r["signals"].get(x, {}).items() if k in ("decisions", "min_green_violations", "rule_vehicle", "rule_ped", "all_red_s")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
