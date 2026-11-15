"""[추가 탐색] RELAX1 — 학습된 신경망 정책을 신호 규칙을 푼 환경에 올린다(사전 등록 results/explore/relax1_20261108/사전등록.md). 학습 없음.

규칙은 RELAX0(explore_relax0.apply_rule)와 같이 실행 프로세스 안에서만 바꾼다. 잠긴 파일·이전 실험 코드와 결과는 고치지 않는다.
지금 규칙의 같은 정책 값과 고정신호는 라운드 4(explore_nn3/r4/eval)의 같은 84상황 결과를 읽는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_relax1.py make-config --n3 <Drive>/explore_nn3                                  (맥, SUMO 없음)
  python src/explore_relax1.py check --n3 <…> --out <dir> --work /content/x1c
  python src/explore_relax1.py run --rule B --n3 <…> --out <Drive>/explore_tune/relax1 --work /content/x1 --workers 8
  python src/explore_relax1.py judge --n3 <…> --root <Drive>/explore_tune/relax1 --out <…/judge>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import arena3_referee as ref  # noqa: E402
import arena3_stage2_eval as s2e  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3r2 as r2  # noqa: E402
import explore_nn3r4 as r4  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_relax0 as rx  # noqa: E402
import explore_weight as w  # noqa: E402

EXPERIMENT = "RELAX1_V1"
CONFIG = ROOT / "config/explore_relax1_v1.json"
PREREG = ROOT / "results/explore/relax1_20261108/사전등록.md"
SOURCES = ("src/explore_relax1.py", "config/explore_relax1_v1.json", "results/explore/relax1_20261108/사전등록.md", "src/explore_relax0.py", *r4.SOURCES)
RULES = ("A", "B", "C")
N5, BASE, R4W, FIXC = "N5", "BASE", "all_s05", "FIXC"
POLICIES = (N5, BASE, R4W)
TARGET_PCT = 35.0


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("RELAX1 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("nn3r4_config_sha256", r4.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"RELAX1 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def make_config(n3_root: Path) -> dict:
    """맥, SUMO 없음. 라운드 4 후보 학생의 해시·문턱을 고정한다(앞 정책은 라운드 4 설정에 이미 고정)."""
    r4cfg = r4.config()
    students = {}
    for seed in r4cfg["training"]["seeds"]:
        folder = Path(n3_root) / "r4" / "students" / "all" / f"seed_{seed}"
        students[str(seed)] = {"student_sha256": nn.model_identity(folder), "tau": float(w.read(folder / "manifest.json")["training"]["taus"]["0.05"])}
    cfg = {"experiment": EXPERIMENT, "world": "P", "design": "PROJECT_PROGRESS.md 290·291절, results/explore/relax1_20261108/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG), "lock_sha256": w.file_hash(ac.CONFIG), "nn3r4_config_sha256": w.file_hash(r4.CONFIG),
           "rules": {k: rx.RULES[k] for k in RULES}, "rule_labels": {k: rx.LABELS[k] for k in RULES}, "policies": list(POLICIES), "r4_student": {"data": "all", "share": 0.05, "frozen": students}, "target_reduction_pct": TARGET_PCT,
           "reporting": "검증 날짜의 개발 비교다. 이득은 규칙을 푼 몫이고 강화학습의 몫이 아니다. 무리 도착은 모형이다. 시뮬레이션에 보행자는 없다.", "situations": r4cfg["situations_final"]}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "situations": len(cfg["situations"]), "students": students}


def policy_stacks(n3_root: Path, cfg: dict) -> tuple[dict, dict]:
    """정책 이름 → 난수별 학생 목록. 모든 모델은 해시로 대조한다."""
    r4cfg = r4.config()
    models, base = r4.base_policy(n3_root, r4cfg)
    r4w = {}
    for seed, stack in base.items():
        folder = Path(n3_root) / "r4" / "students" / "all" / f"seed_{seed}"
        frozen = cfg["r4_student"]["frozen"][str(seed)]
        if nn.model_identity(folder) != frozen["student_sha256"]:
            raise ValueError(f"라운드 4 후보 학생이 설정에 고정한 것과 다릅니다: 난수 {seed}")
        r4w[seed] = [*stack, [str(folder), float(frozen["tau"])]]
    return models, {N5: None, BASE: base, R4W: r4w}


# ----------------------------------------------------------------------------- 실행
def rule_values() -> dict:
    import focused_rl as fr
    return {"veh_min": fr.VEHICLE_MIN_GREEN, "ped_wait": {n: c["max_wait"] for n, c in fr.CROSSWALKS.items()}, "walk_min": dict(fr.CROSSWALK_MIN_GREEN)}


def rule_worker(job: dict) -> dict:
    """규칙을 바꾼 뒤 신경망 정책으로 한 판(explore_nn3.free_job과 같은 경로 + 규칙 기록)."""
    started = time.monotonic()
    work = Path(job["work"])
    name = f"{job['rule']}/{job['policy']}/{job['sid']}"
    try:
        w.configure()
        rx.apply_rule(rx.RULES[job["rule"]] if job["rule"] != "base" else {})
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        net = nn.load_model(Path(job["model_dir"]))[0]
        policy = n3.StackPolicy(net, job["policy"], [(nn.load_model(Path(d))[0], float(t)) for d, t in job["stack"]])
        with nn.planner_free(policy, "NN") as guard:
            result = pt.run_episode(job["situation"], work, policy, max_seconds=rx.MAX_EPISODE_S)
        if result.metrics["route_sha256"] != job["situation"]["route_sha256"]:
            raise ValueError(f"차량 파일의 SHA가 설정과 다릅니다: {result.metrics['route_sha256']}")
        executed = [int(d["executed_green"]) for d in result.decisions]
        ac.write_run(Path(job["target"]), result, {"policy": job["policy"], "fingerprint": job["fingerprint"], "model_identity": job.get("model_identity"), "job_seconds": time.monotonic() - started, "information": policy.info(),
                                                   "planner_free": True, "tail": "NN", "tail_planner_calls": guard["tail_calls"], "rule": job["rule"], "rule_values": rule_values(), "greens": rx.green_stats(executed)})
        return {"ok": True, "seconds": time.monotonic() - started, "name": name}
    except BaseException as error:
        return {"ok": False, "seconds": time.monotonic() - started, "name": name, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def rule_jobs(rule: str, folder: Path, work: Path, fp_: str, models: dict, stacks: dict, sits: list[dict]) -> list[dict]:
    jobs = []
    for name in POLICIES:
        for job in n3.nn_jobs(folder, work, fp_, name, models, sits, stacks=stacks[name]):
            job["rule"] = rule
            jobs.append(job)
    return jobs


def run(rule: str, n3_root: Path, out: Path, work: Path, workers: int, cfg: dict) -> dict:
    if rule not in RULES:
        raise ValueError(f"규칙은 {RULES} 중 하나: {rule}")
    folder = Path(out) / rule / "eval"
    fp_ = ref.register(folder, extra_files=SOURCES)
    nn.prepare_caches("P")
    models, stacks = policy_stacks(Path(n3_root), cfg)
    jobs = rule_jobs(rule, folder, Path(work), fp_, models, stacks, cfg["situations"])
    status = ref.run_jobs(jobs, max(1, workers), ref.Ledger(folder, rule), worker=rule_worker)
    s2e._write(folder / "status.json", {**status, "total": len(jobs), "updated_unix": time.time()})
    return status


# ----------------------------------------------------------------------------- 판정
def pedestrian(folder: Path, name: str, sids: list[str]) -> dict:
    return rx.ped_summary([rx.executed_of(Path(folder) / "runs" / f"{name}_m0", s) for s in sids])


def collect_report(n3_root: Path, root: Path, cfg: dict) -> dict:
    n3_root, root = Path(n3_root), Path(root)
    sits = cfg["situations"]
    ids = [ac.situation_id(s) for s in sits]
    r4eval = n3_root / "r4" / "eval"
    report = {"experiment": EXPERIMENT}
    try:
        fixed = r2.read_fixed(r4eval, sits)[FIXC]
        base_rows = n3.read_stage_runs(r4eval, list(POLICIES), sits)
        rule_rows = {rule: n3.read_stage_runs(root / rule / "eval", list(POLICIES), sits) for rule in RULES}
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    fixed_mean = n3.weighted_mean([fixed[s] for s in ids])
    fixed_rows = [fixed[s] for s in ids]
    report["fixed"] = {"mean_delay_s": fixed_mean, "left_east_s": statistics.fmean(r["left_east"] for r in fixed_rows if r["left_east"] is not None), "left_south_s": statistics.fmean(r["left_south"] for r in fixed_rows if r["left_south"] is not None), "pedestrian": rx.ped_summary([rx.executed_of(r4eval / "runs" / FIXC, s) for s in ids])}
    report["table"] = {}
    for name in POLICIES:
        current = n3._by_situation(base_rows, name, ids)
        cs = n3.policy_summary(current)
        row = {"current": {"summary": cs, "percent_vs_fixed": r2.percent(cs["mean_delay_s"], fixed_mean), "pedestrian": pedestrian(r4eval, name, ids)}}
        for rule in RULES:
            rows = n3._by_situation(rule_rows[rule], name, ids)
            for s in ids:
                if {r["vehicles"] for r in rows[s]} != {fixed[s]["vehicles"]}:
                    raise ValueError(f"고정신호와 차 수가 다릅니다: {rule}/{name}/{s}")
            summary = n3.policy_summary(rows)
            gain = n3.paired_gain(current, rows)
            reading = "줄어듦" if gain["t95"][0] is not None and gain["t95"][0] > 0 else ("늘어남" if gain["t95"][1] is not None and gain["t95"][1] < 0 else "구분 안 됨")
            row[rule] = {"summary": summary, "percent_vs_fixed": r2.percent(summary["mean_delay_s"], fixed_mean), "gain_vs_current": gain, "reading": reading, "reaches_target": -r2.percent(summary["mean_delay_s"], fixed_mean) >= float(cfg["target_reduction_pct"]),
                         "pedestrian": pedestrian(root / rule / "eval", name, ids)}
        report["table"][name] = row
    best = min(((name, rule) for name in POLICIES for rule in RULES), key=lambda k: report["table"][k[0]][k[1]]["summary"]["mean_delay_s"])
    report["best"] = {"policy": best[0], "rule": best[1], **{k: report["table"][best[0]][best[1]][k] for k in ("percent_vs_fixed", "reaches_target")}, "mean_delay_s": report["table"][best[0]][best[1]]["summary"]["mean_delay_s"]}
    return {**report, "status": "done"}


def render(report: dict) -> str:
    lines = ["# RELAX1 결과 — 학습된 신경망 정책을 규칙을 푼 환경에 올림(학습 없음, 무리 세계, 라운드 4 확인 84상황)", ""]
    if report["status"] != "done":
        return "\n".join([*lines, f"아직 끝나지 않았습니다: {report.get('missing', report['status'])}"]) + "\n"
    fx = report["fixed"]
    walk = lambda p: ", ".join(f"{n} 평균 {p['gap_mean'][n]:.0f}·최대 {p['gap_max'][n]:.0f}초" for n in p["gap_mean"])  # noqa: E731
    lines += [f"고정신호 {fx['mean_delay_s']:.2f}초(규칙과 무관). 보행 쪽 녹색 다시 열리는 간격: {walk(fx['pedestrian'])}.", "",
              "| 정책 | 규칙 | 지연 | 고정신호 대비 | 지금 규칙 대비 [t95] | 읽기 | 동 좌회전 | 남 좌회전 | 300초 초과(판당) | 미확인 충돌 | 보행 간격(모델 0) |", "|---|---|---:|---:|---|---|---:|---:|---:|---:|---|"]
    for name, row in report["table"].items():
        c = row["current"]
        lines.append(f"| {name} | 지금 | {c['summary']['mean_delay_s']:.2f} | {c['percent_vs_fixed']:+.1f}% | - | - | {c['summary']['left_east_s']:.1f} | {c['summary']['left_south_s']:.1f} | {c['summary']['long_per_run']:.2f} | {c['summary']['collisions_unexplained']} | {walk(c['pedestrian'])} |")
        for rule in RULES:
            r = row[rule]
            m = r["summary"]
            lines.append(f"| {name} | {rule} | {m['mean_delay_s']:.2f} | {r['percent_vs_fixed']:+.1f}% | {n3.gain_text(r['gain_vs_current'])} | {r['reading']} | {m['left_east_s']:.1f} | {m['left_south_s']:.1f} | {m['long_per_run']:.2f} | {m['collisions_unexplained']} | {walk(r['pedestrian'])} |")
    b = report["best"]
    lines += ["", f"**가장 짧은 칸:** {b['policy']} × 규칙 {b['rule']} {b['mean_delay_s']:.2f}초({b['percent_vs_fixed']:+.1f}%), −35% 도달 {b['reaches_target']}.", "",
              "- 규칙: A 좌회전 최소 녹색 10초, B 보행 최대 대기 200·155초, C = A + B. 학습 없이 지금 규칙에서 배운 정책을 그대로 올렸다.", "- 이득은 규칙을 푼 몫이다. 검증 날짜의 개발 비교, 무리 도착은 모형, 시뮬레이션에 보행자는 없다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 점검
SAME_KEYS = ("executed_sha16", "route_sha256", "actual_total_delay")


def check(n3_root: Path, out: Path, work: Path, cfg: dict) -> dict:
    """(1) 지금 규칙의 BASE 한 판 = 라운드 4 저장 결과 (2) 규칙 B 판의 프로세스 규칙 값이 B (3) 계획기 0, 품질 오류 0."""
    n3_root, out, work = Path(n3_root), Path(out), Path(work)
    shutil.rmtree(work, ignore_errors=True)
    nn.prepare_caches("P")
    models, stacks = policy_stacks(n3_root, cfg)
    s = cfg["situations"][0]
    sid = ac.situation_id(s)
    one = {42: models[42]}
    stored = w.read(n3_root / "r4" / "eval" / "runs" / f"{BASE}_m0" / sid / "metrics.json")
    got = {}
    for rule in ("base", "B"):
        job = n3.nn_jobs(work / "out" / rule, work / "run", "check", BASE, one, [s], stacks={42: stacks[BASE][42]})[0]
        job["rule"] = rule
        done = rule_worker(job)
        if not done["ok"]:
            raise RuntimeError(f"{rule}: {done['error']}")
        got[rule] = w.read(Path(job["target"]) / "metrics.json")
    report = {"base_same_as_stored": {k: got["base"][k] == stored[k] for k in SAME_KEYS}, "rule_b_values": got["B"]["rule_values"], "rule_b_applied": got["B"]["rule_values"]["ped_wait"] == rx.PED_LONGER, "base_values": got["base"]["rule_values"],
              "b_changes_signal": got["B"]["executed_sha16"] != got["base"]["executed_sha16"], "delays": {k: v["mean_delay_s"] for k, v in got.items()}, "planner_calls": sum(int(v.get("tail_planner_calls") or 0) for v in got.values()), "quality_errors": [e for v in got.values() for e in ref.quality_errors(v)], "seconds": {k: v["job_seconds"] for k, v in got.items()}}
    report["ok"] = bool(all(report["base_same_as_stored"].values()) and report["rule_b_applied"] and report["base_values"]["ped_wait"] != rx.PED_LONGER and report["planner_calls"] == 0 and not report["quality_errors"])
    s2e._write(out / "check.json", w.plain(report))
    shutil.rmtree(work, ignore_errors=True)
    return report


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("--n3", required=True)
    p = sub.add_parser("check")
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("run")
    p.add_argument("--rule", required=True, choices=RULES)
    p.add_argument("--n3", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    p.add_argument("--n3", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    w.configure()
    if args.cmd == "make-config":
        print(json.dumps(make_config(Path(args.n3)), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = check(Path(args.n3), Path(args.out), Path(args.work), cfg)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "run":
        status = run(args.rule, Path(args.n3), Path(args.out), Path(args.work), args.workers, cfg)
        return 1 if status["failed"] else 0
    report = collect_report(Path(args.n3), Path(args.root), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
