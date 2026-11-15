"""[추가 탐색] TUNE2 — 처음부터 PPO 64-64의 학습률·배치·에포크와 학습 길이(사전 등록 results/explore/tune2_20261107/사전등록.md).

학습·평가 절차는 TUNE1(explore_tune.py) 그대로이고, 칸 설정만 다르다. PPO_long은 TUNE1 PPO_64의 600판 체크포인트에서 이어 1,800판까지 간다.
비교 기준(고정신호·N5·PPO_64·라운드 3 정책)은 같은 VU 84상황의 저장 결과를 읽는다. 잠긴 파일·이전 실험 코드와 결과는 고치지 않는다.

사용(FOCUSED_RULESET=pet1 FOCUSED_NORTH_EXT=240):
  python src/explore_tune2.py make-config --tune1 <Drive>/explore_tune/tune1                         (맥, SUMO 없음)
  python src/explore_tune2.py check --cell PPO_lr1e-4 --prep <Drive>/explore_nn3/prep --out <dir> --work /content/tc
  python src/explore_tune2.py prepare --cell PPO_long --tune1 <…/tune1> --out <Drive>/explore_tune/tune2
  python src/explore_tune2.py train --cell PPO_long --seed 42 --out <…/tune2> --work /content/tt
  python src/explore_tune2.py evaluate --cell PPO_long --out <…/tune2> --work /content/te --workers 8
  python src/explore_tune2.py judge --root <…/tune2> --tune1 <…/tune1> --r3grid <…/r3grid> --out <…/tune2/judge>
"""
from __future__ import annotations

import argparse
import json
import os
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
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402

EXPERIMENT = "TUNE2_V1"
CONFIG = ROOT / "config/explore_tune2_v1.json"
PREREG = ROOT / "results/explore/tune2_20261107/사전등록.md"
SOURCES = ("src/explore_tune2.py", "config/explore_tune2_v1.json", "results/explore/tune2_20261107/사전등록.md", *t.SOURCES)
BASE_CELL = "PPO_64"
LONG = "PPO_long"
CHANGES = {"PPO_lr1e-4": {"learning_rate": 0.0001}, "PPO_lr1e-3": {"learning_rate": 0.001}, "PPO_b256": {"batch_size": 256}, "PPO_ep4": {"n_epochs": 4}}
LONG_TRAINING = {"episodes": 1800, "marks": [900, 1200, 1500]}
RULES = {"better_gain_s": 0.3, "models_positive": 2, "beats_round3_gain_s": 0.2, "target_reduction_pct": 35.0}
R3 = "recent_s10"


def cells() -> dict[str, dict]:
    base = t.cells()[BASE_CELL]
    out = {name: {**base, "settings": {**base["settings"], **change}} for name, change in CHANGES.items()}
    out[LONG] = {**base, "training": LONG_TRAINING, "sample_as": BASE_CELL}   # 탐색 난수도 PPO_64 것을 이어 쓴다
    return out


def run_training(cfg: dict, cell: str) -> dict:
    return {**cfg["training"], **cfg["cells"][cell].get("training", {})}


def identity_of(cfg: dict, cell: str) -> dict:
    """explore_tune.train이 체크포인트에 쓰는 칸 정체(같은 계산)."""
    spec = cfg["cells"][cell]
    return {"cell": cell, "algo": spec["algo"], "network": spec["network"], "settings": spec["settings"], "training": run_training(cfg, cell)}


def tune1_identity(tune1_cfg: dict) -> dict:
    spec = tune1_cfg["cells"][BASE_CELL]
    return {"cell": BASE_CELL, "algo": spec["algo"], "network": spec["network"], "settings": spec["settings"], "training": tune1_cfg["training"]}


# ----------------------------------------------------------------------------- 설정
def config() -> dict:
    cfg = w.read(CONFIG)
    if cfg.get("experiment") != EXPERIMENT:
        raise ValueError("TUNE2 설정이 아닙니다.")
    for key, path in (("prereg_sha256", PREREG), ("lock_sha256", ac.CONFIG), ("tune1_config_sha256", t.CONFIG)):
        if cfg.get(key) != w.file_hash(path):
            raise ValueError(f"TUNE2 설정을 만든 때와 파일이 다릅니다: {Path(path).relative_to(ROOT)}")
    return cfg


def make_config(tune1: Path) -> dict:
    """맥, SUMO 없음. TUNE1 PPO_64의 600판 체크포인트·최종 모델 해시를 고정한다."""
    t1 = t.config()
    frozen = {}
    for seed in t1["training"]["seeds"]:
        seed_dir = Path(tune1) / BASE_CELL / "train" / f"seed_{seed}"
        meta = w.read(seed_dir / "checkpoint.json")
        if meta["episodes"] != t1["training"]["episodes"] or w.file_hash(seed_dir / "checkpoint.pt") != meta["sha256"]:
            raise ValueError(f"TUNE1 PPO_64 체크포인트가 600판 끝이 아닙니다: 난수 {seed}")
        frozen[str(seed)] = {"checkpoint_sha256": meta["sha256"], "final_sha256": t.net_identity(seed_dir / "final")}
    cfg = {"experiment": EXPERIMENT, "world": t.WORLD, "design": "PROJECT_PROGRESS.md 287·288절, results/explore/tune2_20261107/사전등록.md", "prereg": PREREG.relative_to(ROOT).as_posix(), "prereg_sha256": w.file_hash(PREREG), "lock_sha256": w.file_hash(ac.CONFIG), "tune1_config_sha256": w.file_hash(t.CONFIG),
           "dates": t1["dates"], "cells": cells(), "training": t1["training"], "rules": RULES, "n5": t1["n5"], "input": t1["input"], "curve_situations": t1["curve_situations"], "tune1_ppo64": frozen,
           "reporting": "검증 날짜의 개발 비교다. 처음부터 강화학습한 값이다. 무리 도착은 모형이다.", "situations_screen": t1["situations_screen"]}
    CONFIG.write_text(json.dumps(w.plain(cfg), ensure_ascii=False, indent=1) + "\n")
    return {"config": str(CONFIG), "sha256": w.file_hash(CONFIG), "cells": sorted(cfg["cells"]), "frozen": frozen}


# ----------------------------------------------------------------------------- 이어 받기
def adopt(seed: int, tune1: Path, seed_dir: Path, cfg: dict, tune1_cfg: dict | None = None, *, frozen: dict | None = None) -> dict:
    """TUNE1 PPO_64의 600판 체크포인트를 PPO_long의 출발점으로 쓴다. 학습 상태·난수 상태는 그대로 두고 칸 정체만 바꾼다."""
    seed_dir = Path(seed_dir)
    marker = seed_dir / "adopted.json"
    if marker.exists():
        return w.read(marker)
    src = Path(tune1) / BASE_CELL / "train" / f"seed_{seed}"
    want = (frozen or cfg["tune1_ppo64"])[str(seed)]
    if w.file_hash(src / "checkpoint.pt") != want["checkpoint_sha256"]:
        raise ValueError(f"TUNE1 PPO_64 체크포인트가 설정에 고정한 것과 다릅니다: 난수 {seed}")
    p = torch.load(src / "checkpoint.pt", map_location="cpu", weights_only=False)
    t1 = tune1_cfg or t.config()
    if p.get("kind") != t.KIND or p.get("identity") != tune1_identity(t1) or p.get("seed") != seed or p["state"]["episodes"] != t1["training"]["episodes"]:
        raise ValueError(f"TUNE1 PPO_64 체크포인트의 칸·설정·난수·판 수가 다릅니다: 난수 {seed}")
    seed_dir.mkdir(parents=True, exist_ok=True)
    p["identity"] = identity_of(cfg, LONG)
    p["state"]["adopted_from"] = {"cell": BASE_CELL, "checkpoint_sha256": want["checkpoint_sha256"], "episodes": p["state"]["episodes"]}
    tmp = seed_dir / "checkpoint.pt.tmp"
    torch.save(p, tmp)
    sha = w.file_hash(tmp)
    os.replace(tmp, seed_dir / "checkpoint.pt")
    s2e._write(seed_dir / "checkpoint.json", {"sha256": sha, "episodes": p["state"]["episodes"], "updated_unix": time.time()})
    record = {"seed": seed, "from": str(src), "checkpoint_sha256": want["checkpoint_sha256"], "episodes": p["state"]["episodes"], "new_checkpoint_sha256": sha}
    s2e._write(marker, record)
    return record


# ----------------------------------------------------------------------------- 평가
def evaluate(cell: str, root: Path, work: Path, workers: int, cfg: dict, *, worker=t.eval_worker, executor=None) -> dict:
    root = Path(root)
    train_dir, evaluation = root / cell / "train", root / cell / "eval"
    sits = cfg["situations_screen"]
    curve = [s for s in sits if ac.situation_id(s) in set(cfg["curve_situations"])]
    seeds = cfg["training"]["seeds"]
    for seed in seeds:
        if not (train_dir / f"seed_{seed}" / "final" / "manifest.json").exists():
            raise FileNotFoundError(f"학습이 끝나지 않았습니다: {cell} 난수 {seed}")
    fp_ = ref.register(evaluation, extra_files=SOURCES)
    if worker is t.eval_worker and executor is None:
        nn.prepare_caches(t.WORLD)
    jobs = t.cell_jobs(evaluation, Path(work) / "final", fp_, cell, [train_dir / f"seed_{s}" / "final" for s in seeds], sits)
    for mark in run_training(cfg, cell)["marks"]:
        jobs += t.cell_jobs(evaluation, Path(work) / f"e{mark}", fp_, f"{cell}_e{mark}", [train_dir / f"seed_{s}" / "marks" / f"e{mark}" for s in seeds], curve)
    status = ref.run_jobs(jobs, max(1, workers), ref.Ledger(evaluation, "eval"), worker=worker, executor=executor)
    s2e._write(evaluation / "status.json", {**status, "total": len(jobs), "updated_unix": time.time()})
    return status


# ----------------------------------------------------------------------------- 판정
def better(gain: dict, models: list[float], rules: dict) -> bool:
    return gain["t95"][0] is not None and gain["gain_s"] >= float(rules["better_gain_s"]) and gain["t95"][0] > 0.0 and sum(x > 0 for x in models) >= int(rules["models_positive"])


def collect_report(root: Path, tune1: Path, r3grid: Path, cfg: dict) -> dict:
    root, tune1, r3grid = Path(root), Path(tune1), Path(r3grid)
    sits = cfg["situations_screen"]
    ids = [ac.situation_id(s) for s in sits]
    curve_sits = [s for s in sits if ac.situation_id(s) in set(cfg["curve_situations"])]
    curve_ids = [ac.situation_id(s) for s in curve_sits]
    report = {"experiment": EXPERIMENT}
    try:
        fixed = r2.read_fixed(tune1 / "baseline", sits)[t.FIXC]
        n5 = n3._by_situation(n3.read_stage_runs(tune1 / "baseline", [t.N5], sits), t.N5, ids)
        base = n3._by_situation(n3.read_stage_runs(tune1 / BASE_CELL / "eval", [BASE_CELL], sits), BASE_CELL, ids)
        base_curve = {str(m): n3.weighted_mean([r for v in n3._by_situation(n3.read_stage_runs(tune1 / BASE_CELL / "eval", [f"{BASE_CELL}_e{m}"], curve_sits), f"{BASE_CELL}_e{m}", curve_ids).values() for r in v]) for m in cfg["training"]["marks"]}
        round3 = n3._by_situation(n3.read_stage_runs(r3grid / "eval", [R3], sits), R3, ids)
        by_cell, curves = {}, {}
        for cell in cfg["cells"]:
            by_cell[cell] = n3._by_situation(n3.read_stage_runs(root / cell / "eval", [cell], sits), cell, ids)
            marks = run_training(cfg, cell)["marks"]
            rows = n3.read_stage_runs(root / cell / "eval", [f"{cell}_e{m}" for m in marks], curve_sits)
            curves[cell] = {str(m): n3.weighted_mean([r for v in n3._by_situation(rows, f"{cell}_e{m}", curve_ids).values() for r in v]) for m in marks}
    except FileNotFoundError as error:
        return {**report, "status": "incomplete", "missing": str(error)}
    fixed_mean = n3.weighted_mean([fixed[s] for s in ids])
    report["fixed_s"] = fixed_mean
    report["references"] = {name: {"mean_delay_s": n3.policy_summary(rows)["mean_delay_s"], "percent_vs_fixed": r2.percent(n3.policy_summary(rows)["mean_delay_s"], fixed_mean)} for name, rows in ((t.N5, n5), (BASE_CELL, base), (R3, round3))}
    base_curve["600"] = n3.weighted_mean([r for s in curve_ids for r in base[s]])
    report["base_curve"] = base_curve
    report["cells"] = {}
    for cell, rows in by_cell.items():
        for s in ids:
            if {r["vehicles"] for r in rows[s]} != {fixed[s]["vehicles"]}:
                raise ValueError(f"고정신호와 차 수가 다릅니다: {cell}/{s}")
        summary = n3.policy_summary(rows)
        gain = n3.paired_gain(base, rows)
        models = t.model_gains(base, rows)
        curve = dict(curves[cell])
        curve[str(run_training(cfg, cell)["episodes"])] = n3.weighted_mean([r for s in curve_ids for r in rows[s]])
        report["cells"][cell] = {"summary": summary, "percent_vs_fixed": r2.percent(summary["mean_delay_s"], fixed_mean), "gain_vs_ppo64": gain, "models_vs_ppo64": models, "better": better(gain, models, cfg["rules"]),
                                 "gain_vs_n5": n3.paired_gain(n5, rows), "gain_vs_round3": n3.paired_gain(round3, rows), "per_band_vs_ppo64": t.by_band_gain(base, rows), "curve": curve,
                                 "beats_round3": t.beats(n3.paired_gain(round3, rows), cfg["rules"]["beats_round3_gain_s"]), "reaches_target_here": -r2.percent(summary["mean_delay_s"], fixed_mean) >= float(cfg["rules"]["target_reduction_pct"])}
    report["reading"] = {"better_settings": [c for c in CHANGES if report["cells"][c]["better"]], "long_better": report["cells"][LONG]["better"], "any_beats_round3": [c for c in cfg["cells"] if report["cells"][c]["beats_round3"]]}
    training = {}
    for cell in cfg["cells"]:
        training[cell] = {}
        for seed in cfg["training"]["seeds"]:
            path = root / cell / "train" / f"seed_{seed}" / "status.json"
            if path.exists():
                s = w.read(path)
                training[cell][str(seed)] = {k: s.get(k) for k in ("episodes", "decisions", "discarded", "recent_delay_s", "cpu_hours")} | {"last": {k: s.get("last", {}).get(k) for k in ("approx_kl", "explained_variance", "entropy")}}
    report["training"] = training
    return {**report, "status": "done"}


gain_text = n3.gain_text


def render(report: dict) -> str:
    lines = ["# TUNE2 결과 — 처음부터 PPO 64-64의 학습률·배치·에포크와 학습 길이(VU 84상황, 검증 날짜 개발 비교)", ""]
    if report["status"] != "done":
        return "\n".join([*lines, f"아직 끝나지 않았습니다: {report.get('missing', report['status'])}"]) + "\n"
    ref_ = report["references"]
    lines += [f"고정신호 {report['fixed_s']:.2f}초. N5 {ref_[t.N5]['mean_delay_s']:.2f}초({ref_[t.N5]['percent_vs_fixed']:+.1f}%), PPO_64(TUNE1) {ref_[BASE_CELL]['mean_delay_s']:.2f}초({ref_[BASE_CELL]['percent_vs_fixed']:+.1f}%), 라운드 3 정책 {ref_[R3]['mean_delay_s']:.2f}초({ref_[R3]['percent_vs_fixed']:+.1f}%).", "",
              "| 칸 | 지연 | 고정신호 대비 | PPO_64 대비 [t95] | 모델별(PPO_64 대비) | 낫다 | N5 대비 [t95] | 라운드 3 대비 [t95] | 동 좌회전 | 남 좌회전 | 미확인 충돌 |", "|---|---:|---:|---|---|---|---|---|---:|---:|---:|"]
    for cell, row in report["cells"].items():
        m = row["summary"]
        lines.append(f"| {cell} | {m['mean_delay_s']:.2f} | {row['percent_vs_fixed']:+.1f}% | {gain_text(row['gain_vs_ppo64'])} | {', '.join(f'{x:+.2f}' for x in row['models_vs_ppo64'])} | {'예' if row['better'] else '아니오'} | {gain_text(row['gain_vs_n5'])} | {gain_text(row['gain_vs_round3'])} | {m['left_east_s']:.1f} | {m['left_south_s']:.1f} | {m['collisions_unexplained']} |")
    lines += ["", "## 학습 곡선(VU1 12상황)", "", f"PPO_64(TUNE1): " + " → ".join(f"{k}판 {v:.2f}" for k, v in report["base_curve"].items()), ""]
    for cell, row in report["cells"].items():
        lines.append(f"- {cell}: " + " → ".join(f"{k}판 {v:.2f}" for k, v in sorted(row["curve"].items(), key=lambda kv: int(kv[0]))))
    r = report["reading"]
    lines += ["", f"**읽기:** '낫다' 설정 {r['better_settings'] or '없음'}, 긴 학습 '낫다' {r['long_better']}, 라운드 3 정책을 넘은 칸 {r['any_beats_round3'] or '없음'}.", "", "- 기준: PPO_64 대비 +0.3초 이상, t95 하한 > 0, 모델 2개 이상 양수. 검증 날짜의 개발 비교, 모델 3개, 처음부터 강화학습한 값이다. 무리 도착은 모형이다."]
    return "\n".join(lines) + "\n"


def save_report(out: Path, report: dict) -> None:
    s2e._write(Path(out) / "judge.json", w.plain(report))
    (Path(out) / "summary.md").write_text(render(report), encoding="utf-8")


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("--tune1", required=True)
    p = sub.add_parser("check")
    p.add_argument("--cell", required=True)
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--cell", required=True)
    p.add_argument("--tune1", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("--cell", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--cell", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p = sub.add_parser("judge")
    p.add_argument("--root", required=True)
    p.add_argument("--tune1", required=True)
    p.add_argument("--r3grid", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    w.configure()
    if args.cmd == "make-config":
        print(json.dumps(make_config(Path(args.tune1)), ensure_ascii=False, indent=1))
        return 0
    cfg = config()
    if args.cmd == "check":
        report = t.check(args.cell, Path(args.prep), Path(args.out), Path(args.work), cfg)
        print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
        return 0 if report["ok"] else 1
    if args.cmd == "prepare":
        fp_ = ref.register(Path(args.out) / args.cell / "train", extra_files=SOURCES)
        for seed in cfg["training"]["seeds"]:
            seed_dir = Path(args.out) / args.cell / "train" / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            if args.cell == LONG:
                print("이어 받기:", json.dumps(adopt(seed, Path(args.tune1), seed_dir, cfg), ensure_ascii=False))
        nn.prepare_caches(t.WORLD)
        print("준비 끝. 지문", fp_)
        return 0
    if args.cmd == "train":
        ref.register(Path(args.out) / args.cell / "train", extra_files=SOURCES)
        if args.cell == LONG and not (Path(args.out) / args.cell / "train" / f"seed_{args.seed}" / "adopted.json").exists():
            raise SystemExit("PPO_long은 prepare로 TUNE1 체크포인트를 먼저 이어 받아야 합니다.")
        result = t.train(args.cell, args.seed, Path(args.out) / args.cell / "train", Path(args.work), cfg, training=cfg["cells"][args.cell].get("training"))
        print(json.dumps(w.plain(result), ensure_ascii=False))
        return 0 if result["finished"] else 1
    if args.cmd == "evaluate":
        status = evaluate(args.cell, Path(args.out), Path(args.work), args.workers, cfg)
        return 1 if status["failed"] else 0
    report = collect_report(Path(args.root), Path(args.tune1), Path(args.r3grid), cfg)
    save_report(Path(args.out), report)
    print(render(report))
    return 0 if report["status"] == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
