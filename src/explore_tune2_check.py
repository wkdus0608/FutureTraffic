"""[추가 탐색] TUNE2 실행 전 점검 — explore_tune.check와 같은 점검이고, 작은 학습에서 '확인 안 된 충돌'로 버린 판만 허용한다(본 학습 규칙과 같음, 진행 기록 289절).

본 학습은 난수당 30판까지 버릴 수 있는데 점검은 0판을 요구해, 처음에 거의 무작위로 고르는 빈 신경망 PPO가 작은 학습 4판 중 1판을 버리자 멈췄다(PPO_lr1e-4).
학습·평가 코드(explore_tune.py·explore_tune2.py)는 고치지 않는다. 이미 학습 중인 칸의 지문이 바뀌지 않게 하려는 것이다.
  python src/explore_tune2_check.py --cell PPO_lr1e-4 --prep <Drive>/explore_nn3/prep --out <dir> --work /content/tc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_stage2_eval as s2e  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_tune2 as t2  # noqa: E402
import explore_weight as w  # noqa: E402

ALLOWED_REASON = "확인 안 된 충돌"


def relaxed_train_ok(train: dict, reasons: list) -> bool:
    """끝까지 돌았고, 결정이 있고, 버린 판이 모두 확인 안 된 충돌이며, 남은 판이 있다."""
    return bool(train["finished"] and train["decisions"] > 0 and len(reasons) == train["discarded"] and train["discarded"] < train["episodes"] and all(r == ALLOWED_REASON for r in reasons))


def overall_ok(report: dict) -> bool:
    return bool(report["train_ok"] and report["eval_ok"] and report["same_as_greedy"] and report["planner_calls"] == 0 and report["n5_error"] is None and report.get("same_as_mac", True))


def check(cell: str, prep: Path, out: Path, work: Path, cfg: dict) -> dict:
    seen = {}
    original = t.train

    def train(*args, **kwargs):
        status = original(*args, **kwargs)
        seen["discarded"] = w.read(Path(args[2]) / f"seed_{args[1]}" / "history.json")["discarded"]
        return status

    t.train = train
    try:
        report = t.check(cell, prep, out, work, cfg)
    finally:
        t.train = original
    reasons = [d.get("reason") for d in seen.get("discarded", [])]
    report.update(strict_train_ok=report["train_ok"], strict_ok=report["ok"], discard_reasons=reasons)
    report["train_ok"] = relaxed_train_ok(report["train"], reasons)
    report["ok"] = overall_ok(report)
    s2e._write(Path(out) / "check.json", w.plain(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--prep", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True)
    args = parser.parse_args()
    w.configure()
    report = check(args.cell, Path(args.prep), Path(args.out), Path(args.work), t2.config())
    print(json.dumps(w.plain(report), ensure_ascii=False, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
