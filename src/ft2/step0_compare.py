"""Compare Step 0 non-learning baselines (Queue-First, Max-Pressure, Actuated) against saved EQ12FINAL results.

Usage (after running FT2_Step0_Baselines.ipynb for all 3 policies on dev_eval):
  python3 src/ft2/step0_compare.py --step0-root /content/drive/MyDrive/FutureTraffic/ft2_step0 --split dev_eval
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.baselines import summarize_policy_runs  # noqa: E402

# Verified reference snapshot from results/explore/eq12_20261118/final/final_summary.json (dev_eval, 230 runs each).
# Used as fallback when gitignored results/explore/... is absent (e.g. fresh Colab git clone).
EQ12FINAL_DEV_EVAL_REF = [
    {
        "policy": "기존 고정신호 (EQ12FIXC)",
        "runs": 230,
        "vehicle_weighted_delay_s": 99.4043,
        "window_mean_delay_s": 93.9697,
        "worst10pct_window_delay_s": None,
        "in_intersection_collisions": 0,
        "min_green_violations": 0,
    },
    {
        "policy": "예측제어 선생님 (P0)",
        "runs": 230,
        "vehicle_weighted_delay_s": 78.3578,
        "window_mean_delay_s": 71.2296,
        "worst10pct_window_delay_s": None,
        "in_intersection_collisions": 0,
        "min_green_violations": 0,
    },
    {
        "policy": "방법 1 (모방+라운드1)",
        "runs": 230,
        "vehicle_weighted_delay_s": 76.5088,
        "window_mean_delay_s": 69.8593,
        "worst10pct_window_delay_s": None,
        "in_intersection_collisions": 3,
        "min_green_violations": 0,
    },
    {
        "policy": "방법 2 (공유 PPO 80칸)",
        "runs": 230,
        "vehicle_weighted_delay_s": 75.8948,
        "window_mean_delay_s": 69.1106,
        "worst10pct_window_delay_s": None,
        "in_intersection_collisions": 2,
        "min_green_violations": 0,
    },
]


def load_runs(folder: Path) -> list[dict]:
    runs_dir = folder / "runs"
    if not runs_dir.exists():
        return []
    return [json.loads(gzip.decompress(f.read_bytes())) for f in sorted(runs_dir.glob("*.json.gz"))]


def load_eq12final_reference(final_json: Path | None = None) -> list[dict]:
    path = final_json or (PROJECT / "results/explore/eq12_20261118/final/final_summary.json")
    if not path.exists():
        return [dict(r) for r in EQ12FINAL_DEV_EVAL_REF]
    fd = json.loads(path.read_text())
    net = fd["rows"]["network"]
    saf = fd.get("safety") or {}

    def _in_col(key: str) -> int:
        places = (saf.get(key) or {}).get("places") or {}
        return int(sum(v.get("collisions", 0) for v in places.values()))

    m1 = net["m1_vs_fixc"]
    m2 = net["m2_vs_fixc"]
    tc = net["teacher_vs_fixc"]
    n_runs = int(fd.get("windows", 46)) * 5
    return [
        {
            "policy": "기존 고정신호 (EQ12FIXC)",
            "runs": n_runs,
            "vehicle_weighted_delay_s": round(float(m2["b_weighted_s"]), 4),
            "window_mean_delay_s": round(float(m2["b_s"]), 4),
            "worst10pct_window_delay_s": None,
            "in_intersection_collisions": _in_col("fixc"),
            "min_green_violations": 0,
        },
        {
            "policy": "예측제어 선생님 (P0)",
            "runs": n_runs,
            "vehicle_weighted_delay_s": round(float(tc["a_weighted_s"]), 4),
            "window_mean_delay_s": round(float(tc["a_s"]), 4),
            "worst10pct_window_delay_s": None,
            "in_intersection_collisions": _in_col("teacher"),
            "min_green_violations": 0,
        },
        {
            "policy": "방법 1 (모방+라운드1)",
            "runs": n_runs,
            "vehicle_weighted_delay_s": round(float(m1["a_weighted_s"]), 4),
            "window_mean_delay_s": round(float(m1["a_s"]), 4),
            "worst10pct_window_delay_s": None,
            "in_intersection_collisions": _in_col("m1"),
            "min_green_violations": 0,
        },
        {
            "policy": "방법 2 (공유 PPO 80칸)",
            "runs": n_runs,
            "vehicle_weighted_delay_s": round(float(m2["a_weighted_s"]), 4),
            "window_mean_delay_s": round(float(m2["a_s"]), 4),
            "worst10pct_window_delay_s": None,
            "in_intersection_collisions": _in_col("m2"),
            "min_green_violations": 0,
        },
    ]


def compare_step0(
    step0_root: Path,
    split: str = "dev_eval",
    fixc_runs: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[list[dict], str]:
    target_out = out_dir or step0_root
    target_out.mkdir(parents=True, exist_ok=True)
    base_runs = load_runs(fixc_runs) if fixc_runs else None

    rows: list[dict] = []
    if split == "dev_eval":
        rows.extend(load_eq12final_reference())

    for pol, label in [
        ("fixc", "고정신호 재실행 (Step 0)"),
        ("queue_first", "단순 제어 (Queue-First)"),
        ("max_pressure", "Max-Pressure (하류 100m)"),
        ("actuated", "감응식 (Actuated 75m)"),
    ]:
        runs = load_runs(step0_root / f"{pol}_{split}")
        if not runs:
            continue
        s = summarize_policy_runs(runs, base_runs)
        rows.append({"policy": label, **s})

    ref_vw = next((r["vehicle_weighted_delay_s"] for r in rows if "고정신호" in r["policy"] and r.get("vehicle_weighted_delay_s")), None)

    md = [
        f"# Step 0 12곳 동일 안전 규칙 기준선 비교 ({split})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 SUMO 시뮬레이션 기준 (실도로 검증 아님).",
        "",
        "| 정책 | 판 수 | 차량 가중 지연(초) | 고정 대비(%) | 조각 평균 지연(초) | 최악 10% 조각(초) | 교차로 충돌 | 최소녹색 위반 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        vw_v = r.get("vehicle_weighted_delay_s")
        wm_v = r.get("window_mean_delay_s")
        w10_v = r.get("worst10pct_window_delay_s")
        vw = f"{vw_v:.2f}" if vw_v is not None else "—"
        pct = f"{(vw_v - ref_vw) / ref_vw * 100.0:+.1f}%" if (vw_v is not None and ref_vw) else "—"
        wm = f"{wm_v:.2f}" if wm_v is not None else "—"
        w10 = f"{w10_v:.2f}" if w10_v is not None else "—"
        md.append(
            f"| {r['policy']} | {r.get('runs', 0)} | {vw} | {pct} | {wm} | {w10} | "
            f"{r.get('in_intersection_collisions', 0)} | {r.get('min_green_violations', 0)} |"
        )

    md_text = "\n".join(md) + "\n"
    (target_out / f"step0_comparison_{split}.md").write_text(md_text)
    (target_out / f"step0_comparison_{split}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    return rows, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step0-root", type=Path, required=True)
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--fixc-runs", type=Path, default=None, help="Optional folder with fixc runs for paired CI.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    _, md_text = compare_step0(args.step0_root, args.split, args.fixc_runs, args.out)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
