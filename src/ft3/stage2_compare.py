"""FT3 Stage 2 Comparator — Clean 1-Factor-at-a-Time Ablation Table & Paired 95% CIs.

Compares all Stage 2-A models under the EXACT SAME FT3 recipe & strict 13-day rules:
- A0: Stabilized 68-dim MLP (no downstream)
- A1: Stabilized Masked Phase-Card Attention (no downstream)
- A2: Stabilized Masked Phase-Card Attention + Downstream 100m
- A3: Stabilized Legacy FT2-GNN (undirected neighbor pooling, selfish reward)
- A4: Stabilized Directional-GNN (neighbor-phase directionality, selfish reward)
- A5_a25: Directional-GNN + Cooperative MARL (alpha=0.25) + Collision Penalty + CTDE Critic
- A5_a50: Directional-GNN + Cooperative MARL (alpha=0.50) + Collision Penalty + CTDE Critic
- B_ext: CoLight (Wei et al., CIKM 2019 external literature baseline)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.baselines import paired_ci95  # noqa: E402

MODEL_SPECS: list[tuple[str, str]] = [
    ("A0_mlp_s42", "A0: 안정화 MLP (하류 없음)"),
    ("A1_attn_nods_s42", "A1: 안정화 Attention (하류 없음)"),
    ("A2_attn_ds_s42", "A2: 안정화 Attention + 하류 100m"),
    ("A3_gnn_legacy_s42", "A3: 안정화 기존 FT2-GNN (무방향, 이기적)"),
    ("A4_dir_gnn_s42", "A4: 안정화 Directional-GNN (방향성, 이기적)"),
    ("A5_dir_gnn_marl25_s42", "A5: Directional-GNN + 협조(0.25) + 안전 + CTDE"),
    ("A5_dir_gnn_marl50_s42", "A5+: Directional-GNN + 협조(0.50) + 안전 + CTDE"),
    ("B_colight_s42", "B_ext: CoLight (CIKM 2019 외부 기준선)"),
]

FACTOR_PAIRS: list[tuple[str, str, str]] = [
    ("A1_attn_nods_s42", "A0_mlp_s42", "순수 순서등변 Attention (A1 vs A0)"),
    ("A2_attn_ds_s42", "A1_attn_nods_s42", "순수 하류 100m 피처 (A2 vs A1)"),
    ("A3_gnn_legacy_s42", "A2_attn_ds_s42", "기존 무방향 GNN 통신 (A3 vs A2)"),
    ("A4_dir_gnn_s42", "A3_gnn_legacy_s42", "이웃 현시 방향성 메시지 (A4 vs A3)"),
    ("A4_dir_gnn_s42", "A2_attn_ds_s42", "방향성 GNN 통신 총합 (A4 vs A2)"),
    ("A5_dir_gnn_marl25_s42", "A4_dir_gnn_s42", "협조(0.25)+안전+CTDE (A5 vs A4)"),
    ("A5_dir_gnn_marl50_s42", "A4_dir_gnn_s42", "협조(0.50)+안전+CTDE (A5+ vs A4)"),
    ("A5_dir_gnn_marl25_s42", "B_colight_s42", "FT3 최종 GNN vs CoLight (A5 vs B_ext)"),
    ("A4_dir_gnn_s42", "B_colight_s42", "Directional-GNN vs CoLight (A4 vs B_ext)"),
]


def _read_gz(p: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(p.read_bytes()))


def _load_runs(folder: Path) -> list[dict[str, Any]]:
    rdir = folder / "runs" if (folder / "runs").is_dir() else folder
    if not rdir.exists():
        return []
    files = sorted(rdir.glob("*.json.gz"))
    if not files:
        return []
    with ThreadPoolExecutor(max_workers=min(16, len(files))) as pool:
        return list(pool.map(_read_gz, files))


def _win_means(runs: list[dict[str, Any]]) -> dict[tuple[str, int], float]:
    by: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        net = r.get("network") or {}
        if net.get("mean_delay_s") is not None:
            by[(str(r["date"]), int(r["hour"]))].append(float(net["mean_delay_s"]))
    return {w: statistics.fmean(vs) for w, vs in by.items()}


def _summarize(runs: list[dict[str, Any]], label: str, hours: float | None = None, best_mark: int | None = None) -> dict[str, Any]:
    td, tv = 0.0, 0
    col_in, col_net, mg, ped = 0, 0, 0, 0
    for r in runs:
        net = r.get("network") or {}
        v = int(net.get("vehicles", 0))
        if v > 0:
            tv += v
            td += float(net.get("mean_delay_s", 0.0)) * v
        col_in += sum((r.get("place_collisions") or {}).values())
        col_net += int(r.get("collisions_total") or 0)
        mg += sum(s.get("min_green_violations", 0) for s in (r.get("signals") or {}).values())
        ped += sum(s.get("ped_infeasible", 0) for s in (r.get("signals") or {}).values())
    wm = _win_means(runs)
    ws = sorted(wm.values(), reverse=True)
    kt = max(1, math.ceil(len(ws) * 0.1)) if ws else 1
    return {
        "label": label,
        "runs": len(runs),
        "windows": len(wm),
        "best_mark": best_mark,
        "train_hours": round(hours, 2) if hours is not None else None,
        "network_vw_s": round(td / tv, 3) if tv else 0.0,
        "network_win_s": round(statistics.fmean(ws), 3) if ws else 0.0,
        "worst10_s": round(statistics.fmean(ws[:kt]), 3) if ws else 0.0,
        "collisions_in": int(col_in),
        "collisions_total": int(col_net),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped),
    }


def compare_stage2a(stage2_root: Path, split: str, stage0_root: Path | None = None) -> tuple[dict[str, Any], str]:
    loaded: dict[str, list[dict[str, Any]]] = {}
    rows: dict[str, dict[str, Any]] = {}

    # Optionally load Stage 0 baselines (`fixc`, `actuated_cal`, `weighted_mp`) for reference
    ref_fixc_vw = None
    if stage0_root is not None:
        for bkey, blabel in (
            ("fixc", "기준: 실제 고정신호 (13일 규칙)"),
            ("actuated_cal", "기준: 보정 감응식 (CalibratedActuated)"),
            ("weighted_mp", "기준: 가중 Max-Pressure + 히스테리시스"),
        ):
            rs = _load_runs(stage0_root / f"eval_{split}" / bkey)
            if rs:
                loaded[f"ref_{bkey}"] = rs
                rows[f"ref_{bkey}"] = _summarize(rs, blabel)
                if bkey == "fixc":
                    ref_fixc_vw = rows[f"ref_{bkey}"]["network_vw_s"]

    for key, label in MODEL_SPECS:
        run_root = stage2_root / key
        rs = _load_runs(run_root / f"eval_{split}")
        if not rs:
            continue
        hours = None
        best_m = None
        st_p = run_root / "status.json"
        if st_p.exists():
            hours = json.loads(st_p.read_text()).get("hours")
        sel_p = run_root / "select_poc_screen" / "selection.json"
        if sel_p.exists():
            best_m = json.loads(sel_p.read_text()).get("best_mark")
        loaded[key] = rs
        rows[key] = _summarize(rs, label, hours=hours, best_mark=best_m)

    paired: dict[str, dict[str, Any]] = {}
    for cand, base, desc in FACTOR_PAIRS:
        if cand in loaded and base in loaded:
            wc, wb = _win_means(loaded[cand]), _win_means(loaded[base])
            common = sorted(set(wc) & set(wb))
            diffs = [wb[w] - wc[w] for w in common]
            mu, lo, hi = paired_ci95(diffs)
            paired[f"{cand}_vs_{base}"] = {
                "desc": desc,
                "mean_s": round(mu, 3),
                "ci95": [round(lo, 3), round(hi, 3)],
                "wins": f"{sum(x > 0 for x in diffs)}/{len(diffs)}",
            }

    lines = [
        f"# FT3 Stage 2-A — 12곳 1-Factor-at-a-Time 절제 사다리 비교 (`{split}`, seed=42, 완전 13일 규칙)",
        "",
        "| 모델 | 선정판 | 학습시간 | 판수 | 차량가중(초) | 고정 대비 | 조각평균(초) | 최악 10%(초) | 충돌(12곳) | 보행불가 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in rows.items():
        pct = f"{(r['network_vw_s'] - ref_fixc_vw) / ref_fixc_vw * 100:+.1f}%" if ref_fixc_vw else "—"
        mstr = f"e{r['best_mark']}" if r["best_mark"] else "—"
        hstr = f"{r['train_hours']:.2f}h" if r["train_hours"] is not None else "—"
        lines.append(
            f"| {r['label']} | {mstr} | {hstr} | {r['runs']} | **{r['network_vw_s']:.2f}** | {pct} | "
            f"{r['network_win_s']:.2f} | {r['worst10_s']:.2f} | {r['collisions_in']} | {r['ped_infeasible']} |"
        )

    if paired:
        lines += ["", "## 1-Factor 짝지음 95% 신뢰구간 (조각 평균, 양수 = 앞 모델 우세)", ""]
        for _k, g in paired.items():
            lines.append(
                f"- **{g['desc']}**: `{g['mean_s']:+.2f}s` (95% CI `[{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]`, 승률 {g['wins']})"
            )

    md = "\n".join(lines) + "\n"
    rep = {"split": split, "models": rows, "paired": paired}
    stage2_root.mkdir(parents=True, exist_ok=True)
    (stage2_root / f"stage2a_ablation_{split}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    (stage2_root / f"stage2a_ablation_{split}.md").write_text(md, encoding="utf-8")
    return rep, md


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare FT3 Stage 2-A 1-Factor Ablation Ladder")
    ap.add_argument("--stage2-root", type=Path, required=True)
    ap.add_argument("--stage0-root", type=Path, default=None)
    ap.add_argument("--splits", nargs="+", default=["screen", "dev_eval"])
    args = ap.parse_args()
    for sp in args.splits:
        _, md = compare_stage2a(args.stage2_root, sp, stage0_root=args.stage0_root)
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
