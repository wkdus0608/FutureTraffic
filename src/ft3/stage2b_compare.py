"""FT3 Stage 2-B Comparator — 3-Seed Finalists & 2x2 Architecture/Downstream/Stress Comparison.

Aggregates 3-seed (`s42, s43, s44`) results seamlessly across `ft3_stage2a/` (existing `s42` for A1/A4)
and `ft3_stage2b/` for:
- `A1_attn_nods`: Stabilized Masked Attention (no downstream) — honest 12-TLS Attention control
- `A4_dir_gnn`: Stabilized Directional-GNN (+ downstream 100m)
- `A4_dir_gnn_nods`: Stabilized Directional-GNN (no downstream) — isolates pure Directional-GNN communication

Reports per-seed + 3-seed pooled tables & paired 95% CIs on:
- `screen` (92 runs/seed)
- `dev_eval` (92 runs/seed, plus peak vs off-peak breakdown)
- `dev_stress` x 3 (`sensor_drop20`, `detector_blackout`, `demand_plus25`, 28 runs/seed each)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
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

FAMILIES: list[tuple[str, str]] = [
    ("A1_attn_nods", "A1: 안정화 Attention (하류 없음)"),
    ("A4_dir_gnn", "A4: 안정화 Directional-GNN (+하류 100m)"),
    ("A4_dir_gnn_nods", "A4_nods: 안정화 Directional-GNN (하류 없음)"),
]

SEEDS: tuple[int, ...] = (42, 43, 44)
PEAK_HOURS: set[int] = {7, 8, 9, 17, 18, 19}

EVAL_TASKS: list[tuple[str, str, str]] = [
    ("screen", "eval_screen", "정상 screen (92판/시드)"),
    ("dev_eval", "eval_dev_eval", "정상 dev_eval (92판/시드)"),
    ("dev_stress_sensor_drop20", "eval_dev_stress_sensor_drop20", "스트레스: 검지기 20% 결측+노이즈 (28판/시드)"),
    ("dev_stress_detector_blackout", "eval_dev_stress_detector_blackout", "스트레스: 검지기 25% 지속 먹통 (28판/시드)"),
    ("dev_stress_demand_plus25", "eval_dev_stress_demand_plus25", "스트레스: 수요 +25% 급증 (28판/시드)"),
]

PAIR_COMPS: list[tuple[str, str, str]] = [
    ("A4_dir_gnn_nods", "A1_attn_nods", "순수 방향성 GNN 통신 (A4_nods vs A1, 둘 다 무하류)"),
    ("A4_dir_gnn", "A1_attn_nods", "Directional-GNN+하류 vs Attention (A4 vs A1)"),
    ("A4_dir_gnn_nods", "A4_dir_gnn", "Dir-GNN 내 로컬 하류 제거 효과 (A4_nods vs A4)"),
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


def _find_eval_dir(family: str, seed: int, eval_subdir: str, stage2b_root: Path, stage2a_root: Path | None) -> Path | None:
    run_key = f"{family}_s{seed}"
    for root in (stage2b_root, stage2a_root):
        if root is None:
            continue
        cand = root / run_key / eval_subdir
        rdir = cand / "runs" if (cand / "runs").is_dir() else cand
        if rdir.is_dir() and any(rdir.glob("*.json.gz")):
            return cand
    return None


def _win_means(runs: list[dict[str, Any]]) -> dict[tuple[str, int], float]:
    by: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        net = r.get("network") or {}
        if net.get("mean_delay_s") is not None:
            by[(str(r["date"]), int(r["hour"]))].append(float(net["mean_delay_s"]))
    return {w: statistics.fmean(vs) for w, vs in by.items()}


def _summarize_single(runs: list[dict[str, Any]]) -> dict[str, Any]:
    td, tv, arrived = 0.0, 0, 0
    col_in, col_net, mg, ped = 0, 0, 0, 0
    p95s: list[float] = []
    for r in runs:
        net = r.get("network") or {}
        v = int(net.get("vehicles", 0))
        if v > 0:
            tv += v
            td += float(net.get("mean_delay_s", 0.0)) * v
        if "arrived_vehicles" in net:
            arrived += int(net["arrived_vehicles"])
        if "p95_delay_s" in net:
            p95s.append(float(net["p95_delay_s"]))
        col_in += sum((r.get("place_collisions") or {}).values())
        col_net += int(r.get("collisions_total") or 0)
        mg += sum(s.get("min_green_violations", 0) for s in (r.get("signals") or {}).values())
        ped += sum(s.get("ped_infeasible", 0) for s in (r.get("signals") or {}).values())
    wm = _win_means(runs)
    ws = sorted(wm.values(), reverse=True)
    kt = max(1, math.ceil(len(ws) * 0.1)) if ws else 1
    return {
        "runs": len(runs),
        "windows": len(wm),
        "network_vw_s": round(td / tv, 3) if tv else 0.0,
        "network_win_s": round(statistics.fmean(ws), 3) if ws else 0.0,
        "worst10_s": round(statistics.fmean(ws[:kt]), 3) if ws else 0.0,
        "p95_s": round(statistics.fmean(p95s), 2) if p95s else None,
        "throughput_pct": round(100.0 * arrived / tv, 2) if (tv and arrived > 0) else None,
        "collisions_in": int(col_in),
        "collisions_total": int(col_net),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped),
    }


def _pool_seeds(seed_runs: dict[int, list[dict[str, Any]]]) -> tuple[dict[str, Any], dict[tuple[str, int], float]]:
    per_seed = {s: _summarize_single(rs) for s, rs in sorted(seed_runs.items())}
    vws = [v["network_vw_s"] for v in per_seed.values()]
    wins = [v["network_win_s"] for v in per_seed.values()]
    w10s = [v["worst10_s"] for v in per_seed.values()]
    p95s = [v["p95_s"] for v in per_seed.values() if v["p95_s"] is not None]
    cols = [v["collisions_in"] for v in per_seed.values()]
    peds = [v["ped_infeasible"] for v in per_seed.values()]

    # Pooled window means: average each window across available seeds
    by_win: dict[tuple[str, int], list[float]] = defaultdict(list)
    for rs in seed_runs.values():
        wm = _win_means(rs)
        for w, val in wm.items():
            by_win[w].append(val)
    pooled_wm = {w: statistics.fmean(vs) for w, vs in by_win.items()}

    def _ms(xs: list[float]) -> tuple[float, float]:
        if not xs:
            return 0.0, 0.0
        return round(statistics.fmean(xs), 3), round(statistics.stdev(xs), 3) if len(xs) > 1 else 0.0

    vw_m, vw_sd = _ms(vws)
    win_m, win_sd = _ms(wins)
    w10_m, w10_sd = _ms(w10s)
    col_m, _ = _ms([float(c) for c in cols])
    agg = {
        "n_seeds": len(per_seed),
        "seeds": sorted(per_seed.keys()),
        "vw_mean_s": vw_m,
        "vw_sd_s": vw_sd,
        "win_mean_s": win_m,
        "win_sd_s": win_sd,
        "worst10_mean_s": w10_m,
        "worst10_sd_s": w10_sd,
        "p95_mean_s": round(statistics.fmean(p95s), 2) if p95s else None,
        "collisions_in_mean": round(col_m, 2),
        "collisions_in_sum": int(sum(cols)),
        "ped_infeasible_sum": int(sum(peds)),
        "per_seed": {str(k): v for k, v in per_seed.items()},
    }
    return agg, pooled_wm


def compare_stage2b(
    stage2b_root: Path,
    stage2a_root: Path | None = None,
    stage0_root: Path | None = None,
) -> tuple[dict[str, Any], str]:
    ref_fixc: dict[str, float] = {}
    if stage0_root is not None:
        for sp in ("screen", "dev_eval"):
            p = stage0_root / f"stage0_baselines_{sp}.json"
            if p.exists():
                js = json.loads(p.read_text())
                if "fixc" in js.get("summaries", {}):
                    ref_fixc[sp] = float(js["summaries"]["fixc"]["network_vw_s"])

    report: dict[str, Any] = {"tasks": {}}
    lines = [
        "# FT3 Stage 2-B — 3-Seed 결승전 (`A1` vs `A4` vs `A4_nods`) & 스트레스 종합 비교",
        "",
        "> 완전 13일 규칙 v2(`config/ft3_rules_13d_v2.json`), 3-Seed(`s42, s43, s44`) 동일 예산(250판)·PopArt·Cosine LR. (SUMO 시뮬레이션 한정)",
        "",
    ]

    for task_key, subdir, title in EVAL_TASKS:
        fam_agg: dict[str, dict[str, Any]] = {}
        fam_wm: dict[str, dict[tuple[str, int], float]] = {}

        for fkey, flabel in FAMILIES:
            seed_runs: dict[int, list[dict[str, Any]]] = {}
            for s in SEEDS:
                edir = _find_eval_dir(fkey, s, subdir, stage2b_root, stage2a_root)
                if edir is not None:
                    rs = _load_runs(edir)
                    if rs:
                        seed_runs[s] = rs
            if seed_runs:
                agg, wm = _pool_seeds(seed_runs)
                agg["label"] = flabel
                fam_agg[fkey] = agg
                fam_wm[fkey] = wm

        if not fam_agg:
            continue

        lines += [
            f"## {title}",
            "",
            "| 모델 | 시드수 | 차량가중 평균±SD(초) | 고정 대비 | 조각평균(초) | 최악 10%(초) | p95(초) | 교차로 충돌(평균/합) | 보행불가 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        fixc_v = ref_fixc.get(task_key)
        for fkey, flabel in FAMILIES:
            if fkey not in fam_agg:
                continue
            a = fam_agg[fkey]
            vw_str = f"**{a['vw_mean_s']:.2f}** ± {a['vw_sd_s']:.2f}" if a["n_seeds"] > 1 else f"**{a['vw_mean_s']:.2f}**"
            pct = f"{(a['vw_mean_s'] - fixc_v) / fixc_v * 100:+.1f}%" if fixc_v else "—"
            p95_s = f"{a['p95_mean_s']:.1f}" if a["p95_mean_s"] is not None else "—"
            lines.append(
                f"| {flabel} | {a['n_seeds']}/3 | {vw_str} | {pct} | {a['win_mean_s']:.2f} | "
                f"{a['worst10_mean_s']:.2f} | {p95_s} | {a['collisions_in_mean']:.2f} ({a['collisions_in_sum']}) | {a['ped_infeasible_sum']} |"
            )

        paired_out: dict[str, Any] = {}
        pair_lines: list[str] = []
        for cand, base, desc in PAIR_COMPS:
            if cand not in fam_wm or base not in fam_wm:
                continue
            wc, wb = fam_wm[cand], fam_wm[base]
            common = sorted(set(wc) & set(wb))
            if not common:
                continue
            diffs = [wb[w] - wc[w] for w in common]
            mu, lo, hi = paired_ci95(diffs)
            entry: dict[str, Any] = {
                "desc": desc,
                "mean_s": round(mu, 3),
                "ci95": [round(lo, 3), round(hi, 3)],
                "wins": f"{sum(x > 0 for x in diffs)}/{len(diffs)}",
            }
            extra = ""
            if task_key in ("screen", "dev_eval"):
                p_diffs = [wb[w] - wc[w] for w in common if w[1] in PEAK_HOURS]
                o_diffs = [wb[w] - wc[w] for w in common if w[1] not in PEAK_HOURS]
                if p_diffs and o_diffs:
                    pm, plo, phi = paired_ci95(p_diffs)
                    om, olo, ohi = paired_ci95(o_diffs)
                    entry["peak"] = {"mean_s": round(pm, 3), "ci95": [round(plo, 3), round(phi, 3)], "wins": f"{sum(x > 0 for x in p_diffs)}/{len(p_diffs)}"}
                    entry["off_peak"] = {"mean_s": round(om, 3), "ci95": [round(olo, 3), round(ohi, 3)], "wins": f"{sum(x > 0 for x in o_diffs)}/{len(o_diffs)}"}
                    extra = f" | 첨두 `{pm:+.2f}s` ({entry['peak']['wins']}), 비첨두 `{om:+.2f}s` ({entry['off_peak']['wins']})"
            paired_out[f"{cand}_vs_{base}"] = entry
            pair_lines.append(
                f"- **{desc}**: `{mu:+.2f}s` (95% CI `[{lo:+.2f}, {hi:+.2f}]`, 승률 {entry['wins']}){extra}"
            )

        if pair_lines:
            lines += ["", "### 3-Seed 풀링 짝지음 95% 신뢰구간 (양수 = 앞 모델 우세)", ""] + pair_lines
        lines.append("")
        report["tasks"][task_key] = {"models": fam_agg, "paired": paired_out}

    md = "\n".join(lines).rstrip() + "\n"
    stage2b_root.mkdir(parents=True, exist_ok=True)
    j_path = stage2b_root / "stage2b_3seed_summary.json"
    m_path = stage2b_root / "stage2b_3seed_summary.md"
    j_tmp = j_path.with_suffix(".json.tmp")
    m_tmp = m_path.with_suffix(".md.tmp")
    j_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    m_tmp.write_text(md, encoding="utf-8")
    os.replace(j_tmp, j_path)
    os.replace(m_tmp, m_path)
    return report, md


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare FT3 Stage 2-B 3-Seed Finalists & Stress Diagnostics")
    ap.add_argument("--stage2b-root", type=Path, required=True)
    ap.add_argument("--stage2a-root", type=Path, default=None)
    ap.add_argument("--stage0-root", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_stage2b(args.stage2b_root, stage2a_root=args.stage2a_root, stage0_root=args.stage0_root)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
