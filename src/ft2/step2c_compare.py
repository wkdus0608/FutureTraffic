"""Step 2-C Comparator — Curriculum Warm-Start Fine-Tuning (4->12, 120ep) vs Stabilized Scratch (12-TLS, 250ep) & 3-Seed Shield.

Answers the decisive Step 2-C scalability & stability questions on dev_eval (230 runs):
1. Curriculum Transfer vs Zero-shot (3 seeds 42/43/44): Does 120ep stabilized fine-tuning from 4-TLS GNN improve
   network & outer-8 delay while preserving peak defense (`20220928_08`, `worst10_s`)?
2. EQ12FT Redemption (Fair Ablation): Under the SAME stabilized recipe (`train_peak` 11d + Cosine LR + batch 256 + tail-weighted
   checkpoint selection), does 120ep warm-start fine-tuning match/beat 250ep from-scratch 12-TLS training at half the 12-TLS cost?
3. 3-Seed Pedestrian-Safe Shield Verification: Across all 3 fine-tuned seeds (690 runs total), does the fixed shield keep
   `ped_infeasible == 0` with ~0s delay cost while reducing `PET < 1` transitions?
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.baselines import paired_ci95  # noqa: E402
from ft2.step2a_compare import REF_12_ROWS, _load_runs, _paired_net_gain, _window_net_means, summarize_zero12  # noqa: E402


def _peak_stats(runs: list[dict], date: str = "20220928", hour: int = 8) -> dict:
    peak = [r for r in runs if str(r.get("date")) == date and int(r.get("hour", -1)) == hour]
    if not peak:
        return {"mean_s": None, "max_s": None, "tls204820_mean_s": None, "tls204820_max_s": None}
    nets = [float(r["network"]["mean_delay_s"]) for r in peak]
    s20 = [float(r["places"]["204820"]["mean_delay_s"]) for r in peak if "204820" in r.get("places", {})]
    return {
        "mean_s": round(statistics.fmean(nets), 2),
        "max_s": round(max(nets), 2),
        "tls204820_mean_s": round(statistics.fmean(s20), 2) if s20 else None,
        "tls204820_max_s": round(max(s20), 2) if s20 else None,
    }


def _summarize_with_peak(runs: list[dict], label: str, train_cost: str) -> dict:
    row = summarize_zero12(runs, label, train_cost)
    row["peak_0928_08"] = _peak_stats(runs)
    return row


def _train_hours(*roots_and_names: tuple[Path, str]) -> str:
    for root, name in roots_and_names:
        st_f = root / name / "status.json"
        if st_f.exists():
            st = json.loads(st_f.read_text())
            return f"{float(st.get('hours', 0.0)):.2f}h"
    return "—"


def _multiseed_agg(seed_rows: list[dict]) -> dict:
    vws = [r["network_vw_s"] for r in seed_rows]
    wins = [r["network_win_s"] for r in seed_rows]
    w10s = [r["worst10_s"] for r in seed_rows]
    u8s = [r["unseen8_vw_s"] for r in seed_rows]
    p_means = [r["peak_0928_08"]["mean_s"] for r in seed_rows if r.get("peak_0928_08", {}).get("mean_s") is not None]
    p_maxs = [r["peak_0928_08"]["max_s"] for r in seed_rows if r.get("peak_0928_08", {}).get("max_s") is not None]
    p1s = [r["pet_lt_1"] for r in seed_rows if r.get("pet_lt_1") is not None]
    p0s = [r["pet_lt_0"] for r in seed_rows if r.get("pet_lt_0") is not None]
    return {
        "n_seeds": len(seed_rows),
        "network_vw_mean_s": round(statistics.fmean(vws), 3),
        "network_vw_sd_s": round(statistics.stdev(vws), 3) if len(vws) > 1 else 0.0,
        "network_win_mean_s": round(statistics.fmean(wins), 3),
        "worst10_mean_s": round(statistics.fmean(w10s), 3),
        "unseen8_vw_mean_s": round(statistics.fmean(u8s), 3),
        "peak_0928_08_mean_s": round(statistics.fmean(p_means), 2) if p_means else None,
        "peak_0928_08_max_s": round(max(p_maxs), 2) if p_maxs else None,
        "collisions_total": sum(r["collisions"] for r in seed_rows),
        "ped_infeasible_total": sum(r["ped_infeasible"] for r in seed_rows),
        "pet_lt_0_total": sum(p0s) if p0s else None,
        "pet_lt_1_mean": round(statistics.fmean(p1s), 1) if p1s else None,
        "shield_ext_s_total": sum(r.get("shield_ext_s", 0) for r in seed_rows),
    }


def _paired_multiseed_gain(cand_by_seed: dict[int, list[dict]], base_by_seed: dict[int, list[dict]]) -> list[float] | None:
    common_seeds = sorted(set(cand_by_seed) & set(base_by_seed))
    if not common_seeds:
        return None
    cand_wms = [_window_net_means(cand_by_seed[s]) for s in common_seeds]
    base_wms = [_window_net_means(base_by_seed[s]) for s in common_seeds]
    common_w = sorted(set.intersection(*(set(m) for m in cand_wms + base_wms)))
    if not common_w:
        return None
    diffs = [
        statistics.fmean(bm[w] for bm in base_wms) - statistics.fmean(cm[w] for cm in cand_wms)
        for w in common_w
    ]
    return [round(x, 3) for x in paired_ci95(diffs)]


def compare_step2c(
    step2c_root: Path,
    *,
    step2b_root: Path | None = None,
    step2a_root: Path | None = None,
    step1_root: Path | None = None,
    split: str = "dev_eval",
    out_dir: Path | None = None,
) -> tuple[dict, str]:
    s2b = step2b_root or (step2c_root.parent / "ft2_step2b")
    s2a = step2a_root or (step2c_root.parent / "ft2_step2a")
    s1 = step1_root or (step2c_root.parent / "ft2_step1")
    target_out = out_dir or step2c_root
    target_out.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "split": split,
        "poc4_zero12": {},
        "scratch12_raw": {},
        "scratch12_stab": {},
        "scratch12_stab_shield": {},
        "ft12": {},
        "ft12_shield": {},
        "summaries": {},
        "pairwise": {},
    }

    poc4_runs: dict[int, list[dict]] = {}
    ft12_runs: dict[int, list[dict]] = {}
    ft12_sh_runs: dict[int, list[dict]] = {}
    stab12_runs_by_seed: dict[int, list[dict]] = {}
    stab12_sh_runs_by_seed: dict[int, list[dict]] = {}

    for seed in (42, 43, 44):
        # Baseline 4-TLS GNN zero-shot from Step 2-A / 2-B
        p_runs = _load_runs(s2a / f"gnn_zero12_{split}") if seed == 42 else _load_runs(s2b / f"gnn_poc4_all_s{seed}/eval12_{split}")
        if p_runs:
            poc4_runs[seed] = p_runs
            hrs = _train_hours((s2b, f"gnn_poc4_all_s{seed}"), (s1, f"gnn_poc4_all_s{seed}"))
            report["poc4_zero12"][str(seed)] = _summarize_with_peak(p_runs, f"4곳 GNN s{seed} → 12곳 0판", f"{hrs} (4곳)")

        # Step 2-C Warm-start FT 120ep
        f_runs = _load_runs(step2c_root / f"gnn_ft12_120_s{seed}/eval12_{split}")
        if f_runs:
            ft12_runs[seed] = f_runs
            hrs = _train_hours((step2c_root, f"gnn_ft12_120_s{seed}"))
            report["ft12"][str(seed)] = _summarize_with_peak(f_runs, f"4→12 FT GNN 120판 s{seed}", f"+{hrs} (12곳)")
            if seed in poc4_runs:
                report["pairwise"][f"ft12_s{seed}_vs_poc4_zero12_s{seed}"] = _paired_net_gain(f_runs, poc4_runs[seed])

        # Step 2-C Warm-start FT 120ep + Pedestrian-Safe Shield
        fs_runs = _load_runs(step2c_root / f"gnn_ft12_120_s{seed}/eval12_shield_{split}")
        if fs_runs:
            ft12_sh_runs[seed] = fs_runs
            hrs = _train_hours((step2c_root, f"gnn_ft12_120_s{seed}"))
            report["ft12_shield"][str(seed)] = _summarize_with_peak(fs_runs, f"4→12 FT GNN 120판 s{seed} + 쉴드", f"+{hrs} (12곳)")

        # Step 2-C/2-D Stabilized 12-TLS Scratch 250ep (3 seeds: 42, 43, 44)
        st_runs = _load_runs(step2c_root / f"gnn_scratch12_stab_250_s{seed}/eval12_{split}")
        if st_runs:
            stab12_runs_by_seed[seed] = st_runs
            hrs_st = _train_hours((step2c_root, f"gnn_scratch12_stab_250_s{seed}"))
            report["scratch12_stab"][str(seed)] = _summarize_with_peak(
                st_runs, f"12곳 안정화 GNN 250판 s{seed}", f"{hrs_st} (12곳)"
            )
            if seed in poc4_runs:
                report["pairwise"][f"scratch12_stab_s{seed}_vs_poc4_zero12_s{seed}"] = _paired_net_gain(st_runs, poc4_runs[seed])
            if seed in ft12_runs:
                report["pairwise"][f"scratch12_stab_s{seed}_vs_ft12_s{seed}"] = _paired_net_gain(st_runs, ft12_runs[seed])

        st_sh_runs = _load_runs(step2c_root / f"gnn_scratch12_stab_250_s{seed}/eval12_shield_{split}")
        if st_sh_runs:
            stab12_sh_runs_by_seed[seed] = st_sh_runs
            hrs_st = _train_hours((step2c_root, f"gnn_scratch12_stab_250_s{seed}"))
            report["scratch12_stab_shield"][str(seed)] = _summarize_with_peak(
                st_sh_runs, f"12곳 안정화 GNN 250판 s{seed} + 쉴드", f"{hrs_st} (12곳)"
            )

    # Scratch 12-TLS raw (Step 2-B)
    raw12_runs = _load_runs(s2b / f"gnn_all12_250_s42/eval12_{split}")
    if raw12_runs:
        hrs_raw = _train_hours((s2b, "gnn_all12_250_s42"))
        report["scratch12_raw"]["42"] = _summarize_with_peak(raw12_runs, "12곳 처음부터 GNN 250판 (기존 raw s42)", f"{hrs_raw} (12곳)")

    # Multi-seed summaries
    for key, bucket in (
        ("poc4_zero12", report["poc4_zero12"]),
        ("ft12", report["ft12"]),
        ("ft12_shield", report["ft12_shield"]),
        ("scratch12_stab", report["scratch12_stab"]),
        ("scratch12_stab_shield", report["scratch12_stab_shield"]),
    ):
        rows = list(bucket.values())
        if rows:
            report["summaries"][key] = _multiseed_agg(rows)

    # Key pairwise CIs
    if poc4_runs and ft12_runs:
        report["pairwise"]["ft12_vs_poc4_zero12_multiseed"] = _paired_multiseed_gain(ft12_runs, poc4_runs)
    if ft12_sh_runs and ft12_runs:
        report["pairwise"]["ft12_shield_vs_ft12_multiseed"] = _paired_multiseed_gain(ft12_sh_runs, ft12_runs)
    if stab12_runs_by_seed and poc4_runs:
        report["pairwise"]["scratch12_stab_vs_poc4_zero12_multiseed"] = _paired_multiseed_gain(stab12_runs_by_seed, poc4_runs)
    if stab12_runs_by_seed and ft12_runs:
        report["pairwise"]["scratch12_stab_vs_ft12_multiseed"] = _paired_multiseed_gain(stab12_runs_by_seed, ft12_runs)
    if stab12_sh_runs_by_seed and stab12_runs_by_seed:
        report["pairwise"]["scratch12_stab_shield_vs_unshielded_multiseed"] = _paired_multiseed_gain(stab12_sh_runs_by_seed, stab12_runs_by_seed)
    if 42 in ft12_runs and raw12_runs:
        report["pairwise"]["ft12_s42_vs_scratch12_raw_s42"] = _paired_net_gain(ft12_runs[42], raw12_runs)
    if 42 in ft12_runs and 42 in stab12_runs_by_seed:
        report["pairwise"]["ft12_s42_vs_scratch12_stab_s42"] = _paired_net_gain(ft12_runs[42], stab12_runs_by_seed[42])
    if 42 in stab12_runs_by_seed and raw12_runs:
        report["pairwise"]["scratch12_stab_s42_vs_scratch12_raw_s42"] = _paired_net_gain(stab12_runs_by_seed[42], raw12_runs)

    # Markdown generation
    ref_vw = 99.40

    def _pct(v: float) -> str:
        return f"{(v - ref_vw) / ref_vw * 100.0:+.1f}%"

    def _fmt_peak(pk: dict | None) -> str:
        if not pk or pk.get("mean_s") is None:
            return "—"
        if pk.get("max_s") is None:
            return f"{pk['mean_s']:.1f}"
        return f"{pk['mean_s']:.1f} (최악 {pk['max_s']:.1f})"

    def _fmt_row(r: dict) -> str:
        p0 = str(r["pet_lt_0"]) if r.get("pet_lt_0") is not None else "—"
        p1 = str(r["pet_lt_1"]) if r.get("pet_lt_1") is not None else "—"
        w10 = f"{r['worst10_s']:.2f}" if r.get("worst10_s") is not None else "—"
        return (
            f"| {r['label']} | {r['train_cost']} | {r['network_vw_s']:.2f} | {_pct(r['network_vw_s'])} | "
            f"{r['network_win_s']:.2f} | {w10} | {_fmt_peak(r.get('peak_0928_08'))} | "
            f"{r['unseen8_vw_s']:.2f} | {r['collisions']} | {r.get('ped_infeasible', 0)} | {p0} | {p1} |"
        )

    def _fmt_agg(label: str, agg: dict) -> str:
        pk = f"{agg['peak_0928_08_mean_s']:.1f} (최악 {agg['peak_0928_08_max_s']:.1f})" if agg.get("peak_0928_08_mean_s") is not None else "—"
        p0 = str(agg["pet_lt_0_total"]) if agg.get("pet_lt_0_total") is not None else "—"
        p1 = f"{agg['pet_lt_1_mean']:.1f}" if agg.get("pet_lt_1_mean") is not None else "—"
        return (
            f"| **{label} ({agg['n_seeds']}-Seed)** | — | **{agg['network_vw_mean_s']:.2f} ± {agg['network_vw_sd_s']:.2f}** | "
            f"{_pct(agg['network_vw_mean_s'])} | **{agg['network_win_mean_s']:.2f}** | **{agg['worst10_mean_s']:.2f}** | "
            f"{pk} | **{agg['unseen8_vw_mean_s']:.2f}** | {agg['collisions_total']}(합) | "
            f"**{agg['ped_infeasible_total']}** | {p0}(합) | {p1} |"
        )

    md = [
        f"# Step 2-C 결과 보고서 — 4→12 커리큘럼 이어 학습(120판) vs 12곳 안정화 처음부터(250판) & 3-Seed 쉴드 ({split})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 SUMO 시뮬레이션 개발 비교(`dev_eval` 230판, 실도로 검증 아님).",
        "",
        "## 1. 전체 12곳 성능 · 첨두 방어 · 안전성 비교",
        "",
        "| 정책 | 학습 비용 | 도로망 가중(초) | 고정 대비 | 조각 평균(초) | 최악 10%(초) | `09-28 08시`(최악 판) | 외곽 8곳(초) | 충돌 | 보행불가 | PET<0 | PET<1 |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in REF_12_ROWS:
        r_ext = dict(r)
        if "M2" in r["label"]:
            r_ext["worst10_s"] = 89.92
            r_ext["peak_0928_08"] = {"mean_s": 106.83, "max_s": None}
        md.append(_fmt_row(r_ext))

    for seed in ("42", "43", "44"):
        if seed in report["poc4_zero12"]:
            md.append(_fmt_row(report["poc4_zero12"][seed]))
    if "poc4_zero12" in report["summaries"] and report["summaries"]["poc4_zero12"]["n_seeds"] > 1:
        md.append(_fmt_agg("4곳 GNN → 12곳 0판 평균", report["summaries"]["poc4_zero12"]))

    if "42" in report["scratch12_raw"]:
        md.append(_fmt_row(report["scratch12_raw"]["42"]))

    for seed in ("42", "43", "44"):
        if seed in report["ft12"]:
            md.append(_fmt_row(report["ft12"][seed]))
    if "ft12" in report["summaries"] and report["summaries"]["ft12"]["n_seeds"] > 1:
        md.append(_fmt_agg("4→12 커리큘럼 FT 120판 평균", report["summaries"]["ft12"]))

    for seed in ("42", "43", "44"):
        if seed in report["ft12_shield"]:
            md.append(_fmt_row(report["ft12_shield"][seed]))
    if "ft12_shield" in report["summaries"] and report["summaries"]["ft12_shield"]["n_seeds"] > 1:
        md.append(_fmt_agg("4→12 FT 120판 + 보행-안전 쉴드 평균", report["summaries"]["ft12_shield"]))

    for seed in ("42", "43", "44"):
        if seed in report["scratch12_stab"]:
            md.append(_fmt_row(report["scratch12_stab"][seed]))
    if "scratch12_stab" in report["summaries"] and report["summaries"]["scratch12_stab"]["n_seeds"] > 1:
        md.append(_fmt_agg("12곳 안정화 GNN 250판 평균", report["summaries"]["scratch12_stab"]))

    for seed in ("42", "43", "44"):
        if seed in report["scratch12_stab_shield"]:
            md.append(_fmt_row(report["scratch12_stab_shield"][seed]))
    if "scratch12_stab_shield" in report["summaries"] and report["summaries"]["scratch12_stab_shield"]["n_seeds"] > 1:
        md.append(_fmt_agg("12곳 안정화 GNN 250판 + 보행-안전 쉴드 평균", report["summaries"]["scratch12_stab_shield"]))

    if report["pairwise"]:
        md += ["", "## 2. 핵심 짝지음 95% 신뢰구간 (도로망 조각 평균, 양수 = 앞 정책이 더 빠름)", ""]
        for k, ci in report["pairwise"].items():
            if ci is not None:
                md.append(f"- `{k}`: **{ci[0]:+.2f}초** (95% CI `[{ci[1]:+.2f}, {ci[2]:+.2f}]`)")

    md_text = "\n".join(md) + "\n"
    (target_out / f"step2c_comparison_{split}.md").write_text(md_text)
    (target_out / f"step2c_comparison_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step2c-root", type=Path, required=True)
    ap.add_argument("--step2b-root", type=Path, default=None)
    ap.add_argument("--step2a-root", type=Path, default=None)
    ap.add_argument("--step1-root", type=Path, default=None)
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_step2c(
        args.step2c_root,
        step2b_root=args.step2b_root,
        step2a_root=args.step2a_root,
        step1_root=args.step1_root,
        split=args.split,
        out_dir=args.out,
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
