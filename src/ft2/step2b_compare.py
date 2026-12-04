"""Step 2-B Comparator — 3-Seed Architecture Confirmation, Same-Budget 12-TLS Check, & Fixed Shield Verification.

Answers the 3 decisive questions identified after Step 2-A:
1. Multi-seed confirmation (3 seeds: 42, 43, 44): Does 4-TLS GNN robustly beat 4-TLS Attention when transferred zero-shot to 12 TLS?
2. Compute efficiency verdict (250-ep budget): Does training on all 12 TLS simultaneously for 250 eps (~4.5h) outperform
   training on 4 TLS for 250 eps + zero-shot transfer (~4.4h)?
3. Fixed Dynamic Clearance Shield: Does checking pedestrian feasibility eliminate `ped_infeasible` (41 -> 0) while preserving PET<1 reduction?
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.baselines import paired_ci95  # noqa: E402
from ft2.step2a_compare import REF_12_ROWS, _load_runs, _paired_net_gain, _window_net_means, summarize_zero12  # noqa: E402


def _find_4to12_runs(step2a_root: Path, step2b_root: Path, arch: str, seed: int, split: str) -> list[dict]:
    if seed == 42:
        runs = _load_runs(step2a_root / f"{arch}_zero12_{split}")
        if runs:
            return runs
    return _load_runs(step2b_root / f"{arch}_poc4_all_s{seed}" / f"eval12_{split}")


def _train_hours(step1_root: Path, step2b_root: Path, folder_name: str) -> str:
    for root in (step2b_root, step1_root):
        st_f = root / folder_name / "status.json"
        if st_f.exists():
            st = json.loads(st_f.read_text())
            return f"{float(st.get('hours', 0.0)):.2f}h"
    return "—"


def compare_step2b(
    step2b_root: Path,
    *,
    step2a_root: Path | None = None,
    step1_root: Path | None = None,
    split: str = "dev_eval",
    out_dir: Path | None = None,
) -> tuple[dict, str]:
    s2a = step2a_root or (step2b_root.parent / "ft2_step2a")
    s1 = step1_root or (step2b_root.parent / "ft2_step1")
    target_out = out_dir or step2b_root
    target_out.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "split": split,
        "multiseed_4to12": {"attn": {}, "gnn": {}},
        "multiseed_summary": {},
        "same_budget_all12": {},
        "fixed_shield": {},
        "pairwise": {},
    }

    # 1. Per-seed 4 -> 12 Zero-shot for Attention & GNN across seeds 42, 43, 44
    attn_runs_by_seed: dict[int, list[dict]] = {}
    gnn_runs_by_seed: dict[int, list[dict]] = {}
    for arch, bucket in (("attn", attn_runs_by_seed), ("gnn", gnn_runs_by_seed)):
        for seed in (42, 43, 44):
            runs = _find_4to12_runs(s2a, step2b_root, arch, seed, split)
            if not runs:
                continue
            bucket[seed] = runs
            hrs = _train_hours(s1, step2b_root, f"{arch}_poc4_all_s{seed}")
            report["multiseed_4to12"][arch][str(seed)] = summarize_zero12(runs, f"4곳 {arch.upper()} s{seed} → 12곳 0판", f"{hrs} (4곳)")

        seed_rows = list(report["multiseed_4to12"][arch].values())
        if seed_rows:
            vws = [r["network_vw_s"] for r in seed_rows]
            wins = [r["network_win_s"] for r in seed_rows]
            u8s = [r["unseen8_vw_s"] for r in seed_rows]
            report["multiseed_summary"][arch] = {
                "n_seeds": len(seed_rows),
                "network_vw_mean_s": round(statistics.fmean(vws), 3),
                "network_vw_sd_s": round(statistics.stdev(vws), 3) if len(vws) > 1 else 0.0,
                "network_win_mean_s": round(statistics.fmean(wins), 3),
                "unseen8_vw_mean_s": round(statistics.fmean(u8s), 3),
                "collisions_total": sum(r["collisions"] for r in seed_rows),
                "ped_infeasible_total": sum(r["ped_infeasible"] for r in seed_rows),
            }

    # Seed-paired across common seeds (per-window mean across seeds)
    common_seeds = sorted(set(attn_runs_by_seed) & set(gnn_runs_by_seed))
    if common_seeds:
        gnn_seed_wins = [_window_net_means(gnn_runs_by_seed[s]) for s in common_seeds]
        att_seed_wins = [_window_net_means(attn_runs_by_seed[s]) for s in common_seeds]
        common_w = sorted(set.intersection(*(set(m) for m in gnn_seed_wins + att_seed_wins)))
        if common_w:
            diffs = [
                statistics.fmean(am[w] for am in att_seed_wins) - statistics.fmean(gm[w] for gm in gnn_seed_wins)
                for w in common_w
            ]
            report["pairwise"]["gnn_vs_attn_multiseed_net_win"] = [round(x, 3) for x in paired_ci95(diffs)]

    # 2. Same-budget 250-ep 12-TLS simultaneous training
    all12_runs = _load_runs(step2b_root / f"gnn_all12_250_s42/eval12_{split}")
    if all12_runs:
        hrs12 = _train_hours(s1, step2b_root, "gnn_all12_250_s42")
        report["same_budget_all12"]["gnn_all12_250_s42"] = summarize_zero12(
            all12_runs, "12곳 동시 GNN 250판 (s42)", f"{hrs12} (12곳)"
        )
        if 42 in gnn_runs_by_seed:
            report["pairwise"]["all12_250_vs_poc4_zero12_s42"] = _paired_net_gain(all12_runs, gnn_runs_by_seed[42])

    # 3. Fixed safety shield re-evaluation on s42
    sh_fixed_runs = _load_runs(step2b_root / f"gnn_fixed_shield_zero12_{split}")
    if sh_fixed_runs:
        report["fixed_shield"]["gnn_fixed_shield_zero12"] = summarize_zero12(
            sh_fixed_runs, "4곳 GNN s42 + 수정 안전쉴드 → 12곳 0판", "4.4h (4곳)"
        )
        if 42 in gnn_runs_by_seed:
            report["pairwise"]["fixed_shield_vs_unshielded_s42"] = _paired_net_gain(sh_fixed_runs, gnn_runs_by_seed[42])

    # Markdown report
    ref_vw = 99.40
    def _pct(v: float) -> str:
        return f"{(v - ref_vw) / ref_vw * 100.0:+.1f}%"

    md = [
        f"# Step 2-B 결과 보고서 — 다중 시드 GNN vs Attention · 250판 12곳 동시 학습 · 보행-안전 쉴드 ({split})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 SUMO 시뮬레이션 (실도로 검증 아님).",
        "",
        "## 1. 4곳 모델 → 부천 12곳 0판 투입 (다중 시드 42·43·44)",
        "",
        "| 정책 | 학습 비용 | 도로망 가중(초) | 고정 대비 | 조각 평균(초) | 미학습 8곳(초) | 충돌 | 보행불가(`ped_inf`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in REF_12_ROWS:
        md.append(
            f"| {r['label']} | {r['train_cost']} | {r['network_vw_s']:.2f} | {_pct(r['network_vw_s'])} | "
            f"{r['network_win_s']:.2f} | {r['unseen8_vw_s']:.2f} | {r['collisions']} | 0 |"
        )
    for arch in ("attn", "gnn"):
        for seed in (42, 43, 44):
            r = report["multiseed_4to12"][arch].get(str(seed))
            if r:
                md.append(
                    f"| {r['label']} | {r['train_cost']} | {r['network_vw_s']:.2f} | {_pct(r['network_vw_s'])} | "
                    f"{r['network_win_s']:.2f} | {r['unseen8_vw_s']:.2f} | {r['collisions']} | {r['ped_infeasible']} |"
                )
        ms = report["multiseed_summary"].get(arch)
        if ms and ms["n_seeds"] > 1:
            md.append(
                f"| **{arch.upper()} {ms['n_seeds']}-Seed 평균 ± 표준편차** | — | "
                f"**{ms['network_vw_mean_s']:.2f} ± {ms['network_vw_sd_s']:.2f}** | {_pct(ms['network_vw_mean_s'])} | "
                f"**{ms['network_win_mean_s']:.2f}** | **{ms['unseen8_vw_mean_s']:.2f}** | "
                f"{ms['collisions_total']} | {ms['ped_infeasible_total']} |"
            )

    if report["same_budget_all12"]:
        r12 = report["same_budget_all12"]["gnn_all12_250_s42"]
        md += [
            "",
            "## 2. 동일 250판 예산 비교: 4곳 0판 vs 12곳 동시 학습 (`seed=42`)",
            "",
            f"- **4곳 GNN → 12곳 0판**: `{gnn_runs_by_seed.get(42) and report['multiseed_4to12']['gnn']['42']['network_vw_s']:.2f}초` (`4.4h`)" if 42 in gnn_runs_by_seed else "",
            f"- **12곳 동시 GNN 250판 (`{r12['train_cost']}`)**: **`{r12['network_vw_s']:.2f}초` ({_pct(r12['network_vw_s'])})** | 조각 평균 `{r12['network_win_s']:.2f}초` | 충돌 `{r12['collisions']}` | 보행불가 `{r12['ped_infeasible']}`",
        ]

    if report["fixed_shield"]:
        rs = report["fixed_shield"]["gnn_fixed_shield_zero12"]
        md += [
            "",
            "## 3. 수정된 보행-안전 쉴드 재검증 (`ped_infeasible == 0` 확인)",
            "",
            f"- **4곳 GNN + 수정 안전 쉴드**: 도로망 `{rs['network_vw_s']:.2f}초` | 충돌 `{rs['collisions']}` | "
            f"**보행불가 `{rs['ped_infeasible']}`** | `PET<0` `{rs.get('pet_lt_0')}` | `PET<1` `{rs.get('pet_lt_1')}` | 쉴드 연장 `{rs['shield_ext_s']}초`",
        ]

    if report["pairwise"]:
        md += ["", "## 4. 핵심 짝지음 95% 신뢰구간 (도로망 조각 평균, 양수 = 앞 정책 우세)", ""]
        for k, ci in report["pairwise"].items():
            if ci is not None:
                md.append(f"- `{k}`: **{ci[0]:+.2f}초** (95% CI `[{ci[1]:+.2f}, {ci[2]:+.2f}]`)")

    md_text = "\n".join(line for line in md if line is not None) + "\n"
    (target_out / f"step2b_comparison_{split}.md").write_text(md_text)
    (target_out / f"step2b_comparison_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step2b-root", type=Path, required=True)
    ap.add_argument("--step2a-root", type=Path, default=None)
    ap.add_argument("--step1-root", type=Path, default=None)
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_step2b(
        args.step2b_root,
        step2a_root=args.step2a_root,
        step1_root=args.step1_root,
        split=args.split,
        out_dir=args.out,
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
