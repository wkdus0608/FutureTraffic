"""Step 3 Comparator — Bucheon 15-TLS V3 Expansion (Zero-Shot 3-Seed vs Short FT 120ep vs Stabilized Scratch 250ep).

Evaluates all models on the exact EQ12S15V3 benchmark (`dev_eval` 46 windows x seeds [42, 43, 44] = 138 runs):
- Reference baselines from EQ12S15V3 (`v3fixed` 15-TLS coordinated fixed signal, 600ep MLP `seed 42/43` with `204817` collapse,
  and 500ep MLP best intermediate mark).
- Step 3 non-RL 15-TLS baseline (`Queue-First` under identical 15-TLS V3 safety rules).
- Zero-shot 12->15 transfer (0h extra training) using the 3-seed Step 2-D stabilized 12-TLS GNN champions (`s42/43/44` + `s44` shield).
- Short 12->15 fine-tuning (120ep, ~2h, `s42/s44` + `s44` shield) with plasticity-preserving settings (`actor_lr=1.5e-4`, `ent_coef=0.008`).
- Fair ablation control: 15-TLS V3 stabilized from-scratch GNN (250ep, ~4.3h, `s42` + shield).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.baselines import paired_ci95  # noqa: E402
from ft2.step2a_compare import _load_runs, _paired_net_gain, _window_net_means  # noqa: E402
from ft2.step2c_compare import _paired_multiseed_gain  # noqa: E402

ORIG12_TLS: tuple[str, ...] = tuple(ec.TLS[:12])
NEW3_TLS: tuple[str, ...] = ("204817", "203037", "cluster_634204_634264")
ALL15_TLS: tuple[str, ...] = ORIG12_TLS + NEW3_TLS

# Exact verified reference rows from results/explore/eq12_20261118/s15v3/summary_mac/s15v3_summary.json
# (dev_eval 46 windows x seeds [42, 43, 44] = 138 runs)
REF_15_ROWS = [
    {
        "label": "V3 15곳 고정신호 (v3fixed)",
        "train_cost": "—",
        "runs": 138,
        "network_vw_s": 102.42,
        "network_win_s": 96.77,
        "worst10_s": None,
        "orig12_vw_s": None,
        "new3_vw_s": {"204817": 29.63, "203037": 29.01, "cluster_634204_634264": 25.76},
        "new3_win_s": {"204817": 28.59, "203037": 29.71, "cluster_634204_634264": 25.85},
        "tls204817_max_win_s": None,
        "collisions": 0,
        "new3_collisions": 0,
        "ped_infeasible": 0,
        "pet_lt_0": None,
        "pet_lt_1": None,
    },
    {
        "label": "기존 1단계 15곳 MLP 600판 (2-Seed, 204817 붕괴)",
        "train_cost": "8.5h (15곳)",
        "runs": 276,
        "network_vw_s": 90.80,
        "network_win_s": 81.70,
        "worst10_s": None,
        "orig12_vw_s": None,
        "new3_vw_s": {"204817": 48.17, "203037": 14.61, "cluster_634204_634264": 14.57},
        "new3_win_s": {"204817": 38.55, "203037": 15.15, "cluster_634204_634264": 15.42},
        "tls204817_max_win_s": 1070.0,
        "collisions": 13,
        "new3_collisions": 5,
        "ped_infeasible": 0,
        "pet_lt_0": None,
        "pet_lt_1": None,
    },
    {
        "label": "기존 1단계 15곳 MLP 500판 최고판 (s42, 참고)",
        "train_cost": "7.2h (15곳)",
        "runs": 46,
        "network_vw_s": 81.67,
        "network_win_s": 75.56,
        "worst10_s": None,
        "orig12_vw_s": None,
        "new3_vw_s": {"204817": 18.38, "203037": 14.10, "cluster_634204_634264": 13.73},
        "new3_win_s": {"204817": 17.42, "203037": 15.01, "cluster_634204_634264": 14.42},
        "tls204817_max_win_s": None,
        "collisions": 2,
        "new3_collisions": 2,
        "ped_infeasible": 0,
        "pet_lt_0": None,
        "pet_lt_1": None,
    },
]


def _subset_vw_15(runs: list[dict], tls_sub: tuple[str, ...]) -> float:
    td = sum(r["places"][x]["total_delay_s"] for r in runs for x in tls_sub if x in r.get("places", {}))
    tv = sum(r["places"][x]["vehicles"] for r in runs for x in tls_sub if x in r.get("places", {}))
    return round(td / tv, 3) if tv else 0.0


def _tls_window_mean(runs: list[dict], tls: str) -> tuple[float, float]:
    by_w: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        pl = (r.get("places") or {}).get(tls)
        if pl and pl.get("mean_delay_s") is not None:
            by_w[(str(r["date"]), int(r["hour"]))].append(float(pl["mean_delay_s"]))
    if not by_w:
        return 0.0, 0.0
    w_means = [statistics.fmean(vs) for vs in by_w.values()]
    return round(statistics.fmean(w_means), 3), round(max(w_means), 2)


def summarize_v3_15(runs: list[dict], label: str, train_cost: str) -> dict:
    net_td = sum(float((r.get("network") or {}).get("mean_delay_s", 0.0)) * int((r.get("network") or {}).get("vehicles", 0)) for r in runs)
    net_tv = sum(int((r.get("network") or {}).get("vehicles", 0)) for r in runs)
    wm = _window_net_means(runs)
    w_vals = sorted(wm.values(), reverse=True)
    k_tail = max(1, math.ceil(len(w_vals) * 0.1)) if w_vals else 1

    new3_vw = {x: _subset_vw_15(runs, (x,)) for x in NEW3_TLS}
    new3_win = {}
    new3_max = {}
    for x in NEW3_TLS:
        m, mx = _tls_window_mean(runs, x)
        new3_win[x] = m
        new3_max[x] = mx

    col = sum(r.get("place_collisions", {}).get(x, 0) for r in runs for x in ALL15_TLS)
    new3_col = sum(r.get("place_collisions", {}).get(x, 0) for r in runs for x in NEW3_TLS)
    mg = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in ALL15_TLS)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in ALL15_TLS)
    sh_trig = sum((r.get("signals") or {}).get(x, {}).get("shield_triggers", 0) for r in runs for x in ALL15_TLS)
    sh_ext = sum((r.get("signals") or {}).get(x, {}).get("shield_ext_s", 0) for r in runs for x in ALL15_TLS)

    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    pet_lt_0 = sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in ORIG12_TLS) if pet_runs else None
    pet_lt_1 = sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in ORIG12_TLS) if pet_runs else None

    return {
        "label": label,
        "train_cost": train_cost,
        "runs": len(runs),
        "network_vw_s": round(net_td / net_tv, 3) if net_tv else 0.0,
        "network_win_s": round(statistics.fmean(wm.values()), 3) if wm else 0.0,
        "worst10_s": round(statistics.fmean(w_vals[:k_tail]), 3) if w_vals else 0.0,
        "orig12_vw_s": _subset_vw_15(runs, ORIG12_TLS),
        "new3_vw_s": new3_vw,
        "new3_win_s": new3_win,
        "tls204817_max_win_s": new3_max["204817"],
        "collisions": int(col),
        "new3_collisions": int(new3_col),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped_inf),
        "shield_triggers": int(sh_trig),
        "shield_ext_s": int(sh_ext),
        "pet_lt_0": int(pet_lt_0) if pet_lt_0 is not None else None,
        "pet_lt_1": int(pet_lt_1) if pet_lt_1 is not None else None,
    }


def _train_hours(root: Path, folder: str) -> str:
    st_f = root / folder / "status.json"
    if st_f.exists():
        st = json.loads(st_f.read_text())
        return f"{float(st.get('hours', 0.0)):.2f}h"
    return "—"


def _agg_v3(rows: list[dict]) -> dict:
    vws = [r["network_vw_s"] for r in rows]
    wins = [r["network_win_s"] for r in rows]
    w10s = [r["worst10_s"] for r in rows]
    o12 = [r["orig12_vw_s"] for r in rows]
    p0s = [r["pet_lt_0"] for r in rows if r.get("pet_lt_0") is not None]
    p1s = [r["pet_lt_1"] for r in rows if r.get("pet_lt_1") is not None]
    return {
        "n_seeds": len(rows),
        "network_vw_mean_s": round(statistics.fmean(vws), 3),
        "network_vw_sd_s": round(statistics.stdev(vws), 3) if len(vws) > 1 else 0.0,
        "network_win_mean_s": round(statistics.fmean(wins), 3),
        "worst10_mean_s": round(statistics.fmean(w10s), 3),
        "orig12_vw_mean_s": round(statistics.fmean(o12), 3),
        "new3_vw_mean_s": {x: round(statistics.fmean(r["new3_vw_s"][x] for r in rows), 3) for x in NEW3_TLS},
        "tls204817_max_win_s": round(max(r["tls204817_max_win_s"] for r in rows), 2),
        "collisions_total": sum(r["collisions"] for r in rows),
        "new3_collisions_total": sum(r["new3_collisions"] for r in rows),
        "ped_infeasible_total": sum(r["ped_infeasible"] for r in rows),
        "pet_lt_0_total": sum(p0s) if p0s else None,
        "pet_lt_1_mean": round(statistics.fmean(p1s), 1) if p1s else None,
    }


def compare_step3(
    step3_root: Path,
    *,
    split: str = "dev_eval",
    out_dir: Path | None = None,
) -> tuple[dict, str]:
    target_out = out_dir or step3_root
    target_out.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "split": split,
        "baselines": {},
        "zero15": {},
        "zero15_shield": {},
        "ft15": {},
        "ft15_shield": {},
        "scratch15_stab": {},
        "scratch15_stab_shield": {},
        "summaries": {},
        "pairwise": {},
    }

    qf_runs = _load_runs(step3_root / f"baseline_queue_first_{split}")
    if qf_runs:
        report["baselines"]["queue_first"] = summarize_v3_15(qf_runs, "단순 제어 15곳 (Queue-First)", "0h (규칙)")

    zero_runs: dict[int, list[dict]] = {}
    ft_runs: dict[int, list[dict]] = {}

    for seed in (42, 43, 44):
        zr = _load_runs(step3_root / f"gnn_zero15_s{seed}_{split}")
        if zr:
            zero_runs[seed] = zr
            report["zero15"][str(seed)] = summarize_v3_15(zr, f"12곳 챔피언 s{seed} → 15곳 0판", "0h 추가")

        zsr = _load_runs(step3_root / f"gnn_zero15_s{seed}_shield_{split}")
        if zsr:
            report["zero15_shield"][str(seed)] = summarize_v3_15(zsr, f"12곳 챔피언 s{seed} → 15곳 0판 + 쉴드", "0h 추가")
            if seed in zero_runs:
                report["pairwise"][f"zero15_s{seed}_shield_vs_unshielded"] = _paired_net_gain(zsr, zero_runs[seed])

        fr = _load_runs(step3_root / f"gnn_ft15_120_s{seed}/eval15_{split}")
        if fr:
            ft_runs[seed] = fr
            hrs = _train_hours(step3_root, f"gnn_ft15_120_s{seed}")
            report["ft15"][str(seed)] = summarize_v3_15(fr, f"12→15 짧은 FT GNN 120판 s{seed}", f"+{hrs} (15곳)")
            if seed in zero_runs:
                report["pairwise"][f"ft15_s{seed}_vs_zero15_s{seed}"] = _paired_net_gain(fr, zero_runs[seed])

        fsr = _load_runs(step3_root / f"gnn_ft15_120_s{seed}/eval15_shield_{split}")
        if fsr:
            hrs = _train_hours(step3_root, f"gnn_ft15_120_s{seed}")
            report["ft15_shield"][str(seed)] = summarize_v3_15(fsr, f"12→15 짧은 FT GNN 120판 s{seed} + 쉴드", f"+{hrs} (15곳)")
            if seed in ft_runs:
                report["pairwise"][f"ft15_s{seed}_shield_vs_unshielded"] = _paired_net_gain(fsr, ft_runs[seed])

    scr_runs = _load_runs(step3_root / f"gnn_scratch15_stab_250_s42/eval15_{split}")
    if scr_runs:
        hrs_s = _train_hours(step3_root, "gnn_scratch15_stab_250_s42")
        report["scratch15_stab"]["42"] = summarize_v3_15(scr_runs, "15곳 안정화 처음부터 GNN 250판 s42", f"{hrs_s} (15곳)")
        if 42 in zero_runs:
            report["pairwise"]["scratch15_stab_s42_vs_zero15_s42"] = _paired_net_gain(scr_runs, zero_runs[42])
        if 42 in ft_runs:
            report["pairwise"]["ft15_s42_vs_scratch15_stab_s42"] = _paired_net_gain(ft_runs[42], scr_runs)

    scr_sh_runs = _load_runs(step3_root / f"gnn_scratch15_stab_250_s42/eval15_shield_{split}")
    if scr_sh_runs:
        hrs_s = _train_hours(step3_root, "gnn_scratch15_stab_250_s42")
        report["scratch15_stab_shield"]["42"] = summarize_v3_15(scr_sh_runs, "15곳 안정화 처음부터 GNN 250판 s42 + 쉴드", f"{hrs_s} (15곳)")
        if scr_runs:
            report["pairwise"]["scratch15_stab_s42_shield_vs_unshielded"] = _paired_net_gain(scr_sh_runs, scr_runs)

    for key, bucket in (("zero15", report["zero15"]), ("ft15", report["ft15"])):
        rows = list(bucket.values())
        if rows:
            report["summaries"][key] = _agg_v3(rows)

    if zero_runs and qf_runs:
        report["pairwise"]["zero15_multiseed_vs_queue_first"] = _paired_multiseed_gain(zero_runs, {s: qf_runs for s in zero_runs})
    if ft_runs and zero_runs:
        report["pairwise"]["ft15_vs_zero15_multiseed"] = _paired_multiseed_gain(ft_runs, zero_runs)

    # Markdown report
    ref_vw = 102.42
    ref_win = 96.77

    def _pct(v: float, ref: float) -> str:
        return f"{(v - ref) / ref * 100.0:+.1f}%"

    def _fmt_row(r: dict) -> str:
        w10 = f"{r['worst10_s']:.2f}" if r.get("worst10_s") is not None else "—"
        o12 = f"{r['orig12_vw_s']:.2f}" if r.get("orig12_vw_s") is not None else "—"
        n3 = r["new3_vw_s"]
        mx17 = f"{r['tls204817_max_win_s']:.1f}" if r.get("tls204817_max_win_s") is not None else "—"
        pet = f"{r['pet_lt_0']}/{r['pet_lt_1']}" if r.get("pet_lt_0") is not None else "—"
        return (
            f"| {r['label']} | {r['train_cost']} | {r['network_vw_s']:.2f} ({_pct(r['network_vw_s'], ref_vw)}) | "
            f"{r['network_win_s']:.2f} ({_pct(r['network_win_s'], ref_win)}) | {w10} | {o12} | "
            f"{n3['204817']:.2f} ({mx17}) | {n3['203037']:.2f} | {n3['cluster_634204_634264']:.2f} | "
            f"{r['collisions']} ({r['new3_collisions']}) | {r['ped_infeasible']} | {pet} |"
        )

    def _fmt_agg(label: str, a: dict) -> str:
        n3 = a["new3_vw_mean_s"]
        pet = f"{a['pet_lt_0_total']}(합)/{a['pet_lt_1_mean']:.1f}" if a.get("pet_lt_0_total") is not None else "—"
        return (
            f"| **{label} ({a['n_seeds']}-Seed)** | — | **{a['network_vw_mean_s']:.2f} ± {a['network_vw_sd_s']:.2f}** "
            f"({_pct(a['network_vw_mean_s'], ref_vw)}) | **{a['network_win_mean_s']:.2f}** ({_pct(a['network_win_mean_s'], ref_win)}) | "
            f"**{a['worst10_mean_s']:.2f}** | {a['orig12_vw_mean_s']:.2f} | "
            f"**{n3['204817']:.2f}** ({a['tls204817_max_win_s']:.1f}) | **{n3['203037']:.2f}** | **{n3['cluster_634204_634264']:.2f}** | "
            f"{a['collisions_total']}({a['new3_collisions_total']}) | **{a['ped_infeasible_total']}** | {pet} |"
        )

    md = [
        f"# Step 3 결과 보고서 — 부천 15곳 V3 확장: 0판 투입(3-Seed) vs 짧은 FT(120판) vs 안정화 처음부터(250판) ({split})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 부천 15곳 V3 SUMO 시뮬레이션 (`dev_eval` 46조각 × seeds 42·43·44 = 138판, `EQ12S15V3` 동일 잣대, 실도로 검증 아님).",
        "",
        "## 1. 15곳 V3 종합 비교표 (`204817` 괄호 안은 최악 시간대 평균 지연)",
        "",
        "| 정책 | 추가 학습 | 도로망 가중(V3고정 대비) | 조각 평균(V3고정 대비) | 최악 10% | 기존 12곳 | **새 `204817`(최악)** | **새 `203037`** | **새 `cluster_634`** | 충돌(새3곳) | 보행불가 | PET<0/<1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in REF_15_ROWS:
        md.append(_fmt_row(r))
    if "queue_first" in report["baselines"]:
        md.append(_fmt_row(report["baselines"]["queue_first"]))

    for s in ("42", "43", "44"):
        if s in report["zero15"]:
            md.append(_fmt_row(report["zero15"][s]))
    if "zero15" in report["summaries"] and report["summaries"]["zero15"]["n_seeds"] > 1:
        md.append(_fmt_agg("12곳 챔피언 → 15곳 0판 평균", report["summaries"]["zero15"]))
    for s in ("42", "43", "44"):
        if s in report["zero15_shield"]:
            md.append(_fmt_row(report["zero15_shield"][s]))

    for s in ("42", "43", "44"):
        if s in report["ft15"]:
            md.append(_fmt_row(report["ft15"][s]))
    if "ft15" in report["summaries"] and report["summaries"]["ft15"]["n_seeds"] > 1:
        md.append(_fmt_agg("12→15 짧은 FT 120판 평균", report["summaries"]["ft15"]))
    for s in ("42", "43", "44"):
        if s in report["ft15_shield"]:
            md.append(_fmt_row(report["ft15_shield"][s]))

    if "42" in report["scratch15_stab"]:
        md.append(_fmt_row(report["scratch15_stab"]["42"]))
    if "42" in report["scratch15_stab_shield"]:
        md.append(_fmt_row(report["scratch15_stab_shield"]["42"]))

    if report["pairwise"]:
        md += ["", "## 2. 핵심 짝지음 95% 신뢰구간 (15곳 도로망 조각 평균, 양수 = 앞 정책이 더 빠름)", ""]
        for k, ci in report["pairwise"].items():
            if ci is not None:
                md.append(f"- `{k}`: **{ci[0]:+.2f}초** (95% CI `[{ci[1]:+.2f}, {ci[2]:+.2f}]`)")

    md_text = "\n".join(md) + "\n"
    (target_out / f"step3_comparison_{split}.md").write_text(md_text)
    (target_out / f"step3_comparison_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step3-root", type=Path, required=True)
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_step3(args.step3_root, split=args.split, out_dir=args.out)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
