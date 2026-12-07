"""Step 4 Comparator — Sealed 4-Day Blind Test & Real-World Robustness Stress Suite.

Reads Step 4 evaluation folders under `step4_root` (default `ft2_step4/`):
- Blind test (`locked_test`, 4 sealed dates x 23 hours = 92 windows, unified leak-free 13-day rules):
  - `blind_fixc`, `blind_queue_first`, `blind_max_pressure`, `blind_m2`
  - `blind_attn4_s42`, `blind_gnn4_s42`
  - `blind_champ12_s42_sh3`, `blind_champ12_s43_sh3`, `blind_champ12_s44_sh3`
  - `blind_champ12_s44_unshielded`
- Stress suite (`dev_stress`, 14 stratified dev_eval windows x 2 seeds = 28 runs):
  - `stress_{scenario}_{policy}` for scenarios in (`demand_plus25`, `sensor_drop20`, `driver_shift`)
    and policies in (`fixc`, `queue_first`, `m2`, `champ12_s44_sh3`, `champ12_s44_sh3_fb`).

Outputs:
- `step4_blind_locked_test.json` & `step4_blind_locked_test.md`
- `step4_stress_dev_eval.json` & `step4_stress_dev_eval.md`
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

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.baselines import paired_ci95  # noqa: E402

TLS12: tuple[str, ...] = tuple(ec.TLS[:12])

DATE_LABELS: dict[str, str] = {
    "20220810": "2022-08-10 (수/평일)",
    "20220821": "2022-08-21 (일/주말)",
    "20220910": "2022-09-10 (토/추석)",
    "20221028": "2022-10-28 (금/평일첨두)",
}

BLIND_SPECS: list[tuple[str, str, str]] = [
    ("blind_fixc", "EQ12FIXC (실제 고정신호)", "—"),
    ("blind_queue_first", "Queue-First (로컬 비학습)", "—"),
    ("blind_max_pressure", "Max-Pressure (하류 비학습)", "—"),
    ("blind_m2", "기존 1단계 M2 (p2s43e1500)", "23.1h (1,500판)"),
    ("blind_attn4_s42", "4곳 Phase-Card Attention → 12곳 0판 (s42)", "1.9h (4곳 150판)"),
    ("blind_gnn4_s42", "4곳 Neighbor GNN → 12곳 0판 (s42)", "2.3h (4곳 200판)"),
    ("blind_champ12_s44_unshielded", "12곳 안정화 챔피언 GNN 무쉴드 (s44)", "3.6h (12곳 250판)"),
    ("blind_champ12_s42_sh3", "12곳 챔피언 GNN + 보행안전 쉴드 (s42)", "3.6h (12곳 250판)"),
    ("blind_champ12_s43_sh3", "12곳 챔피언 GNN + 보행안전 쉴드 (s43)", "3.6h (12곳 200판)"),
    ("blind_champ12_s44_sh3", "12곳 챔피언 GNN + 보행안전 쉴드 (s44)", "3.6h (12곳 250판)"),
]

CHAMP_SHIELD_KEYS: tuple[str, ...] = (
    "blind_champ12_s42_sh3",
    "blind_champ12_s43_sh3",
    "blind_champ12_s44_sh3",
)

STRESS_SCENARIOS: list[tuple[str, str]] = [
    ("demand_plus25", "수요 +25% 급증 (Demand Surge)"),
    ("sensor_drop20", "검지기 20% 결측 + 노이즈 (Sensor Dropout)"),
    ("driver_shift", "운전자 행태 변화 (σ=0.5, τ=1.25, 저가속)"),
]

STRESS_POLICIES: list[tuple[str, str]] = [
    ("fixc", "EQ12FIXC (고정신호)"),
    ("queue_first", "Queue-First"),
    ("m2", "기존 1단계 M2"),
    ("champ12_s44_sh3", "12곳 챔피언 GNN + 쉴드"),
    ("champ12_s44_sh3_fb", "12곳 챔피언 GNN + 쉴드 + 비상폴백"),
]


def _read_one_gz(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def load_runs_fast(folder: Path, max_workers: int = 16) -> list[dict]:
    runs_dir = folder / "runs" if (folder / "runs").is_dir() else folder
    if not runs_dir.exists():
        return []
    files = sorted(runs_dir.glob("*.json.gz"))
    if not files:
        return []
    if len(files) <= 8:
        return [_read_one_gz(f) for f in files]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
        return list(pool.map(_read_one_gz, files))


def _window_means(runs: list[dict]) -> dict[tuple[str, int], float]:
    by_w: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        net = r.get("network") or {}
        if net.get("mean_delay_s") is not None:
            by_w[(str(r["date"]), int(r["hour"]))].append(float(net["mean_delay_s"]))
    return {w: statistics.fmean(vs) for w, vs in by_w.items()}


def _date_vw_means(runs: list[dict]) -> dict[str, float]:
    td: dict[str, float] = defaultdict(float)
    tv: dict[str, int] = defaultdict(int)
    for r in runs:
        d = str(r["date"])
        net = r.get("network") or {}
        v = int(net.get("vehicles", 0))
        if v > 0:
            td[d] += float(net.get("mean_delay_s", 0.0)) * v
            tv[d] += v
    return {d: td[d] / tv[d] for d in sorted(tv) if tv[d] > 0}


def summarize_runs(runs: list[dict], label: str, train_cost: str = "—") -> dict:
    net_td = 0.0
    net_tv = 0
    arrived = 0
    co2_kg = 0.0
    fuel_l = 0.0
    p95s: list[float] = []
    for r in runs:
        net = r.get("network") or {}
        v = int(net.get("vehicles", 0))
        if v > 0:
            net_tv += v
            net_td += float(net.get("mean_delay_s", 0.0)) * v
        if "arrived_vehicles" in net:
            arrived += int(net["arrived_vehicles"])
        if "co2_kg" in net:
            co2_kg += float(net["co2_kg"])
        if "fuel_l" in net:
            fuel_l += float(net["fuel_l"])
        if "p95_delay_s" in net:
            p95s.append(float(net["p95_delay_s"]))

    wm = _window_means(runs)
    w_vals = sorted(wm.values(), reverse=True)
    k_tail = max(1, math.ceil(len(w_vals) * 0.1)) if w_vals else 1
    dm = _date_vw_means(runs)

    col_in = sum(r.get("place_collisions", {}).get(x, 0) for r in runs for x in TLS12)
    col_net = sum(int(r.get("collisions_total") or 0) for r in runs)
    mg = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in TLS12)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in TLS12)
    sh_trig = sum((r.get("signals") or {}).get(x, {}).get("shield_triggers", 0) for r in runs for x in TLS12)
    sh_ext = sum((r.get("signals") or {}).get(x, {}).get("shield_ext_s", 0) for r in runs for x in TLS12)
    fb_trig = sum((r.get("signals") or {}).get(x, {}).get("fallback_triggers", 0) for r in runs for x in TLS12)
    fb_dec = sum((r.get("signals") or {}).get(x, {}).get("fallback_decisions", 0) for r in runs for x in TLS12)

    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    pet_lt_0 = sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in TLS12) if pet_runs else None
    pet_lt_1 = sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in TLS12) if pet_runs else None
    pet_mins = [p[x]["pet_min"] for p in pet_runs for x in TLS12 if x in p and p[x].get("pet_min") is not None]

    return {
        "label": label,
        "train_cost": train_cost,
        "runs": len(runs),
        "windows": len(wm),
        "vehicles_total": int(net_tv),
        "network_vw_s": round(net_td / net_tv, 3) if net_tv else 0.0,
        "network_win_s": round(statistics.fmean(wm.values()), 3) if wm else 0.0,
        "worst10_s": round(statistics.fmean(w_vals[:k_tail]), 3) if w_vals else 0.0,
        "p95_delay_s": round(statistics.fmean(p95s), 2) if p95s else None,
        "throughput_pct": round(100.0 * arrived / net_tv, 2) if (net_tv and arrived > 0) else None,
        "co2_kg_per_run": round(co2_kg / len(runs), 1) if (runs and co2_kg > 0) else None,
        "co2_kg_total": round(co2_kg, 1) if co2_kg > 0 else None,
        "fuel_l_per_run": round(fuel_l / len(runs), 1) if (runs and fuel_l > 0) else None,
        "by_date_vw_s": {d: round(v, 2) for d, v in dm.items()},
        "collisions": int(col_in),
        "collisions_total": int(col_net),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped_inf),
        "shield_triggers": int(sh_trig),
        "shield_ext_s": int(sh_ext),
        "fallback_triggers": int(fb_trig),
        "fallback_decisions": int(fb_dec),
        "pet_lt_0": int(pet_lt_0) if pet_lt_0 is not None else None,
        "pet_lt_1": int(pet_lt_1) if pet_lt_1 is not None else None,
        "pet_min": round(min(pet_mins), 3) if pet_mins else None,
    }


def paired_gain_report(
    base_runs: list[dict],
    cand_runs_list: list[list[dict]],
) -> dict:
    """Compute both window-paired 95% t-CI (df=n_win-1) and date-clustered 95% t-CI (df=n_date-1).

    Positive values mean `cand` beats `base` (lower delay).
    When `cand_runs_list` has multiple training seeds, averages candidate per-window & per-date values
    across seeds before pairing against `base` (matching multi-seed paired CI protocol).
    """
    bw = _window_means(base_runs)
    bd = _date_vw_means(base_runs)
    cws = [_window_means(rs) for rs in cand_runs_list if rs]
    cds = [_date_vw_means(rs) for rs in cand_runs_list if rs]
    if not bw or not cws:
        return {}

    common_w = sorted(set(bw).intersection(*(cw.keys() for cw in cws)))
    w_diffs = [bw[w] - statistics.fmean(cw[w] for cw in cws) for w in common_w]
    w_mu, w_lo, w_hi = paired_ci95(w_diffs)

    common_d = sorted(set(bd).intersection(*(cd.keys() for cd in cds)))
    d_diffs = [bd[d] - statistics.fmean(cd[d] for cd in cds) for d in common_d]
    d_mu, d_lo, d_hi = paired_ci95(d_diffs)

    return {
        "n_windows": len(common_w),
        "win_gain_mean_s": round(w_mu, 3),
        "win_ci95": [round(w_lo, 3), round(w_hi, 3)],
        "win_rate": f"{sum(x > 0 for x in w_diffs)}/{len(w_diffs)}",
        "n_dates": len(common_d),
        "date_gain_mean_s": round(d_mu, 3),
        "date_ci95": [round(d_lo, 3), round(d_hi, 3)],
        "per_date_gain_s": {d: round(g, 2) for d, g in zip(common_d, d_diffs)},
    }


def aggregate_multiseed(rows: list[dict]) -> dict:
    def _mean(key: str):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.fmean(vals), 3) if vals else None

    def _sd(key: str):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0

    dates = sorted({d for r in rows for d in r.get("by_date_vw_s", {})})
    by_date = {
        d: round(statistics.fmean(r["by_date_vw_s"][d] for r in rows if d in r.get("by_date_vw_s", {})), 2)
        for d in dates
    }
    return {
        "n_seeds": len(rows),
        "runs_total": sum(r["runs"] for r in rows),
        "network_vw_mean_s": _mean("network_vw_s"),
        "network_vw_sd_s": _sd("network_vw_s"),
        "network_win_mean_s": _mean("network_win_s"),
        "worst10_mean_s": _mean("worst10_s"),
        "p95_delay_mean_s": _mean("p95_delay_s"),
        "throughput_pct_mean": _mean("throughput_pct"),
        "co2_kg_per_run_mean": _mean("co2_kg_per_run"),
        "fuel_l_per_run_mean": _mean("fuel_l_per_run"),
        "by_date_vw_s": by_date,
        "collisions_total": sum(r["collisions"] for r in rows),
        "collisions_mean": round(statistics.fmean(r["collisions"] for r in rows), 2),
        "min_green_violations_total": sum(r["min_green_violations"] for r in rows),
        "ped_infeasible_total": sum(r["ped_infeasible"] for r in rows),
        "pet_lt_0_total": sum(r["pet_lt_0"] for r in rows if r.get("pet_lt_0") is not None),
        "pet_lt_1_mean": _mean("pet_lt_1"),
        "shield_triggers_mean": _mean("shield_triggers"),
    }


def _fmt_opt(val, suffix: str = "", fmt: str = ".2f") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def compare_blind_test(step4_root: Path, out_dir: Path | None = None) -> tuple[dict, str]:
    target_out = out_dir or step4_root
    target_out.mkdir(parents=True, exist_ok=True)

    loaded_runs: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    for key, label, cost in BLIND_SPECS:
        rs = load_runs_fast(step4_root / key)
        if rs:
            loaded_runs[key] = rs
            summaries[key] = summarize_runs(rs, label, cost)

    champ_rows = [summaries[k] for k in CHAMP_SHIELD_KEYS if k in summaries]
    champ_agg = aggregate_multiseed(champ_rows) if champ_rows else None
    champ_run_lists = [loaded_runs[k] for k in CHAMP_SHIELD_KEYS if k in loaded_runs]

    fixc_vw = summaries["blind_fixc"]["network_vw_s"] if "blind_fixc" in summaries else None
    fixc_co2 = summaries["blind_fixc"]["co2_kg_per_run"] if "blind_fixc" in summaries else None

    paired: dict[str, dict] = {}
    if champ_run_lists:
        for base_k, name in [
            ("blind_fixc", "champ3_sh_vs_fixc"),
            ("blind_queue_first", "champ3_sh_vs_queue_first"),
            ("blind_max_pressure", "champ3_sh_vs_max_pressure"),
            ("blind_m2", "champ3_sh_vs_m2"),
            ("blind_attn4_s42", "champ3_sh_vs_attn4"),
            ("blind_gnn4_s42", "champ3_sh_vs_gnn4"),
        ]:
            if base_k in loaded_runs:
                paired[name] = paired_gain_report(loaded_runs[base_k], champ_run_lists)
    if "blind_attn4_s42" in loaded_runs and "blind_gnn4_s42" in loaded_runs:
        paired["gnn4_vs_attn4"] = paired_gain_report(loaded_runs["blind_attn4_s42"], [loaded_runs["blind_gnn4_s42"]])
    if "blind_m2" in loaded_runs and "blind_gnn4_s42" in loaded_runs:
        paired["gnn4_vs_m2"] = paired_gain_report(loaded_runs["blind_m2"], [loaded_runs["blind_gnn4_s42"]])
    if "blind_champ12_s44_unshielded" in loaded_runs and "blind_champ12_s44_sh3" in loaded_runs:
        paired["shield_vs_unshielded_s44"] = paired_gain_report(
            loaded_runs["blind_champ12_s44_unshielded"], [loaded_runs["blind_champ12_s44_sh3"]]
        )

    report = {
        "split": "locked_test",
        "dates": list(DATE_LABELS.keys()),
        "rules": "config/ft2_rules_13d_v1.json (leak-free 13-day rules)",
        "policies": summaries,
        "champion_3seed_shield_agg": champ_agg,
        "paired_comparisons": paired,
    }

    lines = [
        "# FT2 Step 4 — 봉인 4일 최종 블라인드 테스트 종합 보고 (Sealed 4-Day `locked_test`)",
        "",
        "> **검증 조건**: 학습·선정·규칙 산출에서 완전히 배제된 **봉인 4일** (`2022-08-10 수`, `2022-08-21 일`, `2022-09-10 토/추석`, `2022-10-28 금` · 총 92조각 × 2 SUMO seeds = 184판/정책)에서 **누수 0% 13일 운영 규칙(`config/ft2_rules_13d_v1.json`)**을 전 정책에 동일 적용.",
        "> **해석 한계**: 본 결과는 AI Hub 71572 실제 회전 교통량·신호 기록 기반 SUMO 미시 시뮬레이션 결과이며, 실도로 성능으로 직접 확장하지 않는다.",
        "",
        "## 1. 최종 블라인드 테스트 종합표 (지연 · 꼬리 · 처리량 · CO₂ · 안전)",
        "",
        "| 정책 | 학습 비용 | 판수 | 차량가중 지연(초) | 고정 대비 | 조각 평균(초) | 최악 10%(초) | 차량 p95(초) | 도착률(%) | CO₂(kg/판) | CO₂ 변화 | 충돌(12곳) | 보행불가 | PET<0 | PET<1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _pct(val, ref) -> str:
        if val is None or ref is None or ref == 0:
            return "—"
        return f"{(val - ref) / ref * 100:+.1f}%"

    for key, _label, _cost in BLIND_SPECS:
        if key not in summaries:
            continue
        r = summaries[key]
        lines.append(
            f"| {r['label']} | {r['train_cost']} | {r['runs']} | **{r['network_vw_s']:.2f}** | "
            f"{_pct(r['network_vw_s'], fixc_vw)} | {r['network_win_s']:.2f} | {r['worst10_s']:.2f} | "
            f"{_fmt_opt(r['p95_delay_s'], '', '.1f')} | {_fmt_opt(r['throughput_pct'], '%', '.2f')} | "
            f"{_fmt_opt(r['co2_kg_per_run'], '', '.1f')} | {_pct(r['co2_kg_per_run'], fixc_co2)} | "
            f"{r['collisions']} | {r['ped_infeasible']} | "
            f"{'—' if r['pet_lt_0'] is None else r['pet_lt_0']} | "
            f"{'—' if r['pet_lt_1'] is None else r['pet_lt_1']} |"
        )

    if champ_agg:
        c = champ_agg
        lines.append(
            f"| **★ 최종 12곳 챔피언 3-Seed + 보행안전 쉴드 ({c['n_seeds']}시드 평균)** | **3.6h/시드** | **{c['runs_total']}** | "
            f"**{c['network_vw_mean_s']:.2f} ± {c['network_vw_sd_s']:.2f}** | "
            f"**{_pct(c['network_vw_mean_s'], fixc_vw)}** | **{c['network_win_mean_s']:.2f}** | **{c['worst10_mean_s']:.2f}** | "
            f"**{_fmt_opt(c['p95_delay_mean_s'], '', '.1f')}** | **{_fmt_opt(c['throughput_pct_mean'], '%', '.2f')}** | "
            f"**{_fmt_opt(c['co2_kg_per_run_mean'], '', '.1f')}** | **{_pct(c['co2_kg_per_run_mean'], fixc_co2)}** | "
            f"**{c['collisions_total']} ({c['collisions_mean']:.1f}/시드)** | **{c['ped_infeasible_total']}** | "
            f"**{c['pet_lt_0_total']}** | **{c['pet_lt_1_mean']:.1f}/시드** |"
        )

    lines += [
        "",
        "## 2. 봉인 4일 날짜별 차량가중 지연(초) — 평일 · 주말 · 추석 명절 · 금요일 첨두",
        "",
        "| 정책 | " + " | ".join(DATE_LABELS.values()) + " |",
        "|---|" + "---:|" * len(DATE_LABELS),
    ]
    for key, _label, _cost in BLIND_SPECS:
        if key not in summaries:
            continue
        r = summaries[key]
        cells = [f"{r['by_date_vw_s'].get(d, 0.0):.2f}" if d in r["by_date_vw_s"] else "—" for d in DATE_LABELS]
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    if champ_agg:
        cells = [f"**{champ_agg['by_date_vw_s'].get(d, 0.0):.2f}**" if d in champ_agg["by_date_vw_s"] else "—" for d in DATE_LABELS]
        lines.append("| **★ 최종 12곳 챔피언 3-Seed + 쉴드** | " + " | ".join(cells) + " |")

    if paired:
        lines += [
            "",
            "## 3. 통계적 유의성 검정 — 날짜 군집 95% t-CI (df=3) & 92조각 대응 95% t-CI (df=91)",
            "",
            "| 비교 (양수 = 앞 모델 우세) | 날짜 군집 평균 이득(초) | 날짜 군집 95% CI (df=3) | 92조각 대응 평균 이득(초) | 92조각 95% CI (df=91) | 승률 |",
            "|---|---:|---|---:|---|---:|",
        ]
        pair_labels = {
            "champ3_sh_vs_fixc": "챔피언 3-Seed + 쉴드 vs EQ12FIXC",
            "champ3_sh_vs_queue_first": "챔피언 3-Seed + 쉴드 vs Queue-First",
            "champ3_sh_vs_max_pressure": "챔피언 3-Seed + 쉴드 vs Max-Pressure",
            "champ3_sh_vs_m2": "챔피언 3-Seed + 쉴드 vs 기존 1단계 M2",
            "champ3_sh_vs_attn4": "챔피언 3-Seed + 쉴드 vs 4곳 Attn 0판",
            "champ3_sh_vs_gnn4": "챔피언 3-Seed + 쉴드 vs 4곳 GNN 0판",
            "gnn4_vs_attn4": "4곳 GNN 0판 vs 4곳 Attn 0판",
            "gnn4_vs_m2": "4곳 GNN 0판 vs 기존 1단계 M2",
            "shield_vs_unshielded_s44": "챔피언 s44 + 쉴드 vs s44 무쉴드",
        }
        for k, g in paired.items():
            if not g:
                continue
            lines.append(
                f"| {pair_labels.get(k, k)} | {g['date_gain_mean_s']:+.2f}s | "
                f"[{g['date_ci95'][0]:+.2f}, {g['date_ci95'][1]:+.2f}] | "
                f"{g['win_gain_mean_s']:+.2f}s | [{g['win_ci95'][0]:+.2f}, {g['win_ci95'][1]:+.2f}] | "
                f"{g['win_rate']} |"
            )

    md = "\n".join(lines) + "\n"
    (target_out / "step4_blind_locked_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (target_out / "step4_blind_locked_test.md").write_text(md, encoding="utf-8")
    return report, md


def compare_stress_suite(step4_root: Path, out_dir: Path | None = None) -> tuple[dict, str]:
    target_out = out_dir or step4_root
    target_out.mkdir(parents=True, exist_ok=True)

    report: dict = {"split": "dev_stress", "scenarios": {}}
    lines = [
        "# FT2 Step 4 — 현실 스트레스·강건성 테스트 보고 (`dev_stress`, 14 대표조각 × 2 seeds = 28판)",
        "",
        "> **해석 한계**: SUMO 미시 시뮬레이션 내 스트레스 섭동(수요 +25% 급증 · 검지기 20% 결측/노이즈 · 운전자 행태 변화)에 대한 강건성 검증 결과이다.",
        "",
    ]

    for sc_key, sc_title in STRESS_SCENARIOS:
        sc_runs: dict[str, list[dict]] = {}
        sc_sum: dict[str, dict] = {}
        for pol_key, pol_label in STRESS_POLICIES:
            rs = load_runs_fast(step4_root / f"stress_{sc_key}_{pol_key}")
            if rs:
                sc_runs[pol_key] = rs
                sc_sum[pol_key] = summarize_runs(rs, pol_label)
        if not sc_sum:
            continue

        sc_paired: dict[str, dict] = {}
        if "champ12_s44_sh3" in sc_runs:
            for bk in ("fixc", "queue_first", "m2"):
                if bk in sc_runs:
                    sc_paired[f"champ_sh3_vs_{bk}"] = paired_gain_report(sc_runs[bk], [sc_runs["champ12_s44_sh3"]])
        if "champ12_s44_sh3" in sc_runs and "champ12_s44_sh3_fb" in sc_runs:
            sc_paired["fallback_vs_no_fallback"] = paired_gain_report(
                sc_runs["champ12_s44_sh3"], [sc_runs["champ12_s44_sh3_fb"]]
            )

        report["scenarios"][sc_key] = {"title": sc_title, "policies": sc_sum, "paired": sc_paired}
        lines += [
            f"## {sc_title}",
            "",
            "| 정책 | 판수 | 차량가중 지연(초) | 최악 10%(초) | 차량 p95(초) | 도착률(%) | CO₂(kg/판) | 충돌(12곳) | 보행불가 | 폴백 발동(회/판단) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for pol_key, _pol_label in STRESS_POLICIES:
            if pol_key not in sc_sum:
                continue
            r = sc_sum[pol_key]
            fb_str = f"{r['fallback_triggers']} / {r['fallback_decisions']}" if (r["fallback_triggers"] or r["fallback_decisions"]) else "0"
            lines.append(
                f"| {r['label']} | {r['runs']} | **{r['network_vw_s']:.2f}** | {r['worst10_s']:.2f} | "
                f"{_fmt_opt(r['p95_delay_s'], '', '.1f')} | {_fmt_opt(r['throughput_pct'], '%', '.2f')} | "
                f"{_fmt_opt(r['co2_kg_per_run'], '', '.1f')} | {r['collisions']} | {r['ped_infeasible']} | {fb_str} |"
            )
        if sc_paired:
            lines.append("")
            for pk, g in sc_paired.items():
                if g:
                    lines.append(
                        f"- `{pk}`: 조각 평균 이득 **{g['win_gain_mean_s']:+.2f}s** "
                        f"95% CI [{g['win_ci95'][0]:+.2f}, {g['win_ci95'][1]:+.2f}] (승률 {g['win_rate']})"
                    )
        lines.append("")

    md = "\n".join(lines) + "\n"
    (target_out / "step4_stress_dev_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (target_out / "step4_stress_dev_eval.md").write_text(md, encoding="utf-8")
    return report, md


def main() -> int:
    ap = argparse.ArgumentParser(description="FT2 Step 4 Blind Test & Stress Comparator")
    ap.add_argument("--step4-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    _, blind_md = compare_blind_test(args.step4_root, out_dir=args.out)
    print(blind_md)
    _, stress_md = compare_stress_suite(args.step4_root, out_dir=args.out)
    print(stress_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
