"""Step 2-A Comparator — 4-Intersection Models Evaluated Zero-Shot on Full Bucheon 12 Intersections (dev_eval, 230 runs).

Directly compares:
- Saved 12-intersection baselines (EQ12FIXC, Queue-First, Max-Pressure, EQ12FINAL M2 12-TLS 1,500-ep 23.1h)
- 4-intersection trained models (`mlp_poc4_all`, `attn_poc4_all`, `gnn_poc4_all`, `gnn_poc4_all + Dynamic Shield`)
  applied ZERO-SHOT (0h extra training) to all 12 Bucheon intersections (4 seen + 8 completely unseen!).
- Breaks down Seen 4 vs Unseen 8 vs Full 12 Network delay, collisions, PET<0, PET<1, and shield activation rate.
"""
from __future__ import annotations

import argparse
import gzip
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
from ft2.splits import POC4_TLS  # noqa: E402

SEEN4_TLS = tuple(POC4_TLS)
UNSEEN8_TLS = tuple(x for x in ec.TLS if x not in set(POC4_TLS))

# Verified 12-intersection dev_eval (230 runs) reference rows from EQ12FINAL & Step 0
REF_12_ROWS = [
    {
        "label": "기존 고정신호 (EQ12FIXC)",
        "train_cost": "—",
        "runs": 230,
        "network_vw_s": 99.40,
        "network_win_s": 93.97,
        "seen4_vw_s": 46.76,
        "unseen8_vw_s": 38.22,
        "worst10_s": 111.99,
        "collisions": 0,
        "pet_lt_0": None,
        "pet_lt_1": None,
        "shield_ext_s": 0,
    },
    {
        "label": "단순 제어 (Step 0 Queue-First)",
        "train_cost": "0h (규칙)",
        "runs": 230,
        "network_vw_s": 81.38,
        "network_win_s": 73.76,
        "seen4_vw_s": 40.34,
        "unseen8_vw_s": 29.20,
        "worst10_s": 97.97,
        "collisions": 0,
        "pet_lt_0": None,
        "pet_lt_1": None,
        "shield_ext_s": 0,
    },
    {
        "label": "기존 12곳 공유 PPO (M2, 1500판)",
        "train_cost": "23.1h (12곳)",
        "runs": 230,
        "network_vw_s": 75.89,
        "network_win_s": 69.11,
        "seen4_vw_s": 36.40,
        "unseen8_vw_s": 28.18,
        "worst10_s": None,
        "collisions": 2,
        "pet_lt_0": 1,
        "pet_lt_1": 133,
        "shield_ext_s": 0,
    },
]


def _load_runs(folder: Path) -> list[dict]:
    rd = folder / "runs"
    if not rd.exists():
        return []
    return [json.loads(gzip.decompress(f.read_bytes())) for f in sorted(rd.glob("*.json.gz"))]


def _subset_vw(runs: list[dict], tls_sub: tuple[str, ...]) -> float:
    td = sum(r["places"][x]["total_delay_s"] for r in runs for x in tls_sub)
    tv = sum(r["places"][x]["vehicles"] for r in runs for x in tls_sub)
    return round(td / tv, 3) if tv else 0.0


def _window_net_means(runs: list[dict]) -> dict[tuple[str, int], float]:
    by_w: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        net = r.get("network") or {}
        if net.get("mean_delay_s") is not None:
            by_w[(str(r["date"]), int(r["hour"]))].append(float(net["mean_delay_s"]))
    return {w: statistics.fmean(v) for w, v in by_w.items()}


def _paired_net_gain(cand_runs: list[dict], base_runs: list[dict]) -> list[float] | None:
    if not cand_runs or not base_runs:
        return None
    cm = _window_net_means(cand_runs)
    bm = _window_net_means(base_runs)
    common = sorted(set(cm) & set(bm))
    if not common:
        return None
    return [round(x, 3) for x in paired_ci95([bm[w] - cm[w] for w in common])]


def summarize_zero12(runs: list[dict], label: str, train_cost: str) -> dict:
    net_td = sum(float((r.get("network") or {}).get("mean_delay_s", 0.0)) * int((r.get("network") or {}).get("vehicles", 0)) for r in runs)
    net_tv = sum(int((r.get("network") or {}).get("vehicles", 0)) for r in runs)
    wm = _window_net_means(runs)
    w_vals = sorted(wm.values(), reverse=True)
    k_tail = max(1, math.ceil(len(w_vals) * 0.1)) if w_vals else 1

    per_tls = {x: _subset_vw(runs, (x,)) for x in ec.TLS}
    col = sum(r["place_collisions"].get(x, 0) for r in runs for x in ec.TLS)
    mg = sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in ec.TLS)
    ped_inf = sum((r.get("signals") or {}).get(x, {}).get("ped_infeasible", 0) for r in runs for x in ec.TLS)
    sh_trig = sum((r.get("signals") or {}).get(x, {}).get("shield_triggers", 0) for r in runs for x in ec.TLS)
    sh_ext = sum((r.get("signals") or {}).get(x, {}).get("shield_ext_s", 0) for r in runs for x in ec.TLS)

    pet_runs = [r["pet"] for r in runs if r.get("pet")]
    pet_lt_0 = sum(p.get(x, {}).get("pet_lt_0", 0) for p in pet_runs for x in ec.TLS) if pet_runs else None
    pet_lt_1 = sum(p.get(x, {}).get("pet_lt_1", 0) for p in pet_runs for x in ec.TLS) if pet_runs else None
    pet_blk = sum(p.get(x, {}).get("blocked", 0) for p in pet_runs for x in ec.TLS) if pet_runs else None
    pet_tr = sum(p.get(x, {}).get("transitions", 0) for p in pet_runs for x in ec.TLS) if pet_runs else None
    pet_mins = [p[x]["pet_min"] for p in pet_runs for x in ec.TLS if x in p and p[x].get("pet_min") is not None]

    return {
        "label": label,
        "train_cost": train_cost,
        "runs": len(runs),
        "network_vw_s": round(net_td / net_tv, 3) if net_tv else 0.0,
        "network_win_s": round(statistics.fmean(wm.values()), 3) if wm else 0.0,
        "seen4_vw_s": _subset_vw(runs, SEEN4_TLS),
        "unseen8_vw_s": _subset_vw(runs, UNSEEN8_TLS),
        "worst10_s": round(statistics.fmean(w_vals[:k_tail]), 3) if w_vals else 0.0,
        "per_tls_vw_s": per_tls,
        "collisions": int(col),
        "min_green_violations": int(mg),
        "ped_infeasible": int(ped_inf),
        "shield_triggers": int(sh_trig),
        "shield_ext_s": int(sh_ext),
        "pet_transitions": int(pet_tr) if pet_tr is not None else None,
        "pet_blocked": int(pet_blk) if pet_blk is not None else None,
        "pet_lt_0": int(pet_lt_0) if pet_lt_0 is not None else None,
        "pet_lt_1": int(pet_lt_1) if pet_lt_1 is not None else None,
        "pet_min": round(min(pet_mins), 3) if pet_mins else None,
    }


def compare_step2a(step2a_root: Path, split: str = "dev_eval", out_dir: Path | None = None) -> tuple[dict, str]:
    target_out = out_dir or step2a_root
    target_out.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("mlp_zero12", "4곳 MLP → 12곳 0판", "4.5h (4곳만)"),
        ("attn_zero12", "4곳 Attention → 12곳 0판", "3.5h (4곳만)"),
        ("gnn_zero12", "4곳 GNN → 12곳 0판", "4.4h (4곳만)"),
        ("gnn_shield_zero12", "4곳 GNN + 안전쉴드 → 12곳 0판", "4.4h (4곳만)"),
    ]
    rows = [dict(r) for r in REF_12_ROWS] if split == "dev_eval" else []
    loaded: dict[str, list[dict]] = {}
    cand_rows: dict[str, dict] = {}
    for key, label, cost in candidates:
        runs = _load_runs(step2a_root / f"{key}_{split}")
        if not runs:
            continue
        loaded[key] = runs
        s = summarize_zero12(runs, label, cost)
        cand_rows[key] = s
        rows.append(s)

    pairwise = {}
    for a, b in [
        ("gnn_zero12", "attn_zero12"),
        ("gnn_zero12", "mlp_zero12"),
        ("attn_zero12", "mlp_zero12"),
        ("gnn_shield_zero12", "gnn_zero12"),
    ]:
        if a in loaded and b in loaded:
            pairwise[f"{a}_vs_{b}_net_win"] = _paired_net_gain(loaded[a], loaded[b])

    ref_vw = 99.40
    md = [
        f"# Step 2-A: 4곳 학습 모델 → 부천 12곳 전체 0판 바로 투입 ({split})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 SUMO 시뮬레이션 (학습 4곳 + **완전 미학습 8곳**, 추가 학습 0시간, 실도로 검증 아님).",
        "",
        "| 정책 | 학습 비용 | 판 수 | 도로망 가중(초) | 고정 대비 | 조각 평균(초) | 학습 4곳(초) | **미학습 8곳(초)** | 충돌 | PET<0 | PET<1 | 쉴드 연장(초) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        vw = r["network_vw_s"]
        pct = f"{(vw - ref_vw) / ref_vw * 100.0:+.1f}%"
        p0 = str(r["pet_lt_0"]) if r.get("pet_lt_0") is not None else "—"
        p1 = str(r["pet_lt_1"]) if r.get("pet_lt_1") is not None else "—"
        sh = str(r.get("shield_ext_s", 0))
        md.append(
            f"| {r['label']} | {r['train_cost']} | {r['runs']} | {vw:.2f} | {pct} | {r['network_win_s']:.2f} | "
            f"{r['seen4_vw_s']:.2f} | {r['unseen8_vw_s']:.2f} | {r['collisions']} | {p0} | {p1} | {sh} |"
        )

    if pairwise:
        md += ["", "## 핵심 짝지음 95% 신뢰구간 (도로망 조각 평균, 양수 = 앞 모델이 더 빠름)", ""]
        for k, ci in pairwise.items():
            if ci is not None:
                md.append(f"- `{k}`: **{ci[0]:+.2f}초** (95% CI `[{ci[1]:+.2f}, {ci[2]:+.2f}]`)")

    report = {"split": split, "rows": rows, "candidates": cand_rows, "pairwise": pairwise}
    md_text = "\n".join(md) + "\n"
    (target_out / f"step2a_comparison_{split}.md").write_text(md_text)
    (target_out / f"step2a_comparison_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step2a-root", type=Path, required=True)
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_step2a(args.step2a_root, split=args.split, out_dir=args.out)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
