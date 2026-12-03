"""Step 1 Gate 1 Comparator — 4-Intersection PoC (MLP vs Phase-Card Attention vs Neighbor GNN).

Aggregates:
- Test A (`poc4_zero`): trained on 3 intersections -> zero-shot evaluated on 4 (adding swapped unseen `204822`)
- Test B (`poc4_all`):  trained & evaluated on all 4 connected corridor intersections
- Reference baselines on the exact same 4 intersections (`fixc`, `queue_first`)

Outputs Gate 1 decision markdown & JSON with paired 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from ft2.baselines import paired_ci95  # noqa: E402
from ft2.splits import POC4_TLS, POC4_TRAIN_TLS, POC4_UNSEEN_TLS  # noqa: E402


def _load_runs(folder: Path) -> list[dict]:
    rd = folder / "runs"
    if not rd.exists():
        return []
    return [json.loads(gzip.decompress(f.read_bytes())) for f in sorted(rd.glob("*.json.gz"))]


def _corridor_window_means(runs: list[dict], tls_subset: tuple[str, ...]) -> dict[tuple[str, int], float]:
    by_w: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in runs:
        td = sum(r["places"][x]["total_delay_s"] for x in tls_subset)
        tv = sum(r["places"][x]["vehicles"] for x in tls_subset)
        if tv > 0:
            by_w[(str(r["date"]), int(r["hour"]))].append(td / tv)
    return {w: statistics.fmean(v) for w, v in by_w.items()}


def _paired_gain(cand_runs: list[dict], base_runs: list[dict], tls_subset: tuple[str, ...]) -> list[float] | None:
    if not cand_runs or not base_runs:
        return None
    cm = _corridor_window_means(cand_runs, tls_subset)
    bm = _corridor_window_means(base_runs, tls_subset)
    common = sorted(set(cm) & set(bm))
    if not common:
        return None
    diffs = [bm[w] - cm[w] for w in common]  # positive = cand better (lower delay)
    return [round(x, 3) for x in paired_ci95(diffs)]


def _summarize(runs: list[dict], fixc_runs: list[dict] | None) -> dict:
    per_tls = {}
    for x in POC4_TLS:
        td = sum(r["places"][x]["total_delay_s"] for r in runs)
        tv = sum(r["places"][x]["vehicles"] for r in runs)
        per_tls[x] = round(td / tv, 3) if tv else 0.0

    def _sub_vw(tls_sub: tuple[str, ...]) -> float:
        td = sum(r["places"][x]["total_delay_s"] for r in runs for x in tls_sub)
        tv = sum(r["places"][x]["vehicles"] for r in runs for x in tls_sub)
        return round(td / tv, 3) if tv else 0.0

    wm = _corridor_window_means(runs, POC4_TLS)
    vals = sorted(wm.values(), reverse=True)
    k_tail = max(1, (len(vals) + 9) // 10)
    w10 = round(statistics.fmean(vals[:k_tail]), 3) if vals else 0.0

    return {
        "runs": len(runs),
        "corridor_vw_s": _sub_vw(POC4_TLS),
        "seen3_vw_s": _sub_vw(POC4_TRAIN_TLS),
        "unseen_204822_s": per_tls[POC4_UNSEEN_TLS[0]],
        "worst10pct_s": w10,
        "per_tls_s": per_tls,
        "collisions": int(sum(r["place_collisions"].get(x, 0) for r in runs for x in POC4_TLS)),
        "min_green_violations": int(
            sum((r.get("signals") or {}).get(x, {}).get("min_green_violations", 0) for r in runs for x in POC4_TLS)
        ),
        "gain_vs_fixc_ci95": _paired_gain(runs, fixc_runs or [], POC4_TLS),
    }


def _load_best_model_runs(step1_root: Path, arch: str, regime: str, seed: int, split: str) -> tuple[str | None, list[dict]]:
    eval_root = step1_root / f"{arch}_{regime}_s{seed}" / f"eval_{split}"
    sel_file = eval_root / "selection.json"
    if not sel_file.exists():
        return None, []
    sel = json.loads(sel_file.read_text())
    best_m = int(sel["best_mark"])
    return f"e{best_m}", _load_runs(eval_root / f"e{best_m}")


def compare_step1(step1_root: Path, split: str = "poc_screen", seed: int = 42, out_dir: Path | None = None) -> tuple[dict, str]:
    target_out = out_dir or step1_root
    target_out.mkdir(parents=True, exist_ok=True)

    fixc_runs = _load_runs(step1_root / f"baseline_fixc_{split}")
    qf_runs = _load_runs(step1_root / f"baseline_queue_first_{split}")
    fixc_sum = _summarize(fixc_runs, None) if fixc_runs else None
    qf_sum = _summarize(qf_runs, fixc_runs) if qf_runs else None

    report: dict = {"split": split, "seed": seed, "baselines": {}, "poc4_zero": {}, "poc4_all": {}, "pairwise": {}}
    if fixc_sum:
        report["baselines"]["fixc"] = fixc_sum
    if qf_sum:
        report["baselines"]["queue_first"] = qf_sum

    runs_by_key: dict[tuple[str, str], list[dict]] = {}
    for regime in ("poc4_zero", "poc4_all"):
        for arch in ("mlp", "attn", "gnn"):
            mark_lbl, runs = _load_best_model_runs(step1_root, arch, regime, seed, split)
            if runs:
                runs_by_key[(regime, arch)] = runs
                report[regime][arch] = {"best_mark": mark_lbl, **_summarize(runs, fixc_runs)}

    # Key Gate 1 pairwise comparisons (95% paired window CI, positive = first beats second)
    for regime in ("poc4_zero", "poc4_all"):
        if (regime, "attn") in runs_by_key and (regime, "mlp") in runs_by_key:
            report["pairwise"][f"{regime}_attn_vs_mlp_corridor"] = _paired_gain(
                runs_by_key[(regime, "attn")], runs_by_key[(regime, "mlp")], POC4_TLS
            )
            report["pairwise"][f"{regime}_attn_vs_mlp_204822"] = _paired_gain(
                runs_by_key[(regime, "attn")], runs_by_key[(regime, "mlp")], POC4_UNSEEN_TLS
            )
        if (regime, "gnn") in runs_by_key and (regime, "attn") in runs_by_key:
            report["pairwise"][f"{regime}_gnn_vs_attn_corridor"] = _paired_gain(
                runs_by_key[(regime, "gnn")], runs_by_key[(regime, "attn")], POC4_TLS
            )
            report["pairwise"][f"{regime}_gnn_vs_attn_204822"] = _paired_gain(
                runs_by_key[(regime, "gnn")], runs_by_key[(regime, "attn")], POC4_UNSEEN_TLS
            )

    def _pct(val: float | None, ref: float | None) -> str:
        if val is None or not ref:
            return "—"
        return f"{(val - ref) / ref * 100.0:+.1f}%"

    ref_corr = fixc_sum["corridor_vw_s"] if fixc_sum else None
    ref_204822 = fixc_sum["unseen_204822_s"] if fixc_sum else None

    md = [
        f"# Step 1 4곳 PoC 비교표 ({split}, seed={seed})",
        "",
        "> 범위: AI Hub 실제 교통량 기반 SUMO 시뮬레이션 (4곳 제어: `cluster_204796_205202 ↔ 204820 ↔ 204822 ↔ 201293`, 실도로 검증 아님).",
        "",
        "## 시험 A — 3곳 학습 → 미학습·번호반전 `204822` 0판 바로 붙이기 (`poc4_zero`)",
        "",
        "| 모델 | 선정 판 | 4곳 가중 지연(초) | 고정 대비 | 미학습 `204822`(초) | `204822` 고정 대비 | 학습 3곳(초) | 최악 10%(초) | 충돌 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if fixc_sum:
        md.append(f"| 고정신호 (fixc) | — | {fixc_sum['corridor_vw_s']:.2f} | +0.0% | {fixc_sum['unseen_204822_s']:.2f} | +0.0% | {fixc_sum['seen3_vw_s']:.2f} | {fixc_sum['worst10pct_s']:.2f} | {fixc_sum['collisions']} |")
    if qf_sum:
        md.append(f"| 단순 제어 (Queue-First) | — | {qf_sum['corridor_vw_s']:.2f} | {_pct(qf_sum['corridor_vw_s'], ref_corr)} | {qf_sum['unseen_204822_s']:.2f} | {_pct(qf_sum['unseen_204822_s'], ref_204822)} | {qf_sum['seen3_vw_s']:.2f} | {qf_sum['worst10pct_s']:.2f} | {qf_sum['collisions']} |")
    for arch, label in [("mlp", "기존 68칸 MLP"), ("attn", "버전 1: 현시 카드 Attention"), ("gnn", "버전 2: Attention + 이웃 GNN")]:
        d = report["poc4_zero"].get(arch)
        if not d:
            continue
        md.append(
            f"| {label} | {d['best_mark']} | {d['corridor_vw_s']:.2f} | {_pct(d['corridor_vw_s'], ref_corr)} | "
            f"{d['unseen_204822_s']:.2f} | {_pct(d['unseen_204822_s'], ref_204822)} | {d['seen3_vw_s']:.2f} | "
            f"{d['worst10pct_s']:.2f} | {d['collisions']} |"
        )

    md += [
        "",
        "## 시험 B — 4곳 직결 구간 전체 동시 학습·제어 (`poc4_all`, 이웃 GNN 통신 효과 검증)",
        "",
        "| 모델 | 선정 판 | 4곳 가중 지연(초) | 고정 대비 | `cluster`(초) | `204820`(초) | `204822`(초) | `201293`(초) | 충돌 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if fixc_sum:
        pt = fixc_sum["per_tls_s"]
        md.append(f"| 고정신호 (fixc) | — | {fixc_sum['corridor_vw_s']:.2f} | +0.0% | {pt['cluster_204796_205202']:.2f} | {pt['204820']:.2f} | {pt['204822']:.2f} | {pt['201293']:.2f} | {fixc_sum['collisions']} |")
    if qf_sum:
        pt = qf_sum["per_tls_s"]
        md.append(f"| 단순 제어 (Queue-First) | — | {qf_sum['corridor_vw_s']:.2f} | {_pct(qf_sum['corridor_vw_s'], ref_corr)} | {pt['cluster_204796_205202']:.2f} | {pt['204820']:.2f} | {pt['204822']:.2f} | {pt['201293']:.2f} | {qf_sum['collisions']} |")
    for arch, label in [("mlp", "기존 68칸 MLP"), ("attn", "버전 1: 현시 카드 Attention"), ("gnn", "버전 2: Attention + 이웃 GNN")]:
        d = report["poc4_all"].get(arch)
        if not d:
            continue
        pt = d["per_tls_s"]
        md.append(
            f"| {label} | {d['best_mark']} | {d['corridor_vw_s']:.2f} | {_pct(d['corridor_vw_s'], ref_corr)} | "
            f"{pt['cluster_204796_205202']:.2f} | {pt['204820']:.2f} | {pt['204822']:.2f} | {pt['201293']:.2f} | {d['collisions']} |"
        )

    if report["pairwise"]:
        md += ["", "## 핵심 짝지음 95% 신뢰구간 (양수 = 앞 모델이 더 빠름)", ""]
        for k, ci in report["pairwise"].items():
            if ci is not None:
                md.append(f"- `{k}`: **{ci[0]:+.2f}초** (95% CI `[{ci[1]:+.2f}, {ci[2]:+.2f}]`)")

    md_text = "\n".join(md) + "\n"
    (target_out / f"step1_comparison_{split}.md").write_text(md_text)
    (target_out / f"step1_comparison_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report, md_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step1-root", type=Path, required=True)
    ap.add_argument("--split", default="poc_screen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, md = compare_step1(args.step1_root, split=args.split, seed=args.seed, out_dir=args.out)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
