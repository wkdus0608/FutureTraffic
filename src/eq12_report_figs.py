"""EQ12 교수님 보고용 그림·표(11/22, 363절). 저장 요약만 읽는다(새 실행 없음).

그림 1: 검증 2일 도로망 평균 지연(고정신호·선생님·방법 1·방법 2).
그림 2: 검증 2일 교차로별 고정신호 대비 감소율(방법 1·방법 2).
그림 3: 거르기 2일 도로망 감소율 — 방법 1 단계(흉내 → 라운드 1 → 라운드 2)와 방법 2.
표: 검증 2일 교차로별 지연·감소율.

  .venv/bin/python src/eq12_report_figs.py --out 보고서/교수님메일_20261122
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
FINAL = PROJECT / "results/explore/eq12_20261118/final/final_summary.json"
SCREEN = {"fixc": 96.55, "IM": 70.87, "R05": 69.23, "r2MR03": 68.54, "P2": 68.53}      # 359·360절(거르기 2일, 같은 판 재계산)
PLACES = ["201292", "201293", "201300", "201301", "201305", "201306", "201329", "201330", "204820", "204822", "204920", "cluster_204796_205202"]
NAME = {"204820": "204820 석천", "cluster_204796_205202": "cluster(204796·205202)"}

# 색(dataviz 기본 팔레트, 밝은 화면): 방법 1 = 1번 파랑, 방법 2 = 2번 주황, 기준선은 회색. 검사기 통과(363절).
C = {"m1": "#2a78d6", "m2": "#eb6834", "fixc": "#898781", "teacher": "#c3c2b7",
     "text": "#0b0b0b", "text2": "#52514e", "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb",
     "m1_steps": ["#9cc3ee", "#5c9ae2", "#2a78d6"]}


def _font() -> None:
    for path in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf"):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
                         "axes.edgecolor": C["axis"], "axes.labelcolor": C["text2"], "xtick.color": C["text2"], "ytick.color": C["text2"], "text.color": C["text"],
                         "font.size": 11})


def _clean(ax, grid_axis: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=C["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def load() -> dict:
    d = json.loads(FINAL.read_text())
    rows = d["rows"]
    out = {"network": {"fixc": rows["network"]["m1_vs_fixc"]["b_s"], "teacher": rows["network"]["teacher_vs_fixc"]["a_s"], "m1": rows["network"]["m1_vs_fixc"]["a_s"],
                       "m2": rows["network"]["m2_vs_fixc"]["a_s"], "teacher_pct": rows["network"]["teacher_vs_fixc"]["pct"], "m1_pct": rows["network"]["m1_vs_fixc"]["pct"],
                       "m2_pct": rows["network"]["m2_vs_fixc"]["pct"], "diff": rows["network"]["m2_vs_m1"]["gain_s"], "t95": rows["network"]["m2_vs_m1"]["t95"]},
           "places": {}}
    for x in PLACES:
        r = rows[x]
        out["places"][x] = {"fixc": r["m1_vs_fixc"]["b_s"], "teacher": r["teacher_vs_fixc"]["a_s"], "teacher_pct": r["teacher_vs_fixc"]["pct"],
                            "m1": r["m1_vs_fixc"]["a_s"], "m1_pct": r["m1_vs_fixc"]["pct"], "m2": r["m2_vs_fixc"]["a_s"], "m2_pct": r["m2_vs_fixc"]["pct"],
                            "diff": r["m2_vs_m1"]["gain_s"], "t95": r["m2_vs_m1"]["t95"], "judge": r["judge"]}
    return out


def fig_network(d: dict):
    n = d["network"]
    labels = ["고정신호", "선생님\n(예측 제어)", "방법 1\n(흉내 → 라운드)", "방법 2\n(공유 PPO)"]
    vals = [n["fixc"], n["teacher"], n["m1"], n["m2"]]
    pcts = [None, n["teacher_pct"], n["m1_pct"], n["m2_pct"]]
    colors = [C["fixc"], C["teacher"], C["m1"], C["m2"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar(labels, vals, color=colors, width=0.62, edgecolor=C["surface"], linewidth=2)
    for b, v, p in zip(bars, vals, pcts):
        txt = f"{v:.2f}초" + ("" if p is None else f"\n({p:+.1f}%)")
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, txt, ha="center", va="bottom", fontsize=11, color=C["text"])
    ax.set_ylabel("차 한 대 평균 지연(초)")
    ax.set_ylim(0, 112)
    _clean(ax)
    ax.set_title("그림 1. 12개 교차로 도로망 평균 지연(검증 2일 46조각 × 난수 5)", fontsize=12.5, loc="left", pad=12)
    fig.text(0.01, 0.01, "SUMO 시뮬레이션·AI Hub 수요 기준. 방법 2 - 방법 1 = 0.75초 [0.17, 1.33](방법 2가 짧음). 방법 1은 라운드 1까지.", fontsize=8.5, color=C["text2"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_places(d: dict):
    order = sorted(PLACES, key=lambda x: d["places"][x]["m2_pct"])           # 많이 줄인 곳부터
    labels = [NAME.get(x, x) for x in order]
    m1 = [-d["places"][x]["m1_pct"] for x in order]
    m2 = [-d["places"][x]["m2_pct"] for x in order]
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    y = range(len(order))
    h = 0.38
    ax.barh([i - h / 2 for i in y], m1, height=h, color=C["m1"], label="방법 1(흉내 → 라운드)", edgecolor=C["surface"], linewidth=1.5)
    ax.barh([i + h / 2 for i in y], m2, height=h, color=C["m2"], label="방법 2(공유 PPO)", edgecolor=C["surface"], linewidth=1.5)
    for i, (a, b) in enumerate(zip(m1, m2)):
        ax.text(max(a, b) + 0.8, i, f"{a:.0f}% / {b:.0f}%", va="center", fontsize=9, color=C["text2"])
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("고정신호 대비 지연 감소율(%)")
    ax.set_xlim(0, 70)
    _clean(ax, "x")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("그림 2. 교차로별 지연 감소율(검증 2일, 각 교차로 감지 구간 지연)", fontsize=12.5, loc="left", pad=12)
    fig.text(0.01, 0.01, "숫자 = 방법 1 / 방법 2. 12곳 모두 고정신호보다 짧음. 곳별 값은 보정 없는 참고값.", fontsize=8.5, color=C["text2"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_rounds():
    f = SCREEN["fixc"]
    labels = ["흉내 학생", "+ 라운드 1", "+ 라운드 2", "방법 2\n(공유 PPO)"]
    vals = [SCREEN["IM"], SCREEN["R05"], SCREEN["r2MR03"], SCREEN["P2"]]
    pct = [100 * (f - v) / f for v in vals]
    colors = [*C["m1_steps"], C["m2"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(labels, pct, color=colors, width=0.6, edgecolor=C["surface"], linewidth=2)
    for b, p, v in zip(bars, pct, vals):
        ax.text(b.get_x() + b.get_width() / 2, p + 0.4, f"{p:.1f}%\n({v:.2f}초)", ha="center", va="bottom", fontsize=10.5)
    ax.axvline(2.5, color=C["axis"], linewidth=1, linestyle=(0, (3, 3)))
    ax.text(1.0, 35.6, "방법 1", ha="center", fontsize=10.5, color=C["text2"])
    ax.text(3.0, 35.6, "방법 2", ha="center", fontsize=10.5, color=C["text2"])
    ax.set_ylabel("고정신호 대비 도로망 지연 감소율(%)")
    ax.set_ylim(0, 37.5)
    _clean(ax)
    ax.set_title("그림 3. 방법 1 라운드 효과(거르기 2일 46조각 × 난수 3, 개발 값)", fontsize=12.5, loc="left", pad=12)
    fig.text(0.01, 0.01, f"고정신호 {f:.2f}초 기준. 라운드 1 +1.64초, 라운드 2 +0.69초. 라운드 2 - 방법 2 = -0.01초(구분 안 됨).", fontsize=8.5, color=C["text2"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def table_rows(d: dict) -> list[list[str]]:
    rows = [["교차로", "고정신호(초)", "선생님", "방법 1", "방법 2", "방법 2 - 방법 1(초)"]]
    for x in [*PLACES, "network"]:
        r = d["places"][x] if x != "network" else d["network"]
        name = "도로망 전체" if x == "network" else NAME.get(x, x)
        rows.append([name, f"{r['fixc']:.2f}", f"{r['teacher']:.2f} ({r['teacher_pct']:+.1f}%)", f"{r['m1']:.2f} ({r['m1_pct']:+.1f}%)", f"{r['m2']:.2f} ({r['m2_pct']:+.1f}%)",
                     f"{r['diff']:+.2f} [{r['t95'][0]:+.2f}, {r['t95'][1]:+.2f}]"])
    return rows


def fig_table(d: dict):
    rows = table_rows(d)
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    ax.axis("off")
    t = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center", colLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.45)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor(C["grid"])
        if i == 0:
            cell.set_text_props(weight="bold", color=C["text"])
            cell.set_facecolor("#f1f0ec")
        elif i == len(rows) - 1:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f6f5f2")
    ax.set_title("표 1. 교차로별 평균 지연과 고정신호 대비 감소율(검증 2일 46조각 × 난수 5)", fontsize=12.5, loc="left", pad=6)
    fig.text(0.01, 0.02, "+ 마지막 열은 방법 2가 짧음, 괄호는 95% 신뢰구간. 교차로별은 그 곳 감지 구간 지연, 도로망 전체는 모든 차의 평균 지연. SUMO·AI Hub 수요 기준.", fontsize=8.5, color=C["text2"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _font()
    d = load()
    figs = {"그림1_도로망_평균지연.png": fig_network(d), "그림2_교차로별_감소율.png": fig_places(d), "그림3_방법1_라운드효과.png": fig_rounds(), "표1_교차로별_성능.png": fig_table(d)}
    for name, fig in figs.items():
        fig.savefig(a.out / name, dpi=200)
    with PdfPages(a.out / "EQ12_결과요약_20261122.pdf") as pdf:
        for fig in figs.values():
            pdf.savefig(fig)
    with open(a.out / "표1_교차로별_성능.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(table_rows(d))
    print(json.dumps({"out": str(a.out), "files": sorted(p.name for p in a.out.iterdir())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
