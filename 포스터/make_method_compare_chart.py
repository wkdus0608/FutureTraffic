"""포스터용 방법 1·방법 2 비교 그래프.

값은 진행 기록 354절(EQ12FINAL, 검증 2일 도로망 평균 지연)과 포스터의 학습 시간.
SUMO 시뮬레이션(AI Hub 수요) 값이며 실제 도로 성능이 아니다.

실행: .venv/bin/python 포스터/make_method_compare_chart.py
출력: 포스터/그림/방법비교_그래프.png, .svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["svg.fonttype"] = "none"

OUT = Path(__file__).resolve().parent / "그림"

FIXED = 93.97
DELAY = {"방법 1": 69.86, "방법 2": 69.11}
HOURS = {"방법 1": 44.9, "방법 2": 23.1}

INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e4e4e4"
C_FIXED = "#d6d6d6"
C_M1 = "#9a9a9a"
C_M2 = "#7a3e9d"  # 포스터 보라색


def style(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, unit, transform=ax.transAxes, fontsize=11, color=MUTED, va="bottom")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", length=0, labelsize=10, colors=MUTED)
    ax.tick_params(axis="x", length=0, labelsize=13, colors=INK, pad=8)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def bar(ax, x, h, color):
    ax.bar(x, h, width=0.62, color=color, edgecolor="white", linewidth=2)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.35})

# 왼쪽: 도로망 평균 지연
labels = ["기존 신호", "방법 1", "방법 2"]
vals = [FIXED, DELAY["방법 1"], DELAY["방법 2"]]
colors = [C_FIXED, C_M1, C_M2]
for i, (v, c) in enumerate(zip(vals, colors)):
    bar(a1, i, v, c)
    a1.text(i, v + 2, f"{v:.2f}초", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
for i, name in ((1, "방법 1"), (2, "방법 2")):
    pct = (DELAY[name] - FIXED) / FIXED * 100
    a1.text(i, DELAY[name] / 2, f"{pct:.1f}%", ha="center", va="center", fontsize=13,
            fontweight="bold", color="white")
a1.set_xticks(range(3), labels)
a1.set_ylim(0, 110)
style(a1, "차량 1대당 평균 지연 시간", "초 (낮을수록 좋음)")

# 오른쪽: 학습 시간
names = ["방법 1", "방법 2"]
for i, (n, c) in enumerate(zip(names, (C_M1, C_M2))):
    bar(a2, i, HOURS[n], c)
    a2.text(i, HOURS[n] + 1, f"{HOURS[n]:.1f}시간", ha="center", va="bottom", fontsize=13,
            fontweight="bold", color=INK)
a2.set_xticks(range(2), names)
a2.set_ylim(0, 52)
a2.set_xlim(-0.6, 1.6)
style(a2, "학습 시간", "시간 (낮을수록 좋음)")
a2.text(1, HOURS["방법 2"] / 2, "약 1/2", ha="center", va="center", fontsize=13,
        fontweight="bold", color="white")

fig.text(0.01, -0.02, "방법 1: 교차로별 모방 + 라운드 학습(12개 신경망)    방법 2: 공유 PPO(1개 신경망)",
         fontsize=10.5, color=MUTED)

OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"방법비교_그래프.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved", OUT / "방법비교_그래프.png")
