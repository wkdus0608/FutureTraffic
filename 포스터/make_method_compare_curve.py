"""포스터용 방법 1·방법 2 비교 곡선(개념도).

곡선 모양은 그림 표현(사용자 요청)이고 실제 학습 중간 값이 아니다. 끝점만 실제 값:
방법 1 = 44.9시간·25.7% 감소, 방법 2 = 23.1시간·26.5% 감소(진행 기록 354절, 포스터 학습 시간).
글자는 '방법 1'·'방법 2'만 남긴다.

실행: .venv/bin/python 포스터/make_method_compare_curve.py
출력: 포스터/그림/방법비교_곡선.png, .svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["svg.fonttype"] = "none"

OUT = Path(__file__).resolve().parent / "그림"

C_M1 = "#8c8c8c"
C_M2 = "#7a3e9d"  # 포스터 보라색
AXIS = "#9a9a9a"


def curve(x_end, y_end, tau, x0=1.5, y0=4.0):
    """(x0, y0)에서 시작해 (x_end, y_end)에서 끝나는 포화 곡선(모양만 그림 표현)."""
    x = np.linspace(x0, x_end, 300)
    s = (1 - np.exp(-(x - x0) / tau)) / (1 - np.exp(-(x_end - x0) / tau))
    return x, y0 + (y_end - y0) * s


M1 = (44.9, 25.7, 14.0)
M2 = (23.1, 26.5, 7.0)

x1, y1 = curve(*M1)
x2, y2 = curve(*M2)

fig, ax = plt.subplots(figsize=(9, 5.4))

# 점선 안내선: 두 끝점(실제 학습 시간)에서 가로축까지 세로, 방법 2 끝점 높이에서 방법 1 끝 시간까지 가로
dot = dict(ls=(0, (1.5, 3)), lw=2)
ax.plot([M2[0], M2[0]], [0, M2[1]], color=C_M2, **dot)
ax.plot([M2[0], M1[0]], [M2[1], M2[1]], color=C_M2, **dot)
ax.plot([M1[0], M1[0]], [0, M1[1]], color=C_M1, **dot)

ax.plot(x1, y1, color=C_M1, lw=5, solid_capstyle="round")
ax.plot(x2, y2, color=C_M2, lw=5, solid_capstyle="round")

ax.text(M2[0] + 0.8, M2[1] + 0.9, "방법 2", ha="left", va="bottom", fontsize=18, fontweight="bold", color=C_M2)
ax.text(M1[0], M1[1] - 2.2, "방법 1", ha="center", va="top", fontsize=18, fontweight="bold", color="#555555",
        bbox=dict(facecolor="white", edgecolor="none", pad=3))

ax.set_xlim(0, 50)
ax.set_ylim(0, 30)
ax.set_xticks([])
ax.set_yticks([])
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
    ax.spines[s].set_linewidth(1.2)

OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"방법비교_곡선.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved", OUT / "방법비교_곡선.png")
