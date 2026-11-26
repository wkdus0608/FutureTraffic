"""포스터용 방법 1·방법 2 비교 그래프(학습 시간 대 지연 감소율, 점 두 개 + 점선 안내선).

값은 진행 기록 354절(EQ12FINAL, 검증 2일 도로망 평균 지연, 기존 신호 93.97초)과 포스터의 학습 시간.
중간 학습 과정 값은 쓰지 않으므로 곡선은 그리지 않는다(끝점만 실제 값).
SUMO 시뮬레이션(AI Hub 수요) 값이며 실제 도로 성능이 아니다.

실행: .venv/bin/python 포스터/make_method_compare_dot.py
출력: 포스터/그림/방법비교_점그래프.png, .svg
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
M1 = {"name": "방법 1", "sub": "교차로별 모방 + 라운드 학습", "delay": 69.86, "hours": 44.9}
M2 = {"name": "방법 2", "sub": "공유 PPO", "delay": 69.11, "hours": 23.1}
for m in (M1, M2):
    m["pct"] = (FIXED - m["delay"]) / FIXED * 100

INK = "#222222"
MUTED = "#6b6b6b"
AXIS = "#9a9a9a"
C_M1 = "#8c8c8c"
C_M2 = "#7a3e9d"  # 포스터 보라색

X_MAX, Y_MIN, Y_MAX = 52, 20, 30
LABEL_BG = dict(facecolor="white", edgecolor="none", pad=3)  # 이름표가 점선을 가리게

fig, ax = plt.subplots(figsize=(9, 5.4))

# 점선 안내선: 각 점에서 가로축으로
for m, c in ((M1, C_M1), (M2, C_M2)):
    ax.plot([m["hours"], m["hours"]], [Y_MIN, m["pct"]], ls=(0, (1.5, 3)), lw=2, color=c)

# 방법 1 성능 높이의 가로 점선(같은 성능 수준)
ax.plot([0, M1["hours"]], [M1["pct"], M1["pct"]], ls=(0, (1.5, 3)), lw=2, color=C_M1)
ax.plot([0, M2["hours"]], [M2["pct"], M2["pct"]], ls=(0, (1.5, 3)), lw=2, color=C_M2)

# 점
for m, c in ((M1, C_M1), (M2, C_M2)):
    ax.scatter(m["hours"], m["pct"], s=260, color=c, edgecolor="white", linewidth=3, zorder=5)

# 점 이름표
# 방법 2는 점 위, 방법 1은 점 아래(가로 점선과 겹치지 않게)
ax.text(M2["hours"], M2["pct"] + 1.15, f"{M2['name']}  {M2['sub']}", ha="center", va="bottom",
        fontsize=14, fontweight="bold", color=C_M2)
ax.text(M2["hours"], M2["pct"] + 0.45, f"{M2['pct']:.1f}% 감소 · {M2['hours']:.1f}시간", ha="center",
        va="bottom", fontsize=12, color=INK, bbox=LABEL_BG)
ax.text(M1["hours"], M1["pct"] - 0.45, f"{M1['pct']:.1f}% 감소 · {M1['hours']:.1f}시간", ha="center",
        va="top", fontsize=12, color=INK, bbox=LABEL_BG)
ax.text(M1["hours"], M1["pct"] - 1.15, f"{M1['name']}  {M1['sub']}", ha="center", va="top",
        fontsize=14, fontweight="bold", color=INK, bbox=LABEL_BG)

# 학습 시간 차이 화살표
y_arrow = 22.2
ax.annotate("", xy=(M2["hours"], y_arrow), xytext=(M1["hours"], y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=C_M2, lw=2, mutation_scale=18))
ax.text((M1["hours"] + M2["hours"]) / 2, y_arrow + 0.35, "학습 시간 약 절반", ha="center", va="bottom",
        fontsize=14, fontweight="bold", color=C_M2)

# 축
ax.set_xlim(0, X_MAX)
ax.set_ylim(Y_MIN, Y_MAX)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
    ax.spines[s].set_linewidth(1.2)
ax.tick_params(colors=MUTED, labelsize=11, length=0, pad=6)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_yticks([20, 22, 24, 26, 28, 30])
ax.set_yticklabels([f"{v}%" for v in (20, 22, 24, 26, 28, 30)])
ax.set_xlabel("학습 시간 (시간, 적을수록 좋음)", fontsize=12, color=MUTED, labelpad=10)
ax.set_ylabel("기존 신호 대비 지연 감소율 (높을수록 좋음)", fontsize=12, color=MUTED, labelpad=10)

OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"방법비교_점그래프.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved", OUT / "방법비교_점그래프.png")
