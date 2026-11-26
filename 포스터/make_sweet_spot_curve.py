"""포스터용 '얼마나 학습하면 충분한가' 곡선(학습 시간 대 지연 감소율).

점은 모두 실제 평가 값이다(진행 기록 368·370절, 12개 교차로 지도, 검증 2일 46조각 도로망 평균 지연).
  - 50·100·200·400판: EQ12FT의 S(빈 신경망에서 처음부터, 신경망 2개 평균). 50~200판은 SUMO 난수 1개, 400판은 5개.
  - 1,500판: EQ12UN의 A(같은 방법·같은 학습 판 순서로 1,500판, 신경망 2개 × SUMO 난수 5개).
  - 가로축은 두 신경망 학습 시간의 평균(Colab).
400판과 1,500판 사이에는 평가한 저장이 없어서 점선으로만 잇는다.
15곳 지도의 알맞은 판 수(EQ12S15)는 Colab에서 재는 중이라 이 그림은 12곳 지도 기준 임시 값이다.
SUMO 시뮬레이션(AI Hub 수요) 값이며 실제 도로 성능이 아니다.

실행: .venv/bin/python 포스터/make_sweet_spot_curve.py
출력: 포스터/그림/학습량_곡선.png, .svg
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "results/explore/eq12_20261118/ft/summary_mac/ft_summary.json"
UN = ROOT / "results/explore/eq12_20261118/un/un_summary.json"
OUT = Path(__file__).resolve().parent / "그림"

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["svg.fonttype"] = "none"

# ── 값 읽기 ──────────────────────────────────────────────
ft = json.loads(FT.read_text())
un = json.loads(UN.read_text())
pts = []
for mark in ("50", "100", "200", "400"):
    pct = -ft["marks"][mark]["rows"]["network"]["S"]["pct"]
    hours = sum(ft["training"][m]["mark_hours"][mark] for m in ("ftS42", "ftS43")) / 2
    pts.append({"ep": int(mark), "pct": pct, "hours": hours})
a_pct = -ft["marks"]["400"]["rows"]["network"]["A"]["pct"]
a_hours = sum(un["training"][m]["hours"] for m in ("unA42", "unA43")) / 2
full = {"ep": 1500, "pct": a_pct, "hours": a_hours}
knee = pts[-1]
share = knee["pct"] / full["pct"] * 100
time_share = knee["hours"] / full["hours"] * 100
print({p["ep"]: (round(p["pct"], 1), round(p["hours"], 2)) for p in [*pts, full]},
      f"share {share:.0f}%  time {time_share:.0f}%")

# ── 모양 ────────────────────────────────────────────────
INK = "#222222"
MUTED = "#6b6b6b"
AXIS = "#9a9a9a"
C_S = "#7a3e9d"     # 포스터 보라색
C_REF = "#8c8c8c"
LABEL_BG = dict(facecolor="white", edgecolor="none", pad=2.5)
X_MAX, Y_MAX = 20, 30

fig, ax = plt.subplots(figsize=(9, 5.4))

# 1,500판 성능 높이 안내선
ax.plot([0, full["hours"]], [full["pct"], full["pct"]], ls=(0, (1.5, 3)), lw=1.6, color=C_REF, zorder=1)

# 실제 평가 점끼리 실선, 400 → 1,500판은 점선(사이 평가 없음)
ax.plot([p["hours"] for p in pts], [p["pct"] for p in pts], lw=2.4, color=C_S, zorder=3,
        solid_capstyle="round")
ax.plot([knee["hours"], full["hours"]], [knee["pct"], full["pct"]], lw=2.4, color=C_S,
        ls=(0, (4, 3)), zorder=3)

for p in pts[:-1]:
    ax.scatter(p["hours"], p["pct"], s=70, color=C_S, edgecolor="white", linewidth=2, zorder=5)
ax.scatter(full["hours"], full["pct"], s=110, color=C_REF, edgecolor="white", linewidth=2.5, zorder=5)
ax.scatter(knee["hours"], knee["pct"], s=300, color=C_S, edgecolor="white", linewidth=3, zorder=6)

# 판 수 이름표(작게)
for p, dx, dy, ha in ((pts[0], 0.35, -0.2, "left"), (pts[1], 0.35, -0.4, "left"), (pts[2], 0.3, -0.9, "left")):
    ax.text(p["hours"] + dx, p["pct"] + dy, f"{p['ep']}판", ha=ha, va="center", fontsize=11, color=MUTED)

# 알맞은 지점(400판) 이름표
ax.text(knee["hours"] + 0.15, knee["pct"] - 2.0, "400판 · 약 5.5시간", ha="left", va="top",
        fontsize=14, fontweight="bold", color=C_S, bbox=LABEL_BG)
ax.text(knee["hours"] + 0.15, knee["pct"] - 3.7, f"{knee['pct']:.1f}% 감소 · 1,500판 성능의 {share:.0f}%",
        ha="left", va="top", fontsize=12, color=INK, bbox=LABEL_BG)

# 1,500판 이름표
ax.text(full["hours"], full["pct"] + 2.3, f"1,500판 · 약 {full['hours']:.0f}시간", ha="center", va="bottom",
        fontsize=13, fontweight="bold", color=INK)
ax.text(full["hours"], full["pct"] + 0.7, f"{full['pct']:.1f}% 감소", ha="center", va="bottom",
        fontsize=12, color=INK)

# 학습 시간 절약 화살표
y_arrow = 8.5
ax.annotate("", xy=(knee["hours"], y_arrow), xytext=(full["hours"], y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=C_S, lw=2, mutation_scale=18))
ax.text((knee["hours"] + full["hours"]) / 2, y_arrow + 0.6, f"학습 시간 약 {100 - time_share:.0f}% 절약",
        ha="center", va="bottom", fontsize=14, fontweight="bold", color=C_S)
for x in (knee["hours"], full["hours"]):
    ax.plot([x, x], [0, y_arrow], ls=(0, (1.5, 3)), lw=1.2, color=AXIS, zorder=1)

# 축
ax.set_xlim(0, X_MAX)
ax.set_ylim(0, Y_MAX)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
    ax.spines[s].set_linewidth(1.2)
ax.tick_params(colors=MUTED, labelsize=11, length=0, pad=6)
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_yticks([0, 10, 20, 30])
ax.set_yticklabels([f"{v}%" for v in (0, 10, 20, 30)])
ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel("학습 시간 (시간)", fontsize=12, color=MUTED, labelpad=10)
ax.set_ylabel("기존 신호 대비 지연 감소율 (높을수록 좋음)", fontsize=12, color=MUTED, labelpad=10)

OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"학습량_곡선.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved", OUT / "학습량_곡선.png")
