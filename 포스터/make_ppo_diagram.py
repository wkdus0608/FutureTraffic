"""포스터용 공유 PPO 구조도(SVG). 사용: python3 make_ppo_diagram.py <출력.svg>"""
import sys

W, H = 1800, 1120
F = "Apple SD Gothic Neo, AppleSDGothicNeo, sans-serif"

C = {
    "ink": "#1f2933", "sub": "#52606d", "line": "#9aa5b1",
    "sumo": "#3e4c59", "sumo_bg": "#eef2f6",
    "obs": "#0f766e", "obs_bg": "#e6f4f1",
    "net": "#1d4ed8", "net_bg": "#e8eefc",
    "rule": "#b45309", "rule_bg": "#fdf3e4",
    "learn": "#15803d", "learn_bg": "#eaf6ec",
}

out = []
a = out.append


def text(x, y, s, size=22, color=C["ink"], weight=400, anchor="start"):
    a(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" '
      f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{s}</text>')


def box(x, y, w, h, fill, stroke, r=18, sw=2.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
      f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def badge(x, y, n, color):
    a(f'<circle cx="{x}" cy="{y}" r="19" fill="{color}"/>')
    text(x, y + 8, n, 22, "#fff", 700, "middle")


def arrow(path, color, sw=5, dash=None, marker="ah"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{sw}" '
      f'stroke-linecap="round" stroke-linejoin="round"{d} marker-end="url(#{marker}_{color[1:]})"/>')


a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a("<defs>")
for col in [C["sumo"], C["obs"], C["net"], C["rule"], C["learn"]]:
    a(f'<marker id="ah_{col[1:]}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.2" '
      f'markerHeight="4.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
a("</defs>")
a(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# 제목
text(40, 62, "12개 교차로가 신경망 하나를 함께 쓰는 PPO 신호 제어", 40, C["ink"], 800)
text(40, 100, "SUMO 시뮬레이션 · AI Hub 교통량 기준", 22, C["sub"])

TOP, BOT = 140, 660

# ① SUMO --------------------------------------------------------------
x0, w0 = 40, 400
box(x0, TOP, w0, BOT - TOP, C["sumo_bg"], C["sumo"])
badge(x0 + 34, TOP + 38, "1", C["sumo"])
text(x0 + 64, TOP + 46, "SUMO 시뮬레이션", 28, C["sumo"], 800)
text(x0 + 30, TOP + 86, "AI Hub 실제 교통량으로 차를 만들고", 19, C["sub"])
text(x0 + 30, TOP + 112, "12개 교차로를 동시에 운영", 19, C["sub"])
# 도로망 그림: 4 x 3 교차로
gx, gy, dx, dy = x0 + 75, TOP + 170, 85, 95
for r in range(3):
    a(f'<line x1="{gx - 40}" y1="{gy + r * dy}" x2="{gx + 3 * dx + 40}" y2="{gy + r * dy}" '
      f'stroke="#c3ccd6" stroke-width="10" stroke-linecap="round"/>')
for c in range(4):
    a(f'<line x1="{gx + c * dx}" y1="{gy - 40}" x2="{gx + c * dx}" y2="{gy + 2 * dy + 40}" '
      f'stroke="#c3ccd6" stroke-width="10" stroke-linecap="round"/>')
# 새 교차로
nx, ny = gx + 3 * dx + 70, gy + 2 * dy + 75
a(f'<line x1="{gx + 3 * dx}" y1="{gy + 2 * dy}" x2="{nx}" y2="{ny}" stroke="#c3ccd6" '
  f'stroke-width="8" stroke-dasharray="4 10" stroke-linecap="round"/>')
a(f'<circle cx="{nx}" cy="{ny}" r="17" fill="#fff" stroke="{C["sumo"]}" stroke-width="2.5" stroke-dasharray="5 4"/>')
text(nx - 25, ny + 48, "새 교차로", 18, C["sumo"], 700, "end")

k = 0
for r in range(3):
    for c in range(4):
        k += 1
        cx, cy = gx + c * dx, gy + r * dy
        a(f'<circle cx="{cx}" cy="{cy}" r="17" fill="{C["sumo"]}"/>')
        text(cx, cy + 6, str(k), 16, "#fff", 700, "middle")
text(nx, ny + 6, "+", 20, C["sumo"], 700, "middle")
# ② 입력 --------------------------------------------------------------
x1, w1 = 500, 380
box(x1, TOP, w1, BOT - TOP, C["obs_bg"], C["obs"])
badge(x1 + 34, TOP + 38, "2", C["obs"])
text(x1 + 64, TOP + 46, "교차로마다 같은 입력", 28, C["obs"], 800)
text(x1 + 30, TOP + 86, "각 교차로가 자기 상황을", 19, C["sub"])
text(x1 + 30, TOP + 112, "같은 형식의 숫자 68개로 정리", 19, C["sub"])
# 카드 겹침
for i, off in enumerate([24, 12, 0]):
    box(x1 + 30 + off, TOP + 150 + off, w1 - 84, 290, "#ffffff", C["obs"], 12, 2)
cx1 = x1 + 30
text(cx1 + 22, TOP + 190, "교차로 k의 상태 (68칸)", 21, C["obs"], 800)
items = [
    "방향·이동별 차 수, 멈춘 차",
    "정지선까지 거리",
    "진입 대기, 오래 기다린 차",
    "지금 녹색과 경과 시간",
    "보행 여유, 시각",
]
for i, s in enumerate(items):
    yy = TOP + 236 + i * 46
    a(f'<circle cx="{cx1 + 30}" cy="{yy - 7}" r="5" fill="{C["obs"]}"/>')
    text(cx1 + 46, yy, s, 19)
text(x1 + w1 / 2, BOT - 22, "모든 교차로가 같은 항목", 18, C["obs"], 700, "middle")

# ③ 공유 신경망 --------------------------------------------------------
x2, w2 = 940, 400
box(x2, TOP, w2, BOT - TOP, C["net_bg"], C["net"], sw=3.5)
badge(x2 + 34, TOP + 38, "3", C["net"])
text(x2 + 64, TOP + 46, "공유 PPO 신경망 1개", 28, C["net"], 800)
text(x2 + 30, TOP + 86, "12곳이 같은 신경망으로 판단", 19, C["sub"])
# 층
layers = [
    (x2 + 60, 6, "입력"),
    (x2 + 150, 5, "64"),
    (x2 + 240, 5, "64"),
]
ytop, ybot = TOP + 150, TOP + 385
pos = []
for lx, n, lab in layers:
    ys = [ytop + (ybot - ytop) * (i + 0.5) / n for i in range(n)]
    pos.append((lx, ys))
# 출력: 행위자 4, 평가자 1
ox = x2 + 330
act_ys = [ytop + 8 + i * 42 for i in range(4)]
cri_y = ybot - 20
for (ax, ays), (bx, bys) in zip(pos, pos[1:]):
    for ya in ays:
        for yb in bys:
            a(f'<line x1="{ax}" y1="{ya}" x2="{bx}" y2="{yb}" stroke="#9db4ec" stroke-width="1.2"/>')
lx, lys = pos[-1]
for ya in lys:
    for yb in act_ys + [cri_y]:
        a(f'<line x1="{lx}" y1="{ya}" x2="{ox}" y2="{yb}" stroke="#9db4ec" stroke-width="1.2"/>')
for lx, ys in pos:
    for yy in ys:
        a(f'<circle cx="{lx}" cy="{yy}" r="11" fill="#fff" stroke="{C["net"]}" stroke-width="2.5"/>')
for yy in act_ys:
    a(f'<circle cx="{ox}" cy="{yy}" r="12" fill="{C["net"]}"/>')
a(f'<circle cx="{ox}" cy="{cri_y}" r="12" fill="#fff" stroke="{C["net"]}" stroke-width="3"/>')
for lx, n, lab in layers:
    text(lx, ybot + 36, lab, 18, C["net"], 700, "middle")
text(ox - 20, act_ys[0] - 22, "행위자", 18, C["net"], 800, "start")
text(ox - 20, cri_y + 40, "평가자", 18, C["net"], 800, "start")
text(x2 + 30, BOT - 60, "행위자: 다음 녹색 후보 4개의 점수", 18, C["ink"])
text(x2 + 30, BOT - 28, "평가자: 지금 상황이 얼마나 좋은지", 18, C["ink"])

# ④ 안전 규칙 + 신호 ------------------------------------------------------
x3, w3 = 1400, 360
box(x3, TOP, w3, BOT - TOP, C["rule_bg"], C["rule"])
badge(x3 + 34, TOP + 38, "4", C["rule"])
text(x3 + 64, TOP + 46, "안전 규칙 → 신호", 28, C["rule"], 800)
text(x3 + 30, TOP + 86, "신경망은 허용된 녹색 안에서만", 19, C["sub"])
text(x3 + 30, TOP + 112, "다음 신호를 고른다", 19, C["sub"])
rules = [
    ("최소 녹색 시간", "보장"),
    ("보행자 건널 시간", "보장"),
    ("전적색(정리 시간)", "자동 삽입"),
]
for i, (r1, r2) in enumerate(rules):
    yy = TOP + 150 + i * 92
    box(x3 + 30, yy, w3 - 60, 74, "#ffffff", C["rule"], 12, 2)
    text(x3 + 52, yy + 33, r1, 20, C["ink"], 700)
    text(x3 + 52, yy + 60, r2, 17, C["sub"])
# 신호등 아이콘
sx, sy = x3 + w3 / 2, TOP + 418
box(sx - 92, sy, 184, 56, C["ink"], C["ink"], 28, 0)
for i, col in enumerate(["#4b5563", "#4b5563", "#22c55e"]):
    a(f'<circle cx="{sx - 54 + i * 54}" cy="{sy + 28}" r="17" fill="{col}"/>')
text(x3 + w3 / 2, BOT - 16, "다음 녹색 켜기", 21, C["rule"], 800, "middle")

# 주 흐름 화살표 ---------------------------------------------------------
my = TOP + 300
arrow(f"M{x0 + w0 + 4},{my} L{x1 - 12},{my}", C["sumo"])
text((x0 + w0 + x1) / 2, my - 16, "상태", 18, C["sumo"], 700, "middle")
arrow(f"M{x1 + w1 + 4},{my} L{x2 - 12},{my}", C["obs"])
text((x1 + w1 + x2) / 2, my - 16, "68칸", 18, C["obs"], 700, "middle")
arrow(f"M{x2 + w2 + 4},{my} L{x3 - 12},{my}", C["net"])
text((x2 + w2 + x3) / 2, my - 16, "선택", 18, C["net"], 700, "middle")
# 되돌아가기
ry = BOT + 40
arrow(f"M{x3 + w3 / 2},{BOT + 4} L{x3 + w3 / 2},{ry} L{x0 + w0 / 2},{ry} L{x0 + w0 / 2},{BOT + 14}", C["rule"], 4.5)
box(820, ry - 22, 420, 44, "#ffffff", "#ffffff", 8, 0)
text(1030, ry + 8, "신호가 바뀌면 차 흐름이 바뀌고, 다시 ①로", 19, C["rule"], 700, "middle")

# 학습 띠 ---------------------------------------------------------------
LT = 760
box(40, LT, 1720, 250, C["learn_bg"], C["learn"], dash="10 7")
text(70, LT + 46, "학습 (시뮬레이션 안에서만)", 28, C["learn"], 800)
text(70, LT + 80, "실제 운영 때는 학습 없이 ③ 신경망만 사용", 19, C["sub"])
steps = [
    ("보상", ["교차로마다 자기 지연이", "줄면 +, 늘면 −"]),
    ("경험 모으기", ["12곳의 판단을", "한 묶음으로 (8판마다)"]),
    ("PPO 갱신", ["행위자·평가자를", "조금씩 함께 고침"]),
]
bx, bw, by, bh, gap = 520, 300, LT + 32, 150, 70
for i, (t, lines) in enumerate(steps):
    xx = bx + i * (bw + gap)
    box(xx, by, bw, bh, "#ffffff", C["learn"], 14, 2.5)
    text(xx + bw / 2, by + 44, t, 24, C["learn"], 800, "middle")
    for j, s in enumerate(lines):
        text(xx + bw / 2, by + 86 + j * 30, s, 19, C["ink"], 400, "middle")
    if i < 2:
        arrow(f"M{xx + bw + 8},{by + bh / 2} L{xx + bw + gap - 12},{by + bh / 2}", C["learn"], 4.5)
# 학습 → 신경망
lx_end = bx + 2 * (bw + gap) + bw
arrow(f"M{lx_end + 8},{by + bh / 2} L{lx_end + 80},{by + bh / 2} L{lx_end + 80},{LT - 52} "
      f"L{x2 + w2 - 60},{LT - 52} L{x2 + w2 - 60},{BOT + 12}", C["learn"], 4.5, dash="2 10")
# 보상 근거
text(70, LT + 150, "보상 = −(그 교차로 구간의", 18, C["ink"])
text(70, LT + 178, "시간 손실 증가 + 진입 대기 차)", 18, C["ink"])
text(70, LT + 214, "같은 규칙을 12곳 모두에 적용", 18, C["learn"], 700)

# 각주
text(40, H - 36, "* 최종 평가 모델은 68칸에 교차로 구분 12칸을 더해 사용했다. 새 교차로 시험은 구분 칸 없이 같은 68칸으로 붙였다.",
     17, C["sub"])
text(40, H - 10, "* 결과는 모두 SUMO 시뮬레이션 기준이며 실제 도로 성능을 뜻하지 않는다.", 17, C["sub"])

a("</svg>")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out))
