"""포스터용 공유 PPO 구조도(SVG).

위: 공유 PPO 기술 설명 상자, 아래: 상자 바닥에서 12개 교차로(도로 그림)로 내려가는 화살표.
사용: python3 make_ppo_diagram.py <출력.svg>
값의 근거: config/eq12_p2_v1.json, src/eq12_ppo.py, PROJECT_PROGRESS.md 340·351·354절.
"""
import sys

W, H = 1800, 1150
F = "Apple SD Gothic Neo, AppleSDGothicNeo, sans-serif"
INK, SUB = "#1f2933", "#52606d"
NET, NET_BG, NET_LT = "#1d4ed8", "#eef3fe", "#c7d6fb"
ACC = {"in": "#0f766e", "nn": "#1d4ed8", "act": "#b45309", "rw": "#be123c", "lr": "#15803d"}

out = []
a = out.append


def text(x, y, s, size=20, color=INK, weight=400, anchor="start", opacity=1.0):
    op = f' opacity="{opacity}"' if opacity < 1 else ""
    a(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" font-weight="{weight}" '
      f'fill="{color}" text-anchor="{anchor}"{op}>{s}</text>')


def rect(x, y, w, h, fill, stroke="none", r=12, sw=2, dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' opacity="{opacity}"' if opacity < 1 else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
      f'stroke-width="{sw}"{d}{op}/>')


def arrow(x1, y1, x2, y2, color, sw=4, dash=None, mk="ah"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" '
      f'stroke-linecap="round"{d} marker-end="url(#{mk})"/>')


def heading(x, y, n, t, color):
    a(f'<circle cx="{x + 16}" cy="{y - 8}" r="16" fill="{color}"/>')
    text(x + 16, y - 1, n, 19, "#fff", 700, "middle")
    text(x + 42, y, t, 23, color, 800)


def bullet(x, y, s, color, size=18):
    a(f'<circle cx="{x}" cy="{y - 6}" r="4" fill="{color}"/>')
    text(x + 14, y, s, size)


def layer_row(x, y, labels, color, fills):
    """[80] → [64] → [64] → [출력] 블록 한 줄."""
    bw, bh, gap = 92, 46, 34
    for i, (lab, fill) in enumerate(zip(labels, fills)):
        xx = x + i * (bw + gap)
        rect(xx, y, bw, bh, fill, color, 10, 2)
        text(xx + bw / 2, y + 30, lab, 18, color if fill == "#fff" else "#fff", 800, "middle")
        if i < len(labels) - 1:
            arrow(xx + bw + 4, y + bh / 2, xx + bw + gap - 6, y + bh / 2, color, 3, mk="ahs")


def intersection(cx, cy, s=112, ghost=False):
    """위에서 본 네거리 그림."""
    op = 0.45 if ghost else 1.0
    g = f'<g opacity="{op}">' if ghost else "<g>"
    a(g)
    half, rw = s / 2, 38
    rect(cx - half, cy - half, s, s, "#dbe7d3", r=14)
    rect(cx - half, cy - rw / 2, s, rw, "#4b5563", r=0)
    rect(cx - rw / 2, cy - half, rw, s, "#4b5563", r=0)
    # 가운데 선(노랑)
    for x1, y1, x2, y2 in [(cx - half, cy, cx - rw / 2 - 11, cy), (cx + rw / 2 + 11, cy, cx + half, cy),
                           (cx, cy - half, cx, cy - rw / 2 - 11), (cx, cy + rw / 2 + 11, cx, cy + half)]:
        a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#facc15" stroke-width="2"/>')
    # 횡단보도
    for i in range(5):
        o = -rw / 2 + 3 + i * 7
        rect(cx - rw / 2 - 10, cy + o, 7, 4, "#fff", r=0)
        rect(cx + rw / 2 + 3, cy + o, 7, 4, "#fff", r=0)
        rect(cx + o, cy - rw / 2 - 10, 4, 7, "#fff", r=0)
        rect(cx + o, cy + rw / 2 + 3, 4, 7, "#fff", r=0)
    # 차
    cars = [(cx - half + 6, cy + 4, 13, 7, "#60a5fa"), (cx - half + 23, cy + 4, 13, 7, "#f87171"),
            (cx + half - 19, cy - 11, 13, 7, "#fbbf24"),
            (cx + 4, cy + half - 19, 7, 13, "#a78bfa"), (cx - 11, cy - half + 6, 7, 13, "#34d399")]
    for x, y, w, h, c in cars:
        rect(x, y, w, h, c, r=2)
    # 신호등
    sx, sy = cx + rw / 2 + 9, cy - rw / 2 - 25
    rect(sx, sy, 15, 25, "#111827", r=4)
    a(f'<circle cx="{sx + 7.5}" cy="{sy + 7}" r="3.6" fill="#4b5563"/>')
    a(f'<circle cx="{sx + 7.5}" cy="{sy + 17.5}" r="3.6" fill="#22c55e"/>')
    a("</g>")
    if ghost:
        rect(cx - half - 4, cy - half - 4, s + 8, s + 8, "none", NET, 16, 2.5, "7 6")


a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a("<defs>")
a(f'<marker id="ah" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto">'
  f'<path d="M0,0 L10,5 L0,10 z" fill="{NET}"/></marker>')
for k, c in ACC.items():
    pass
a('<marker id="ahs" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto">'
  '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>')
a("</defs>")
a(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# 제목
text(40, 60, "12개 교차로가 함께 쓰는 공유 PPO 신호 제어", 40, INK, 800)
text(40, 98, "SUMO 시뮬레이션 · AI Hub 교통량 기준", 21, SUB)

# 큰 상자 ------------------------------------------------------------------
BX, BY, BW, BH = 40, 128, 1720, 640
rect(BX, BY, BW, BH, NET_BG, NET, 22, 4)
a(f'<path d="M{BX},{BY + 70} V{BY + 22} Q{BX},{BY} {BX + 22},{BY} H{BX + BW - 22} '
  f'Q{BX + BW},{BY} {BX + BW},{BY + 22} V{BY + 70} Z" fill="{NET}"/>')
text(BX + 30, BY + 47, "공유 PPO 신경망 1개", 30, "#fff", 800)
text(BX + 330, BY + 46, "12개 교차로가 같은 신경망으로 각자 다음 녹색을 고른다 · 실제 운영 때는 학습 없이 이 신경망만 사용",
     19, "#dbe5ff")

PT, PB = BY + 92, BY + 470   # 위쪽 판 세로 범위
# ① 입력
x, w = BX + 26, 520
rect(x, PT, w, PB - PT, "#fff", "#c9d5ee", 14, 1.5)
heading(x + 18, PT + 42, "1", "입력 · 교차로마다 같은 항목", ACC["in"])
yy = PT + 84
text(x + 22, yy, "교차로 상태 68칸", 20, ACC["in"], 800)
rows = ["진입로 4개 × 12칸: 좌·직·우별 차 수와 멈춘 차,",
        "    정지선까지 거리, 진입 대기, 오래 기다린 차",
        "녹색 후보 4개 × 3칸",
        "지금 녹색 경과 시간 · 최소 녹색 충족 여부",
        "진입로별 보행 여유 · 시각"]
for i, s in enumerate(rows):
    if s.startswith("    "):
        text(x + 44, yy + 34 + i * 32, s.strip(), 18)
    else:
        bullet(x + 30, yy + 34 + i * 32, s, ACC["in"])
yy2 = yy + 34 + len(rows) * 32 + 14
text(x + 22, yy2, "+ 교차로 구분 12칸 = 80칸", 20, ACC["in"], 800)
text(x + 22, yy2 + 32, "모든 칸은 고정 평균·표준편차로 표준화", 17, SUB)

# ② 신경망
x2, w2 = x + w + 20, 560
rect(x2, PT, w2, PB - PT, "#fff", "#c9d5ee", 14, 1.5)
heading(x2 + 18, PT + 42, "2", "신경망 · 행위자와 평가자를 따로", ACC["nn"])
text(x2 + 24, PT + 92, "행위자 (정책)", 20, ACC["nn"], 800)
text(x2 + 160, PT + 92, "ReLU", 17, SUB)
layer_row(x2 + 24, PT + 110, ["80", "64", "64", "녹색 4"], ACC["nn"], ["#fff", "#fff", "#fff", ACC["nn"]])
text(x2 + 24, PT + 190, "허용 안 된 녹색은 가리고 소프트맥스 → 녹색별 확률", 17, INK)
text(x2 + 24, PT + 248, "평가자 (가치)", 20, "#4338ca", 800)
text(x2 + 160, PT + 248, "tanh", 17, SUB)
layer_row(x2 + 24, PT + 266, ["80", "64", "64", "V(s)"], "#4338ca", ["#fff", "#fff", "#fff", "#4338ca"])
text(x2 + 24, PT + 346, "지금 상황에서 앞으로 받을 보상의 크기를 추정", 17, INK)

# ③ 행동·안전 ④ 보상
x3 = x2 + w2 + 20
w3 = BX + BW - 26 - x3
mid = PT + 222
rect(x3, PT, w3, mid - PT - 8, "#fff", "#c9d5ee", 14, 1.5)
heading(x3 + 18, PT + 42, "3", "행동과 안전 규칙", ACC["act"])
for i, s in enumerate(["판단: 녹색을 끝낼 수 있고 고를 녹색이 2개 이상일 때",
                       "행동: 허용된 녹색 중 다음 녹색 하나",
                       "규칙이 늘 보장: 최소 녹색 · 보행 시간 · 전적색"]):
    bullet(x3 + 30, PT + 86 + i * 38, s, ACC["act"], 17.5)
text(x3 + 44, PT + 196, "학습 때는 확률로 뽑고, 실행 때는 가장 높은 녹색", 16.5, SUB)
rect(x3, mid, w3, PB - mid, "#fff", "#c9d5ee", 14, 1.5)
heading(x3 + 18, mid + 42, "4", "보상 · 교차로마다 따로", ACC["rw"])
rect(x3 + 24, mid + 62, w3 - 48, 50, "#fff1f2", "#fecdd3", 10, 1.5)
text(x3 + w3 / 2, mid + 95, "r = −(시간 손실 증가 + 진입 대기 차) ÷ 1,000", 19, ACC["rw"], 800, "middle")
text(x3 + 24, mid + 140, "1초마다 그 교차로 구간에서 계산, 지연이 줄수록 큼", 16.5, SUB)

# ⑤ PPO 학습 띠
LT, LB = PB + 16, BY + BH - 22
rect(BX + 26, LT, BW - 52, LB - LT, "#fff", "#bfe3c8", 14, 1.5)
heading(BX + 44, LT + 42, "5", "PPO 학습 · 시뮬레이션 안에서만", ACC["lr"])
chips = ["빈 신경망에서 시작", "12곳 판단을 한 묶음으로", "8판마다 갱신", "10에포크 · 배치 64",
         "학습률 3×10⁻⁴", "클리핑 0.2", "γ 0.99 · λ 0.95", "1,500판 학습"]
cx0, cy0 = BX + 50, LT + 62
xx = cx0
for c in chips:
    cw = 30 + len(c) * 14.2
    if xx + cw > BX + BW - 40:
        break
    rect(xx, cy0, cw, 40, "#eaf6ec", "#86c79a", 20, 1.5)
    text(xx + cw / 2, cy0 + 27, c, 17, "#14532d", 700, "middle")
    xx += cw + 12

# 화살표와 교차로 ------------------------------------------------------------
N = 13
left, right = BX + 70, BX + BW - 70
pitch = (right - left) / (N - 1)
IY = 920                      # 교차로 중심
for i in range(N):
    cx = left + i * pitch
    ghost = i == N - 1
    arrow(cx, BY + BH + 4, cx, IY - 70, NET, 4.5, "3 9" if ghost else None)
    intersection(cx, IY, 112, ghost)
    if ghost:
        text(cx, IY + 86, "+ 새 교차로", 18, NET, 800, "middle")
    else:
        text(cx, IY + 86, f"교차로 {i + 1}", 18, INK, 700, "middle")

text(W / 2, BY + BH + 46, "", 1)
text(W / 2, IY + 128, "같은 신경망이 12곳의 신호를 각각 결정한다 · 새 교차로는 같은 입력으로 연결한 뒤 짧은 추가 학습으로 적응",
     20, NET, 700, "middle")

text(40, H - 34, "* 새 교차로 시험은 교차로 구분 칸 없이 상태 68칸만 입력으로 썼다. 교차로 그림은 개념도이며 실제 배치와 다르다.", 16.5, SUB)
text(40, H - 10, "* 결과는 모두 SUMO 시뮬레이션 기준이며 실제 도로 성능을 뜻하지 않는다.", 16.5, SUB)

a("</svg>")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out))
