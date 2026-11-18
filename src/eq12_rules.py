"""EQ12 운영 규칙 만들기 — 12곳에 석천사거리와 같은 정의의 규칙을 계산한다(지문 밖, 계산만, 시뮬레이션 없음).

왜: EQ12(12곳 모두 같은 입력 항목·같은 행동 '다음 신호 고르기', 진행 기록 332절)에서 이웃 11곳도 신호 순서를 바꾼다.
석천사거리 규칙(focused_rl.SignalConstraints, v6 잠금)과 같은 정의를 곳마다 그 곳의 지도·실제 신호로 계산한다.

석천사거리 규칙(v6)과 이 파일의 대응:
1. 녹색 4개: 실제 운영 신호의 녹색 상태(석천은 focused_scenario.signal_greens() 순서, 이웃은 실제 순환 순서).
2. 보행 횡단: 석천은 '길주로 횡단'(석천로 직진이 열어 줌)·'석천로 횡단'(길주로 직진). 일반화 = 다리(leg)마다 횡단보도 하나,
   그 다리를 쓰는 우선 녹색(G) 이동이 하나도 없는 현시가 그 횡단보도를 열어 준다. 횡단 길이 = 그 다리 진입 + 진출 차로 폭 합.
3. 최소 녹색 = max(15, 열어 주는 횡단보도마다 7 + ceil(길이 ÷ 1.0 m/s)).
4. 보행 최대 대기 = 실제 운영 신호(19일)에서 그 횡단보도가 닫혔다가 다시 열릴 때까지 걸린 시간의 99% 값을 5초 단위로 올림.
   석천은 '같은 직진 현시가 끝나고 다시 켜질 때까지'였다. 다리 둘을 같은 현시가 열면 석천처럼 한 횡단보도로 묶는다.
5. 최대 녹색 120초, 황색 4초, 판단 간격 5초(석천과 같음).
6. 차량 최대 누적 대기(석천 165초)는 실제 운영 고정신호를 돌린 판의 차량별 누적 대기 99%라 시뮬레이션이 필요하다(3단계에서 잼).
7. 전환 전적색(석천 pet1): 석천은 판에서 잰 통과 후 간격(PET)으로 정했다. 이웃은 순서를 바꾼 판이 아직 없으므로
   먼저 지도 모양으로 계산한다(아래 intergreen). 석천에 같은 계산을 해 pet1과 견준다. 판에서 재는 PET는 3단계에서 한다.

전환 계산(통과 후 간격 = 시작하는 녹색 첫 차가 겹치는 곳에 닿은 시각 − 끝나는 녹색 마지막 차 뒤끝이 그곳을 빠져나간 시각):
- 끝나는 연결: i에서 G·g이고 j에서 G·g가 아님. 시작하는 연결: i에서 G·g가 아니고 j에서 G·g. 계속 녹색인 연결은 뺀다.
- 두 연결의 교차로 안 길(내부 차로 모양)이 GAP_M 안으로 다가오면 겹친다고 본다(교차·합류·스침 모두).
- 마지막 차는 황색이 끝나는 순간 정지선을 지나고(가장 늦은 경우), 속도 v_clear로 겹치는 곳 끝 + 차 길이까지 간다.
- 첫 차는 녹색이 켜지는 순간 정지선에서 속도 v_enter로 들어온다(가장 이른 경우: 멈추지 않고 들어옴).
- 필요한 전적색 R = max(0, ceil(기준 + (빠져나갈 거리 + 차 길이) ÷ v_clear − 닿을 거리 ÷ v_enter)).
값은 설계값이고(아래 DESIGN), 석천 pet1과 견준 결과를 함께 보고한다.

사용: .venv/bin/python src/eq12_rules.py --out results/explore/eq12_20261118/safety
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import focused_data as fd  # noqa: E402
import focused_rl as frl  # noqa: E402
import focused_scenario as fs  # noqa: E402
import network_map as nm  # noqa: E402
import network_signals as ns  # noqa: E402

TARGET = "204820"
TLS = ["201292", "201293", "201300", "201301", "201305", "201306", "201329", "201330", "204820", "204822", "204920",
       "cluster_204796_205202"]
DATES = sorted(p.name for p in (fd.PROJECT / "data/raw/signals").iterdir() if p.is_dir())
VEHICLE_MIN_GREEN = frl.VEHICLE_MIN_GREEN        # 15
WALK_START_S = frl.WALK_START_S                  # 7
WALK_SPEED_MPS = frl.WALK_SPEED_MPS              # 1.0
MAX_GREEN_S = 120
YELLOW_S = 4
DECISION_S = 5
LEG_ANGLE_DEG = 40.0
# 전환 계산 설계값(예시가 아니라 이 계산에 쓴 값; 석천 pet1과 견줘 보고한다).
DESIGN = {
    "gap_m": 2.5,              # 두 길의 중심선이 이 거리 안이면 겹침(차 폭 약 2.5 m)
    "threshold_s": 1.0,        # pet1과 같은 기준
    "length_m": 12.0,          # 끝나는 녹색 마지막 차: 버스·트럭 길이
    "v_clear_mps": {"s": 10.0, "l": 7.0, "r": 7.0, "t": 5.0, "L": 7.0, "R": 7.0},   # 빠져나가는 속도(직진 10, 회전 7)
    "v_enter_mps": {"s": 11.1, "l": 8.3, "r": 8.3, "t": 5.0, "L": 8.3, "R": 8.3},   # 들어오는 속도(멈추지 않고 들어옴)
}


# ----------------------------------------------------------------------------- 지도
class Net:
    def __init__(self, path: Path):
        root = ET.parse(path).getroot()
        self.lanes = {}       # lane id → (shape np.array, width, edge id)
        self.edges = {}       # edge id → {"from","to","lanes":[ids], "function"}
        for e in root.iter("edge"):
            lanes = []
            for ln in e.iter("lane"):
                pts = np.array([[float(v) for v in p.split(",")[:2]] for p in ln.get("shape").split()])
                self.lanes[ln.get("id")] = (pts, float(ln.get("width", 3.2)), e.get("id"))
                lanes.append(ln.get("id"))
            self.edges[e.get("id")] = {"from": e.get("from"), "to": e.get("to"), "lanes": lanes, "function": e.get("function")}
        self.conns = defaultdict(list)    # (from edge, fromLane) → [conn attrs]
        self.tl_links = defaultdict(dict)  # tls → linkIndex → attrs
        for c in root.iter("connection"):
            a = dict(c.attrib)
            self.conns[(a["from"], a["fromLane"])].append(a)
            if "tl" in a:
                self.tl_links[a["tl"]][int(a["linkIndex"])] = a

    def internal_path(self, link: dict) -> np.ndarray:
        """정지선(진입 차로 끝)부터 진출 차로 시작까지의 교차로 안 길(내부 차로를 이어 붙임)."""
        pts = [self.lanes[f"{link['from']}_{link['fromLane']}"][0][-1:]]
        via = link.get("via")
        seen = 0
        while via:
            shape = self.lanes[via][0]
            pts.append(shape)
            edge, idx = via.rsplit("_", 1)
            nxt = [c for c in self.conns[(edge, idx)] if c["to"] == link["to"] and c["toLane"] == link["toLane"]] or self.conns[(edge, idx)]
            via = nxt[0].get("via") if nxt else None
            seen += 1
            if seen > 5:
                raise ValueError(f"내부 차로가 너무 깁니다: {link}")
        pts.append(self.lanes[f"{link['to']}_{link['toLane']}"][0][:1])
        path = np.vstack(pts)
        keep = [0] + [k for k in range(1, len(path)) if np.linalg.norm(path[k] - path[k - 1]) > 1e-6]
        return path[keep]


def _resample(path: np.ndarray, step: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, s[-1] + 1e-9, step)
    if grid[-1] < s[-1]:
        grid = np.append(grid, s[-1])
    xy = np.column_stack([np.interp(grid, s, path[:, 0]), np.interp(grid, s, path[:, 1])])
    return grid, xy


def conflict(pa: np.ndarray, pb: np.ndarray, gap: float) -> tuple[float, float] | None:
    """두 길이 gap 안으로 다가오는 구간. (a가 그 구간을 빠져나가는 거리, b가 그 구간에 닿는 거리) 또는 None."""
    sa, xa = _resample(pa)
    sb, xb = _resample(pb)
    d = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
    close = d < gap
    if not close.any():
        return None
    ia = np.where(close.any(axis=1))[0]
    ib = np.where(close.any(axis=0))[0]
    return float(sa[ia.max()]), float(sb[ib.min()])


def bearing(v: np.ndarray) -> float:
    return math.degrees(math.atan2(v[1], v[0])) % 360


def legs_of(net: Net, tls: str) -> tuple[dict, dict]:
    """다리(같은 방향의 진입·진출 도로 묶음). 반환: 다리 이름 → {in, out, bearing}, 연결 → (진입 다리, 진출 다리)."""
    links = net.tl_links[tls]
    ins = sorted({a["from"] for a in links.values()})
    outs = sorted({a["to"] for a in links.values()})
    items = []
    for e in ins:
        shape = net.lanes[net.edges[e]["lanes"][0]][0]
        items.append(("in", e, bearing(shape[-2] - shape[-1])))     # 교차로에서 바깥쪽
    for e in outs:
        shape = net.lanes[net.edges[e]["lanes"][0]][0]
        items.append(("out", e, bearing(shape[1] - shape[0])))
    groups: list[dict] = []
    for kind, e, b in sorted(items, key=lambda x: x[2]):
        for g in groups:
            if min(abs(b - g["bearing"]), 360 - abs(b - g["bearing"])) < LEG_ANGLE_DEG:
                g[kind].append(e)
                g["bs"].append(b)
                g["bearing"] = statistics.fmean(g["bs"])
                break
        else:
            groups.append({"in": [e] if kind == "in" else [], "out": [e] if kind == "out" else [], "bs": [b], "bearing": b})
    legs = {}
    for g in sorted(groups, key=lambda g: g["bearing"]):
        name = f"leg{int(round(g['bearing'])) :03d}"
        legs[name] = {"in": g["in"], "out": g["out"], "bearing": round(g["bearing"], 1)}
    where = {}
    for name, g in legs.items():
        for e in g["in"]:
            where[("in", e)] = name
        for e in g["out"]:
            where[("out", e)] = name
    link_legs = {i: (where[("in", a["from"])], where[("out", a["to"])]) for i, a in links.items()}
    return legs, link_legs


def _width_sum(net: Net, leg: dict) -> float:
    w = lambda e: sum(net.lanes[l][1] for l in net.edges[e]["lanes"])  # noqa: E731
    return max([w(e) for e in leg["in"]] or [0.0]) + max([w(e) for e in leg["out"]] or [0.0])


# ----------------------------------------------------------------------------- 신호
def greens_and_states(tls: str, dates: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """녹색 4개(순서 고정)와 날짜별 1초 상태."""
    per_day, total = {}, Counter()
    for d in dates:
        progs, _ = ns.day_programs(d)
        sec = [s for dur, s in progs[tls] for _ in range(dur)]
        per_day[d] = sec
        for s in sec:
            if "y" not in s and any(c in "G" for c in s):
                total[s] += 1
    if tls == TARGET:
        greens = fs.signal_greens()
    else:
        top = [s for s, n in total.most_common(4)]
        # 실제 순환 순서(가장 긴 녹색부터)
        seq = [s for s in per_day[dates[0]] if s in top]
        order = [seq[0]]
        for s in seq:
            if s != order[-1] and s not in order:
                order.append(s)
            if len(order) == 4:
                break
        start = max(order, key=lambda s: total[s])
        k = order.index(start)
        greens = order[k:] + order[:k]
    share = sum(total[g] for g in greens) / max(1, sum(total.values()))
    if share < 0.99:
        raise ValueError(f"{tls}: 녹색 4개가 녹색 시간의 {share:.3f}뿐입니다.")
    return greens, per_day


def serving_phases(greens: list[str], legs: dict, link_legs: dict) -> dict[str, list[int]]:
    """다리(횡단보도)마다 열어 주는 현시: 그 다리를 쓰는 우선 녹색(G) 연결이 없는 현시."""
    out = {}
    for name in legs:
        out[name] = [k for k, g in enumerate(greens)
                     if not any(g[i] == "G" and name in link_legs[i] for i in link_legs)]
    return out


def crosswalks(serving: dict[str, list[int]], lengths: dict[str, float]) -> dict[str, dict]:
    """같은 현시들이 열어 주는 다리를 한 횡단보도로 묶는다(석천 '길주로 횡단'은 동·서 다리 둘)."""
    groups = defaultdict(list)
    for leg, ph in serving.items():
        groups[tuple(ph)].append(leg)
    out = {}
    for ph, members in sorted(groups.items()):
        name = "+".join(sorted(members))
        out[name] = {"legs": sorted(members), "phases": list(ph), "length_m": round(max(lengths[m] for m in members), 2)}
    return out


def max_waits(per_day: dict[str, list[str]], greens: list[str], cw: dict[str, dict]) -> dict[str, dict]:
    """실제 운영 19일에서 횡단보도가 닫혔다가 다시 열릴 때까지(열어 주는 현시 중 하나가 켜질 때까지) 걸린 시간."""
    out = {}
    for name, c in cw.items():
        states = {greens[k] for k in c["phases"]}
        gaps = []
        for d, sec in per_day.items():
            red = 0
            seen = False
            for s in sec:
                if s in states:
                    if red and seen:
                        gaps.append(red)
                    red = 0
                    seen = True
                else:
                    red += 1 if seen else 0
        if not gaps:
            out[name] = {"p99_s": None, "max_wait_s": None, "n": 0}
            continue
        p99 = float(np.percentile(gaps, 99))
        out[name] = {"p99_s": round(p99, 1), "max_wait_s": int(5 * math.ceil(p99 / 5)), "n": len(gaps), "max_s": max(gaps)}
    return out


# ----------------------------------------------------------------------------- 전환
def intergreen(net: Net, tls: str, greens: list[str]) -> dict[str, dict]:
    links = net.tl_links[tls]
    paths = {i: net.internal_path(a) for i, a in links.items()}
    dirs = {i: a.get("dir", "s") for i, a in links.items()}
    out = {}
    n = len(greens)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            gi, gj = greens[i], greens[j]
            ending = [l for l in links if gi[l] in "Gg" and gj[l] not in "Gg"]
            starting = [l for l in links if gi[l] not in "Gg" and gj[l] in "Gg"]
            worst = None
            for e in ending:
                for s in starting:
                    if links[e]["from"] == links[s]["from"] and links[e]["fromLane"] == links[s]["fromLane"]:
                        continue   # 같은 차로에서 갈라짐: 같은 줄이라 앞차를 지나쳐 들어올 수 없다
                    c = conflict(paths[e], paths[s], DESIGN["gap_m"])
                    if c is None:
                        continue
                    exit_e, enter_s = c
                    need = DESIGN["threshold_s"] + (exit_e + DESIGN["length_m"]) / DESIGN["v_clear_mps"].get(dirs[e], 7.0) \
                        - enter_s / DESIGN["v_enter_mps"].get(dirs[s], 8.3)
                    if worst is None or need > worst["need_s"]:
                        worst = {"need_s": round(need, 2), "ending": e, "starting": s, "ending_dir": dirs[e], "starting_dir": dirs[s],
                                 "exit_m": round(exit_e, 1), "enter_m": round(enter_s, 1)}
            rec = {"ending_links": ending, "starting_links": starting}
            if worst is None:
                rec.update(all_red_s=0, worst=None)
            else:
                rec.update(all_red_s=max(0, math.ceil(worst["need_s"] - 1e-9)), worst=worst)
            out[f"{i}>{j}"] = rec
    return out


def actual_green_runs(per_day: dict[str, list[str]], greens: list[str]) -> list[dict]:
    """실제 운영 녹색 길이(현시별). 날마다 처음·끝 녹색은 잘렸을 수 있어 뺀다."""
    runs = [[] for _ in greens]
    for sec in per_day.values():
        day = []                      # (현시, 길이)
        cur, n = None, 0
        for s in sec:
            k = greens.index(s) if s in greens else None
            if k is not None and k == cur:
                n += 1
                continue
            if cur is not None:
                day.append((cur, n))
            cur, n = k, 1
        if cur is not None:
            day.append((cur, n))
        for k, n in day[1:-1]:
            runs[k].append(n)
    out = []
    for r in runs:
        out.append({"n": len(r), "p10_s": float(np.percentile(r, 10)) if r else None, "median_s": float(np.median(r)) if r else None,
                    "p90_s": float(np.percentile(r, 90)) if r else None, "min_s": min(r) if r else None, "durations": r})
    return out


def actual_transitions(per_day: dict[str, list[str]], greens: list[str]) -> Counter:
    c = Counter()
    for sec in per_day.values():
        prev = None
        for s in sec:
            if s in greens:
                k = greens.index(s)
                if prev is not None and prev != k:
                    c[f"{prev}>{k}"] += 1
                prev = k
    return c


def build(out_dir: Path, dates: list[str]) -> dict:
    net_path = nm.network_12()
    net = Net(net_path)
    report = {"experiment": "EQ12", "network": net_path.name, "dates": dates, "design": DESIGN,
              "common": {"vehicle_min_green_s": VEHICLE_MIN_GREEN, "walk_start_s": WALK_START_S, "walk_speed_mps": WALK_SPEED_MPS,
                         "max_green_s": MAX_GREEN_S, "yellow_s": YELLOW_S, "decision_s": DECISION_S},
              "tls": {}}
    for tls in TLS:
        greens, per_day = greens_and_states(tls, dates)
        legs, link_legs = legs_of(net, tls)
        lengths = {name: round(_width_sum(net, g), 2) for name, g in legs.items()}
        serving = serving_phases(greens, legs, link_legs)
        cw = crosswalks({k: v for k, v in serving.items() if v}, lengths)
        unserved = [k for k, v in serving.items() if not v]
        waits = max_waits(per_day, greens, cw)
        phase_min = [max([VEHICLE_MIN_GREEN] + [WALK_START_S + math.ceil(c["length_m"] / WALK_SPEED_MPS)
                                                 for c in cw.values() if k in c["phases"]]) for k in range(len(greens))]
        actual = actual_transitions(per_day, greens)
        runs = actual_green_runs(per_day, greens)
        for k, r in enumerate(runs):
            d = r.pop("durations")
            r["below_rule_min"] = round(sum(x < phase_min[k] for x in d) / max(1, len(d)), 3)
        report["tls"][tls] = {"greens": greens, "legs": legs, "crossing_length_m": lengths, "serving": serving,
                              "crosswalks": {n: {**c, **waits[n]} for n, c in cw.items()}, "unserved_legs": unserved,
                              "phase_min_s": phase_min, "actual_green_s": runs, "actual_transitions": dict(actual),
                              "intergreen": intergreen(net, tls, greens)}
    # 석천: 잠근 규칙과 견주기
    t = report["tls"][TARGET]
    rules = json.loads((fd.PROJECT / "config/transition_rules.json").read_text())
    pet1 = rules["rule_sets"]["pet1"]
    t["locked"] = {"phase_min_s": frl.phase_rules(fs.signal_greens())[0], "crosswalk_min_green": frl.CROSSWALK_MIN_GREEN,
                   "crosswalk_max_wait": {n: c["max_wait"] for n, c in frl.CROSSWALKS.items()},
                   "pet1_all_red": pet1, "smallest_pet_s": rules["evidence"]["smallest_pet_s"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rules.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dates", nargs="*", default=None)
    args = ap.parse_args()
    rep = build(Path(args.out), args.dates or DATES)
    for tls, r in rep["tls"].items():
        ar = {k: v["all_red_s"] for k, v in r["intergreen"].items()}
        print(f"{tls}: 최소 녹색 {r['phase_min_s']} | 횡단 {[(n, c['phases'], c['length_m'], c.get('max_wait_s')) for n, c in r['crosswalks'].items()]} "
              f"| 안 열림 {r['unserved_legs']} | 전적색 {ar}")


if __name__ == "__main__":
    main()
