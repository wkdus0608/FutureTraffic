"""EQ12N13(추가 탐색) — 새 교차로 붙이기(사전 등록 14절, 364절).

지도에 신호가 없던 204817(201292에서 134 m, 석천사거리에서 168 m)에 신호를 새로 달고, 13절의 곳 구분 없는 PPO(EQ12UN, 68칸)가
다시 배우지 않고 그 곳을 다루는지 본다. 비교는 같은 지도·같은 수요에서:
  F13 = 13곳 모두 고정(12곳 보정 고정신호 + 새 곳 시간대별 고정 계획)
  H   = 12곳은 신경망, 새 곳은 고정 계획      C = 13곳 모두 신경망
주 질문은 새 곳 구간 지연의 C − H(네 신경망 × SUMO 난수 3 평균, 조각 짝 비교).

고정 파일(eq12_common·eq12_run·network_eval·network_rl·explore_joint2 등)은 고치지 않는다. 실행할 때만 바꿔 끼운다(install):
  신호 목록(ec.TLS + 204817), 지도(network_12 → 13곳 지도), 새 곳 규칙(규칙·전적색·최소 녹색·차량 대기), 새 곳 고정 계획(ns.day_programs),
  옆길 차(nr.window_routes에 더함), 도로망 지표를 원래 차·만든 차로 나눔(ej.network_metrics).

사용:
  .venv/bin/python src/eq12_new13.py build                      # 지도·규칙·고정 계획·설정(config/eq12_n13_v1.json)
  .venv/bin/python src/eq12_new13.py check --out <dir> --work <dir>
  .venv/bin/python src/eq12_new13.py run --models <Drive>/eq12_un/train --out <Drive>/eq12_n13 --work /content/eq12n --shard 0 --workers 8
  .venv/bin/python src/eq12_new13.py summary --root <eq12_n13> --out <dir>
"""
from __future__ import annotations

import argparse
import bisect
import contextlib
import functools
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_unseen as un  # noqa: E402

EXPERIMENT = "EQ12N13_V1"
NEW = "204817"
CONFIG = PROJECT / "config/eq12_n13_v1.json"
DIR = PROJECT / "results/explore/eq12_20261118/n13"
NET13 = DIR / "net13.net.xml"
SIDE_IN = ("477703393_01", "477703597_02")          # 옆길 A(204816 쪽 240 m), 옆길 B(204818 쪽 141 m)
MAIN_IN = ("477604739_02_01", "477706926_02_01")    # 큰길 두 방향(3차로)
MAIN_OUT = ("477604739_02_02", "477706926_02_02")
RESTORE_EDGES = ("477706911_01_01",)                # netconvert가 다시 그리면 지워지는 북쪽 연장(network_map 설명 287.1 m → 47.1 m)
DEMAND = {"side_share": 0.15, "side_split": {"l": 0.3, "s": 0.4, "r": 0.3}, "turn_share": 0.08, "turn_split": {"r": 0.5, "l": 0.5},
          "jitter_s": 60.0, "match_s": 900.0, "type": "passenger", "salt": "eq12n13"}
PLAN = {"saturation_vphpl": 1800.0, "target_saturation": 0.9, "cycle_max_s": 180, "lanes": {"main_through": 2, "main_left": 1, "side": 1}}
VEHICLE_WAIT_RULE = "12곳 차량 최대 누적 대기(config/eq12_vehicle_wait_v1.json)의 중앙값"
PREFIX = "n13_"
SEEDS = [42, 43, 44]
MODELS = ["unA42", "unA43", "unB42", "unB43"]
MODES = {"h": "새 곳은 고정 계획(신경망은 12곳)", "c": "13곳 모두 신경망"}
MARK = 1500
SHARDS = 4
CHECK = {"window": ["20220823", 17], "seed": 42, "seconds": 600}
CODE = ("src/eq12_common.py", "src/eq12_run.py", "src/eq12_ppo.py", "src/eq12_unseen.py", "src/eq12_rules.py", "src/network_eval.py", "src/network_rl.py",
        "src/network_signals.py", "src/network_map.py", "src/explore_joint2.py", "src/focused_sumo.py")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_json(path: Path, obj) -> None:
    pp._write_json(Path(path), obj)


# ----------------------------------------------------------------------------- 지도
def _netconvert() -> str:
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    return sumolib.checkBinary("netconvert")


def _heading(shape, at_end: bool) -> float:
    (x0, y0), (x1, y1) = (shape[-2], shape[-1]) if at_end else (shape[0], shape[1])
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def side_connections(net12: Path) -> list[dict]:
    """옆길 → 큰길 좌·우 연결 4개(지금 지도에는 옆길 직진만 있다). 오른쪽 = 진출 맨 오른쪽 차로, 왼쪽 = 맨 왼쪽 차로."""
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    net = sumolib.net.readNet(str(net12))
    out = []
    for si in SIDE_IN:
        h_in = _heading(net.getEdge(si).getShape(), True)
        for mo in MAIN_OUT:
            turn = (_heading(net.getEdge(mo).getShape(), False) - h_in + 540) % 360 - 180      # + = 오른쪽
            kind = "r" if turn > 0 else "l"
            if not 45 <= abs(turn) <= 135:
                raise ValueError(f"{si} → {mo}: 꺾는 각 {turn:.0f}도가 좌·우회전이 아닙니다")
            out.append({"from": si, "to": mo, "fromLane": "0", "toLane": "0" if kind == "r" else str(net.getEdge(mo).getLaneNumber() - 1),
                        "turn": kind, "angle_deg": round(turn)})
    return out


def _items(root: ET.Element, node: str) -> dict:
    """지도 비교용: 새 곳(node)의 교차로·안쪽 도로·신호 연결을 뺀 모든 요소."""
    out = {}
    for el in root:
        t, i = el.tag, el.get("id")
        if t == "edge":
            if el.get("function") == "internal" and i.startswith(f":{node}_"):
                continue
            out[("edge", i)] = ET.tostring(el)
        elif t == "junction":
            if i == node or i.startswith(f":{node}_"):
                continue
            out[("junction", i)] = ET.tostring(el)
        elif t == "connection":
            if el.get("from", "").startswith(f":{node}_") or el.get("via", "").startswith(f":{node}_") or el.get("tl") == node:
                continue
            out[("connection", el.get("from"), el.get("to"), el.get("fromLane"), el.get("toLane"))] = ET.tostring(el)
        elif t == "tlLogic":
            out[("tlLogic", i)] = ET.tostring(el)
        else:
            out[(t, i)] = ET.tostring(el)
    return out


def net_diff(net12: Path, net13: Path) -> dict:
    a, b = _items(ET.parse(net12).getroot(), NEW), _items(ET.parse(net13).getroot(), NEW)
    return {"only_net12": sorted(map(list, (k for k in a if k not in b))), "only_net13": sorted(map(list, (k for k in b if k not in a))),
            "changed": sorted(map(list, (k for k in a if k in b and a[k] != b[k])))}


def _edge_block(text: str, eid: str) -> str:
    m = re.search(rf'    <edge id="{re.escape(eid)}" .*?</edge>\n', text, re.S)
    if not m:
        raise ValueError(f"도로 {eid}가 지도에 없습니다")
    return m.group(0)


def build_net(net12: Path, out: Path) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    cons = side_connections(net12)
    con_file = out.parent / "n13.con.xml"
    root = ET.Element("connections")
    for c in cons:
        ET.SubElement(root, "connection", {k: c[k] for k in ("from", "to", "fromLane", "toLane")})
    ET.ElementTree(root).write(con_file, encoding="utf-8", xml_declaration=True)
    raw = out.parent / "net13_raw.net.xml"
    cmd = [_netconvert(), "-s", str(net12), "-x", str(con_file), "--tls.set", NEW, "-o", str(raw)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"netconvert 실패: {r.stderr[-1500:]}")
    t12, t13 = Path(net12).read_text(), raw.read_text()
    for eid in RESTORE_EDGES:
        t13 = t13.replace(_edge_block(t13, eid), _edge_block(t12, eid))
    out.write_text(t13)
    raw.unlink()
    diff = net_diff(net12, out)
    if diff["only_net12"] or diff["changed"] or diff["only_net13"] != [["tlLogic", NEW]]:
        raise SystemExit(f"새 곳 밖이 바뀌었습니다: {json.dumps(diff)[:800]}")
    return {"net12": Path(net12).name, "net12_sha256": _sha(net12), "net13_sha256": _sha(out), "side_connections": cons,
            "netconvert": " ".join(["netconvert", "-s", Path(net12).name, "-x", con_file.name, "--tls.set", NEW]), "restored_edges": list(RESTORE_EDGES),
            "diff": diff, "netconvert_warnings": [ln for ln in r.stderr.splitlines() if ln.startswith("Warning")]}


def tl_links(net: Path) -> dict[int, dict]:
    out = {}
    for c in ET.parse(net).getroot().iter("connection"):
        if c.get("tl") == NEW:
            out[int(c.get("linkIndex"))] = {k: c.get(k) for k in ("from", "to", "fromLane", "toLane", "dir", "via")}
    if sorted(out) != list(range(len(out))):
        raise ValueError("새 곳 연결 번호가 0부터 이어지지 않습니다")
    return out


def design_greens(links: dict[int, dict]) -> list[str]:
    """녹색 4개: 0 큰길 직진, 1 큰길 좌회전(+유턴), 2 옆길 A 전체, 3 옆길 B 전체. 우회전은 늘 양보(g)."""
    right = ("r", "R")
    rules = [lambda a: a["from"] in MAIN_IN and a["dir"] == "s",
             lambda a: a["from"] in MAIN_IN and a["dir"] in ("l", "L", "t"),
             lambda a: a["from"] == SIDE_IN[0] and a["dir"] in ("s", "l", "L"),
             lambda a: a["from"] == SIDE_IN[1] and a["dir"] in ("s", "l", "L")]
    greens = ["".join("g" if links[i]["dir"] in right else ("G" if f(links[i]) else "r") for i in sorted(links)) for f in rules]
    unused = [i for i in links if all(g[i] == "r" for g in greens)]
    if unused:
        raise ValueError(f"어느 녹색에도 들지 않는 연결: {unused}")
    return greens


def same_phase_conflicts(rnet, links: dict[int, dict], greens: list[str]) -> dict:
    """같은 녹색 안에서 둘 다 우선(G)인데 교차로 안 길이 겹치는 연결 쌍(같은 진입 도로끼리는 뺌). 있으면 안 된다."""
    import eq12_rules as rr
    paths = {i: rr_path for i, rr_path in ((i, rnet.internal_path(rnet.tl_links[NEW][i])) for i in links)}
    out = {}
    for k, g in enumerate(greens):
        prio = [i for i in links if g[i] == "G"]
        bad = []
        for x in range(len(prio)):
            for y in range(x + 1, len(prio)):
                i, j = prio[x], prio[y]
                if links[i]["from"] == links[j]["from"]:
                    continue
                if links[i]["to"] == links[j]["to"]:
                    bad.append([i, j, "same_exit"])
                    continue
                if rr.conflict(paths[i], paths[j], rr.DESIGN["gap_m"]) is not None:
                    bad.append([i, j, "crossing"])
        out[str(k)] = bad
    return out


# ----------------------------------------------------------------------------- 수요(원래 차 + 만든 차)
def demand_path(date: str) -> Path:
    import network_demand as nd
    import network_rl as nr
    f = nr.final_environment()
    return nd.demand_dir(date, f["uturn"], background=f["background"], depart_fix=f["depart_fix"]) / "routes.rou.xml"


@functools.lru_cache(maxsize=1)
def _edge_cost() -> dict[str, float]:
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    net = sumolib.net.readNet(str(NET13), withInternal=False)
    return {e.getID(): e.getLength() / max(e.getSpeed(), 1.0) for e in net.getEdges()}


@functools.lru_cache(maxsize=4)
def day_info(date: str) -> dict:
    """그날 원래 차 중 새 곳을 지나는 차: 큰길 진입 도로마다 (차, 도착 어림, 경로 앞부분), 큰길 진출 도로마다 (지나는 시각, 경로 뒷부분),
    시간대별 진입 대수(방향·이동별). 도착 어림 = 출발 + 빈 도로 시간."""
    cost = _edge_cost()
    links = tl_links(NET13)
    dir_of = {(a["from"], a["to"]): a["dir"] for a in links.values()}
    root = ET.parse(demand_path(date)).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route")}
    passing = {e: [] for e in MAIN_IN}
    suffix = {e: [] for e in MAIN_OUT}
    counts = defaultdict(Counter)       # 시간 → (진입, 이동) → 대수
    for v in root.iter("vehicle"):
        edges = routes[v.get("route")]
        dep = float(v.get("depart"))
        t = dep
        for k, e in enumerate(edges):
            t += cost.get(e, 0.0)
            if e in passing and k + 1 < len(edges) and (e, edges[k + 1]) in dir_of:
                passing[e].append((v.get("id"), t, dep, edges[:k + 1]))
                counts[int(t // 3600)][(e, dir_of[(e, edges[k + 1])])] += 1
            if e in suffix and k > 0 and (edges[k - 1], e) in dir_of:
                suffix[e].append((t - cost.get(e, 0.0), v.get("id"), edges[k:]))
    for e in suffix:
        suffix[e].sort()
    return {"passing": passing, "suffix": suffix, "counts": {h: dict(c) for h, c in counts.items()}}


def main_flow(info: dict, hour: int) -> dict[str, int]:
    c = info["counts"].get(hour, {})
    return {e: sum(n for (a, _), n in c.items() if a == e) for e in MAIN_IN}


def destinations(links: dict[int, dict]) -> dict[str, dict[str, str]]:
    """진입 도로 → 이동(l·s·r) → 진출 도로(새 곳 연결 기준, 유턴 제외)."""
    out = defaultdict(dict)
    for a in links.values():
        mv = {"l": "l", "L": "l", "s": "s", "r": "r", "R": "r"}.get(a["dir"])
        if mv:
            out[a["from"]].setdefault(mv, a["to"])
    return dict(out)


@functools.lru_cache(maxsize=4)
def synthetic(date: str) -> tuple:
    """그날 만든 차(가정, 사전 등록 14절). 같은 날짜면 언제 불러도 같다. (이름, 출발, 경로, 차종) 묶음, 출발 순."""
    info = day_info(date)
    dest = destinations(tl_links(NET13))
    cost = _edge_cost()
    D = DEMAND
    out = []
    for side, s_in in zip("ab", SIDE_IN):
        rng = random.Random(f"{D['salt']}|{date}|side|{s_in}")
        moves = [m for m in ("l", "s", "r") if m in dest[s_in]]
        weights = [D["side_split"][m] for m in moves]
        k = 0
        for h in range(24):
            mf = main_flow(info, h)
            lam = D["side_share"] * statistics.fmean(mf.values())        # 대/시간
            if lam <= 0:
                continue
            t = h * 3600.0
            while True:
                t += rng.expovariate(lam / 3600.0)
                if t >= (h + 1) * 3600.0:
                    break
                mv = rng.choices(moves, weights)[0]
                to = dest[s_in][mv]
                if mv == "s":
                    edges = [s_in, to]
                else:
                    pool = info["suffix"][to]
                    at = t + cost.get(s_in, 0.0)
                    lo, hi = bisect.bisect_left(pool, (at - D["match_s"],)), bisect.bisect_right(pool, (at + D["match_s"], "￿"))
                    cand = pool[lo:hi] or [min(pool, key=lambda p: abs(p[0] - at))]
                    edges = [s_in] + list(rng.choice(cand)[2])
                out.append((f"{PREFIX}s{side}{k:05d}", round(t, 2), tuple(edges), D["type"]))
                k += 1
    for e_in in MAIN_IN:
        for vid, _, dep, prefix in info["passing"][e_in]:
            rng = random.Random(f"{D['salt']}|{date}|turn|{vid}")
            if rng.random() >= D["turn_share"]:
                continue
            mv = "r" if rng.random() < D["turn_split"]["r"] else "l"
            out.append((f"{PREFIX}t{vid}", round(dep + rng.uniform(0.0, D["jitter_s"]), 2), tuple(prefix) + (dest[e_in][mv],), D["type"]))
    out.sort(key=lambda v: (v[1], v[0]))
    return tuple(out)


# ----------------------------------------------------------------------------- 고정 계획(시간대별 Webster)
def hourly_flows(dates: list[str]) -> dict:
    """학습 날짜 평균, 시간 → 녹색별 차로당 흐름(대/시간): 큰길 직진(직진 + 우회전, 2차로), 큰길 좌회전(좌 + 유턴, 1차로), 옆길 A·B(1차로).
    만든 차도 넣는다(옆길 = 큰길 평균 × 15%, 큰길 → 옆길 = 각 방향 × 8%)."""
    D, L = DEMAND, PLAN["lanes"]
    per = defaultdict(lambda: defaultdict(list))
    for date in dates:
        info = day_info(date)
        syn = Counter()
        for vid, dep, edges, _ in synthetic(date):
            k = next((i for i, e in enumerate(edges) if e in MAIN_IN + SIDE_IN), None)
            if k is None:
                continue
            t = dep + sum(_edge_cost().get(e, 0.0) for e in edges[:k + 1])
            syn[(int(t // 3600), edges[k], vid[len(PREFIX)])] += 1
        for h in range(24):
            c = info["counts"].get(h, {})
            for e in MAIN_IN:
                thr = sum(n for (a, d), n in c.items() if a == e and d in ("s", "r", "R"))
                left = sum(n for (a, d), n in c.items() if a == e and d in ("l", "L", "t"))
                turned = syn[(h, e, "t")]
                per[h][f"thr:{e}"].append((thr + turned * D["turn_split"]["r"]) / L["main_through"])
                per[h][f"left:{e}"].append((left + turned * D["turn_split"]["l"]) / L["main_left"])
            for s_in, side in zip(SIDE_IN, "ab"):
                per[h][f"side:{s_in}"].append(syn[(h, s_in, "s")] / L["side"])
    return {h: {k: statistics.fmean(v) for k, v in per[h].items()} for h in range(24)}


def webster(flows: dict, phase_min: list[int], ig: list[int]) -> dict:
    """녹색 0~3의 흐름 비율로 주기와 녹색을 정한다. 주기 = max(Webster, 포화도 0.9를 지키는 가장 짧은 주기, 최소 녹색 합 + 전환), 최대 180초.
    녹색은 흐름 비율로 나누되 최소 녹색 이상."""
    s = PLAN["saturation_vphpl"]
    y = [max(flows[f"thr:{e}"] for e in MAIN_IN) / s, max(flows[f"left:{e}"] for e in MAIN_IN) / s,
         flows[f"side:{SIDE_IN[0]}"] / s, flows[f"side:{SIDE_IN[1]}"] / s]
    lost = sum(ig)
    Y = sum(y)
    c_min = sum(phase_min) + lost
    c0 = (1.5 * lost + 5) / (1 - Y) if Y < 0.95 else math.inf
    x = PLAN["target_saturation"]                     # 녹색마다 흐름 ÷ 처리 능력 ≤ 0.9가 되게 하는 가장 짧은 주기(최소 녹색에 걸린 녹색은 최소로)
    at_min = set(range(4))
    while True:
        rest_y = sum(y[k] for k in range(4) if k not in at_min) / x
        c_sat = (lost + sum(phase_min[k] for k in at_min)) / (1 - rest_y) if rest_y < 1 else math.inf
        grow = {k for k in at_min if y[k] * c_sat / x > phase_min[k]}
        if not grow or math.isinf(c_sat):
            break
        at_min -= grow
    cycle = int(min(PLAN["cycle_max_s"], max(c_min, math.ceil(c0), math.ceil(c_sat))))
    total = cycle - lost
    g = [float(m) for m in phase_min]
    fixed: set[int] = set()
    while len(fixed) < 4:                              # 흐름 비율로 나누되, 최소 녹색보다 짧아지는 녹색은 최소로 고정하고 다시 나눈다
        free = [k for k in range(4) if k not in fixed]
        rest = total - sum(phase_min[k] for k in fixed)
        ys = sum(y[k] for k in free)
        share = {k: rest * (y[k] / ys if ys > 0 else 1 / len(free)) for k in free}
        low = {k for k in free if share[k] < phase_min[k]}
        if not low:
            for k in free:
                g[k] = share[k]
            break
        fixed |= low
    gi = [int(math.floor(v)) for v in g]
    for k in sorted(range(4), key=lambda k: -(g[k] - gi[k]))[: total - sum(gi)]:
        gi[k] += 1
    if sum(gi) != total or any(a < b for a, b in zip(gi, phase_min)):
        raise ValueError(f"녹색 나누기 실패: {gi} {total} {phase_min}")
    return {"y": [round(v, 4) for v in y], "Y": round(Y, 4), "lost_s": lost, "webster_s": None if math.isinf(c0) else round(c0, 1),
            "saturation_cycle_s": None if math.isinf(c_sat) else round(c_sat, 1), "cycle_s": cycle, "greens_s": gi,
            "degree_of_saturation": [round(y[k] * cycle / gi[k], 3) for k in range(4)]}


def day_seconds(plans: list[dict], greens: list[str], all_red: dict) -> list[str]:
    """하루 86,400초 신호 상태: 매 주기 시작 시각의 시간대 계획으로 0 → 1 → 2 → 3 순서, 전환마다 황색 4초 + 전적색."""
    sec: list[str] = []
    while len(sec) < 86400:
        p = plans[len(sec) // 3600]
        for k in range(4):
            j = (k + 1) % 4
            sec += [greens[k]] * p["greens_s"][k]
            y = ec.yellow_state(greens[k], greens[j])
            sec += [y] * ec.YELLOW_S
            sec += [y.replace("y", "r")] * int(all_red[f"{k}>{j}"])
    return sec[:86400]


@functools.lru_cache(maxsize=1)
def plan_seconds() -> tuple:
    cfg = config()
    sec = day_seconds(cfg["plan"]["hours"], cfg["rules"]["greens"], {k: v["pet1"] for k, v in cfg["all_red"].items()})
    if hashlib.sha256("\n".join(sec).encode()).hexdigest() != cfg["plan"]["seconds_sha256"]:
        raise SystemExit("새 곳 고정 계획이 설정과 다릅니다.")
    return tuple(sec)


def plan_program() -> list[tuple[int, str]]:
    import network_signals as ns
    return ns.compress(list(plan_seconds()))


# ----------------------------------------------------------------------------- 설정 만들기
def training_dates() -> list[str]:
    r1 = json.loads((PROJECT / "config/eq12_r1_v1.json").read_text())
    return sorted({str(w["date"]) for w in r1["data"]["windows"]})


def build() -> dict:
    import eq12_rules as rr
    import network_map as nm
    net12 = nm.network_12()
    netrep = build_net(net12, NET13)
    links = tl_links(NET13)
    greens = design_greens(links)
    rnet = rr.Net(NET13)
    conflicts = same_phase_conflicts(rnet, links, greens)
    if any(conflicts.values()):
        raise SystemExit(f"같은 녹색 안에서 우선 연결이 겹칩니다: {conflicts}")
    legs, link_legs = rr.legs_of(rnet, NEW)
    if len(legs) != 4 or any(len(g["in"]) != 1 for g in legs.values()):
        raise SystemExit(f"새 곳 다리가 4개·진입 1개씩이 아닙니다: {legs}")
    lengths = {name: round(rr._width_sum(rnet, g), 2) for name, g in legs.items()}
    serving = rr.serving_phases(greens, legs, link_legs)
    if any(not v for v in serving.values()):
        raise SystemExit(f"횡단보도를 열어 주는 녹색이 없는 다리: {serving}")
    cw = rr.crosswalks(serving, lengths)
    phase_min = [max([rr.VEHICLE_MIN_GREEN] + [rr.WALK_START_S + math.ceil(c["length_m"] / rr.WALK_SPEED_MPS) for c in cw.values() if k in c["phases"]])
                 for k in range(len(greens))]
    inter = rr.intergreen(rnet, NEW, greens)
    all_red = {k: {"pet1": int(v["all_red_s"]), "geometry_upper_s": int(v["all_red_s"]), "source": "지도 모양 계산(실제 운영이 없어 PET 대신 위쪽 값)"}
               for k, v in inter.items()}
    ig = [ec.YELLOW_S + all_red[f"{k}>{(k + 1) % 4}"]["pet1"] for k in range(4)]
    dates = training_dates()
    flows = hourly_flows(dates)
    hours = [{"hour": h, **webster(flows[h], phase_min, ig), "flows_vphpl": {k: round(v, 1) for k, v in flows[h].items()}} for h in range(24)]
    sec = day_seconds(hours, greens, {k: v["pet1"] for k, v in all_red.items()})
    waits = rr.max_waits({"plan": sec}, greens, cw)
    runs = rr.actual_green_runs({"plan": sec}, greens)
    for k, r in enumerate(runs):
        d = r.pop("durations")
        r["below_rule_min"] = round(sum(x < phase_min[k] for x in d) / max(1, len(d)), 3)
        if min(d) < phase_min[k]:
            raise SystemExit("고정 계획 녹색이 최소 녹색보다 짧습니다")
    rules = {"greens": greens, "legs": legs, "crossing_length_m": lengths, "serving": serving,
             "crosswalks": {n: {**c, **waits[n]} for n, c in cw.items()}, "unserved_legs": [], "phase_min_s": phase_min,
             "actual_green_s": runs, "actual_transitions": dict(rr.actual_transitions({"plan": sec}, greens)), "intergreen": inter,
             "source": "고정 계획(시간대별 Webster)에서 계산; 정의는 eq12_rules와 같음"}
    if any(c["max_wait_s"] is None for c in rules["crosswalks"].values()):
        raise SystemExit("횡단보도 대기를 잴 수 없습니다")
    vw = json.loads((PROJECT / "config/eq12_vehicle_wait_v1.json").read_text())["max_cumulative_wait_s"]
    fixc = json.loads((PROJECT / "config/eq12_fixc_v1.json").read_text())
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 14절(추가 탐색, 새 교차로 붙이기)", "new": NEW,
           "net": {**netrep, "path": NET13.relative_to(PROJECT).as_posix()},
           "links": {str(i): {k: a[k] for k in ("from", "to", "fromLane", "toLane", "dir")} for i, a in links.items()},
           "same_phase_conflicts": conflicts, "rules": rules, "all_red": all_red,
           "min_green": {"phase_min_rule_s": phase_min, "phase_min_s": phase_min, "source": "고정 계획 녹색이 모두 규칙 값 이상이라 규칙 값 그대로"},
           "vehicle_wait_s": float(statistics.median(vw.values())), "vehicle_wait_rule": VEHICLE_WAIT_RULE,
           "demand": DEMAND, "plan": {**PLAN, "training_dates": dates, "hours": hours, "seconds_sha256": hashlib.sha256("\n".join(sec).encode()).hexdigest()},
           "judge": {"source": "config/eq12_fixc_v1.json judge 46조각(검증 2일)", "windows": fixc["judge"]["windows"], "seeds": SEEDS},
           "models": MODELS, "mark": MARK, "modes": MODES, "un_config_sha256": _sha(un.CONFIG),
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    plan_seconds.cache_clear()
    return cfg


@functools.lru_cache(maxsize=1)
def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT or cfg.get("new") != NEW:
        raise SystemExit("EQ12N13 설정이 아닙니다.")
    if _sha(PROJECT / cfg["net"]["path"]) != cfg["net"]["net13_sha256"]:
        raise SystemExit("13곳 지도가 설정과 다릅니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if _sha(un.CONFIG) != cfg["un_config_sha256"]:
        raise SystemExit("EQ12UN 설정이 바뀌었습니다.")
    return cfg


# ----------------------------------------------------------------------------- 실행할 때만 바꿔 끼우기
_ORIG: dict = {}


def install() -> None:
    """이 프로세스에서 13곳 실행으로 바꾼다(여러 번 불러도 한 번만). 일꾼 프로세스는 판마다 처음에 부른다."""
    if _ORIG:
        return
    cfg = config()
    import explore_joint2 as ej
    import network_eval as ne
    import network_map as nm
    import network_rl as nr
    import network_signals as ns
    net = PROJECT / cfg["net"]["path"]
    _ORIG.update(nm_network_12=nm.network_12, ne_network_12=ne.network_12, network_path=ec._network_path, tls=list(ec.TLS),
                 rules_all=ec.rules_all, all_red_all=ec.all_red_all, min_greens=ec.min_greens, vehicle_waits=ec.vehicle_waits,
                 day_programs=ns.day_programs, window_routes=nr.window_routes, network_metrics=ej.network_metrics)
    nm.network_12 = ne.network_12 = lambda: net
    ec._network_path = lambda: net
    for f in (ec._sumo_net, ec._tl_links, ec.layout):
        f.cache_clear()
    o = _ORIG
    ec.rules_all = functools.lru_cache(maxsize=1)(lambda: {**o["rules_all"](), NEW: cfg["rules"]})
    ec.all_red_all = functools.lru_cache(maxsize=1)(lambda: {**o["all_red_all"](), NEW: cfg["all_red"]})
    ec.min_greens = functools.lru_cache(maxsize=1)(lambda: {**o["min_greens"](), NEW: [int(v) for v in cfg["min_green"]["phase_min_s"]]})
    ec.vehicle_waits = functools.lru_cache(maxsize=1)(lambda: {**o["vehicle_waits"](), NEW: float(cfg["vehicle_wait_s"])})
    ec.TLS = [*o["tls"], NEW]

    def day_programs(date):
        programs, info = o["day_programs"](date)
        return {**programs, NEW: plan_program()}, {**info, NEW: {"source": "EQ12N13 고정 계획(시간대별 Webster)"}}

    def window_routes(day_routes, origin, length, out, near=None):
        n, local = o["window_routes"](day_routes, origin, length, out, near)
        date = Path(day_routes).parent.name.split("_")[0]
        add = [v for v in synthetic(date) if origin <= v[1] < origin + length]
        return n + len(add), local | add_vehicles(Path(out), add, origin, near)

    def network_metrics(route_file, tripinfo, h0, h1):
        rep = o["network_metrics"](route_file, tripinfo, h0, h1)
        rep["network"].update(split_network(route_file, tripinfo, h0, h1))
        return rep

    ns.day_programs = day_programs
    nr.window_routes = window_routes
    ej.network_metrics = network_metrics


def uninstall() -> None:
    """시험용: 바꿔 끼운 것을 되돌린다."""
    if not _ORIG:
        return
    import explore_joint2 as ej
    import network_eval as ne
    import network_map as nm
    import network_rl as nr
    import network_signals as ns
    o = dict(_ORIG)
    nm.network_12, ne.network_12, ec._network_path = o["nm_network_12"], o["ne_network_12"], o["network_path"]
    ec.rules_all, ec.all_red_all, ec.min_greens, ec.vehicle_waits = o["rules_all"], o["all_red_all"], o["min_greens"], o["vehicle_waits"]
    ec.TLS = o["tls"]
    ns.day_programs, nr.window_routes, ej.network_metrics = o["day_programs"], o["window_routes"], o["network_metrics"]
    for f in (ec._sumo_net, ec._tl_links, ec.layout):
        f.cache_clear()
    _ORIG.clear()


def add_vehicles(route_file: Path, add: list, origin: int, near) -> set[str]:
    """조각 차 파일에 만든 차를 더하고 출발 순으로 다시 쓴다. 석천 단독 모형과 같은 '구간 출발 차' 규칙에 드는 만든 차 이름을 돌려준다."""
    from focused_rl import MOVEMENT_LINKS
    if not add:
        return set()
    root = ET.parse(route_file).getroot()
    vtypes, routes, vehicles = root.findall("vType"), root.findall("route"), root.findall("vehicle")
    new_routes, new_veh, local = [], [], set()
    for vid, dep, edges, vtype in add:
        rid = f"{PREFIX}r_{vid}"
        new_routes.append(ET.Element("route", {"id": rid, "edges": " ".join(edges)}))
        new_veh.append(ET.Element("vehicle", {"id": vid, "type": vtype, "route": rid, "depart": f"{dep - origin:.2f}", "departLane": "best", "departSpeed": "max"}))
        if near and edges[0] in near and any(m in MOVEMENT_LINKS for m in zip(edges, edges[1:])):
            local.add(vid)
    new = ET.Element("routes")
    new.extend(vtypes)
    new.extend(routes + new_routes)
    new.extend(sorted(vehicles + new_veh, key=lambda e: float(e.get("depart"))))
    ET.ElementTree(new).write(route_file, encoding="utf-8", xml_declaration=True)
    return local


def split_network(route_file: Path, tripinfo: Path, h0: float, h1: float) -> dict:
    """도로망 지연(explore_joint2.network_metrics와 같은 정의)을 원래 차·만든 차로 나눈다."""
    import explore_joint2 as ej
    root = ET.parse(route_file).getroot()
    dep = {v.get("id"): float(v.get("depart")) for v in root.iter("vehicle")}
    info = {t.get("id"): float(t.get("timeLoss", 0)) + float(t.get("departDelay", 0)) for t in ET.parse(tripinfo).getroot().iter("tripinfo")}
    rows = {"real": [], "synthetic": []}
    for vid, d in dep.items():
        if h0 <= d < h1:
            rows["synthetic" if vid.startswith(PREFIX) else "real"].append(info.get(vid, h1 - d))

    def summ(xs):
        return {"vehicles": len(xs), "mean_delay_s": statistics.fmean(xs) if xs else 0.0, "long_delays": sum(x > ej.LONG_S for x in xs), "total_delay_s": math.fsum(xs)}
    return {k: summ(v) for k, v in rows.items()}


@contextlib.contextmanager
def recording(store: list):
    """점검용: 1초마다 새 곳 신호 상태를 적는다(Meter.tick 앞)."""
    orig = ec.Meter

    class RecMeter(orig):
        def tick(self, conn, t):
            store.append((int(t), conn.trafficlight.getRedYellowGreenState(NEW)))
            super().tick(conn, t)

    ec.Meter = RecMeter
    try:
        yield
    finally:
        ec.Meter = orig


# ----------------------------------------------------------------------------- 평가 판
def eval_jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    for d, h in cfg["judge"]["windows"]:
        d, h = str(d), int(h)
        ho = er.handover_of(d, h)
        for s in cfg["judge"]["seeds"]:
            base = {"date": d, "hour": h, "seed": int(s), "handover": ho, "out": str(out), "work": str(work)}
            rows.append({**base, "name": f"{d}_{h:02d}_f13_{s}", "policy": "f13", "model_name": None, "mode": "f"})
            for m in cfg["models"]:
                for mode in ("h", "c"):
                    rows.append({**base, "name": f"{d}_{h:02d}_{m}{mode}_{s}", "policy": f"{m}{mode}", "model_name": m, "mode": mode})
    return rows


def shard_jobs(cfg: dict, out: Path, work: Path, shard: int) -> tuple[list[dict], list[dict]]:
    """조각 k: 고정(F13) 판의 k번째 몫 + 신경망 k의 H·C 판."""
    jobs = eval_jobs(cfg, out, work)
    fixed = [j for j in jobs if j["mode"] == "f"][shard::SHARDS]
    model = [j for j in jobs if j["model_name"] == cfg["models"][shard]]
    return fixed, model


def eval_job(job: dict) -> dict:
    import eq12_run as er
    install()
    t0 = time.time()
    seats = {}
    if job["mode"] == "f":
        r = er.run_window(job, None)
    else:
        w = pp.load_mark(Path(job["model"]))
        if w["w1"].shape[1] != ec.OBS_SIZE:
            raise ValueError(f"입력 {w['w1'].shape[1]}칸 신경망입니다(68칸이어야 함).")

        def make(x):
            seats[x] = un.Greedy(w)
            return seats[x]
        with un.held({NEW} if job["mode"] == "h" else set()):
            r = er.run_window(job, make)
        r["model"] = {"name": job["model_name"], "model_sha256": _sha(Path(job["model"]) / "model.npz")}
    r["mode"] = job["mode"]
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    r["n13"] = {"experiment": EXPERIMENT, "net13_sha256": config()["net"]["net13_sha256"], "tls": list(ec.TLS)}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- 점검
def _check_job(cfg: dict, work: Path, tag: str) -> dict:
    import eq12_run as er
    d, h = CHECK["window"]
    ho = er.handover_of(d, h)
    return {"name": f"{d}_{h:02d}_{tag}_{CHECK['seed']}", "date": d, "hour": int(h), "seed": CHECK["seed"], "handover": ho, "work": str(work), "policy": tag,
            "until": ho + CHECK["seconds"]}


def check_worker(work: str) -> dict:
    """일꾼 하나에서(spawn): (1) 지도 대조, (2) 만든 차가 조각 차 파일에 들어감, (3) F13·H에서 새 곳 신호 = 고정 계획(1초 단위),
    (4) C에서 새 곳을 넘겨받아 판단(최소 녹색 위반 0), (5) 13곳 입력 68칸."""
    import eq12_run as er
    import network_map as nm
    import network_rl as nr
    install()
    cfg = config()
    work = Path(work)
    rep: dict = {"tls": list(ec.TLS)}
    diff = net_diff(_ORIG["nm_network_12"](), PROJECT / cfg["net"]["path"])
    rep["net_same_outside_new"] = not diff["only_net12"] and not diff["changed"] and diff["only_net13"] == [["tlLogic", NEW]]
    lay = ec.layout(NEW)
    rep["layout"] = {"legs": lay.legs, "phase_min": lay.phase_min, "all_red": {f"{i}>{j}": v for (i, j), v in lay.all_red.items()},
                     "zone_edges": len(lay.zone), "nodes": lay.nodes, "vehicle_max_wait": lay.vehicle_max_wait}
    cut = {x: sorted(e for e in ec.layout(x).zone if e in lay.zone) for x in ("201292", "204820")}
    rep["zone_overlap_with_neighbors"] = cut
    d, h = CHECK["window"]
    origin = int(h) * 3600 - nr.WARMUP_S
    rf = work / "routes_check.rou.xml"
    n, _ = nr.window_routes(demand_path(d), origin, nr.WARMUP_S + nr.CONTROL_S, rf, None)
    ids = [v.get("id") for v in ET.parse(rf).getroot().iter("vehicle")]
    deps = [float(v.get("depart")) for v in ET.parse(rf).getroot().iter("vehicle")]
    rep["routes"] = {"vehicles": n, "synthetic": sum(i.startswith(PREFIX) for i in ids), "sorted": deps == sorted(deps), "unique": len(set(ids)) == len(ids)}
    rep["synthetic_same_twice"] = synthetic.__wrapped__(d) == synthetic(d)
    plan = plan_seconds()
    sig = {}
    for tag, mode in (("f13", "f"), ("chk_h", "h"), ("chk_c", "c")):
        store: list = []
        job = _check_job(cfg, work, tag)
        maker = None if mode == "f" else (lambda x: ec.cycle_chooser(0))
        with recording(store), un.held({NEW} if mode == "h" else set()):
            r = er.run_window(job, maker)
        # 1초 걸음이 끝난 뒤 읽으므로 기록 시각 t의 상태 = 계획의 (t − 1)초 상태(맥에서 400초 확인: 어긋남 −1에서 100%, 0에서 91%)
        match = [s == plan[origin + t - 1] for t, s in store]
        late = [s == plan[origin + t - 1] for t, s in store if t >= job["handover"]]
        sig[tag] = {"seconds": len(store), "plan_match": sum(match) / max(1, len(match)), "plan_match_after_handover": sum(late) / max(1, len(late)),
                    "new_place": r["places"][NEW], "new_signal": r["signals"].get(NEW), "places": len(r["places"]),
                    "min_green_violations": sum(s.get("min_green_violations", 0) for s in r["signals"].values()), "place_collisions": r["place_collisions"]}
    rep["runs"] = sig
    s_c = sig["chk_c"]["new_signal"] or {}
    rep["ok"] = bool(rep["net_same_outside_new"] and rep["routes"]["synthetic"] > 0 and rep["routes"]["sorted"] and rep["routes"]["unique"] and rep["synthetic_same_twice"]
                     and len(rep["tls"]) == 13 and sig["f13"]["plan_match"] == 1.0 and sig["chk_h"]["plan_match"] == 1.0
                     and sig["f13"]["new_place"]["vehicles"] > 0 and (sig["chk_h"]["new_signal"] or {}).get("decisions", 0) == 0
                     and s_c.get("taken_over") == 1 and s_c.get("decisions", 0) > 0 and sig["chk_c"]["min_green_violations"] == 0)
    return rep


def check(out: Path, work: Path) -> dict:
    with rd.pool_of(1) as pool:
        return pool.submit(check_worker, str(work)).result()


# ----------------------------------------------------------------------------- Colab 조각 실행
def _model_ready(models_root: Path, name: str) -> Path | None:
    p = Path(models_root) / name / "marks" / f"e{MARK}"
    return p if (p / "manifest.json").exists() and (p / "model.npz").exists() else None


def _pool_run(jobs: list[dict], workers: int, status: Path, phase: str, extra: dict) -> tuple[int, int]:
    done, failed = 0, 0
    with rd.pool_of(workers) as pool:
        futs = {pool.submit(eval_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                print(f"평가 끝 {r['name']} {r['seconds']}초", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"평가 실패 {futs[f]['name']}: {e!r}", flush=True)
            _write_json(status, {**extra, "phase": phase, "finished": extra.get("finished", 0) + done, "failed": failed, "done": False, "ok": failed == 0})
    return done, failed


def run(models_root: Path, out: Path, work: Path, shard: int, workers: int, wait_s: int = 600) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        _write_json(status, {"phase": "check", "done": False, "ok": True})
        rep = check(out, work / "check")
        _write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        _write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", flush=True)
        return 1
    fixed, model = shard_jobs(cfg, out, work / "eval", shard)
    total = len(fixed) + len(model)
    have = lambda j: (out / "runs" / f"{j['name']}.json.gz").exists()  # noqa: E731
    todo = [j for j in fixed if not have(j)]
    base = {"jobs": total, "finished": total - len(todo) - sum(not have(j) for j in model)}
    _, f1 = _pool_run(todo, workers, status, "fixed", base)
    name = cfg["models"][shard]
    while (src := _model_ready(models_root, name)) is None:
        _write_json(status, {"phase": "wait_model", "model": name, "jobs": total, "finished": sum(have(j) for j in fixed + model), "failed": f1, "done": False, "ok": f1 == 0})
        print(time.strftime("%H:%M"), f"{name} {MARK}판 저장을 기다립니다(EQ12UN 학습 중)", flush=True)
        time.sleep(wait_s)
    dest = work / "model"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
    pp.load_mark(dest)
    todo = [{**j, "model": str(dest)} for j in model if not have(j)]
    base = {"jobs": total, "model": name, "finished": sum(have(j) for j in fixed + model)}
    _, f2 = _pool_run(todo, workers, status, "model", base)
    left = sum(not have(j) for j in fixed + model)
    _write_json(status, {"phase": "done", "jobs": total, "finished": total - left, "failed": f1 + f2, "done": True, "ok": f1 + f2 == 0 and left == 0})
    return 0 if f1 + f2 == 0 and left == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _get(kind: str, x: str | None = None):
    if kind == "place":
        return im._place(x)
    if kind == "network":
        return im._net
    return lambda r: (r["network"][kind]["mean_delay_s"], r["network"][kind]["total_delay_s"], r["network"][kind]["vehicles"])


def summary(root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    jobs = eval_jobs(cfg, Path(root), Path("/tmp"))
    paths = {j["name"]: Path(root) / "runs" / f"{j['name']}.json.gz" for j in jobs}
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    by = defaultdict(lambda: defaultdict(list))
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        w = (d, int(h))
        by[p][w].append(r)
        if p != "f13":
            by[p[-1].upper()][w].append(r)               # H·C 묶음(신경망 4개 × SUMO 난수 3)
    need = {"f13": len(SEEDS), "H": len(SEEDS) * len(cfg["models"]), "C": len(SEEDS) * len(cfg["models"])}
    full = sorted(w for w in by["f13"] if all(len(by[p].get(w, [])) == need[p] for p in need))
    sub = {p: {w: by[p][w] for w in full} for p in by}
    rep: dict = {"experiment": EXPERIMENT, "new": NEW, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    if full:
        rows = {}
        targets = [("new", "place", NEW), ("network", "network", None), ("network_real", "real", None), ("network_synthetic", "synthetic", None),
                   *((x, "place", x) for x in ec.TLS)]
        for key, kind, x in targets:
            get = _get(kind, x)
            row = {"C_vs_H": im._paired(sub["C"], sub["H"], get), "C_vs_F13": im._paired(sub["C"], sub["f13"], get), "H_vs_F13": im._paired(sub["H"], sub["f13"], get)}
            row["per_model_C_vs_H"] = {m: im._paired(sub[f"{m}c"], sub[f"{m}h"], get)["gain_s"] for m in cfg["models"] if f"{m}c" in sub}
            rows[key] = row
        rep["rows"] = rows
        g = rows["new"]["C_vs_H"]
        rep["verdict"] = {"C_minus_H_s": g["gain_s"], "t95": g["t95"],
                          "new_place": "새 곳에서 고정 계획보다 낫다" if g["t95"][0] > 0 else ("고정 계획보다 못하다" if g["t95"][1] < 0 else "구분 안 됨"),
                          "network": (lambda n: "도로망 짧아짐" if n["t95"][0] > 0 else ("도로망 길어짐" if n["t95"][1] < 0 else "도로망 구분 안 됨"))(rows["network"]["C_vs_H"])}

        def safety(p):
            rs = [r for v in sub[p].values() for r in v]
            return {"new_place_collisions": sum(r["place_collisions"].get(NEW, 0) for r in rs), "place_collisions": sum(sum(r["place_collisions"].values()) for r in rs),
                    "collisions_total": sum(r.get("collisions_total") or 0 for r in rs),
                    "min_green_violations": sum(sum(s.get("min_green_violations", 0) for s in r["signals"].values()) for r in rs),
                    "new_ped_infeasible": sum((r["signals"].get(NEW) or {}).get("ped_infeasible", 0) for r in rs),
                    "new_decisions": sum((r["signals"].get(NEW) or {}).get("decisions", 0) for r in rs),
                    "new_rule_vehicle": sum((r["signals"].get(NEW) or {}).get("rule_vehicle", 0) for r in rs)}
        rep["safety"] = {p: safety(p) for p in ("f13", "H", "C")}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "n13_summary.json", rep)
    (out / "n13_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 새 교차로 붙이기({rep['new']}, 판 {rep['runs']}/{rep['expected_runs']}, 검증 2일 {rep['windows']}조각, 추가 탐색)", "",
         "F13 = 13곳 모두 고정. H = 12곳 신경망 + 새 곳 고정 계획. C = 13곳 모두 신경망(곳 구분 없는 PPO 4개, 새 곳은 처음 봄). H·C = 신경망 4개 × SUMO 난수 3 평균. + = 앞쪽이 짧음.", ""]
    if not rep.get("rows"):
        return "\n".join(L) + "(판이 모자람)\n"
    names = {"new": f"**새 곳 {rep['new']}**", "network": "도로망(전체)", "network_real": "도로망(원래 차)", "network_synthetic": "도로망(만든 차)"}
    L += ["| 대상 | F13 | H | C | C − H [t95] | C − F13 [t95] | H − F13 [t95] |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in rep["rows"].items():
        a, b, c = v["C_vs_H"], v["C_vs_F13"], v["H_vs_F13"]
        L.append(f"| {names.get(k, k)} | {b['b_s']:.2f} | {a['b_s']:.2f} | {a['a_s']:.2f} | {a['gain_s']:+.2f} [{a['t95'][0]:+.2f}, {a['t95'][1]:+.2f}] | "
                 f"{b['gain_s']:+.2f} [{b['t95'][0]:+.2f}, {b['t95'][1]:+.2f}] | {c['gain_s']:+.2f} [{c['t95'][0]:+.2f}, {c['t95'][1]:+.2f}] |")
    v = rep["verdict"]
    L += ["", f"## 판정: {v['new_place']} (새 곳 C − H {v['C_minus_H_s']:+.2f}초 [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]), {v['network']}",
          "신경망별 새 곳 C − H: " + ", ".join(f"{m} {g:+.2f}" for m, g in rep["rows"]["new"]["per_model_C_vs_H"].items()),
          "안전(새 곳 충돌·교차로 안 충돌·도로망 충돌·최소 녹색 위반·새 곳 보행 불가·새 곳 판단 수): "
          + ", ".join(f"{p} {s['new_place_collisions']}·{s['place_collisions']}·{s['collisions_total']}·{s['min_green_violations']}·{s['new_ped_infeasible']}·{s['new_decisions']}"
                      for p, s in rep["safety"].items())]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    c = sub.add_parser("check")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        cfg = build()
        print(json.dumps({"net13_sha256": cfg["net"]["net13_sha256"], "greens": cfg["rules"]["greens"], "phase_min": cfg["rules"]["phase_min_s"],
                          "all_red": {k: v["pet1"] for k, v in cfg["all_red"].items()},
                          "crosswalks": {k: (v["phases"], v["length_m"], v["max_wait_s"]) for k, v in cfg["rules"]["crosswalks"].items()},
                          "cycles": [h["cycle_s"] for h in cfg["plan"]["hours"]], "greens_8h": cfg["plan"]["hours"][8]["greens_s"]}, ensure_ascii=False, indent=1))
    elif a.cmd == "check":
        rep = check(a.out, a.work)
        _write_json(Path(a.out) / "check.json", rep)
        print(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
        return 0 if rep["ok"] else 1
    elif a.cmd == "run":
        return run(a.models, a.out, a.work, a.shard, a.workers)
    else:
        rep = summary(a.root, a.out, a.partial)
        print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
