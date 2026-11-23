"""EQ12N13 V2(추가 탐색) — 새 교차로 3곳 붙이기(사전 등록 14절, 364·365절).

지도에 신호가 없던 세 곳(204817·203037·cluster_634204_634264)에 신호를 새로 달고, 13절의 곳 구분 없는 PPO(EQ12UN, 68칸)가
다시 배우지 않고 그 곳들을 다루는지 본다. (이름의 '13'은 처음 계획(새 곳 1곳) 때 붙인 것이다. V2는 새 곳 3곳 = 15곳 지도.)
비교는 같은 지도·같은 수요에서:
  F = 15곳 모두 고정(12곳 보정 고정신호 + 새 곳 시간대별 고정 계획)
  H = 12곳은 신경망, 새 3곳은 고정 계획      C = 15곳 모두 신경망
주 질문은 새 곳마다 구간 지연의 C − H(네 신경망 × SUMO 난수 3 평균, 조각 짝 비교).

고정 파일(eq12_common·eq12_run·network_eval·network_rl·explore_joint2 등)은 고치지 않는다. 실행할 때만 바꿔 끼운다(install):
  신호 목록(ec.TLS + 새 3곳), 지도, 새 곳 규칙(규칙·전적색·최소 녹색·차량 대기), 새 곳 고정 계획(ns.day_programs),
  옆길 차(nr.window_routes에 더함), 도로망 지표를 원래 차·만든 차로 나눔(ej.network_metrics).

모든 새 곳에 같은 규칙:
  - 방향(좌·직·우)은 SUMO 방향 이름이 아니라 꺾는 각의 순서로 정한다(비스듬한 교차로에서도 같은 뜻).
  - 네 갈래가 서로 다 갈 수 있게(유턴 빼고) 지금 지도에 빠진 연결만 더한다. 우회전·직진 = 맨 오른쪽 차로, 좌회전 = 맨 왼쪽 차로.
  - 녹색 4개: 0 큰길 직진, 1 큰길 좌회전 + 유턴, 2 옆길 A, 3 옆길 B(우회전은 늘 양보).

사용:
  .venv/bin/python src/eq12_new13.py build                      # 지도·규칙·고정 계획·설정(config/eq12_n13_v2.json)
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_unseen as un  # noqa: E402

EXPERIMENT = "EQ12N13_V2"
CONFIG = PROJECT / "config/eq12_n13_v2.json"
DIR = PROJECT / "results/explore/eq12_20261118/n13"
NET_NEW = DIR / "net15.net.xml"
PLACES = {
    "204817": {"main_in": ("477604739_02_01", "477706926_02_01"), "side_in": ("477703393_01", "477703597_02"),
               "note": "201292에서 134 m·석천사거리에서 168 m, 큰길 한 방향 3차로(출근 약 690대/시간), 옆길 1차로 240·141 m"},
    "203037": {"main_in": ("477649559_01", "477649560_02"), "side_in": ("477649555_01", "477649557_01"),
               "note": "201301에서 148 m, 큰길 한 방향 2차로(출근 약 315대/시간), 옆길 1차로 29 m(막다른 길)"},
    "cluster_634204_634264": {"main_in": ("477649545_01", "477649560_01"), "side_in": ("477672544_02", "477672552_02"),
                              "note": "201305에서 167 m, 203037과 128 m(새 곳끼리 이웃), 큰길 한 방향 2차로(출근 약 315대/시간), 옆길 2차로 38 m·1차로 87 m"},
}
# 뺀 후보: 204811·204812(큰길 2,600~2,950대/시간, 신호를 달면 넘침), cluster_201286_203737(옆길 하나가 큰길과 40° 안이라 12곳 규칙 정의로는 갈래 3개),
# 201274(한 진출 도로에 들어오는 연결이 없음, 지도 자료 문제)
NEW = list(PLACES)
RESTORE_EDGES = ("477706911_01_01",)                # netconvert가 다시 그리면 지워지는 북쪽 연장(network_map 설명 287.1 m → 47.1 m)
DEMAND = {"side_share": 0.15, "side_split": {"other_side": 0.4, "main_each": 0.3}, "turn_share": 0.08, "jitter_s": 60.0, "match_s": 900.0,
          "type": "passenger", "salt": "eq12n13v2"}
PLAN = {"saturation_vphpl": 1800.0, "target_saturation": 0.9, "cycle_max_s": 180}
VEHICLE_WAIT_RULE = "12곳 차량 최대 누적 대기(config/eq12_vehicle_wait_v1.json)의 중앙값"
PREFIX = "n13_"
SEEDS = [42, 43, 44]
MODELS = ["unA42", "unA43", "unB42", "unB43"]
MODES = {"f": "15곳 모두 고정", "h": "새 3곳은 고정 계획(신경망은 12곳)", "c": "15곳 모두 신경망"}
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
def _sumolib():
    from focused_sumo import configure_sumo
    configure_sumo()
    import sumolib
    return sumolib


def _heading(shape, at_end: bool) -> float:
    (x0, y0), (x1, y1) = (shape[-2], shape[-1]) if at_end else (shape[0], shape[1])
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def geometry(net, tls: str) -> dict:
    """곳 하나의 갈래 모양: 진입 도로마다 같은 갈래의 진출 도로(유턴 대상), 진입 → 진출마다 방향(꺾는 각 순서: 가장 오른쪽 r, 가운데 s, 가장 왼쪽 l,
    같은 갈래 u), 역할(큰길·옆길 A·옆길 B)."""
    p = PLACES[tls]
    node = net.getNode(tls)
    ins = {e.getID(): e for e in node.getIncoming() if e.getFunction() != "internal"}
    outs = {e.getID(): e for e in node.getOutgoing() if e.getFunction() != "internal"}
    if set(ins) != set(p["main_in"] + p["side_in"]) or len(outs) != 4:
        raise ValueError(f"{tls}: 진입 도로가 설정과 다르거나 진출이 4개가 아닙니다: {sorted(ins)} {sorted(outs)}")
    own = {}
    for a, e in ins.items():
        m = [b for b, o in outs.items() if o.getToNode().getID() == e.getFromNode().getID()]
        if len(m) != 1:
            raise ValueError(f"{tls}: {a}의 같은 갈래 진출 도로를 못 찾았습니다: {m}")
        own[a] = m[0]
    kind, angle = {}, {}
    for a, e in ins.items():
        h_in = _heading(e.getShape(), True)
        turns = {b: (_heading(o.getShape(), False) - h_in + 540) % 360 - 180 for b, o in outs.items() if b != own[a]}
        for b, k in zip(sorted(turns, key=lambda b: -turns[b]), ("r", "s", "l")):
            kind[f"{a}>{b}"], angle[f"{a}>{b}"] = k, round(turns[b])
        kind[f"{a}>{own[a]}"] = "u"
    role = {**{a: "main" for a in p["main_in"]}, p["side_in"][0]: "sideA", p["side_in"][1]: "sideB"}
    out_role = {own[a]: r for a, r in role.items()}
    return {"own_out": own, "kind": kind, "angle": angle, "role": role, "out_role": out_role,
            "main_out": [own[a] for a in p["main_in"]], "side_out": [own[a] for a in p["side_in"]]}


def missing_connections(net12: Path) -> list[dict]:
    """네 갈래가 서로 다 갈 수 있게(유턴 빼고) 지금 지도에 빠진 연결. 우회전·직진 = 맨 오른쪽 차로끼리, 좌회전 = 맨 왼쪽 차로끼리."""
    net = _sumolib().net.readNet(str(net12))
    out = []
    for tls in NEW:
        g = geometry(net, tls)
        for a in PLACES[tls]["main_in"] + PLACES[tls]["side_in"]:
            e = net.getEdge(a)
            have = {t.getID() for t in e.getOutgoing()}
            for b in g["main_out"] + g["side_out"]:
                if b == g["own_out"][a] or b in have:
                    continue
                k = g["kind"][f"{a}>{b}"]
                o = net.getEdge(b)
                fl, tl = (0, 0) if k in ("r", "s") else (e.getLaneNumber() - 1, o.getLaneNumber() - 1)
                out.append({"tls": tls, "from": a, "to": b, "fromLane": str(fl), "toLane": str(tl), "turn": k, "angle_deg": g["angle"][f"{a}>{b}"]})
    return out


def _bytes(el: ET.Element) -> bytes:
    """요소 내용(뒤에 붙은 줄바꿈 공백은 뺌: 옆에 새 요소가 끼면 공백만 달라진다)."""
    tail, el.tail = el.tail, None
    try:
        return ET.tostring(el)
    finally:
        el.tail = tail


def _items(root: ET.Element, nodes: set[str]) -> dict:
    """지도 비교용: 새 곳(nodes)의 교차로·안쪽 도로·신호 연결을 뺀 모든 요소."""
    inner = tuple(f":{n}_" for n in nodes)
    out = {}
    for el in root:
        t, i = el.tag, el.get("id")
        if t == "edge":
            if el.get("function") == "internal" and i.startswith(inner):
                continue
            out[("edge", i)] = _bytes(el)
        elif t == "junction":
            if i in nodes or i.startswith(inner):
                continue
            out[("junction", i)] = _bytes(el)
        elif t == "connection":
            if el.get("from", "").startswith(inner) or el.get("via", "").startswith(inner) or el.get("tl") in nodes:
                continue
            out[("connection", el.get("from"), el.get("to"), el.get("fromLane"), el.get("toLane"))] = _bytes(el)
        elif t == "tlLogic":
            out[("tlLogic", i)] = _bytes(el)
        else:
            out[(t, i)] = _bytes(el)
    return out


def net_diff(net12: Path, net_new: Path) -> dict:
    a, b = _items(ET.parse(net12).getroot(), set(NEW)), _items(ET.parse(net_new).getroot(), set(NEW))
    return {"only_net12": sorted(map(list, (k for k in a if k not in b))), "only_new": sorted(map(list, (k for k in b if k not in a))),
            "changed": sorted(map(list, (k for k in a if k in b and a[k] != b[k])))}


def diff_ok(diff: dict) -> bool:
    return not diff["only_net12"] and not diff["changed"] and diff["only_new"] == sorted(["tlLogic", t] for t in NEW)


def _edge_block(text: str, eid: str) -> str:
    m = re.search(rf'    <edge id="{re.escape(eid)}" .*?</edge>\n', text, re.S)
    if not m:
        raise ValueError(f"도로 {eid}가 지도에 없습니다")
    return m.group(0)


def build_net(net12: Path, out: Path) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    cons = missing_connections(net12)
    con_file = out.parent / "new.con.xml"
    root = ET.Element("connections")
    for c in cons:
        ET.SubElement(root, "connection", {k: c[k] for k in ("from", "to", "fromLane", "toLane")})
    ET.ElementTree(root).write(con_file, encoding="utf-8", xml_declaration=True)
    raw = out.parent / "net_raw.net.xml"
    cmd = [_sumolib().checkBinary("netconvert"), "-s", str(net12), "-x", str(con_file), "--tls.set", ",".join(NEW), "-o", str(raw)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"netconvert 실패: {r.stderr[-1500:]}")
    t12, tn = Path(net12).read_text(), raw.read_text()
    for eid in RESTORE_EDGES:
        tn = tn.replace(_edge_block(tn, eid), _edge_block(t12, eid))
    out.write_text(tn)
    raw.unlink()
    diff = net_diff(net12, out)
    if not diff_ok(diff):
        raise SystemExit(f"새 곳 밖이 바뀌었습니다: {json.dumps(diff)[:800]}")
    return {"net12": Path(net12).name, "net12_sha256": _sha(net12), "net_sha256": _sha(out), "added_connections": cons,
            "netconvert": " ".join(["netconvert", "-s", Path(net12).name, "-x", con_file.name, "--tls.set", ",".join(NEW)]), "restored_edges": list(RESTORE_EDGES),
            "diff": diff, "netconvert_warnings": [ln for ln in r.stderr.splitlines() if ln.startswith("Warning")]}


def tl_links(net: Path, tls: str) -> dict[int, dict]:
    out = {}
    for c in ET.parse(net).getroot().iter("connection"):
        if c.get("tl") == tls:
            out[int(c.get("linkIndex"))] = {k: c.get(k) for k in ("from", "to", "fromLane", "toLane", "dir", "via")}
    if sorted(out) != list(range(len(out))):
        raise ValueError(f"{tls}: 연결 번호가 0부터 이어지지 않습니다")
    return out


def design_greens(links: dict[int, dict], geo: dict) -> list[str]:
    """녹색 4개: 0 큰길 직진, 1 큰길 좌회전 + 유턴, 2 옆길 A(우회전 빼고 모두), 3 옆길 B. 우회전은 늘 양보(g). 방향은 꺾는 각 순서."""
    kind = lambda a: geo["kind"][f"{a['from']}>{a['to']}"]  # noqa: E731
    role = lambda a: geo["role"][a["from"]]  # noqa: E731
    rules = [lambda a: role(a) == "main" and kind(a) == "s",
             lambda a: role(a) == "main" and kind(a) in ("l", "u"),
             lambda a: role(a) == "sideA" and kind(a) != "r",
             lambda a: role(a) == "sideB" and kind(a) != "r"]
    greens = ["".join("g" if kind(links[i]) == "r" else ("G" if f(links[i]) else "r") for i in sorted(links)) for f in rules]
    unused = [i for i in links if all(g[i] == "r" for g in greens)]
    if unused or any("G" not in g for g in greens):
        raise ValueError(f"어느 녹색에도 들지 않는 연결 {unused} 또는 우선 연결이 없는 녹색")
    return greens


def same_phase_conflicts(rnet, tls: str, links: dict[int, dict], greens: list[str]) -> dict:
    """같은 녹색 안에서 둘 다 우선(G)인데 교차로 안 길이 겹치거나 같은 진출로 드는 연결 쌍(같은 진입 도로끼리는 뺌). 있으면 안 된다."""
    import eq12_rules as rr
    paths = {i: rnet.internal_path(rnet.tl_links[tls][i]) for i in links}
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
                elif rr.conflict(paths[i], paths[j], rr.DESIGN["gap_m"]) is not None:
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
    net = _sumolib().net.readNet(str(NET_NEW), withInternal=False)
    return {e.getID(): e.getLength() / max(e.getSpeed(), 1.0) for e in net.getEdges()}


@functools.lru_cache(maxsize=1)
def _geo_all() -> dict:
    net = _sumolib().net.readNet(str(NET_NEW))
    return {t: geometry(net, t) for t in NEW}


@functools.lru_cache(maxsize=1)
def _pairs() -> dict[tuple[str, str], str]:
    """새 곳 연결(진입, 진출) → 곳."""
    return {(a["from"], a["to"]): t for t in NEW for a in tl_links(NET_NEW, t).values()}


@functools.lru_cache(maxsize=4)
def day_info(date: str) -> dict:
    """그날 원래 차 중 새 곳을 지나는 차(도착 어림 = 출발 + 빈 도로 시간):
    counts[곳][시간][(진입, 진출)] 대수, passing[곳][큰길 진입] = (차, 도착, 출발, 경로 앞부분), suffix[곳][큰길 진출] = (지나는 시각, 차, 경로 뒷부분)."""
    cost, pairs, geo = _edge_cost(), _pairs(), _geo_all()
    root = ET.parse(demand_path(date)).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route")}
    counts = {t: defaultdict(Counter) for t in NEW}
    passing = {t: {e: [] for e in PLACES[t]["main_in"]} for t in NEW}
    suffix = {t: {e: [] for e in geo[t]["main_out"]} for t in NEW}
    for v in root.iter("vehicle"):
        edges = routes[v.get("route")]
        dep = t = float(v.get("depart"))
        for k in range(len(edges) - 1):
            t += cost.get(edges[k], 0.0)
            tls = pairs.get((edges[k], edges[k + 1]))
            if tls is None:
                continue
            counts[tls][int(t // 3600)][(edges[k], edges[k + 1])] += 1
            if edges[k] in passing[tls]:
                passing[tls][edges[k]].append((v.get("id"), t, dep, tuple(edges[:k + 1])))
            if edges[k + 1] in suffix[tls]:
                suffix[tls][edges[k + 1]].append((t, v.get("id"), tuple(edges[k + 1:])))
    for t in NEW:
        for e in suffix[t]:
            suffix[t][e].sort()
    return {"counts": {t: {h: dict(c) for h, c in counts[t].items()} for t in NEW}, "passing": passing, "suffix": suffix}


def main_flow(info: dict, tls: str, hour: int) -> dict[str, int]:
    c = info["counts"][tls].get(hour, {})
    return {e: sum(n for (a, _), n in c.items() if a == e) for e in PLACES[tls]["main_in"]}


@functools.lru_cache(maxsize=4)
def synthetic(date: str) -> tuple:
    """그날 만든 차(가정, 사전 등록 14절). 같은 날짜면 언제 불러도 같다. (이름, 출발, 경로, 차종) 묶음, 출발 순.
    옆길 차: 한 방향 = 그 시간 큰길 두 방향 평균 × 15%, 맞은편 옆길 40%·큰길 두 방향 30%씩. 큰길 → 옆길: 각 방향 8%(옆길 둘 반반, 기존 차에 더함)."""
    info, geo, cost, D = day_info(date), _geo_all(), _edge_cost(), DEMAND
    have = set(_pairs())
    out = []
    for i, tls in enumerate(NEW):
        g, p = geo[tls], PLACES[tls]
        for side, s_in in zip("ab", p["side_in"]):
            other = g["side_out"][1 - p["side_in"].index(s_in)]
            dests = [(b, D["side_split"]["other_side"] if b == other else D["side_split"]["main_each"]) for b in (other, *g["main_out"]) if (s_in, b) in have]
            rng = random.Random(f"{D['salt']}|{date}|{tls}|side|{s_in}")
            k = 0
            for h in range(24):
                lam = D["side_share"] * statistics.fmean(main_flow(info, tls, h).values())       # 대/시간
                if lam <= 0:
                    continue
                t = h * 3600.0
                while True:
                    t += rng.expovariate(lam / 3600.0)
                    if t >= (h + 1) * 3600.0:
                        break
                    to = rng.choices([b for b, _ in dests], [w for _, w in dests])[0]
                    if to in g["side_out"]:
                        edges = (s_in, to)
                    else:
                        pool = info["suffix"][tls][to]
                        at = t + cost.get(s_in, 0.0)
                        lo, hi = bisect.bisect_left(pool, (at - D["match_s"],)), bisect.bisect_right(pool, (at + D["match_s"], "￿"))
                        cand = pool[lo:hi] or [min(pool, key=lambda q: abs(q[0] - at))]
                        edges = (s_in, *rng.choice(cand)[2])
                    out.append((f"{PREFIX}{i}s{side}{k:05d}", round(t, 2), edges, D["type"]))
                    k += 1
        seen: set[str] = set()                         # 한 차가 같은 곳을 두 번 지나면 첫 번째만(이름이 겹치면 SUMO가 멈춘다, 366절)
        for e_in in p["main_in"]:
            sides = sorted(b for b in g["side_out"] if (e_in, b) in have)
            for vid, _, dep, prefix in sorted(info["passing"][tls][e_in], key=lambda q: q[1]):
                if vid in seen:
                    continue
                seen.add(vid)
                rng = random.Random(f"{D['salt']}|{date}|{tls}|turn|{vid}")
                if rng.random() >= D["turn_share"]:
                    continue
                to = rng.choice(sides)
                out.append((f"{PREFIX}{i}t{vid}", round(dep + rng.uniform(0.0, D["jitter_s"]), 2), (*prefix, to), D["type"]))
    out.sort(key=lambda v: (v[1], v[0]))
    return tuple(out)


# ----------------------------------------------------------------------------- 고정 계획(시간대별)
def hourly_flows(tls: str, dates: list[str]) -> dict[int, dict]:
    """학습 날짜 평균, 시간 → (진입, 진출) → 대/시간(원래 차 + 만든 차)."""
    pairs = {p for p, t in _pairs().items() if t == tls}
    acc = defaultdict(Counter)
    for date in dates:
        info = day_info(date)
        for h, c in info["counts"][tls].items():
            acc[h].update(c)
        for _, dep, edges, _ in synthetic(date):
            t = dep
            for k in range(len(edges) - 1):
                t += _edge_cost().get(edges[k], 0.0)
                if (edges[k], edges[k + 1]) in pairs:
                    acc[int(t // 3600)][(edges[k], edges[k + 1])] += 1
                    break
    return {h: {p: n / len(dates) for p, n in acc[h].items()} for h in range(24)}


def phase_y(links: dict[int, dict], greens: list[str], flows: dict) -> list[float]:
    """녹색마다 흐름 비율: 진입 도로마다 (우선 연결 + 같은 차로를 쓰는 양보 연결)의 흐름 ÷ (포화 1,800 × 우선 연결 차로 수), 그중 가장 큰 값."""
    s = PLAN["saturation_vphpl"]
    y = []
    for g in greens:
        best = 0.0
        for a in sorted({ln["from"] for ln in links.values()}):
            prio = [i for i, ln in links.items() if ln["from"] == a and g[i] == "G"]
            if not prio:
                continue
            lanes = {links[i]["fromLane"] for i in prio}
            group = prio + [i for i, ln in links.items() if ln["from"] == a and g[i] == "g" and ln["fromLane"] in lanes]
            flow = sum(flows.get(p, 0.0) for p in {(links[i]["from"], links[i]["to"]) for i in group})
            best = max(best, flow / (s * len(lanes)))
        y.append(best)
    return y


def webster(y: list[float], phase_min: list[int], ig: list[int]) -> dict:
    """주기 = max(Webster, 녹색마다 포화도 0.9를 지키는 가장 짧은 주기, 최소 녹색 합 + 전환), 최대 180초. 녹색은 흐름 비율로 나누되 최소 녹색 이상."""
    lost = sum(ig)
    Y = sum(y)
    c_min = sum(phase_min) + lost
    c0 = (1.5 * lost + 5) / (1 - Y) if Y < 0.95 else math.inf
    x = PLAN["target_saturation"]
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


@functools.lru_cache(maxsize=None)
def plan_seconds(tls: str) -> tuple:
    c = config()["places"][tls]
    sec = day_seconds(c["plan"]["hours"], c["rules"]["greens"], {k: v["pet1"] for k, v in c["all_red"].items()})
    if hashlib.sha256("\n".join(sec).encode()).hexdigest() != c["plan"]["seconds_sha256"]:
        raise SystemExit(f"{tls}: 고정 계획이 설정과 다릅니다.")
    return tuple(sec)


def plan_program(tls: str) -> list[tuple[int, str]]:
    import network_signals as ns
    return ns.compress(list(plan_seconds(tls)))


# ----------------------------------------------------------------------------- 설정 만들기
def training_dates() -> list[str]:
    r1 = json.loads((PROJECT / "config/eq12_r1_v1.json").read_text())
    return sorted({str(w["date"]) for w in r1["data"]["windows"]})


def build_place(rnet, tls: str, geo: dict, dates: list[str]) -> dict:
    import eq12_rules as rr
    links = tl_links(NET_NEW, tls)
    greens = design_greens(links, geo)
    conflicts = same_phase_conflicts(rnet, tls, links, greens)
    if any(conflicts.values()):
        raise SystemExit(f"{tls}: 같은 녹색 안에서 우선 연결이 겹칩니다: {conflicts}")
    legs, link_legs = rr.legs_of(rnet, tls)
    if len(legs) != 4 or any(len(g["in"]) != 1 for g in legs.values()):
        raise SystemExit(f"{tls}: 다리가 4개·진입 1개씩이 아닙니다: {legs}")
    lengths = {name: round(rr._width_sum(rnet, g), 2) for name, g in legs.items()}
    serving = rr.serving_phases(greens, legs, link_legs)
    if any(not v for v in serving.values()):
        raise SystemExit(f"{tls}: 횡단보도를 열어 주는 녹색이 없는 다리: {serving}")
    cw = rr.crosswalks(serving, lengths)
    phase_min = [max([rr.VEHICLE_MIN_GREEN] + [rr.WALK_START_S + math.ceil(c["length_m"] / rr.WALK_SPEED_MPS) for c in cw.values() if k in c["phases"]])
                 for k in range(len(greens))]
    inter = rr.intergreen(rnet, tls, greens)
    all_red = {k: {"pet1": int(v["all_red_s"]), "geometry_upper_s": int(v["all_red_s"]), "source": "지도 모양 계산(실제 운영이 없어 PET 대신 위쪽 값)"}
               for k, v in inter.items()}
    ig = [ec.YELLOW_S + all_red[f"{k}>{(k + 1) % 4}"]["pet1"] for k in range(4)]
    flows = hourly_flows(tls, dates)
    hours = [{"hour": h, **webster(phase_y(links, greens, flows[h]), phase_min, ig)} for h in range(24)]
    sec = day_seconds(hours, greens, {k: v["pet1"] for k, v in all_red.items()})
    waits = rr.max_waits({"plan": sec}, greens, cw)
    runs = rr.actual_green_runs({"plan": sec}, greens)
    for k, r in enumerate(runs):
        d = r.pop("durations")
        r["below_rule_min"] = round(sum(x < phase_min[k] for x in d) / max(1, len(d)), 3)
        if min(d) < phase_min[k]:
            raise SystemExit(f"{tls}: 고정 계획 녹색이 최소 녹색보다 짧습니다")
    rules = {"greens": greens, "legs": legs, "crossing_length_m": lengths, "serving": serving,
             "crosswalks": {n: {**c, **waits[n]} for n, c in cw.items()}, "unserved_legs": [], "phase_min_s": phase_min,
             "actual_green_s": runs, "actual_transitions": dict(rr.actual_transitions({"plan": sec}, greens)), "intergreen": inter,
             "source": "고정 계획(시간대별)에서 계산; 정의는 eq12_rules와 같음"}
    if any(c["max_wait_s"] is None for c in rules["crosswalks"].values()):
        raise SystemExit(f"{tls}: 횡단보도 대기를 잴 수 없습니다")
    return {"note": PLACES[tls]["note"], "geometry": geo,
            "links": {str(i): {k: a[k] for k in ("from", "to", "fromLane", "toLane", "dir")} | {"kind": geo["kind"][f"{a['from']}>{a['to']}"]} for i, a in links.items()},
            "same_phase_conflicts": conflicts, "rules": rules, "all_red": all_red,
            "min_green": {"phase_min_rule_s": phase_min, "phase_min_s": phase_min, "source": "고정 계획 녹색이 모두 규칙 값 이상이라 규칙 값 그대로"},
            "plan": {"hours": hours, "seconds_sha256": hashlib.sha256("\n".join(sec).encode()).hexdigest(),
                     "flows_vph": {str(h): {f"{a}>{b}": round(n, 1) for (a, b), n in sorted(flows[h].items())} for h in range(24)}}}


def build() -> dict:
    import eq12_rules as rr
    import network_map as nm
    for f in (_edge_cost, _geo_all, _pairs, day_info, synthetic, plan_seconds, config):
        f.cache_clear()
    net12 = nm.network_12()
    netrep = build_net(net12, NET_NEW)
    rnet = rr.Net(NET_NEW)
    geo = _geo_all()
    dates = training_dates()
    places = {t: build_place(rnet, t, geo[t], dates) for t in NEW}
    vw = json.loads((PROJECT / "config/eq12_vehicle_wait_v1.json").read_text())["max_cumulative_wait_s"]
    fixc = json.loads((PROJECT / "config/eq12_fixc_v1.json").read_text())
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 14절(추가 탐색, 새 교차로 붙이기, 11/22 3곳으로 고침)", "new": NEW,
           "net": {**netrep, "path": NET_NEW.relative_to(PROJECT).as_posix()}, "places": places,
           "vehicle_wait_s": float(statistics.median(vw.values())), "vehicle_wait_rule": VEHICLE_WAIT_RULE,
           "demand": DEMAND, "plan": {**PLAN, "training_dates": dates},
           "judge": {"source": "config/eq12_fixc_v1.json judge 46조각(검증 2일)", "windows": fixc["judge"]["windows"], "seeds": SEEDS},
           "models": MODELS, "mark": MARK, "modes": MODES, "un_config_sha256": _sha(un.CONFIG),
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    config.cache_clear()
    plan_seconds.cache_clear()
    return cfg


@functools.lru_cache(maxsize=1)
def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT or cfg.get("new") != NEW:
        raise SystemExit("EQ12N13 V2 설정이 아닙니다.")
    if _sha(PROJECT / cfg["net"]["path"]) != cfg["net"]["net_sha256"]:
        raise SystemExit("새 곳 지도가 설정과 다릅니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    if _sha(un.CONFIG) != cfg["un_config_sha256"]:
        raise SystemExit("EQ12UN 설정이 바뀌었습니다.")
    return cfg


# ----------------------------------------------------------------------------- 실행할 때만 바꿔 끼우기
_ORIG: dict = {}


def install() -> None:
    """이 프로세스에서 15곳 실행으로 바꾼다(여러 번 불러도 한 번만). 일꾼 프로세스는 판마다 처음에 부른다."""
    if _ORIG:
        return
    cfg = config()
    import explore_joint2 as ej
    import network_eval as ne
    import network_map as nm
    import network_rl as nr
    import network_signals as ns
    net = PROJECT / cfg["net"]["path"]
    P = cfg["places"]
    _ORIG.update(nm_network_12=nm.network_12, ne_network_12=ne.network_12, network_path=ec._network_path, tls=list(ec.TLS),
                 rules_all=ec.rules_all, all_red_all=ec.all_red_all, min_greens=ec.min_greens, vehicle_waits=ec.vehicle_waits,
                 day_programs=ns.day_programs, window_routes=nr.window_routes, network_metrics=ej.network_metrics)
    nm.network_12 = ne.network_12 = lambda: net
    ec._network_path = lambda: net
    for f in (ec._sumo_net, ec._tl_links, ec.layout):
        f.cache_clear()
    o = _ORIG
    ec.rules_all = functools.lru_cache(maxsize=1)(lambda: {**o["rules_all"](), **{t: P[t]["rules"] for t in NEW}})
    ec.all_red_all = functools.lru_cache(maxsize=1)(lambda: {**o["all_red_all"](), **{t: P[t]["all_red"] for t in NEW}})
    ec.min_greens = functools.lru_cache(maxsize=1)(lambda: {**o["min_greens"](), **{t: [int(v) for v in P[t]["min_green"]["phase_min_s"]] for t in NEW}})
    ec.vehicle_waits = functools.lru_cache(maxsize=1)(lambda: {**o["vehicle_waits"](), **{t: float(cfg["vehicle_wait_s"]) for t in NEW}})
    ec.TLS = [*o["tls"], *NEW]

    def day_programs(date):
        programs, info = o["day_programs"](date)
        return {**programs, **{t: plan_program(t) for t in NEW}}, {**info, **{t: {"source": "EQ12N13 고정 계획(시간대별)"} for t in NEW}}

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
    ids = [v.get("id") for v in vehicles] + [a[0] for a in add]
    if len(set(ids)) != len(ids):                      # 이름이 겹치면 SUMO가 판 중간에 멈추므로 미리 멈춘다(366절)
        raise ValueError(f"차 이름이 겹칩니다: {sorted(k for k, n in Counter(ids).items() if n > 1)[:5]}")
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
            store.append((int(t), {x: conn.trafficlight.getRedYellowGreenState(x) for x in NEW}))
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
            rows.append({**base, "name": f"{d}_{h:02d}_fixed_{s}", "policy": "fixed", "model_name": None, "mode": "f"})
            for m in cfg["models"]:
                for mode in ("h", "c"):
                    rows.append({**base, "name": f"{d}_{h:02d}_{m}{mode}_{s}", "policy": f"{m}{mode}", "model_name": m, "mode": mode})
    return rows


def shard_jobs(cfg: dict, out: Path, work: Path, shard: int) -> tuple[list[dict], list[dict]]:
    """조각 k: 고정 판의 k번째 몫 + 신경망 k의 H·C 판."""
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
        with un.held(set(NEW) if job["mode"] == "h" else set()):
            r = er.run_window(job, make)
        r["model"] = {"name": job["model_name"], "model_sha256": _sha(Path(job["model"]) / "model.npz")}
    r["mode"] = job["mode"]
    r["seat_stats"] = {x: dict(s.stats) for x, s in seats.items()}
    r["n13"] = {"experiment": EXPERIMENT, "net_sha256": config()["net"]["net_sha256"], "tls": list(ec.TLS)}
    rd._write_run(Path(job["out"]) / "runs" / f"{job['name']}.json.gz", r)
    return {"name": r["name"], "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- 점검
def _check_job(work: Path, tag: str) -> dict:
    import eq12_run as er
    d, h = CHECK["window"]
    ho = er.handover_of(d, h)
    return {"name": f"{d}_{h:02d}_{tag}_{CHECK['seed']}", "date": d, "hour": int(h), "seed": CHECK["seed"], "handover": ho, "work": str(work), "policy": tag,
            "until": ho + CHECK["seconds"]}


def check_worker(work: str) -> dict:
    """일꾼 하나에서(spawn): (1) 지도 대조, (2) 만든 차가 조각 차 파일에 들어감, (3) 고정·H에서 새 곳 신호 = 고정 계획(1초 단위),
    (4) C에서 새 곳마다 넘겨받아 판단(최소 녹색 위반 0), (5) 이웃 구간이 새 신호에서 끊김."""
    import eq12_run as er
    import network_rl as nr
    install()
    cfg = config()
    work = Path(work)
    rep: dict = {"tls": list(ec.TLS)}
    rep["net_same_outside_new"] = diff_ok(net_diff(_ORIG["nm_network_12"](), PROJECT / cfg["net"]["path"]))
    rep["layouts"] = {}
    for t in NEW:
        lay = ec.layout(t)
        ins = set(lay.in_edge.values())
        rep["layouts"][t] = {"legs": lay.legs, "phase_min": lay.phase_min, "zone_edges": len(lay.zone), "nodes": lay.nodes, "vehicle_max_wait": lay.vehicle_max_wait,
                             "neighbors_reaching_in_edges": sorted(x for x in ec.TLS if x != t and ins & set(ec.layout(x).zone))}
    d, h = CHECK["window"]
    origin = int(h) * 3600 - nr.WARMUP_S
    rf = work / "routes_check.rou.xml"
    work.mkdir(parents=True, exist_ok=True)
    n, _ = nr.window_routes(demand_path(d), origin, nr.WARMUP_S + nr.CONTROL_S, rf, None)
    ids = [v.get("id") for v in ET.parse(rf).getroot().iter("vehicle")]
    deps = [float(v.get("depart")) for v in ET.parse(rf).getroot().iter("vehicle")]
    rep["routes"] = {"vehicles": n, "synthetic": {t: sum(i.startswith(f"{PREFIX}{k}") for i in ids) for k, t in enumerate(NEW)},
                     "sorted": deps == sorted(deps), "unique": len(set(ids)) == len(ids)}
    rep["synthetic_same_twice"] = synthetic.__wrapped__(d) == synthetic(d)
    plans = {t: plan_seconds(t) for t in NEW}
    sig = {}
    for tag, mode in (("fixed", "f"), ("chk_h", "h"), ("chk_c", "c")):
        store: list = []
        job = _check_job(work, tag)
        maker = None if mode == "f" else (lambda x: ec.cycle_chooser(0))
        with recording(store), un.held(set(NEW) if mode == "h" else set()):
            r = er.run_window(job, maker)
        # 1초 걸음이 끝난 뒤 읽으므로 기록 시각 t의 상태 = 계획의 (t − 1)초 상태(맥에서 400초 확인: 어긋남 −1에서 100%, 0에서 91%)
        match = {x: sum(s[x] == plans[x][origin + t - 1] for t, s in store) / max(1, len(store)) for x in NEW}
        sig[tag] = {"seconds": len(store), "plan_match": match, "places": len(r["places"]),
                    "new_places": {x: {k: r["places"][x][k] for k in ("vehicles", "mean_delay_s")} for x in NEW},
                    "new_signals": {x: r["signals"].get(x) for x in NEW},
                    "min_green_violations": sum(s.get("min_green_violations", 0) for s in r["signals"].values()), "place_collisions": r["place_collisions"]}
    rep["runs"] = sig
    c_ok = all((sig["chk_c"]["new_signals"][x] or {}).get("taken_over") == 1 and (sig["chk_c"]["new_signals"][x] or {}).get("decisions", 0) > 0 for x in NEW)
    rep["ok"] = bool(rep["net_same_outside_new"] and all(v > 0 for v in rep["routes"]["synthetic"].values()) and rep["routes"]["sorted"] and rep["routes"]["unique"]
                     and rep["synthetic_same_twice"] and len(rep["tls"]) == 12 + len(NEW)
                     and all(v == 1.0 for tag in ("fixed", "chk_h") for v in sig[tag]["plan_match"].values())
                     and all(sig["fixed"]["new_places"][x]["vehicles"] > 0 for x in NEW)
                     and all((sig["chk_h"]["new_signals"][x] or {}).get("decisions", 0) == 0 for x in NEW)
                     and c_ok and sig["chk_c"]["min_green_violations"] == 0)
    return rep


def check(out: Path, work: Path) -> dict:
    with rd.pool_of(1) as pool:
        return pool.submit(check_worker, str(work)).result()


# ----------------------------------------------------------------------------- Colab 조각 실행
def _model_ready(models_root: Path, name: str) -> Path | None:
    p = Path(models_root) / name / "marks" / f"e{MARK}"
    return p if (p / "manifest.json").exists() and (p / "model.npz").exists() else None


def _pool_run(jobs: list[dict], workers: int, status: Path, phase: str, extra: dict) -> int:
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
    return failed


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
    count = lambda: sum(have(j) for j in fixed + model)  # noqa: E731
    f1 = _pool_run([j for j in fixed if not have(j)], workers, status, "fixed", {"jobs": total, "finished": count()})
    name = cfg["models"][shard]
    while (src := _model_ready(models_root, name)) is None:
        _write_json(status, {"phase": "wait_model", "model": name, "jobs": total, "finished": count(), "failed": f1, "done": False, "ok": f1 == 0})
        print(time.strftime("%H:%M"), f"{name} {MARK}판 저장을 기다립니다(EQ12UN 학습 중)", flush=True)
        time.sleep(wait_s)
    dest = work / "model"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
    pp.load_mark(dest)
    f2 = _pool_run([{**j, "model": str(dest)} for j in model if not have(j)], workers, status, "model", {"jobs": total, "model": name, "finished": count()})
    left = total - count()
    _write_json(status, {"phase": "done", "jobs": total, "finished": total - left, "failed": f1 + f2, "done": True, "ok": f1 + f2 == 0 and left == 0})
    return 0 if f1 + f2 == 0 and left == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _get(kind: str, x: str | None = None):
    if kind == "place":
        return im._place(x)
    if kind == "network":
        return im._net
    return lambda r: (r["network"][kind]["mean_delay_s"], r["network"][kind]["total_delay_s"], r["network"][kind]["vehicles"])


def _verdict(g: dict, better: str, worse: str) -> str:
    return better if g["t95"][0] > 0 else (worse if g["t95"][1] < 0 else "구분 안 됨")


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
        if p != "fixed":
            by[p[-1].upper()][w].append(r)               # H·C 묶음(신경망 4개 × SUMO 난수 3)
    need = {"fixed": len(SEEDS), "H": len(SEEDS) * len(cfg["models"]), "C": len(SEEDS) * len(cfg["models"])}
    full = sorted(w for w in by["fixed"] if all(len(by[p].get(w, [])) == need[p] for p in need))
    sub = {p: {w: by[p][w] for w in full} for p in by}
    rep: dict = {"experiment": EXPERIMENT, "new": NEW, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    if full:
        rows = {}
        targets = [*((f"new:{t}", "place", t) for t in NEW), ("network", "network", None), ("network_real", "real", None), ("network_synthetic", "synthetic", None),
                   *((x, "place", x) for x in un.ec.TLS if x not in NEW)]
        for key, kind, x in targets:
            get = _get(kind, x)
            row = {"C_vs_H": im._paired(sub["C"], sub["H"], get), "C_vs_F": im._paired(sub["C"], sub["fixed"], get), "H_vs_F": im._paired(sub["H"], sub["fixed"], get)}
            row["per_model_C_vs_H"] = {m: im._paired(sub[f"{m}c"], sub[f"{m}h"], get)["gain_s"] for m in cfg["models"] if f"{m}c" in sub}
            rows[key] = row
        rep["rows"] = rows
        rep["verdict"] = {t: {"C_minus_H_s": rows[f"new:{t}"]["C_vs_H"]["gain_s"], "t95": rows[f"new:{t}"]["C_vs_H"]["t95"],
                              "reading": _verdict(rows[f"new:{t}"]["C_vs_H"], "새 곳에서 고정 계획보다 낫다", "고정 계획보다 못하다")} for t in NEW}
        rep["verdict"]["network"] = _verdict(rows["network"]["C_vs_H"], "도로망 짧아짐", "도로망 길어짐")

        def safety(p):
            rs = [r for v in sub[p].values() for r in v]
            sg = lambda r, x, k: (r["signals"].get(x) or {}).get(k, 0)  # noqa: E731
            return {"new_place_collisions": sum(r["place_collisions"].get(x, 0) for r in rs for x in NEW), "place_collisions": sum(sum(r["place_collisions"].values()) for r in rs),
                    "collisions_total": sum(r.get("collisions_total") or 0 for r in rs),
                    "min_green_violations": sum(sum(s.get("min_green_violations", 0) for s in r["signals"].values()) for r in rs),
                    "new_ped_infeasible": sum(sg(r, x, "ped_infeasible") for r in rs for x in NEW), "new_decisions": sum(sg(r, x, "decisions") for r in rs for x in NEW)}
        rep["safety"] = {p: safety(p) for p in ("fixed", "H", "C")}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "n13_summary.json", rep)
    (out / "n13_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 새 교차로 3곳 붙이기(판 {rep['runs']}/{rep['expected_runs']}, 검증 2일 {rep['windows']}조각, 추가 탐색)", "",
         "고정 = 15곳 모두 고정. H = 12곳 신경망 + 새 3곳 고정 계획. C = 15곳 모두 신경망(곳 구분 없는 PPO 4개, 새 곳은 처음 봄). H·C = 신경망 4개 × SUMO 난수 3 평균. + = 앞쪽이 짧음.", ""]
    if not rep.get("rows"):
        return "\n".join(L) + "(판이 모자람)\n"
    names = {"network": "도로망(전체)", "network_real": "도로망(원래 차)", "network_synthetic": "도로망(만든 차)", **{f"new:{t}": f"**새 곳 {t}**" for t in rep["new"]}}
    L += ["| 대상 | 고정 | H | C | C − H [t95] | C − 고정 [t95] | H − 고정 [t95] |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in rep["rows"].items():
        a, b, c = v["C_vs_H"], v["C_vs_F"], v["H_vs_F"]
        L.append(f"| {names.get(k, k)} | {b['b_s']:.2f} | {a['b_s']:.2f} | {a['a_s']:.2f} | {a['gain_s']:+.2f} [{a['t95'][0]:+.2f}, {a['t95'][1]:+.2f}] | "
                 f"{b['gain_s']:+.2f} [{b['t95'][0]:+.2f}, {b['t95'][1]:+.2f}] | {c['gain_s']:+.2f} [{c['t95'][0]:+.2f}, {c['t95'][1]:+.2f}] |")
    L += ["", "## 판정(새 곳마다 C − H)"]
    for t in rep["new"]:
        v = rep["verdict"][t]
        per = ", ".join(f"{m} {g:+.2f}" for m, g in rep["rows"][f"new:{t}"]["per_model_C_vs_H"].items())
        L.append(f"- {t}: {v['reading']} ({v['C_minus_H_s']:+.2f}초 [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]; 신경망별 {per})")
    L += [f"- 도로망: {rep['verdict']['network']}", "",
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
        print(json.dumps({"net_sha256": cfg["net"]["net_sha256"], "added": [(c["tls"], c["from"], c["to"], c["turn"]) for c in cfg["net"]["added_connections"]],
                          "places": {t: {"greens": p["rules"]["greens"], "phase_min": p["rules"]["phase_min_s"],
                                         "all_red": {k: v["pet1"] for k, v in p["all_red"].items()},
                                         "crosswalks": {k: (v["phases"], v["length_m"], v["max_wait_s"]) for k, v in p["rules"]["crosswalks"].items()},
                                         "cycles": [h["cycle_s"] for h in p["plan"]["hours"]], "greens_18h": p["plan"]["hours"][18]["greens_s"],
                                         "dos_18h": p["plan"]["hours"][18]["degree_of_saturation"]} for t, p in cfg["places"].items()}}, ensure_ascii=False, indent=1))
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
