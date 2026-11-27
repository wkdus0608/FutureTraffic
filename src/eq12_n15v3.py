"""EQ12N15 V3(추가 탐색) — 15곳 지도 고친 판(사전 등록 17절, 380·381절).

EQ12N13 V2(14절)의 15곳 지도·녹색 4개·최소 녹색·전환·차량 최대 대기·옆길 차는 그대로 두고, 380절에서 찾은 두 가정만 새 3곳 모두 같은 규칙으로 고친다.

  1) 고정 계획 = 이웃 실제 신호와 연동.
     - 이웃: 새 곳 큰길 진입을 거슬러 올라가 처음 만나는 신호가 기존 12곳 중 하나이면 그 신호다. 그런 진입이 둘이면 학습 11일 원래 차가 더 많이 들어오는 쪽.
       (지도에서 새 3곳 모두 하나씩이다: 204817 ← 204820, 203037 ← 201301, cluster_634204_634264 ← 201305. 204817 북행은 지도 끝 출발 도로라 이웃이 없다.)
     - 이웃이 새 곳 쪽 출구 도로로 보내는 연결 중 하나라도 우선 녹색('G') 또는 황색('y')인 동안을 '보냄'으로 본다(늘 양보 녹색 'g'인 우회전은 빠진다).
       ANCHOR_MIN_S초 이상 이어진 보냄 구간의 시작을 주기 시작으로 쓰되, 앞 시작과 '최소 주기'(최소 녹색 합 + 전환 합)보다 가까우면 건너뛴다.
     - 주기 시작 + δ초(이웃 출구에서 새 곳 정지선까지 빈 도로 이동 시간, 반올림)에 녹색 0(큰길 직진)을 켜고, 녹색 1·2·3은 최소 녹색만 준다.
       남는 시간은 모두 녹색 0이다. 한 주기 녹색 0이 MAX_MAIN_S(120초, 신경망 최대 녹색과 같음)를 넘으면 그 구간을 같은 길이의 주기 여러 개로 나눈다.
     - 그래서 계획은 날마다 이웃의 실제 신호를 따라 다르다. 19일(eq12_rules.DATES)의 1초 상태 해시를 설정에 적고, 실행 때 대조한다.
  2) 큰길 → 옆길로 꺾는 쌍둥이 차(큰길 각 방향 8%)는 넣지 않는다. 실제 수요에서 새 곳 큰길 좌회전·유턴이 없고(204817은 13일 모두 0대),
     좌회전 차로가 짧아(204817 북쪽 10 m) 직진 차로를 막았다(380절). 옆길 차는 그대로 둔다.
  3) 횡단보도 최대 대기·실제 녹색 길이·전환 순서는 새 계획(19일)에서 eq12_rules와 같은 정의로 다시 잰다(기존 12곳이 실제 운영 19일에서 잰 것과 같은 방법).

고정 파일(eq12_common·eq12_run·eq12_new13 등)과 앞 실험 코드는 고치지 않는다. 실행할 때 eq12_new13.install() 위에 바꿔 끼운다(install).

사용:
  .venv/bin/python src/eq12_n15v3.py build        # config/eq12_n15v3.json
  .venv/bin/python src/eq12_n15v3.py show         # 곳마다 이웃·δ·주기·최대 대기 요약
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_new13 as n13  # noqa: E402

EXPERIMENT = "EQ12N15_V3"
CONFIG = PROJECT / "config/eq12_n15v3.json"
NEW = list(n13.NEW)
ANCHOR_MIN_S = 10
MAX_MAIN_S = 120
LOOKUP_M = 600.0
CODE = ("src/eq12_new13.py", "src/eq12_common.py", "src/eq12_rules.py", "src/network_signals.py")
_ORIG: dict = {}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_sec(sec) -> str:
    return hashlib.sha256("\n".join(sec).encode()).hexdigest()


def turn_prefix(tls: str) -> str:
    """eq12_new13.synthetic의 꺾는 쌍둥이 차 이름 머리(곳 번호 i: 'n13_{i}t')."""
    return f"{n13.PREFIX}{NEW.index(tls)}t"


# ----------------------------------------------------------------------------- 이웃 찾기(지도)
def _heading(edge, at_end: bool) -> float:
    s = edge.getShape()
    (x0, y0), (x1, y1) = (s[-2], s[-1]) if at_end else (s[0], s[1])
    return math.atan2(y1 - y0, x1 - x0)


def _turn(a: float, b: float) -> float:
    return abs((b - a + math.pi) % (2 * math.pi) - math.pi)


def upstream(net, main_in: str, node_tls: dict[str, str]) -> dict:
    """큰길 진입 도로에서 거슬러 올라가 처음 만나는 신호. 갈래가 있으면 가장 곧은 앞 도로를 따라간다."""
    cur = net.getEdge(main_in)
    path, length, travel = [], 0.0, 0.0
    while True:
        path.insert(0, cur.getID())
        length += cur.getLength()
        travel += cur.getLength() / max(cur.getSpeed(), 1.0)
        node = cur.getFromNode()
        if node.getID() in node_tls:
            return {"main_in": main_in, "neighbor": node_tls[node.getID()], "path": path, "length_m": round(length, 1), "travel_s": round(travel, 2)}
        preds = [p for p in node.getIncoming() if cur in p.getOutgoing() and p.getFromNode().getID() != cur.getToNode().getID()]
        if not preds or length > LOOKUP_M:
            return {"main_in": main_in, "neighbor": None, "path": path, "length_m": round(length, 1), "travel_s": round(travel, 2),
                    "why": "지도 끝(출발 도로)" if not preds else f"{LOOKUP_M:.0f} m 안에 신호 없음"}
        h = _heading(cur, False)
        cur = min(preds, key=lambda p: _turn(_heading(p, True), h))


def node_tls_map(net) -> dict[str, str]:
    out = {}
    for t in net.getTrafficLights():
        for c in t.getConnections():
            out[c[0].getEdge().getToNode().getID()] = t.getID()
    return out


def choose_neighbor(tls: str, ups: list[dict], dates: list[str]) -> dict:
    real = [u for u in ups if u["neighbor"] is not None and u["neighbor"] not in NEW]
    if not real:
        raise SystemExit(f"{tls}: 큰길 진입 위쪽에 기존 신호가 없습니다: {ups}")
    if len(real) == 1:
        return {**real[0], "rule": "이웃이 하나"}
    flows = {u["main_in"]: sum(n13.main_flow(n13.day_info(d), tls, h)[u["main_in"]] for d in dates for h in range(24)) for u in real}
    best = max(real, key=lambda u: flows[u["main_in"]])
    return {**best, "rule": "학습 11일 원래 차가 더 많은 진입", "flows": flows}


# ----------------------------------------------------------------------------- 연동 계획
def feed_links(neighbor: str, exit_edge: str) -> list[int]:
    links = n13.tl_links(n13.NET_NEW, neighbor)
    return sorted(i for i, a in links.items() if a["to"] == exit_edge)


def anchors(nb_sec: list[str], links: list[int], min_cycle: int) -> list[int]:
    """이웃이 보내는(연결 중 하나라도 'G'·'y') 구간 중 ANCHOR_MIN_S초 이상인 것의 시작. 앞 시작과 min_cycle보다 가까우면 건너뜀."""
    feed = [any(s[i] in "Gy" for i in links) for s in nb_sec]
    starts, t = [], 0
    while t < len(feed):
        if not feed[t]:
            t += 1
            continue
        u = t
        while u < len(feed) and feed[u]:
            u += 1
        if u - t >= ANCHOR_MIN_S:                                       # 이어진 보냄 구간 [t, u)
            starts.append(t)
        t = u
    out: list[int] = []
    for s in starts:
        if not out or s - out[-1] >= min_cycle:
            out.append(s)
    return out


def _cycle(greens: list[str], mins: list[int], ar: dict[str, int], g0: int) -> list[str]:
    sec: list[str] = []
    for k in range(4):
        j = (k + 1) % 4
        sec += [greens[k]] * (g0 if k == 0 else mins[k])
        y = ec.yellow_state(greens[k], greens[j])
        sec += [y] * ec.YELLOW_S + [y.replace("y", "r")] * int(ar[f"{k}>{j}"])
    return sec


def fixed_part(mins: list[int], ar: dict[str, int]) -> int:
    """녹색 1·2·3 최소 + 전환 4번(황색 + 전적색)."""
    return sum(mins[1:]) + sum(ec.YELLOW_S + int(ar[f"{k}>{(k + 1) % 4}"]) for k in range(4))


def segment(greens: list[str], mins: list[int], ar: dict[str, int], L: int) -> list[str]:
    """길이 L초: 녹색 0으로 시작하는 주기 n개(녹색 0이 MAX_MAIN_S 이하가 되도록 가장 적게), 녹색 0 시간은 고르게 나눔. 너무 짧으면 녹색 0만."""
    fp = fixed_part(mins, ar)
    if L < fp + mins[0]:
        return [greens[0]] * L
    n = max(1, math.ceil(L / (MAX_MAIN_S + fp)))
    while n > 1 and (L - n * fp) / n < mins[0]:
        n -= 1
    main = L - n * fp
    g0s = [main // n + (1 if k < main % n else 0) for k in range(n)]
    sec: list[str] = []
    for g0 in g0s:
        sec += _cycle(greens, mins, ar, g0)
    assert len(sec) == L, (len(sec), L)
    return sec


def day_seconds(tls: str, nb_sec: list[str], place: dict, base: dict) -> list[str]:
    greens = base["rules"]["greens"]
    mins = [int(v) for v in base["min_green"]["phase_min_s"]]
    ar = {k: int(v["pet1"]) for k, v in base["all_red"].items()}
    fp = fixed_part(mins, ar)
    st = [a + int(place["delta_s"]) for a in anchors(nb_sec, place["feed_links"], fp + mins[0])]
    st = [a for a in st if 0 < a < 86400]
    bounds = [0, *st, 86400]
    sec: list[str] = []
    for a, b in zip(bounds, bounds[1:]):
        sec += segment(greens, mins, ar, b - a)
    assert len(sec) == 86400
    return sec


# ----------------------------------------------------------------------------- 설정 만들기
def build() -> dict:
    import eq12_rules as rr
    import network_signals as ns
    import sumolib
    base_cfg = n13.config()
    net = sumolib.net.readNet(str(n13.NET_NEW))
    nt = node_tls_map(net)
    dates_train = n13.training_dates()
    places = {}
    for t in NEW:
        b = base_cfg["places"][t]
        ups = [upstream(net, e, nt) for e in n13.PLACES[t]["main_in"]]
        nb = choose_neighbor(t, ups, dates_train)
        mins = [int(v) for v in b["min_green"]["phase_min_s"]]
        ar = {k: int(v["pet1"]) for k, v in b["all_red"].items()}
        places[t] = {"upstream": ups, "neighbor": nb["neighbor"], "neighbor_rule": nb["rule"], "neighbor_flows": nb.get("flows"),
                     "exit_edge": nb["path"][0], "path": nb["path"], "length_m": nb["length_m"], "travel_s": nb["travel_s"], "delta_s": int(round(nb["travel_s"])),
                     "feed_links": feed_links(nb["neighbor"], nb["path"][0]), "min_cycle_s": fixed_part(mins, ar) + mins[0], "fixed_part_s": fixed_part(mins, ar)}
        if not places[t]["feed_links"]:
            raise SystemExit(f"{t}: 이웃 {nb['neighbor']}이 출구 {nb['path'][0]}로 보내는 연결이 없습니다")
    per_day = {t: {} for t in NEW}
    for d in rr.DATES:
        progs, _ = ns.day_programs(d)                                    # 이 프로세스는 바꿔 끼우기 전: 12곳 실제 신호
        for t in NEW:
            nb_sec = [s for dur, s in progs[places[t]["neighbor"]] for _ in range(dur)]
            per_day[t][d] = day_seconds(t, nb_sec, places[t], base_cfg["places"][t])
    for t in NEW:
        b = base_cfg["places"][t]
        greens = b["rules"]["greens"]
        cw = {n: {k: v for k, v in c.items() if k not in ("p99_s", "max_wait_s", "n", "max_s")} for n, c in b["rules"]["crosswalks"].items()}
        waits = rr.max_waits(per_day[t], greens, cw)
        runs = rr.actual_green_runs(per_day[t], greens)
        mins = [int(v) for v in b["min_green"]["phase_min_s"]]
        cycles = []
        for d, sec in per_day[t].items():
            a = [i for i in range(1, 86400) if sec[i] == greens[0] and sec[i - 1] != greens[0]]
            cycles += list(zip(a, a[1:]))
        for k, r in enumerate(runs):
            dd = r.pop("durations")
            r["below_rule_min"] = round(sum(x < mins[k] for x in dd) / max(1, len(dd)), 3)
            if min(dd) < mins[k]:
                raise SystemExit(f"{t}: 연동 계획 녹색 {k}가 최소 녹색보다 짧습니다")
        rules = {**b["rules"], "crosswalks": {n: {**c, **waits[n]} for n, c in cw.items()}, "actual_green_s": runs,
                 "actual_transitions": dict(rr.actual_transitions(per_day[t], greens)),
                 "source": "EQ12N15 V3 연동 계획(19일)에서 계산; 정의는 eq12_rules와 같음(녹색·다리·횡단보도 열어 주는 녹색은 V2 그대로)"}
        if any(c["max_wait_s"] is None for c in rules["crosswalks"].values()):
            raise SystemExit(f"{t}: 횡단보도 대기를 잴 수 없습니다")
        lens = [b2 - a2 for a2, b2 in cycles]
        places[t].update(rules=rules, seconds_sha256={d: _sha_sec(s) for d, s in per_day[t].items()},
                         cycle_s={"median": statistics.median(lens), "p05": sorted(lens)[len(lens) // 20], "p95": sorted(lens)[-len(lens) // 20], "n": len(lens)},
                         v2_crosswalk_max_wait_s={n: c["max_wait_s"] for n, c in b["rules"]["crosswalks"].items()})
    removed = {}
    for d in rr.DATES:
        if d in n13.training_dates() or d in {str(w[0]) for w in base_cfg["judge"]["windows"]}:
            syn = n13.synthetic(d)
            removed[d] = {t: sum(v[0].startswith(turn_prefix(t)) for v in syn) for t in NEW} | {"all": len(syn)}
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 17절(추가 탐색, 15곳 지도 고친 판 V3)",
           "base": "EQ12N13 V2 15곳 지도(config/eq12_n13_v2.json)", "base_config_sha256": _sha(n13.CONFIG), "net_sha256": base_cfg["net"]["net_sha256"],
           "new": NEW, "rules": {"anchor_min_s": ANCHOR_MIN_S, "max_main_s": MAX_MAIN_S, "drop_turn_twins": True, "keep_side_vehicles": True,
                                 "dates": list(rr.DATES)},
           "places": places, "turn_twins_removed": removed, "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    config.cache_clear()
    return cfg


@functools.lru_cache(maxsize=1)
def config() -> dict:
    cfg = json.loads(CONFIG.read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12N15 V3 설정이 아닙니다.")
    if _sha(n13.CONFIG) != cfg["base_config_sha256"]:
        raise SystemExit("EQ12N13 V2 설정이 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 V3 설정을 만든 뒤 바뀌었습니다.")
    return cfg


@functools.lru_cache(maxsize=64)
def plan_seconds(tls: str, date: str, nb_program: tuple) -> tuple:
    """이웃의 그날 실제 신호(압축 목록)로 새 곳 연동 계획을 만들고, 설정에 적은 해시와 대조한다(19일 밖 날짜면 멈춤)."""
    cfg = config()
    p = cfg["places"][tls]
    want = p["seconds_sha256"].get(str(date))
    if want is None:
        raise SystemExit(f"{tls}: {date}는 V3 계획을 만든 날(19일)이 아닙니다.")
    nb_sec = [s for dur, s in nb_program for _ in range(dur)]
    sec = day_seconds(tls, nb_sec, p, n13.config()["places"][tls])
    if _sha_sec(sec) != want:
        raise SystemExit(f"{tls} {date}: V3 연동 계획이 설정과 다릅니다.")
    return tuple(sec)


def rules_v3(tls: str) -> dict:
    return config()["places"][tls]["rules"]


# ----------------------------------------------------------------------------- 바꿔 끼우기
def install() -> None:
    """이 프로세스에서 V3 15곳 실행으로 바꾼다(여러 번 불러도 한 번만). 일꾼 프로세스는 판마다 처음에 부른다."""
    if _ORIG:
        return
    import network_signals as ns
    n13.install()
    cfg = config()
    _ORIG.update(rules_all=ec.rules_all, day_programs=ns.day_programs, synthetic=n13.synthetic)
    o = _ORIG
    ec.rules_all = functools.lru_cache(maxsize=1)(lambda: {**o["rules_all"](), **{t: rules_v3(t) for t in NEW}})
    ec.layout.cache_clear()

    def day_programs(date):
        programs, info = o["day_programs"](date)                         # V2 15곳(12곳 실제 + 새 3곳 V2 계획)
        programs = dict(programs)
        for t in NEW:
            nb = cfg["places"][t]["neighbor"]
            programs[t] = ns.compress(list(plan_seconds(t, str(date), tuple(programs[nb]))))
        return programs, {**info, **{t: {"source": f"EQ12N15 V3 연동 계획(이웃 {cfg['places'][t]['neighbor']}, δ={cfg['places'][t]['delta_s']}초)"} for t in NEW}}

    drop = tuple(turn_prefix(t) for t in NEW)

    @functools.lru_cache(maxsize=4)
    def synthetic(date):
        return tuple(v for v in o["synthetic"](date) if not v[0].startswith(drop))

    ns.day_programs = day_programs
    n13.synthetic = synthetic


def uninstall() -> None:
    """시험용: V3와 V2 바꿔 끼우기를 모두 되돌린다."""
    if _ORIG:
        import network_signals as ns
        ec.rules_all, ns.day_programs, n13.synthetic = _ORIG["rules_all"], _ORIG["day_programs"], _ORIG["synthetic"]
        ec.layout.cache_clear()
        _ORIG.clear()
    n13.uninstall()


def installed() -> bool:
    return bool(_ORIG)


def show() -> str:
    cfg = config()
    base = n13.config()
    L = []
    for t, p in cfg["places"].items():
        v2 = base["places"][t]["plan"]["hours"]
        L.append(f"{t}: 이웃 {p['neighbor']}({p['neighbor_rule']}), 출구 {p['exit_edge']}에서 {p['length_m']} m, δ {p['delta_s']}초, 보내는 연결 {p['feed_links']}, "
                 f"최소 주기 {p['min_cycle_s']}초, 주기 중앙값 {p['cycle_s']['median']}초(5~95% {p['cycle_s']['p05']}~{p['cycle_s']['p95']}, V2 {min(h['cycle_s'] for h in v2)}~{max(h['cycle_s'] for h in v2)}초)")
        for u in p["upstream"]:
            L.append(f"    진입 {u['main_in']}: 위쪽 {u['neighbor'] or u.get('why')} {u['length_m']} m")
        L.append("    횡단보도 최대 대기 V2 → V3: " + ", ".join(f"{n} {p['v2_crosswalk_max_wait_s'][n]} → {c['max_wait_s']}초" for n, c in p["rules"]["crosswalks"].items()))
        L.append("    실제 녹색 중앙값(초): " + ", ".join(f"{k} {r['median_s']}" for k, r in enumerate(p["rules"]["actual_green_s"])))
    L.append("뺀 꺾는 쌍둥이 차(날짜별): " + "; ".join(f"{d} " + ", ".join(f"{k} {v}" for k, v in r.items()) for d, r in list(cfg["turn_twins_removed"].items())[:3]) + " …")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("show")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    print(show())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
