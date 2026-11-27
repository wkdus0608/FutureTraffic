"""EQ12N15 V3·EQ12S15 V3 검사 — SUMO 실행 없음(연동 계획 만들기, 바꿔 끼우기, 설정·판 목록·조각 나눔, 가짜 판으로 요약·조각 고리)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_n15v3 as v3  # noqa: E402
import eq12_new13 as n13  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_s15v3 as sv  # noqa: E402
import eq12_scratch15 as s15  # noqa: E402

GREENS = ["Grrr", "rGrr", "rrGr", "rrrG"]
MINS = [15, 15, 23, 23]
AR = {f"{k}>{(k + 1) % 4}": 4 for k in range(4)}


def nb_states(cycle: int, feed_on: tuple[int, int], days: int = 86400) -> list[str]:
    """가짜 이웃: 연결 0이 주기마다 [a, b) 동안 'G', 그 뒤 3초 'y', 나머지 'r'. 연결 1은 늘 'g'(양보 우회전)."""
    a, b = feed_on
    out = []
    for t in range(days):
        u = t % cycle
        out.append(("G" if a <= u < b else "y" if b <= u < b + 3 else "r") + "g")
    return out


class PlanTest(unittest.TestCase):
    def test_anchors_and_segment(self):
        fp = v3.fixed_part(MINS, AR)
        self.assertEqual(fp, 15 + 23 + 23 + 4 * (ec.YELLOW_S + 4))
        sec = nb_states(180, (20, 90))
        st = v3.anchors(sec, [0], fp + MINS[0])
        self.assertEqual(st[:3], [20, 200, 380])                          # 보냄 구간 시작(주기 180초)
        self.assertEqual(v3.anchors(sec, [1], fp + MINS[0]), [])           # 늘 'g'인 연결은 보냄이 아니다
        short = nb_states(60, (0, 30))                                     # 주기 60초: 최소 주기(111초)보다 가까운 시작은 건너뜀
        st2 = v3.anchors(short, [0], fp + MINS[0])
        self.assertTrue(all(b - a >= fp + MINS[0] for a, b in zip(st2, st2[1:])))
        seg = v3.segment(GREENS, MINS, AR, 180)
        self.assertEqual(len(seg), 180)
        self.assertEqual(seg[0], GREENS[0])
        self.assertEqual(seg.count(GREENS[0]), 180 - fp)                   # 남는 시간은 모두 녹색 0
        self.assertEqual([seg.count(g) for g in GREENS[1:]], MINS[1:])
        long = v3.segment(GREENS, MINS, AR, 600)                           # 녹색 0이 120초를 넘으면 주기를 나눔
        runs = [len(list(g)) for k, g in __import__("itertools").groupby(long) if k == GREENS[0]]
        self.assertTrue(all(r <= v3.MAX_MAIN_S for r in runs) and len(runs) >= 3)
        self.assertEqual(v3.segment(GREENS, MINS, AR, 50), [GREENS[0]] * 50)   # 최소 주기보다 짧은 구간은 녹색 0만

    def test_day_seconds_follow_neighbor(self):
        base = {"rules": {"greens": GREENS}, "min_green": {"phase_min_s": MINS}, "all_red": {k: {"pet1": v} for k, v in AR.items()}}
        place = {"delta_s": 7, "feed_links": [0]}
        sec = v3.day_seconds("x", nb_states(180, (20, 90)), place, base)
        self.assertEqual(len(sec), 86400)
        starts = [t for t in range(1, 86400) if sec[t] == GREENS[0] and sec[t - 1] != GREENS[0]]
        self.assertEqual(starts[:2], [207, 387])                           # 이웃 보냄 시작(200·380) + δ; 하루 첫 27초는 녹색 0이라 첫 주기와 이어짐
        self.assertEqual(sec[:27], [GREENS[0]] * 27)
        self.assertTrue(all(b - a == 180 for a, b in zip(starts, starts[1:]) if b < 86000))


class V3ConfigTest(unittest.TestCase):
    def test_neighbors_and_rules(self):
        cfg = v3.config()
        self.assertEqual({t: p["neighbor"] for t, p in cfg["places"].items()}, {"204817": "204820", "203037": "201301", "cluster_634204_634264": "201305"})
        self.assertTrue(cfg["rules"]["drop_turn_twins"] and cfg["rules"]["keep_side_vehicles"])
        import eq12_rules as rr
        for t, p in cfg["places"].items():
            self.assertEqual(sorted(p["seconds_sha256"]), sorted(rr.DATES))
            self.assertEqual(p["delta_s"], round(p["travel_s"]))
            base = n13.config()["places"][t]
            self.assertEqual(p["rules"]["greens"], base["rules"]["greens"])                 # 녹색·다리·최소 녹색은 V2 그대로
            self.assertEqual(p["rules"]["phase_min_s"], base["rules"]["phase_min_s"])
            self.assertEqual(sorted(p["rules"]["crosswalks"]), sorted(base["rules"]["crosswalks"]))
            for k, r in enumerate(p["rules"]["actual_green_s"]):
                self.assertEqual(r["below_rule_min"], 0.0)
                self.assertGreaterEqual(r["min_s"], base["min_green"]["phase_min_s"][k])

    def test_plan_matches_config(self):
        import network_signals as ns
        v3.uninstall()
        progs, _ = ns.day_programs("20220813")
        for t, p in v3.config()["places"].items():
            sec = v3.plan_seconds(t, "20220813", tuple(progs[p["neighbor"]]))
            self.assertEqual(len(sec), 86400)
            nb = [s for d, s in progs[p["neighbor"]] for _ in range(d)]
            g0 = n13.config()["places"][t]["rules"]["greens"][0]
            st = [x for x in range(1, 86400) if sec[x] == g0 and sec[x - 1] != g0]
            an = set(v3.anchors(nb, p["feed_links"], p["min_cycle_s"]))
            self.assertGreater(sum((x - p["delta_s"]) in an for x in st) / len(st), 0.95)    # 녹색 0 시작 = 이웃 보냄 시작 + δ(나눈 주기·하루 처음 빼고)
        with self.assertRaises(SystemExit):
            v3.plan_seconds("204817", "20990101", tuple(progs["204820"]))

    def test_install_and_uninstall(self):
        import network_signals as ns
        v3.uninstall()
        v2_syn = n13.synthetic("20220813")
        v3.install()
        try:
            self.assertTrue(v3.installed())
            self.assertEqual(len(ec.TLS), 15)
            vc = v3.config()
            for t in n13.NEW:
                lay = ec.layout(t)
                self.assertEqual([w for _, w, _ in lay.crosswalks], [float(c["max_wait_s"]) for c in vc["places"][t]["rules"]["crosswalks"].values()])
                self.assertEqual(lay.phase_min, n13.config()["places"][t]["rules"]["phase_min_s"])
            progs, info = ns.day_programs("20220813")
            for t in n13.NEW:
                self.assertIn("V3", info[t]["source"])
                self.assertEqual([s for d, s in progs[t] for _ in range(d)], list(v3.plan_seconds(t, "20220813", tuple(progs[vc["places"][t]["neighbor"]]))))
            syn = n13.synthetic("20220813")
            drop = tuple(v3.turn_prefix(t) for t in n13.NEW)
            self.assertFalse(any(v[0].startswith(drop) for v in syn))
            self.assertEqual(len(syn) + sum(v[0].startswith(drop) for v in v2_syn), len(v2_syn))        # 꺾는 쌍둥이만 빠짐
            self.assertEqual([v for v in v2_syn if not v[0].startswith(drop)], list(syn))
        finally:
            v3.uninstall()
        self.assertFalse(v3.installed())
        self.assertEqual(len(ec.TLS), 12)
        self.assertEqual(len(n13.synthetic("20220813")), len(v2_syn))


class ConfigTest(unittest.TestCase):
    def test_jobs(self):
        cfg = sv.config()
        c16 = s15.config()
        for k in ("ppo", "scale", "network", "reward_scale", "episodes", "marks", "seeds", "mid_seeds", "tls"):
            self.assertEqual(cfg[k], c16[k], k)
        self.assertEqual((cfg["judge"]["windows"], cfg["judge"]["seeds"]), (c16["judge"]["windows"], c16["judge"]["seeds"]))
        self.assertEqual(sv.SALT, s15.SALT)                                 # 학습 판 순서·난수는 16절과 같다
        jobs = sv.eval_jobs(cfg, Path("/tmp"), Path("/tmp"))
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        fixed = [j for j in jobs if j["policy"] == sv.FIXED]
        self.assertEqual(len(fixed), 46 * 3)
        self.assertTrue(all(j["shard"] == 2 for j in fixed))
        self.assertEqual({k: sum(j["shard"] == k for j in jobs) for k in range(3)}, {0: 92, 1: 92, 2: 552 + 138})
        self.assertEqual(len(jobs[0]["name"].split("_")), 4)
        self.assertEqual([sv.shard_role(k) for k in range(3)], [("train", 42), ("train", 43), ("eval", None)])


def fake_run(level: float, net: float, rng: random.Random, spread: float = 0.2, v3info: bool = True) -> dict:
    tls = [*n13._ORIG.get("tls", ec.TLS[:12]), *n13.NEW] if len(ec.TLS) == 12 else list(ec.TLS)
    places = {}
    for x in tls:
        d = level + rng.uniform(-0.2, 0.2)
        places[x] = {"mean_delay_s": d, "total_delay_s": d * 1000, "vehicles": 1000}
    n = net + rng.uniform(-spread, spread)
    r = {"places": places, "network": {"mean_delay_s": n, "total_delay_s": n * 20000, "vehicles": 20000}, "place_collisions": {x: 0 for x in tls},
         "collisions_total": 0, "signals": {x: {"min_green_violations": 0} for x in tls}}
    if v3info:
        r["s15v3"] = {"tls": tls, "turn_twins_left": 0}
    return r


class SummaryTest(unittest.TestCase):
    def test_summary(self):
        cfg = sv.config()
        rng = random.Random(2)
        curve = {100: 120.0, 200: 105.0, 300: 98.3, 400: 98.3, 500: 98.3, 600: 98.3}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root, fixc = tmp / "v3", tmp / "fixc"
            for d, h in cfg["judge"]["windows"]:
                for s in cfg["judge"]["seeds"]:
                    rd._write_run(fixc / "runs" / f"{d}_{int(h):02d}_fixc_{s}.json.gz", fake_run(40.0, 94.0, rng, v3info=False))
            for j in sv.eval_jobs(cfg, root, tmp / "work"):
                net = 101.0 if j["policy"] == sv.FIXED else curve[j["mark"]]
                rd._write_run(root / "runs" / f"{j['name']}.json.gz", fake_run(40.0, net, rng, spread=0.2 if j["policy"] == sv.FIXED else 5.0))
            rep = sv.summary(root, fixc, tmp / "out")
            md = (tmp / "out" / "s15v3_summary.md").read_text()
            bad = root / "runs" / f"{cfg['judge']['windows'][0][0]}_{int(cfg['judge']['windows'][0][1]):02d}_{sv.FIXED}_42.json.gz"
            r = rd._load(bad)
            r["s15v3"]["turn_twins_left"] = 3
            rd._write_run(bad, r)
            with self.assertRaises(SystemExit):                              # V3 기록이 어긋난 판이 있으면 멈춤
                sv.summary(root, fixc, tmp / "out2")
        self.assertEqual(rep["runs"], rep["expected_runs"])
        self.assertAlmostEqual(rep["map"]["v3fixed_vs_f12"]["a_s"], 101.0, delta=0.1)
        self.assertFalse(s15.beats(rep["curve"]["100"]["rows"]["network"]["vs_fixed"]))
        marks = cfg["marks"]
        net = {m: rep["curve"][str(m)]["rows"]["network"] for m in marks}
        self.assertEqual(rep["sweet_spot"], s15.sweet_spot(marks, {m: net[m]["vs_fixed"] for m in marks}, {m: net[m].get("final_minus") for m in marks}))
        self.assertIn(rep["sweet_spot"]["mark"], (300, 400, 500))          # 100·200판은 고정보다 길거나 600판보다 확실히 김(판 흔들림 때문에 하나로 못 박지 않음)
        self.assertEqual(rep["final"]["reading"]["word"], "15곳 지도에서 다시 배우면 고정신호를 넘음")
        self.assertIn(f"알맞은 판 수: {rep['sweet_spot']['mark']}판", md)
        self.assertIn("V3 − 12곳", md)


class RunLoopTest(unittest.TestCase):
    def test_eval_shard_fixed_first_then_marks(self):
        cfg = sv.config()
        order = [(m, t) for m in cfg["marks"] for t in cfg["seeds"]]
        calls, batches = {"n": 0}, []
        orig = (sv._try_mark, sv._pool_eval, sv.time.sleep)

        def fake_try(out, work, seed, mark):
            return Path(f"/fake/{seed}_{mark}") if order.index((mark, seed)) < calls["n"] // 3 else None

        def fake_pool(jobs, workers, status, extra, have, phase="eval"):
            batches.append((phase, sorted({(j["mark"], j["train_seed"]) for j in jobs if j["policy"] != sv.FIXED}), sum(j["policy"] == sv.FIXED for j in jobs)))
            for j in jobs:
                rd._write_run(Path(j["out"]) / "runs" / f"{j['name']}.json.gz", {"name": j["name"]})
            return 0

        def fake_sleep(_):
            calls["n"] += 1
        try:
            sv._try_mark, sv._pool_eval, sv.time.sleep = fake_try, fake_pool, fake_sleep
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "v3"
                (out / "check").mkdir(parents=True)
                (out / "check" / "shard2.json").write_text(json.dumps({"ok": True}))
                code = sv.run(out, Path(tmp) / "work", 2, 1, wait_s=0)
                st = json.loads((out / "status" / "shard2.json").read_text())
                n = len(list((out / "runs").glob("*.json.gz")))
        finally:
            sv._try_mark, sv._pool_eval, sv.time.sleep = orig
        self.assertEqual(code, 0)
        self.assertEqual(n, 690)
        self.assertEqual((st["phase"], st["done"], st["ok"], st["finished"]), ("done", True, True, 690))
        self.assertEqual(batches[0], ("fixed", [], 138))                     # V3 고정 판부터
        self.assertEqual([k for _, b, _ in batches[1:] for k in b], order)   # 그다음 저장 순서대로
        self.assertGreater(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
