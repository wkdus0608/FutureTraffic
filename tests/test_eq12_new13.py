"""EQ12N13(새 교차로 붙이기) 시험: 지도 대조·녹색·고정 계획·바꿔 끼우기·차 더하기. SUMO 판은 돌리지 않는다."""
from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_new13 as n13  # noqa: E402


class New13(unittest.TestCase):
    def test_net_and_greens(self):
        cfg = n13.config()
        self.assertEqual(cfg["net"]["diff"], {"only_net12": [], "only_net13": [["tlLogic", n13.NEW]], "changed": []})
        links = n13.tl_links(n13.NET13)
        self.assertEqual(n13.design_greens(links), cfg["rules"]["greens"])
        self.assertTrue(all(len(g) == len(links) for g in cfg["rules"]["greens"]))
        self.assertFalse(any(cfg["same_phase_conflicts"].values()))
        self.assertEqual(len(cfg["net"]["side_connections"]), 4)

    def test_plan(self):
        cfg = n13.config()
        sec = n13.plan_seconds()
        self.assertEqual(len(sec), 86400)
        greens = cfg["rules"]["greens"]
        ar = {k: v["pet1"] for k, v in cfg["all_red"].items()}
        ok = set(greens)
        for i in range(4):
            j = (i + 1) % 4
            y = ec.yellow_state(greens[i], greens[j])
            ok |= {y, y.replace("y", "r")}
        self.assertTrue(set(sec) <= ok)
        pm = cfg["rules"]["phase_min_s"]
        for h in cfg["plan"]["hours"]:
            self.assertTrue(all(g >= m for g, m in zip(h["greens_s"], pm)))
            self.assertLessEqual(h["cycle_s"], n13.PLAN["cycle_max_s"])
            self.assertEqual(h["cycle_s"], sum(h["greens_s"]) + sum(ec.YELLOW_S + ar[f"{k}>{(k + 1) % 4}"] for k in range(4)))
            self.assertLessEqual(max(h["degree_of_saturation"]), 0.91)
        self.assertEqual(sum(d for d, _ in n13.plan_program()), 86400)

    def test_webster_bounds(self):
        pm, ig = [15, 15, 23, 23], [8, 9, 9, 9]
        zero = {f"thr:{e}": 0.0 for e in n13.MAIN_IN} | {f"left:{e}": 0.0 for e in n13.MAIN_IN} | {f"side:{e}": 0.0 for e in n13.SIDE_IN}
        p = n13.webster(zero, pm, ig)
        self.assertEqual((p["cycle_s"], p["greens_s"]), (sum(pm) + sum(ig), pm))
        heavy = dict(zero, **{f"thr:{n13.MAIN_IN[0]}": 1500.0})
        p = n13.webster(heavy, pm, ig)
        self.assertEqual(p["cycle_s"], n13.PLAN["cycle_max_s"])
        self.assertEqual(p["greens_s"][1:], pm[1:])

    def test_install_and_layout(self):
        ins = set(n13.MAIN_IN + n13.SIDE_IN)
        n13.uninstall()
        before = {x: ins & set(ec.layout(x).zone) for x in ("201292", "204820")}
        self.assertTrue(all(before.values()))              # 12개 지도에서는 두 이웃 구간이 새 곳 진입 도로까지 닿는다
        n13.install()
        try:
            self.assertEqual(ec.TLS[-1], n13.NEW)
            self.assertEqual(len(ec.TLS), 13)
            lay = ec.layout(n13.NEW)
            self.assertEqual(lay.phase_min, n13.config()["rules"]["phase_min_s"])
            self.assertEqual(lay.vehicle_max_wait, 150.0)
            self.assertEqual(set(lay.in_edge.values()), ins)
            for x in ("201292", "204820"):                 # 13곳 지도에서는 새 신호에서 끊긴다(같은 정의)
                self.assertFalse(ins & set(ec.layout(x).zone))
        finally:
            n13.uninstall()
        self.assertEqual(len(ec.TLS), 12)
        self.assertNotIn(n13.NEW, ec.rules_all())

    def test_add_vehicles(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r.rou.xml"
            f.write_text('<routes><vType id="passenger"/><route id="a" edges="x y"/>'
                         '<vehicle id="v1" type="passenger" route="a" depart="10.00"/><vehicle id="v2" type="passenger" route="a" depart="50.00"/></routes>')
            n13.add_vehicles(f, [("n13_sa00000", 1030.0, ("p", "q"), "passenger"), ("n13_tv9", 1001.0, ("x", "z"), "passenger")], 1000, None)
            root = ET.parse(f).getroot()
            self.assertEqual([v.get("id") for v in root.iter("vehicle")], ["n13_tv9", "v1", "n13_sa00000", "v2"])
            self.assertEqual({r.get("id") for r in root.iter("route")}, {"a", "n13_r_n13_sa00000", "n13_r_n13_tv9"})


if __name__ == "__main__":
    unittest.main()
