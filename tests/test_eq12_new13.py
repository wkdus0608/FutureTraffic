"""EQ12N13 V2(새 교차로 3곳 붙이기) 시험: 지도 대조·녹색·고정 계획·바꿔 끼우기·차 더하기. SUMO 판은 돌리지 않는다."""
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
        self.assertTrue(n13.diff_ok(cfg["net"]["diff"]))
        self.assertEqual(cfg["new"], n13.NEW)
        geo = n13._geo_all()
        for t in n13.NEW:
            links = n13.tl_links(n13.NET_NEW, t)
            p = cfg["places"][t]
            self.assertEqual(n13.design_greens(links, geo[t]), p["rules"]["greens"])
            self.assertTrue(all(len(g) == len(links) for g in p["rules"]["greens"]))
            self.assertFalse(any(p["same_phase_conflicts"].values()))
            for a in n13.PLACES[t]["main_in"] + n13.PLACES[t]["side_in"]:      # 네 갈래가 서로 다 갈 수 있다(유턴 빼고)
                self.assertEqual({ln["to"] for ln in links.values() if ln["from"] == a} - {geo[t]["own_out"][a]},
                                 set(geo[t]["main_out"] + geo[t]["side_out"]) - {geo[t]["own_out"][a]})

    def test_plan(self):
        cfg = n13.config()
        for t in n13.NEW:
            p = cfg["places"][t]
            sec = n13.plan_seconds(t)
            self.assertEqual(len(sec), 86400)
            greens = p["rules"]["greens"]
            ar = {k: v["pet1"] for k, v in p["all_red"].items()}
            ok = set(greens)
            for i in range(4):
                y = ec.yellow_state(greens[i], greens[(i + 1) % 4])
                ok |= {y, y.replace("y", "r")}
            self.assertTrue(set(sec) <= ok)
            pm = p["rules"]["phase_min_s"]
            for h in p["plan"]["hours"]:
                self.assertTrue(all(g >= m for g, m in zip(h["greens_s"], pm)))
                self.assertLessEqual(h["cycle_s"], n13.PLAN["cycle_max_s"])
                self.assertEqual(h["cycle_s"], sum(h["greens_s"]) + sum(ec.YELLOW_S + ar[f"{k}>{(k + 1) % 4}"] for k in range(4)))
                self.assertLessEqual(max(h["degree_of_saturation"]), 0.91)
            self.assertEqual(sum(d for d, _ in n13.plan_program(t)), 86400)

    def test_webster_bounds(self):
        pm, ig = [15, 15, 23, 23], [8, 9, 9, 9]
        p = n13.webster([0.0] * 4, pm, ig)
        self.assertEqual((p["cycle_s"], p["greens_s"]), (sum(pm) + sum(ig), pm))
        p = n13.webster([0.8, 0.0, 0.0, 0.0], pm, ig)
        self.assertEqual(p["cycle_s"], n13.PLAN["cycle_max_s"])
        self.assertEqual(p["greens_s"][1:], pm[1:])

    def test_install_and_layout(self):
        n13.uninstall()
        ins = {t: set(n13.PLACES[t]["main_in"] + n13.PLACES[t]["side_in"]) for t in n13.NEW}
        self.assertTrue(all(ins["204817"] & set(ec.layout(x).zone) for x in ("201292", "204820")))   # 12개 지도: 이웃 구간이 새 곳 진입까지 닿음
        n13.install()
        try:
            self.assertEqual(ec.TLS[-3:], n13.NEW)
            self.assertEqual(len(ec.TLS), 15)
            for t in n13.NEW:
                lay = ec.layout(t)
                self.assertEqual(lay.phase_min, n13.config()["places"][t]["rules"]["phase_min_s"])
                self.assertEqual(lay.vehicle_max_wait, 150.0)
                self.assertEqual(set(lay.in_edge.values()), ins[t])
                for x in ec.TLS:                               # 15곳 지도: 다른 곳 구간은 새 신호에서 끊긴다(같은 정의)
                    if x != t:
                        self.assertFalse(ins[t] & set(ec.layout(x).zone), (t, x))
        finally:
            n13.uninstall()
        self.assertEqual(len(ec.TLS), 12)
        self.assertFalse(set(n13.NEW) & set(ec.rules_all()))

    def test_add_vehicles(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r.rou.xml"
            f.write_text('<routes><vType id="passenger"/><route id="a" edges="x y"/>'
                         '<vehicle id="v1" type="passenger" route="a" depart="10.00"/><vehicle id="v2" type="passenger" route="a" depart="50.00"/></routes>')
            n13.add_vehicles(f, [("n13_0sa00000", 1030.0, ("p", "q"), "passenger"), ("n13_1tv9", 1001.0, ("x", "z"), "passenger")], 1000, None)
            root = ET.parse(f).getroot()
            self.assertEqual([v.get("id") for v in root.iter("vehicle")], ["n13_1tv9", "v1", "n13_0sa00000", "v2"])
            self.assertEqual({r.get("id") for r in root.iter("route")}, {"a", "n13_r_n13_0sa00000", "n13_r_n13_1tv9"})


if __name__ == "__main__":
    unittest.main()
