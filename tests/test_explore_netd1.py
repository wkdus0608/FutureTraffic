"""[추가 탐색] NETD1 검사 — SUMO 실행 없음(가짜 연결과 지도 파일만)."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_neth0_core as h0  # noqa: E402
import explore_netd1 as d1  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()


class PartsTest(unittest.TestCase):
    def test_parts_equal_plan_cost(self):
        lay = m1.teacher_layout("201300")
        t = m1.ShiftTeacher("201300", None)
        rng = random.Random(7)
        greens = h0.TlsShift.for_date("201300", "20220928").b["greens"]
        line = [(greens[(i // 30) % len(greens)], float(30 * (i // 30))) for i in range(m1.HORIZON_S)]
        ng = len(lay["groups"])
        for _ in range(30):
            q0 = [rng.choice([0.0, 1.0, 4.0, 9.0]) for _ in range(ng)]
            arr = [[rng.choice([0.0, 0.0, 0.1, 0.5, 1.0]) for _ in range(ng)] for _ in range(m1.HORIZON_S)]
            parts = d1.plan_parts(q0, arr, line, 3.0, t.rates_of)
            self.assertEqual(d1.total_of(parts), m1.plan_cost(q0, arr, line, 3.0, t.rates_of))      # 정확히 같음
            self.assertGreaterEqual(parts[1], 0.0)


def point(costs, parts, choice, options=None, tls="201300"):
    best = m1.best_shift(costs)
    return {"tls": tls, "t": 0.0, "g": 0, "z": [0.0] * d1.INPUT_SIZE, "options": sorted(options or costs), "choice": choice, "best": best,
            "costs": {str(k): v for k, v in costs.items()}, "parts": {str(k): list(v) for k, v in parts.items()}}


class PointTest(unittest.TestCase):
    def test_point_arrays(self):
        parts = {-5: (100.0, 2.0), 0: (90.0, 2.0), 5: (80.0, 3.0)}          # 75초: 250, 240, 305 → 0초
        costs = {s: d1.total_of(p) for s, p in parts.items()}
        a = d1.point_arrays(point(costs, parts, choice=5))
        self.assertEqual(c2.SHIFTS[a["y"]], 0)
        self.assertAlmostEqual(a["regret"], 65.0)
        self.assertAlmostEqual(a["raw"], (10.0 + 0.0 + 65.0) / 3)
        self.assertEqual(a["agree"], 0)
        # 25초: 150, 140, 155 → 0초(같음), 150초: 400, 390, 530 → 0초(같음)
        self.assertEqual(a["flips"], [0, 0])
        parts2 = {0: (100.0, 0.0), 5: (60.0, 1.0)}                       # 75초: 100 대 135 → 0, 25초: 100 대 85 → +5
        costs2 = {s: d1.total_of(p) for s, p in parts2.items()}
        self.assertEqual(d1.point_arrays(point(costs2, parts2, choice=0))["flips"], [1, 0])

    def test_point_mismatch_raises(self):
        parts = {0: (10.0, 1.0), 5: (5.0, 1.0)}
        costs = {0: 85.0, 5: 81.0}                                         # 5초 쪽이 두 항과 다름
        with self.assertRaises(ValueError):
            d1.point_arrays(point(costs, parts, choice=0))

    def test_cw_weights(self):
        raw = np.array([0.0, 1.0, 2.0, 3.0, 1000.0])
        wt, med = d1.cw_weights(raw, [0.1, 10.0])
        self.assertEqual(med, 2.5)
        self.assertAlmostEqual(float(wt[0]), 0.1)
        self.assertAlmostEqual(float(wt[2]), 0.8)
        self.assertAlmostEqual(float(wt[4]), 10.0)


class FitTest(unittest.TestCase):
    def test_fit_learns_rule_and_weights(self):
        rng = np.random.default_rng(0)
        n = 3000
        x = rng.normal(size=(n, 6)).astype(np.float32)
        y = np.where(x[:, 0] > 0, c2.SHIFTS.index(5), c2.SHIFTS.index(-5)).astype(np.int64)
        mask = np.ones((n, c2.K), bool)
        st = {**d1.TRAINING, "epochs": 5}
        net = d1.fit(x, y, mask, np.ones(n, np.float32), 42, st)
        pred = np.array([m1.imit_choice(net, z, mk) for z, mk in zip(x[:300], mask[:300])])
        self.assertGreater(float(np.mean(pred == y[:300])), 0.95)
        # 무게 0에 가까운 판단은 거의 배우지 않음: 무게 있는 절반만 규칙을 따르게
        y2 = y.copy()
        y2[x[:, 1] > 0] = c2.BASE
        wt = np.where(x[:, 1] > 0, 1e-3, 1.0).astype(np.float32)
        net2 = d1.fit(x, y2, mask, wt, 42, st)
        sel = x[:600, 1] > 0
        pred2 = np.array([m1.imit_choice(net2, z, mk) for z, mk in zip(x[:600][sel], mask[:600][sel])])
        self.assertGreater(float(np.mean(pred2 == y[:600][sel])), 0.8)


class FakeConn:
    class _E:
        def __init__(self, ids):
            self.ids = ids

        def getLastStepVehicleIDs(self, e):
            return self.ids.get(e, [])

    class _V:
        def __init__(self, info):
            self.info = info

        def getSpeed(self, v):
            return self.info[v][0]

        def getLanePosition(self, v):
            return self.info[v][1]

    def __init__(self, ids, info):
        self.edge, self.vehicle = self._E(ids), self._V(info)


class InputTest(unittest.TestCase):
    def test_bins(self):
        self.assertEqual([d1.bin_of(x) for x in (0.0, 74.9, 75.0, 149.0, 150.0, 224.9, 225.0, 900.0)], [0, 0, 1, 1, 2, 2, 3, 3])

    def test_approach_bins(self):
        lay = h0.tls_layout("201300")
        a = lay["approaches"][1]
        near = next(e for e in lay["zone_of"][a] if lay["zone"][e][1] == 0.0)
        length = h0._net().getEdge(near).getLength()
        conn = FakeConn({near: ["v1", "v2", "v3"]}, {"v1": (10.0, length - 10.0), "v2": (0.0, length - 5.0), "v3": (8.0, max(0.0, length - 80.0))})
        got = d1.ApproachBins("201300")(conn)
        self.assertEqual(len(got), d1.DETAIL)
        block = got[4:8]
        want = [0.0] * 4
        want[0] += 0.1                                                     # v1 10 m
        want[d1.bin_of(min(80.0, length))] += 0.1                          # v3 80 m(구간 길이 안), v2는 멈춤 → 빠짐
        self.assertEqual(block, want)
        self.assertEqual(sum(got) - sum(block), 0.0)

    def test_setup(self):
        self.assertEqual(d1.INPUT_SIZE, 174)
        self.assertEqual(tuple(h0.neighbor_ids("20220928")), d1.TARGETS)
        self.assertEqual(d1.place_onehot("204822").index(1.0), d1.TARGETS.index("204822"))
        self.assertEqual(len(d1.candidates()), 8)

    def test_choose_candidate(self):
        self.assertEqual(d1.choose_candidate({"S0_CE": 0.1, "S0_CW": 0.3, "S1_CE": 0.3, "S1_CW": -1.0}), "S1_CE")
        self.assertEqual(d1.choose_candidate({"S0_CE": 0.3, "S0_CW": 0.3}), "S0_CW")
        self.assertEqual(d1.choose_candidate({"S2_CW": 0.2, "S3_CE": 0.1}), "S2_CW")


class WaitTest(unittest.TestCase):
    def test_wait_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = []

            def sleep(_):
                calls.append(1)
                if len(calls) == 1:
                    r1.write_status(r1.stage_status(out, "s0", 1), jobs=3, done=False)
                else:
                    r1.write_status(r1.stage_status(out, "s0", 1), jobs=3, done=True)
            r1.write_status(r1.stage_status(out, "s0", 0), jobs=3, done=True)
            d1.wait_done(out, "s0", 2, 0, sleep=sleep)
            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
