"""[추가 탐색] NETH2 검사 — SUMO 실행 없음(가짜 신호와 지도 파일만)."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_neth0_core as h0  # noqa: E402
import explore_neth2 as n  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_neth1 import wide_control  # noqa: E402
from test_explore_netr2 import PEAK, FakeTLS  # noqa: E402

w.configure()


class FifoTest(unittest.TestCase):
    def test_waits_simple(self):
        # 줄 2대, 0~4초 빨강, 5초부터 초당 1대
        cap = [0.0] * 5 + [1.0] * 10
        dep, waits = n.fifo_waits(2.0, [0.0] * 15, cap)
        self.assertEqual(sum(dep), 2.0)
        self.assertEqual(waits[0], 7.0)            # 앞의 2대가 5·6초에 빠지고 이 차는 7초
        self.assertEqual(waits[9], 0.0)            # 줄이 비고 녹색이면 바로
        _, never = n.fifo_waits(0.0, [0.0] * 6, [0.0] * 6)
        self.assertEqual(never[2], 4.0 + n.TERMINAL_S)

    def test_departures_follow_queue(self):
        rng = random.Random(3)
        for _ in range(200):
            arr = [rng.choice([0.0, 0.3, 1.0]) for _ in range(40)]
            cap = [rng.choice([0.0, 0.5, 1.0]) for _ in range(40)]
            q0 = rng.choice([0.0, 3.0])
            dep, _ = n.fifo_waits(q0, arr, cap)
            self.assertTrue(all(d <= c + 1e-12 for d, c in zip(dep, cap)))
            self.assertLessEqual(sum(dep), q0 + sum(arr) + 1e-9)

    def test_plan_trace_matches_netm1(self):
        lay = m1.teacher_layout("201300")
        t = m1.ShiftTeacher("201300", None)
        rng = random.Random(5)
        greens = h0.TlsShift.for_date("201300", "20220928").b["greens"]
        line = [(greens[(i // 30) % len(greens)], float(30 * (i // 30))) for i in range(m1.HORIZON_S)]
        ng = len(lay["groups"])
        for _ in range(20):
            q0 = [rng.choice([0.0, 2.0, 5.0]) for _ in range(ng)]
            arr = [[rng.choice([0.0, 0.0, 0.2, 1.0]) for _ in range(ng)] for _ in range(m1.HORIZON_S)]
            cost, released = n.plan_trace(q0, arr, line, 0.0, t.rates_of)
            self.assertAlmostEqual(cost, m1.plan_cost(q0, arr, line, 0.0, t.rates_of), places=9)
            self.assertTrue(all(x >= -1e-9 for row in released for x in row))


class NowLineTest(unittest.TestCase):
    def test_matches_program_and_pending(self):
        ctl = wide_control(PEAK, "KEEP10")
        conn = FakeTLS(PEAK)
        program = [s for d, s in PEAK for _ in range(int(d))]
        for _ in range(37):
            conn.step()
        ctl.setup(conn)
        line = [s for s, _ in n.now_line(ctl, conn, "x", conn.t, 300)]
        self.assertEqual(line, program[int(conn.t):int(conn.t) + 300])
        # 받는 녹색의 끝을 바꿔 둔 경우: 그 녹색이 원래 끝 대신 pending 끝까지
        ctl.pending = {"phase": 2, "end": 84 + 4 + 18, "shift": 10}
        line = [s for s, _ in n.now_line(ctl, conn, "x", conn.t, 200)]
        self.assertEqual(sum(1 for s in line if s == "G1"), 18)


class MapTest(unittest.TestCase):
    def test_204822_feeds_center(self):
        lay = m1.teacher_layout("204822")
        reach = [n.downstream_of(to).get("204820") for _, to in lay["groups"]]
        taus = [x for x in reach if x is not None]
        self.assertTrue(taus)
        self.assertTrue(all(15.0 < x < 60.0 for x in taus), taus)       # 약 415 m

    def test_extended_zone_reaches_upstream(self):
        std, ext = h0.tls_layout("204820")["zone"], n.extended_zone("204820")
        self.assertTrue(set(std) <= set(ext))
        self.assertGreater(len(ext), len(std))                          # 204822 쪽 415 m가 300 m를 넘음
        self.assertTrue(all(off < n.LINK_MAX_M for _, off in ext.values()))

    def test_upstreams(self):
        board = {}
        for t in n.all_tls():
            board[t] = n.Scanner(t, None, True, board)
        ups = board["204820"].upstreams()
        self.assertIn("204822", ups)
        self.assertIn("cluster_204796_205202", ups)
        self.assertNotIn("201300", ups)
        self.assertEqual(len(n.all_tls()), 12)
        for t in n.all_tls():
            self.assertTrue(n.measure_edges(t), t)

    def test_measure_edges_disjoint(self):
        seen = {}
        for t in n.all_tls():
            for e in n.measure_edges(t):
                self.assertNotIn(e, seen, (e, t, seen.get(e)))
                seen[e] = t


class ShareTest(unittest.TestCase):
    def test_shares(self):
        entries = [(100.0, "a", 1, {"from": None, "next": ("D", 2)}), (110.0, "a", 1, {"from": None, "next": ("D", 2)}),
                   (120.0, "a", 1, {"from": None, "next": None}), (130.0, "a", 1, {"from": None, "next": ("E", 0)}), (130.0, "a", 2, {"from": None, "next": ("D", 2)})]
        got = n.shares(entries, 1, 200.0)
        self.assertEqual(got, {("D", 2): 0.5, ("E", 0): 0.25})
        self.assertEqual(n.shares(entries, 1, 1000.0), {})              # 300초 밖


class SetupTest(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(n.FINAL_NAMES, ("ZERO", "ALL10", "D10", "C10", "C20", "CF20"))
        self.assertEqual(n.VARIANTS["D10_W0"]["down"], 0.0)
        for k in ("D10", "C10", "C20", "CF20"):
            self.assertEqual(n.VARIANTS[k]["down"], 1.0)
        self.assertTrue(n.VARIANTS["CF20"]["free"] and not n.VARIANTS["C20"]["free"])

    def test_word(self):
        r = n.RULES
        self.assertEqual(n.word_of({"mean": 0.6, "t95": [0.1, 1.1]}, r), "정보 몫 있음")
        self.assertEqual(n.word_of({"mean": 0.3, "t95": [0.1, 0.5]}, r), "작은 몫")
        self.assertEqual(n.word_of({"mean": -0.5, "t95": [-0.9, -0.1]}, r), "나빠짐")
        self.assertEqual(n.word_of({"mean": 0.9, "t95": [-0.1, 1.9]}, r), "구분 안 됨")


if __name__ == "__main__":
    unittest.main()
