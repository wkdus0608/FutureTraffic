"""[추가 탐색] NET12A 검사 — SUMO 실행 없음(가짜 신호기로 이웃 제어 규칙을 본다)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explore_net12 as x  # noqa: E402
import explore_net12_package as pkg  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
CFG = x.config()
G = ["GGrr", "rrGG", "GrGr", "rGrG"]
Y = ["yyrr", "rryy", "yryr", "ryry"]


def program(cycles=30):
    lengths = [(40, 50), (20, 30), (30, 40), (15, 25)]
    out = []
    for c in range(cycles):
        for g in range(4):
            lo, hi = lengths[g]
            out += [(lo + (c % (hi - lo + 1)), G[g]), (3, Y[g])]
    return out


class FakeTL:
    def __init__(self, state, spent):
        self.state, self.spent0 = state, spent
        self.logic = None
        self.phase = None
        self.set_at = 0.0
        self.now = 0.0

    def getRedYellowGreenState(self, tls):
        return self.state if self.logic is None else self.logic.phases[self.phase].state

    def getSpentDuration(self, tls):
        return self.spent0 if self.logic is None else self.now - self.set_at

    def getControlledLinks(self, tls):
        return [[(f"in{i}", f"out{i}", "")] for i in range(4)]

    def setProgramLogic(self, tls, logic):
        self.logic = logic

    def setProgram(self, tls, pid):
        pass

    def setPhase(self, tls, idx):
        self.phase, self.set_at = idx, self.now

    def setPhaseDuration(self, tls, d):
        self.until = self.now + d

    def getPhase(self, tls):
        return self.phase


class FakeLane:
    def getLastStepHaltingNumber(self, lane):
        return 2

    def getLastStepVehicleNumber(self, lane):
        return 3


class FakeConn:
    def __init__(self, state="GGrr", spent=10.0):
        self.trafficlight = FakeTL(state, spent)
        self.lane = FakeLane()

    def tick(self, now):
        """SUMO처럼 단계 길이가 끝나면 다음 단계로 넘긴다."""
        tl = self.trafficlight
        tl.now = now
        while tl.logic is not None and now - tl.set_at >= tl.logic.phases[tl.phase].duration - 1e-9:
            tl.set_at += tl.logic.phases[tl.phase].duration
            tl.phase = (tl.phase + 1) % len(tl.logic.phases)


class BoundsTest(unittest.TestCase):
    def test_bounds_from_program(self):
        b = x.bounds(program())
        self.assertEqual(b["greens"], G)
        self.assertEqual(b["yellows"], Y)
        self.assertEqual(b["yellow_s"], [3.0] * 4)
        same = x.ej.green_bounds(program())
        self.assertEqual((b["min"], b["max"]), (same["min"], same["max"]))
        self.assertTrue(40.0 <= b["min"][0] < b["max"][0] <= 50.0)


class OrderTest(unittest.TestCase):
    def test_same_as_joint2_when_order_is_clean(self):
        a, b = x.bounds(program()), x.ej.green_bounds(program())
        for key in ("greens", "yellows", "min", "max"):
            self.assertEqual(a[key], b[key])

    def test_rare_skips_pass_but_many_fail(self):
        base = program(cycles=100)
        skipped = list(base)
        for k in range(3):                       # 녹색 하나(와 그 황색)를 세 번 건너뜀
            i = 40 + 30 * k
            del skipped[i:i + 2]
        self.assertEqual(x.bounds(skipped)["order_breaks"], 3)
        with self.assertRaises(ValueError):
            x.ej.green_bounds(skipped)
        many = list(base)
        for k in range(10):
            i = 20 + 30 * k
            del many[i:i + 2]
        with self.assertRaises(ValueError):
            x.bounds(many)

    def test_every_real_day_passes(self):
        import json
        import network_signals as ns
        dates = json.loads((ROOT / "config/network12_windows.json").read_text())["screened_dates"]
        for date in dates:
            programs = ns.day_programs(date)[0]
            for tls in x.neighbor_ids(programs):
                b = x.bounds(programs[tls])
                self.assertTrue(all(lo <= hi for lo, hi in zip(b["min"], b["max"])), (date, tls))


class AgentTest(unittest.TestCase):
    def agent(self):
        return x.NeighborAgent("T", 0, 11, program())

    def test_takeover_in_green_keeps_elapsed_and_skips_first_green(self):
        a, conn = self.agent(), FakeConn("GGrr", 10.0)
        conn.tick(100.0)
        a.takeover(conn, 100.0)
        self.assertEqual(conn.trafficlight.getPhase("T"), 0)
        self.assertAlmostEqual(a.green_start, 90.0)
        self.assertEqual(a.lanes[0], ["in0", "in1"])
        obs, choice = a.observe(conn, 100.0)
        self.assertFalse(choice, "최소 40초 전에는 고르지 않는다")
        self.assertEqual(obs.shape, (x.input_size(11),))
        self.assertAlmostEqual(float(obs[0]), 0.4)              # 멈춘 차 2대 × 차로 2개 ÷ 10
        conn.tick(135.0)
        _, choice = a.observe(conn, 135.0)
        self.assertTrue(choice)
        a.next_green(conn, 135.0)
        self.assertEqual(conn.trafficlight.getPhase("T"), 1)
        self.assertEqual(a.log["first_green_skipped"], 1)
        self.assertEqual(a.log["out_of_bounds"], 0)

    def test_choices_only_between_min_and_max_and_forced_at_max(self):
        a, conn = self.agent(), FakeConn("rrrr", 0.0)
        conn.tick(0.0)
        a.takeover(conn, 0.0)                                    # 황색에서 넘겨받음
        seen = []
        for k in range(1, 200):
            now = 5.0 * k
            conn.tick(now)
            obs, choice = a.observe(conn, now)
            if choice:
                g = conn.trafficlight.getPhase("T") // 2
                elapsed = now - a.green_start
                self.assertGreaterEqual(elapsed, a.b["min"][g] - 1e-6)
                self.assertLess(elapsed, a.b["max"][g])
                seen.append(g)
        self.assertEqual(a.log["out_of_bounds"], 0)
        self.assertGreater(a.log["forced_max"], 0, "유지만 하면 최대 길이에서 SUMO가 넘긴다")
        self.assertEqual(set(seen), {0, 1, 2, 3})

    def test_cannot_switch_in_yellow(self):
        a, conn = self.agent(), FakeConn("rrrr", 0.0)
        conn.tick(0.0)
        a.takeover(conn, 0.0)
        with self.assertRaises(RuntimeError):
            a.next_green(conn, 0.0)


class RewardTest(unittest.TestCase):
    def test_rewards_shift_by_one(self):
        nb = x.Neighbors.__new__(x.Neighbors)
        nb.costs = [10.0, 20.0, 30.0]
        self.assertEqual(nb.rewards(), [-20.0 * 5 / x.REWARD_SCALE, -30.0 * 5 / x.REWARD_SCALE, -30.0 * 5 / x.REWARD_SCALE])


class LearnerTest(unittest.TestCase):
    def test_shared_learner_uses_every_agent(self):
        seen = []

        class Probe(x.SharedPPO):
            pass

        original = x.t.PPOLearner.absorb
        x.t.PPOLearner.absorb = lambda self, rows: seen.append(len(rows)) or {}
        try:
            learner = Probe.__new__(Probe)
            learner.absorb([{"agents": [1, 2, 3]}, {"agents": [4]}])
        finally:
            x.t.PPOLearner.absorb = original
        self.assertEqual(seen, [4])


class ConfigTest(unittest.TestCase):
    def test_config(self):
        self.assertEqual(len(CFG["neighbors"]), 11)
        self.assertNotIn("204820", CFG["neighbors"])
        self.assertEqual(CFG["input_size"], x.input_size(11))
        self.assertFalse(set(CFG["dates"]["train"]) & set(n12.DATES))
        self.assertTrue(all(1 <= h <= 23 for _, h in CFG["train_windows"]))
        self.assertEqual(CFG["cells"]["NET12A"]["network"], [64, 64])
        self.assertEqual(CFG["training"], x.TRAINING)

    def test_scenarios_are_training_windows(self):
        original = x.nn.model_identity
        x.nn.model_identity = lambda path: "id"
        try:
            maker = x.scenario_maker(CFG, {42: ROOT / "README.md"}, {42: []})
            got = [maker(42, k) for k in range(50)]
            again = maker(42, 7)
        finally:
            x.nn.model_identity = original
        windows = {tuple(w_) for w_ in CFG["train_windows"]}
        self.assertTrue(all((s_["date"], s_["hour"]) in windows for s_ in got))
        self.assertEqual(again, got[7])
        self.assertTrue(all(s_["date"] in CFG["dates"]["train"] for s_ in got))


class PackageTest(unittest.TestCase):
    def test_notebooks(self):
        self.assertEqual(set(pkg.NOTEBOOKS), {"train42", "train43", "train44", "R3W", "eval"})
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            self.assertEqual(nb["metadata"]["colab"]["machine_shape"], "hm")
            text = "".join("".join(c["source"]) for c in nb["cells"])
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), name, "exec")
            self.assertIn("FutureTraffic_NET12A.zip", text)
            self.assertIn("FutureTraffic_network12.zip", text)
            self.assertIn('"discover"', text)


if __name__ == "__main__":
    unittest.main()
