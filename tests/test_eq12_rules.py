"""EQ12 운영 규칙: 일반화한 정의가 석천사거리에서 잠근 v6 규칙과 같은 값을 내는지 확인."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_rules as er  # noqa: E402
import focused_rl as frl  # noqa: E402
import focused_scenario as fs  # noqa: E402
import network_map as nm  # noqa: E402


class SeokcheonReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = er.Net(nm.network_12())
        cls.greens = fs.signal_greens()
        cls.legs, cls.link_legs = er.legs_of(cls.net, er.TARGET)
        lengths = {n: er._width_sum(cls.net, g) for n, g in cls.legs.items()}
        serving = er.serving_phases(cls.greens, cls.legs, cls.link_legs)
        cls.cw = er.crosswalks({k: v for k, v in serving.items() if v}, lengths)

    def test_four_legs(self):
        self.assertEqual(len(self.legs), 4)

    def test_crosswalk_phases_match_locked(self):
        _, locked = frl.phase_rules(self.greens)
        self.assertEqual(sorted(tuple(c["phases"]) for c in self.cw.values()), sorted(tuple(v) for v in locked.values()))

    def test_min_green_matches_locked(self):
        phase_min = [max([er.VEHICLE_MIN_GREEN] + [er.WALK_START_S + int(-(-c["length_m"] // er.WALK_SPEED_MPS))
                                                   for c in self.cw.values() if k in c["phases"]]) for k in range(4)]
        self.assertEqual(phase_min, frl.phase_rules(self.greens)[0])

    def test_saved_max_waits_match_locked(self):
        path = ROOT / "results/explore/eq12_20261118/safety/rules.json"
        if not path.exists():
            self.skipTest("rules.json 없음")
        t = json.loads(path.read_text())["tls"][er.TARGET]
        got = sorted((tuple(c["phases"]), c["max_wait_s"]) for c in t["crosswalks"].values())
        _, serving = frl.phase_rules(self.greens)
        want = sorted((tuple(serving[n]), c["max_wait"]) for n, c in frl.CROSSWALKS.items())
        self.assertEqual(got, want)


class ConflictGeometry(unittest.TestCase):
    def test_crossing_paths(self):
        import numpy as np
        a = np.array([[0.0, -10.0], [0.0, 10.0]])
        b = np.array([[-10.0, 0.0], [10.0, 0.0]])
        exit_a, enter_b = er.conflict(a, b, 2.5)
        self.assertAlmostEqual(exit_a, 12.5, delta=0.3)
        self.assertAlmostEqual(enter_b, 7.5, delta=0.3)

    def test_far_paths(self):
        import numpy as np
        a = np.array([[0.0, 0.0], [10.0, 0.0]])
        b = np.array([[0.0, 5.0], [10.0, 5.0]])
        self.assertIsNone(er.conflict(a, b, 2.5))


if __name__ == "__main__":
    unittest.main()
