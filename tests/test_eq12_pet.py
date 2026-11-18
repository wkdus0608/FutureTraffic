"""EQ12 이웃 전환 PET 재기: 제어기 규칙(최소 녹색·황색·보행 최대 대기), 황색 모양, 막힘 분류, 지도 경로 일반화."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_pet as ep  # noqa: E402


class FakeConn:
    """신호 하나만 있는 가짜 TraCI(제어기 규칙 시험용)."""

    def __init__(self, state: str, links: int):
        self.state = state
        self.trafficlight = self
        self.lane = self
        self._links = [[(f"in{i}", f"out{i}", f"via{i}")] for i in range(links)]

    def getRedYellowGreenState(self, tls):
        return self.state

    def setRedYellowGreenState(self, tls, s):
        self.state = s

    def getSpentDuration(self, tls):
        return 0.0

    def getControlledLinks(self, tls):
        return self._links

    def getLastStepHaltingNumber(self, lane):
        return 3


class DriverRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = json.loads(ep.RULES.read_text())["tls"]
        cls.cfg = ep.config()
        cls.cfg_seok = ep.config(ep.CONFIG_SEOK)       # 석천 포함 12곳(337절)

    def drive(self, tls: str, seconds: int = 20000, seed: int = 42, start: int = 0):
        r = self.rules[tls]
        conn = FakeConn(r["greens"][start], len(r["greens"][0]))
        d = ep.Driver(tls, r, "cycle", seed, 0, self.cfg)
        states = []
        for t in range(seconds):
            d.tick(conn, t)
            states.append(conn.state)
        return r, d, states

    def test_min_green_yellow_and_types(self):
        """난수 2개 × 시작 녹색 2개를 합쳐 전환 12종이 모두 나온다(보행 대기가 빠듯한 곳은 시작 상태에 따라 한쪽 회전으로 굳음). 석천 포함 12곳."""
        for tls in self.cfg_seok["driven"]:
            types = Counter()
            for seed in self.cfg["seeds"]:
                for start in (0, 2):
                    types += self._one(tls, seed, start)
            self.assertEqual(len(types), 12, f"{tls}: 전환 종류 {len(types)}")

    def _one(self, tls, seed, start):
        if True:
            r, d, states = self.drive(tls, seed=seed, start=start)
            greens = r["greens"]
            runs, types, prev_green = [], Counter(), None
            cur, n = states[0], 0
            for s in states + ["END"]:
                if s == cur:
                    n += 1
                    continue
                runs.append((cur, n))
                cur, n = s, 1
            for (s, n), (s2, n2) in zip(runs, runs[1:]):
                if s in greens and s2 != "END":
                    self.assertIn("y", s2, f"{tls}: 녹색 다음에 황색이 없습니다")
                if "y" in s and s2 in greens:
                    self.assertEqual(n, ep.YELLOW_S, f"{tls}: 황색이 {n}초")
            for k, (s, n) in enumerate(runs[1:-1], 1):
                if s in greens:
                    self.assertGreaterEqual(n, r["phase_min_s"][greens.index(s)], f"{tls}: 최소 녹색 위반")
                    if prev_green is not None and prev_green != s:
                        types[(greens.index(prev_green), greens.index(s))] += 1
                    prev_green = s
            self.assertEqual(d.summary()["min_green_violations"], 0)
            self.assertEqual(d.summary().get("ped_infeasible", 0), 0)
            return types

    def test_pedestrian_max_wait(self):
        for tls in self.cfg_seok["driven"]:
          for seed in self.cfg["seeds"]:
            r, d, states = self.drive(tls, seed=seed)
            for c in r["crosswalks"].values():
                open_states = {r["greens"][k] for k in c["phases"]}
                closed = worst = 0
                for s in states:
                    closed = 0 if s in open_states else closed + 1
                    worst = max(worst, closed)
                self.assertLessEqual(worst, c["max_wait_s"], f"{tls}: 보행 최대 대기 {worst} > {c['max_wait_s']}")


class Pieces(unittest.TestCase):
    def test_yellow_state(self):
        self.assertEqual(ep.yellow_state("GgrG", "rGGg"), "ygrG")

    def test_blocked(self):
        cfg = {"blocked_s": 10.0}
        self.assertTrue(ep.is_blocked({"clearing_in_out": [100.0, 150.0]}, cfg))
        self.assertFalse(ep.is_blocked({"clearing_in_out": [100.0, 101.5]}, cfg))

    def test_seok_config_same_as_neighbor_config_except_driven(self):
        """석천 포함 설정은 제어하는 곳(석천 더함)과 실험 이름만 다르다(날짜·조각·난수·제어기 값 같음)."""
        a, b = ep.config(), ep.config(ep.CONFIG_SEOK)
        self.assertEqual(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)), ["driven", "experiment"])
        self.assertEqual(b["driven"], [ep.TARGET] + a["neighbors"])

    def test_jobs(self):
        cfg = ep.config()
        jobs = ep.jobs(cfg, Path("/tmp/o"), Path("/tmp/w"))
        self.assertEqual(len(jobs), len(cfg["windows"]) * len(cfg["modes"]) * len(cfg["seeds"]))
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))

    def test_link_paths_match_seokcheon_single_model(self):
        """일반화한 경로(12개 지도, 곳 이름으로)가 석천 단독 지도의 focused_intergreen.link_paths와 같은 연결·길이."""
        import network_map as nm
        from focused_data import find_network
        from focused_intergreen import link_paths as single
        a = ep.link_paths(nm.network_12(), ep.TARGET)
        b = single(find_network())
        self.assertEqual(sorted(a), sorted(b))
        for k in a:
            self.assertAlmostEqual(a[k]["length"], b[k]["length"], delta=0.5)
            self.assertEqual(a[k]["dir"], b[k]["dir"])


if __name__ == "__main__":
    unittest.main()
