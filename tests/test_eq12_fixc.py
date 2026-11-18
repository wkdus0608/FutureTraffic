"""EQ12FIXC: 판 목록(심판 230 + 대기 345, 겹침 46), 분위수 계산이 석천 165초를 정한 방법과 같은지, 곳별 요약."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_fixc as ef  # noqa: E402
import eq12_run as er  # noqa: E402


class Jobs(unittest.TestCase):
    def test_counts(self):
        cfg = ef.config()
        j = ef.jobs(cfg, Path("/tmp/o"), Path("/tmp/w"))
        self.assertEqual(len(cfg["judge"]["windows"]) * len(cfg["judge"]["seeds"]), 230)
        self.assertEqual(len(cfg["wait"]["windows"]) * len(cfg["wait"]["seeds"]), 345)
        self.assertEqual(len(j), 529)
        self.assertEqual(len({x["name"] for x in j}), 529)
        self.assertEqual(sum("judge" in x["parts"] for x in j), 230)
        self.assertEqual(sum("wait" in x["parts"] for x in j), 345)


class Quantile(unittest.TestCase):
    def test_same_as_seokcheon_script(self):
        """석천 스크립트(정렬 값의 int(q·n)번째)와 같은 답(1초 칸 정수 값)."""
        rng = random.Random(1)
        values = [rng.randint(0, 600) for _ in range(5000)]
        hist = {}
        for v in values:
            hist[v] = hist.get(v, 0) + 1
        for q in (0.5, 0.9, 0.99, 0.999):
            want = sorted(values)[min(len(values) - 1, int(q * len(values)))]
            self.assertEqual(ef.quantile_hist(hist, q), want)


class PlaceMetrics(unittest.TestCase):
    def test_summary(self):
        lays = {x: None for x in ec.TLS}
        rec = [{"tls": "201292", "leg": "a", "move": "s", "start": 0, "delay": 10.0, "wait": 5.4, "finished": True},
               {"tls": "201292", "leg": "a", "move": "l", "start": 1, "delay": 400.0, "wait": 380.0, "finished": False, "not_inserted": True}]
        m = er.place_metrics(rec, lays)
        self.assertEqual(m["201292"]["vehicles"], 2)
        self.assertEqual(m["201292"]["mean_delay_s"], 205.0)
        self.assertEqual(m["201292"]["long_delays"], 1)
        self.assertEqual(m["201292"]["unfinished"], 1)
        self.assertEqual(m["201292"]["not_inserted"], 1)
        self.assertEqual(m["201292"]["wait_hist"], {"5": 1, "380": 1})
        self.assertEqual(m["204820"]["vehicles"], 0)


if __name__ == "__main__":
    unittest.main()
