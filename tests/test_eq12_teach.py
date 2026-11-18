"""EQ12TEACH: 판 목록(자료 253 + 선생님 참고 230), 자료 판의 조각·난수가 NETR1과 같은지, 짝 비교 부호."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_teach as tt  # noqa: E402


class Jobs(unittest.TestCase):
    def test_counts_and_seeds(self):
        cfg = tt.config()
        j = tt.jobs(cfg, Path("/tmp/o"), Path("/tmp/w"))
        self.assertEqual(len(j), 483)
        self.assertEqual(len({x["name"] for x in j}), 483)
        self.assertEqual(sum(x["role"] == "data" for x in j), 253)
        self.assertEqual(sum(x["role"] == "judge" for x in j), 230)
        netr1 = json.loads((ROOT / "config/explore_netr1_v1.json").read_text())["data_windows"]
        got = {(x["date"], x["hour"], x["seed"]) for x in j if x["role"] == "data"}
        self.assertEqual(got, {(r["date"], int(r["hour"]), int(r["eval_seed"])) for r in netr1})
        fixc = json.loads((ROOT / "config/eq12_fixc_v1.json").read_text())["judge"]
        self.assertEqual({(x["date"], x["hour"], x["seed"]) for x in j if x["role"] == "judge"},
                         {(str(d), int(h), int(s)) for d, h in fixc["windows"] for s in fixc["seeds"]})


class Compare(unittest.TestCase):
    def test_sign_and_weighting(self):
        def run(m, n):
            return {"m": m, "n": n}
        teach = {("d", 1, 42): run(10.0, 100), ("d", 1, 43): run(12.0, 100), ("d", 2, 42): run(20.0, 300), ("d", 2, 43): run(20.0, 300)}
        fixc = {k: run(v["m"] + 2.0, v["n"]) for k, v in teach.items()}
        r = tt._compare(teach, fixc, lambda x: (x["m"], x["m"] * x["n"], x["n"]))
        self.assertAlmostEqual(r["gain_s"], 2.0)
        self.assertEqual(r["windows"], 2)
        self.assertEqual(r["windows_teacher_shorter"], 2)
        self.assertAlmostEqual(r["teacher_window_mean_s"], 15.5)
        self.assertAlmostEqual(r["teacher_vehicle_weighted_s"], (1000 + 1200 + 6000 + 6000) / 800)
        self.assertLess(r["reduction_pct"], 0)


if __name__ == "__main__":
    unittest.main()
