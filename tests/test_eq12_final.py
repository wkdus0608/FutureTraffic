"""EQ12FINAL(7단계 최종 확인): 판 목록, 판정 규칙, PET 셈(막힘 따로), 기록기 고리(12곳 신호 뒤 초마다 한 번)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import eq12_common as ec  # noqa: E402
import eq12_final as fn  # noqa: E402
from test_eq12_common import FakeConn, FakeMeter  # noqa: E402


class Plans(unittest.TestCase):
    def test_jobs(self):
        cfg = fn.config()
        jobs = fn.jobs(cfg, Path("/o"), Path("/w"), {"im": "", "r1": "", "m2": ""})
        self.assertEqual(len(jobs), 46 * 5 * 2)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        self.assertTrue(all(len(j["name"].split("_")) == 4 for j in jobs))
        self.assertEqual({j["date"] for j in jobs}, {"20220813", "20220928"})
        self.assertEqual(sorted({j["seed"] for j in jobs}), [42, 43, 44, 45, 46])
        got = [j["name"] for s in range(fn.SHARDS) for k, j in enumerate(jobs) if k % fn.SHARDS == s]
        self.assertEqual(sorted(got), sorted(j["name"] for j in jobs))
        self.assertEqual(cfg["m2"]["candidate"], "p2s43e1500")
        self.assertEqual(cfg["m1"]["round_threshold"], "R05")
        self.assertEqual(len([k for k in cfg["m1"]["round_models_sha256"] if k.endswith(".npz")]), 36)

    def test_judge_rule(self):
        self.assertEqual(fn.judge_of({"t95": [0.1, 2.0]}), "방법 2가 낫다")
        self.assertEqual(fn.judge_of({"t95": [-2.0, -0.1]}), "방법 1이 낫다")
        self.assertEqual(fn.judge_of({"t95": [-0.5, 0.5]}), "구분 안 됨")


class Pet(unittest.TestCase):
    def test_rows_and_counts(self):
        def ev(i, j, cf=None, ef=None):
            return {"from": i, "to": j, "green_start": 100.0, "pet": {"clearing_first": cf, "entering_first": ef}}
        cf = lambda pet, a, b: {"pet": pet, "clearing_in_out": [a, b]}  # noqa: E731
        events = {"A": [ev(0, 1, cf(2.0, 0, 3)), ev(1, 2, cf(0.5, 0, 2)), ev(2, 3, cf(-0.3, 0, 1)), ev(3, 0, cf(0.2, 5, 20)), ev(0, 2, None, {"pet": 1.0})]}
        rows = fn.pet_rows(events)["A"]
        self.assertEqual([r[4] for r in rows], [0, 0, 0, 1, 0])
        c = fn.pet_counts(rows)
        self.assertEqual(c, {"transitions": 5, "with_conflict": 3, "blocked": 1, "blocked_pet_lt_1": 1, "pet_lt_0": 1, "pet_lt_1": 2, "pet_min": -0.3})

    def test_recorder_hook_once_per_second(self):
        """고리를 끼우면 er.run_window이 만드는 신호가 바뀐 신호가 되고, 12곳을 다 돈 뒤 초마다 기록기가 한 번 불린다. 빼면 원래대로."""
        calls = []

        class Rec:
            def tick(self, conn, t):
                calls.append(t)
        orig = ec.Signal
        with fn.pet_recording(Rec()):
            sigs = {x: ec.Signal(ec.Layout(x), 10, chooser=ec.cycle_chooser(0), meter=FakeMeter(x)) for x in ec.TLS}
        self.assertIs(ec.Signal, orig)
        conns = {x: FakeConn(sigs[x].lay.greens[0]) for x in ec.TLS}
        for t in range(300):
            for x in ec.TLS:
                sigs[x].tick(conns[x], t)
        self.assertEqual(calls, list(range(300)))


if __name__ == "__main__":
    unittest.main()
