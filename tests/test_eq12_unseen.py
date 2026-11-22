"""EQ12UN(처음 보는 교차로): 뺀 곳 신호는 손대지 않음(판단·전환 없음, 되돌리면 원래 신호), 입력 68칸, 평가 목록, 설정."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import eq12_common as ec  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_unseen as un  # noqa: E402
from test_eq12_common import FakeConn, FakeMeter  # noqa: E402


class Hooks(unittest.TestCase):
    def test_held_signals_untouched(self):
        calls = {x: 0 for x in ec.TLS}

        def chooser(x):
            def c(sig, t, allowed):
                calls[x] += 1
                return allowed[0]
            return c
        orig = ec.Signal
        with un.held(set(un.HOLDOUT)):
            sigs = {x: ec.Signal(ec.Layout(x), 10, chooser=chooser(x), meter=FakeMeter(x)) for x in ec.TLS}
        self.assertIs(ec.Signal, orig)
        conns = {x: FakeConn(sigs[x].lay.greens[0]) for x in ec.TLS}
        start = {x: conns[x].state for x in ec.TLS}
        for t in range(3000):
            for x in ec.TLS:
                sigs[x].tick(conns[x], t)
        for x in ec.TLS:
            if x in un.HOLDOUT:
                self.assertEqual(calls[x], 0, x)
                self.assertIsNone(sigs[x].cur, x)
                self.assertEqual(conns[x].state, start[x], x)
                self.assertEqual(sigs[x].summary()["min_green_violations"], 0)
            else:
                self.assertGreater(calls[x], 0, x)
                self.assertIsNotNone(sigs[x].cur, x)

    def test_noid_input(self):
        orig = pp.z_of
        with un.noid():
            self.assertIs(pp.z_of, un.z_noid)
        self.assertIs(pp.z_of, orig)
        lay = ec.Layout(ec.TLS[0])
        sig = ec.Signal(lay, 0, meter=FakeMeter(ec.TLS[0]))
        conn = FakeConn(lay.greens[0])
        sig.tick(conn, 0)
        self.assertEqual(un.z_noid(sig, 5, [0, 1]).shape, (ec.OBS_SIZE,))


class Plans(unittest.TestCase):
    def test_config_and_jobs(self):
        cfg = un.config()
        p2c = pp.config()
        self.assertEqual(cfg["arms"]["B"], un.HOLDOUT)
        self.assertTrue(set(un.HOLDOUT) <= set(ec.TLS))
        np.testing.assert_allclose(cfg["scale"]["mean"], p2c["scale"]["mean"][:ec.OBS_SIZE])
        self.assertEqual(len(cfg["scale"]["std"]), ec.OBS_SIZE)
        self.assertEqual(cfg["ppo"], p2c["ppo"])
        jobs = un.eval_jobs(cfg, Path("/o"), Path("/w"))
        self.assertEqual(len(jobs), 4 * 46 * 5)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        self.assertTrue(all(len(j["name"].split("_")) == 4 for j in jobs))
        self.assertEqual(sorted({(j["arm"], j["train_seed"]) for j in jobs}), sorted(map(tuple, cfg["shard_jobs"])))
        learner = pp.Learner(42, un.scale_of(cfg), cfg["ppo"])
        self.assertEqual(learner.actor.net[0].in_features, ec.OBS_SIZE)


if __name__ == "__main__":
    unittest.main()
