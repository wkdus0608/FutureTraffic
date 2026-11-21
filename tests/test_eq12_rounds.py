"""EQ12RK(방법 1 여러 라운드): 다음 라운드 결정, 기준 정책 사슬(단계마다 앞 선택에서만 바꿈), P 자료의 기준 선택 다시 계산, 거르기 목록."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_rounds as rk  # noqa: E402


def _im_w(seed):
    rng = np.random.default_rng(seed)
    h = 16
    return {"mean": np.zeros(ec.OBS_SIZE, np.float32), "std": np.ones(ec.OBS_SIZE, np.float32), "w1": rng.normal(size=(h, ec.OBS_SIZE)).astype(np.float32),
            "b1": np.zeros(h, np.float32), "w2": rng.normal(size=(h, h)).astype(np.float32), "b2": np.zeros(h, np.float32),
            "w3": rng.normal(size=(4, h)).astype(np.float32), "b3": np.zeros(4, np.float32)}


def _round_w(seed):
    rng = np.random.default_rng(seed)
    h = 16
    return {"mean": np.zeros(ec.OBS_SIZE, np.float32), "std": np.ones(ec.OBS_SIZE, np.float32), "scale": np.float32(10.0),
            "w1": rng.normal(size=(h, ec.OBS_SIZE + 4)).astype(np.float32), "b1": np.zeros(h, np.float32), "w2": rng.normal(size=(h, h)).astype(np.float32),
            "b2": np.zeros(h, np.float32), "w3": rng.normal(size=(4, h)).astype(np.float32), "b3": np.zeros(4, np.float32)}


class Rounds(unittest.TestCase):
    def test_next_round(self):
        cfg = rk.config()
        with tempfile.TemporaryDirectory() as d:
            r1, root = Path(d) / "r1", Path(d) / "rk"
            (r1 / "summary").mkdir(parents=True)
            (r1 / "summary" / "r1_summary.json").write_text(json.dumps({"decision": {"adopted": True, "best": "R05", "gain_s": 1.6, "t95": [0.3, 3.0]}}))
            self.assertEqual(rk.next_round(root, r1, cfg), {"round": 2})
            rk._write_json(rk.round_dir(root, 2) / "decision.json", {"round": 2, "adopted": True, "best": "r2PR05", "mode": "P", "threshold": "R05"})
            self.assertEqual(rk.next_round(root, r1, cfg), {"round": 3})
            rk._write_json(rk.round_dir(root, 3) / "decision.json", {"round": 3, "adopted": False, "best": "r3MR03", "mode": "M", "threshold": "R03"})
            self.assertEqual(rk.next_round(root, r1, cfg), {"stop": "라운드 3 미채택", "final_round": 2})
            spec = rk.chain_spec(cfg, Path("/im"), r1, root, 2)
            self.assertEqual([lv["name"] for lv in spec["levels"]], ["R05", "r2PR05"])
            self.assertTrue(spec["levels"][1]["models"].endswith("round_2/models/P"))
            with self.assertRaises(SystemExit):
                rk.chain_spec(cfg, Path("/im"), r1, root, 3)
            (r1 / "summary" / "r1_summary.json").write_text(json.dumps({"decision": {"adopted": False, "best": "R05", "gain_s": 0.1, "t95": [-1, 1]}}))
            self.assertEqual(rk.next_round(root, r1, cfg)["stop"], "라운드 1 미채택")

    def test_chain_levels(self):
        """단계 0개 = 흉내 학생 선택, 단계 1개 = RoundStudent와 같음, 단계 2개는 1단계 선택에서만 바꾼다."""
        rng = np.random.default_rng(0)
        imw, ws1, ws2 = _im_w(1), [_round_w(2), _round_w(3)], [_round_w(4)]
        zero = rk.ChainStudent(imw, [])
        one = rk.ChainStudent(imw, [(ws1, 0.5)])
        two = rk.ChainStudent(imw, [(ws1, 0.5), (ws2, 0.5)])
        ref = rd.RoundStudent(imw, ws1, 0.5)
        changed1 = changed2 = 0
        for _ in range(500):
            z = rng.normal(size=ec.OBS_SIZE).astype(np.float32)
            allowed = sorted(rng.choice(4, size=int(rng.integers(2, 5)), replace=False).tolist())
            cur = int(rng.choice(allowed))
            b0 = im.pick(im.scores(imw, z), allowed, cur)
            self.assertEqual(zero.choose(z, allowed, cur), b0)
            b1 = one.choose(z, allowed, cur)
            g = rd.ensemble_gains(ws1, z, [b0])[0]
            self.assertEqual(b1, rd.round_pick(g, allowed, b0, 0.5)[0])
            b2 = two.choose(z, allowed, cur)
            g2 = rd.ensemble_gains(ws2, z, [b1])[0]
            self.assertEqual(b2, rd.round_pick(g2, allowed, b1, 0.5)[0])
            changed1 += b1 != b0
            changed2 += b2 != b1
        self.assertGreater(changed1, 0)
        self.assertGreater(changed2, 0)
        self.assertIsInstance(ref, rd.RoundStudent)

    def test_prepare_recompute(self):
        """P 자료: 앞 라운드 점의 기준 선택을 지금 기준 정책으로 다시 계산하고, 이득은 그 선택 대비다."""
        rng = np.random.default_rng(5)
        n = 50
        obs = rng.normal(size=(n, ec.OBS_SIZE)).astype(np.float32)
        allowed = np.ones((n, 4), np.uint8)
        cost = rng.normal(100, 10, size=(n, 4)).astype(np.float32)
        old_base = np.zeros(n, np.int8)
        d = {"obs": obs, "allowed": allowed, "im": old_base, "cost": cost, "cur": np.zeros(n, np.int8), "date": np.full(n, "20220811")}
        pts = {x: (d if x == ec.TLS[0] else None) for x in ec.TLS}
        new_base = rng.integers(0, 4, n)
        orig = rk.chain_choose_batch
        rk.chain_choose_batch = lambda spec, x, o, a, c: new_base
        try:
            got = rk.prepare([(pts, True)], {})[ec.TLS[0]]
            same = rk.prepare([(pts, False)], {})[ec.TLS[0]]
        finally:
            rk.chain_choose_batch = orig
        np.testing.assert_array_equal(got["base"], new_base)
        np.testing.assert_allclose(got["gains"], cost[np.arange(n), new_base][:, None] - cost, rtol=1e-6)
        self.assertEqual(got["recomputed_changed"], int((new_base != 0).sum()))
        np.testing.assert_array_equal(same["base"], np.zeros(n))

    def test_screen_jobs(self):
        cfg = rk.config()
        jobs = rk.screen_jobs(cfg, 2, Path("/o"), Path("/w"))
        self.assertEqual(len(jobs), 6 * 46 * 3)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        self.assertTrue(all(len(j["name"].split("_")) == 4 for j in jobs))
        self.assertEqual(sorted({j["policy"] for j in jobs}), sorted(f"r2{m}{t}" for m in ("M", "P") for t in ("R03", "R05", "R10")))
        self.assertEqual(rk.rollout_cfg(cfg, 3)["rollout"]["salt"], "eq12r3")
        self.assertEqual(len(rk.data_jobs(cfg, 2, Path("/o"), Path("/w"), {})), 253)


if __name__ == "__main__":
    unittest.main()
