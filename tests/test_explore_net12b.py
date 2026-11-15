"""[추가 탐색] NET12B 검사 — SUMO 실행 없음."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_net12 as a12  # noqa: E402
import explore_net12b as b12  # noqa: E402
import explore_net12b_package as pkg  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_net12 import FakeConn, G, Y, program  # noqa: E402

w.configure()
CFG = b12.config()


class TableTest(unittest.TestCase):
    def test_full_bounds_cover_every_real_length(self):
        b = b12.full_bounds(program())
        self.assertEqual(b["min"][0], 40.0)
        self.assertEqual(b["max"][0], 50.0)
        self.assertEqual(b["greens"], G)

    def test_target_and_remaining(self):
        b = b12.full_bounds(program())
        self.assertEqual(b12.target_green(G[2], b), 2)
        self.assertEqual(b12.target_green(Y[3], b), 0)
        self.assertIsNone(b12.target_green("rrrr", b))
        table = b12.per_second(program())
        self.assertEqual(b12.remaining_green(table, 0), 39)
        self.assertEqual(b12.remaining_green(table, 39), 0)

    def test_anchor_follows_the_table(self):
        agent = b12.AnchoredAgent("T", 0, 11, program(), origin_s=b12.TABLE_LAG_S)
        self.assertEqual(agent.anchor(10.0, 0)[0], 0)          # 실제도 녹색 0 → 유지
        self.assertEqual(agent.anchor(41.0, 0)[0], 1)          # 실제는 황색 0 뒤 → 다음
        self.assertEqual(agent.anchor(41.0, 1)[0], 0)          # 이미 녹색 1 → 유지
        a, extra = agent.anchor(10.0, 0)
        self.assertEqual(extra[:2], [1.0, 0.0])
        self.assertAlmostEqual(extra[2], 29 / 60)
        self.assertEqual(extra[3], 1.0)

    def test_following_only_tracks_the_real_signal(self):
        """기준만 따라가면 실제 신호의 녹색 순서·길이를 5초 안쪽 늦음으로 따라간다."""
        agent, conn = b12.AnchoredAgent("T", 0, 11, program(), origin_s=b12.TABLE_LAG_S), FakeConn("GGrr", 0.0)
        conn.tick(0.0)
        agent.takeover(conn, 0.0)
        greens = []
        for k in range(1, 400):
            now = 5.0 * k
            conn.tick(now)
            x, choice = agent.observe(conn, now)
            if choice and agent.last_anchor == 1:
                agent.next_green(conn, now)
        greens = [(g, l) for g, l in agent.durations[1:]]
        table = program()
        real = [(G.index(s), d) for d, s in table if s in G][1:len(greens) + 1]
        self.assertEqual([g for g, _ in greens], [g for g, _ in real])
        self.assertTrue(all(abs(l - d) <= 5.0 + 1e-6 for (_, l), (_, d) in zip(greens, real)), list(zip(greens, real))[:6])
        self.assertEqual(agent.log["out_of_bounds"], 0)


class NetTest(unittest.TestCase):
    def test_zero_head_picks_anchor_and_bias_is_ln19(self):
        net = b12.zero_head(b12.AnchoredNet([64, 64], [0.0] * 31, [1.0] * 31, size=31))
        for anchor in (0, 1):
            x = np.zeros(31, np.float32)
            x[b12.ANCHOR_COLS[anchor]] = 1.0
            self.assertEqual(b12.nn.green_choice(net, x, [0, 1]), anchor)
            p = torch.softmax(net(torch.from_numpy(x).view(1, -1))[0, :2], 0)
            self.assertAlmostEqual(float(p[anchor]), 0.95, places=5)

    def test_learner_starts_at_anchor(self):
        learner = b12.AnchoredPPO(42, [64, 64], {"mean": [0.0] * 31, "std": [1.0] * 31}, b12.t.PPO)
        self.assertIsInstance(learner.actor, b12.AnchoredNet)
        self.assertEqual(float(learner.actor.net[-1].weight.abs().sum()), 0.0)
        self.assertIs(learner.actor_opt.param_groups[0]["params"][0], next(learner.actor.parameters()))

    def test_same_state_dict_as_plain_net(self):
        a = b12.AnchoredNet([64, 64], [0.0] * 31, [1.0] * 31, size=31)
        p = b12.t.TuneNet([64, 64], [0.0] * 31, [1.0] * 31, size=31)
        self.assertEqual(list(a.state_dict()), list(p.state_dict()))


class ConfigTest(unittest.TestCase):
    def test_config(self):
        base = a12.config()
        self.assertEqual(CFG["input_size"], 31)
        self.assertEqual(CFG["anchor_cols"], [27, 28])
        for key in ("neighbors", "train_windows", "training", "reward", "dates"):
            self.assertEqual(CFG[key], base[key], key)


class PackageTest(unittest.TestCase):
    def test_notebooks(self):
        self.assertEqual(set(pkg.NOTEBOOKS), {"train42", "train43", "train44", "eval"})
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            text = "".join("".join(c["source"]) for c in nb["cells"])
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), name, "exec")
            self.assertIn("FutureTraffic_NET12B.zip", text)
            self.assertIn("explore_net12b.py", text)
            self.assertNotIn("src/explore_net12.py", text)


if __name__ == "__main__":
    unittest.main()
