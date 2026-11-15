"""[추가 탐색] NETP1 검사 — SUMO 실행 없음(지도 파일만 읽음)."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_neth0_core as h0  # noqa: E402
import explore_netp1 as m  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
SIZE = m.BASE_SIZE + 3
SCALE = {"mean": [0.0] * SIZE, "std": [1.0] * SIZE}


class NetTest(unittest.TestCase):
    def test_five_outputs_and_almost_uniform_start(self):
        learner = m.ShiftPPO(42, [64, 64], SCALE, dict(t.PPO))
        out = learner.actor(torch.zeros(2, SIZE))
        self.assertEqual(tuple(out.shape), (2, c2.K))
        self.assertLess(float(out.detach().abs().max()), 0.1)
        raw = t.net_bytes(learner.net)
        again = m.shift_net_from_bytes(raw, [64, 64], SCALE)
        z = torch.randn(3, SIZE)
        self.assertTrue(torch.allclose(again(z), learner.actor(z)))

    def test_pick_respects_mask(self):
        net = m.ShiftNet([8], [0.0] * SIZE, [1.0] * SIZE, SIZE)
        mask = np.array([False, True, True, False, False])
        rng = random.Random(0)
        seen = {m.pick_shift(net, np.random.randn(SIZE), mask, True, rng)["action"] for _ in range(200)}
        self.assertEqual(seen, {1, 2})
        with torch.no_grad():
            net.net[-1].weight.zero_()
            net.net[-1].bias.copy_(torch.tensor([0.0, 1.0, 1.0, 3.0, 0.0]))
        got = m.pick_shift(net, np.zeros(SIZE), mask, False, rng)
        self.assertEqual(got["action"], 2)                       # 같은 점수면 0초(실제 신호)에 가까운 쪽
        self.assertAlmostEqual(got["log_prob"], float(np.log(0.5)), places=6)


class RewardTest(unittest.TestCase):
    def test_rewards_are_next_step_cost_penalties(self):
        a = m.Agents.__new__(m.Agents)
        a.costs = {"X": [10.0, 20.0, 40.0]}
        self.assertEqual(a.rewards("X"), [-20.0 * 5 / m.REWARD_SCALE, -40.0 * 5 / m.REWARD_SCALE, -40.0 * 5 / m.REWARD_SCALE])
        a.costs = {"X": []}
        self.assertEqual(a.rewards("X"), [])

    def test_learner_takes_separate_lines(self):
        learner = m.ShiftPPO(42, [16, 16], SCALE, {**t.PPO, "critic_warmup_updates": 0, "n_epochs": 1})
        rng = np.random.default_rng(0)

        def line(cost):
            choices = []
            for step in (0, 4, 9):
                mask = np.array([True, True, True, False, True])
                choices.append({"step": step, "observation": rng.normal(size=SIZE).astype(np.float32), "mode": 2, "mask": mask, "log_prob": float(np.log(0.25))})
            return {"choices": choices, "rewards": [-cost] * 12}
        info = learner.absorb([{"agents": [line(0.1), line(0.5)]}, {"agents": [line(0.3)]}])
        self.assertEqual(info["decisions"], 9)
        self.assertTrue(info["actor_updated"])


class ZoneTest(unittest.TestCase):
    def test_out_zone_reaches_next_signal_and_stops(self):
        out = set(m.out_zone(h0.REFERENCE))
        seok = set(h0.tls_layout("204820")["zone"])
        self.assertTrue(out & seok, "204822가 내보내는 도로에 석천사거리로 들어가는 도로가 있어야 한다")
        net = h0._net()
        for e in out:
            edge = net.getEdge(e)
            self.assertNotEqual(edge.getFromNode().getID(), "204820")   # 석천사거리를 지나 더 가지 않는다
        self.assertFalse(set(m.in_zone(h0.REFERENCE)) & out)

    def test_every_neighbor_has_both_zones(self):
        for tls in h0.neighbor_ids_cached():
            self.assertTrue(m.in_zone(tls), tls)
            self.assertTrue(m.out_zone(tls), tls)


class ShortTargetTest(unittest.TestCase):
    """정정 1: 2초짜리 녹색이 받는 녹색이 되면 SUMO가 5초 판단 사이에 지나친다(cluster 0906 10시 재현과 같은 꼴)."""
    PROGRAM = [(84, "G0"), (4, "Y0"), (2, "G1"), (4, "Y1"), (46, "G2"), (4, "Y2"), (26, "G3"), (4, "Y3")] * 8

    def run_fake(self, use_filter):
        from test_explore_netr2 import B, FakeTLS
        conn, ctl = FakeTLS(self.PROGRAM), h0.TlsShift("X", B)
        for _ in range(1100):
            conn.step()
            if int(conn.t) % 5:
                continue
            d = ctl.tick(conn, conn.t)
            if use_filter:
                m.drop_short_targets(ctl, d)
            if d is not None and len(d.options) >= 2:
                ctl.apply(conn, conn.t, d, min(d.options))
        return ctl

    def test_without_filter_the_target_is_passed(self):
        with self.assertRaises(RuntimeError):
            self.run_fake(False)

    def test_filter_removes_short_targets_and_runs(self):
        ctl = self.run_fake(True)
        self.assertGreater(ctl.log["short_target_dropped"], 0)
        self.assertGreater(ctl.log["shifted"], 0)
        self.assertGreaterEqual(ctl.log["absorbed"], ctl.log["shifted"] - 1)


class FreezeTest(unittest.TestCase):
    """정정 1 뒤 이어 가기: 정정 전 기록(정확한 지문)만 받아들이고 experiment.json은 다시 쓰지 않는다."""

    def test_only_the_earlier_record_is_accepted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment.json"
            old, new, other = {"sources": {"a": "1"}}, {"sources": {"a": "2"}}, {"sources": {"a": "3"}}
            self.assertEqual(m.freeze_record(path, old), old)               # 처음이면 고정
            self.assertEqual(m.freeze_record(path, old), old)               # 같으면 그대로
            with self.assertRaises(ValueError):
                m.freeze_record(path, new)                                  # 지문을 모르면 멈춤
            got = m.freeze_record(path, new, (w.digest(old),))
            self.assertEqual(got, old)
            self.assertEqual(w.read(path), old)                             # 옛 기록을 덮어쓰지 않는다
            note = w.read(path.with_name(m.CORRECTION_FILE))
            self.assertEqual((note["earlier_fingerprint"], note["now"]), (w.digest(old), new))
            self.assertEqual(m.freeze_record(path, new, (w.digest(old),)), old)   # 다시 불러도 같음
            with self.assertRaises(ValueError):
                m.freeze_record(path, other, (w.digest(old),))              # 정정 기록과 다른 새 코드면 멈춤
            p2 = Path(tmp) / "b" / "experiment.json"
            m.freeze_record(p2, other)
            with self.assertRaises(ValueError):
                m.freeze_record(p2, new, (w.digest(old),))                  # 다른 폴더의 옛 기록은 받지 않음


class ConfigTest(unittest.TestCase):
    def test_make_config_needs_three_neighbors(self):
        with self.assertRaises(ValueError):
            m.make_config(["201292", "201293"], None)
        with self.assertRaises(ValueError):
            m.make_config(["201292", "201293", "204820"], None)

    def test_candidates_from_marks(self):
        self.assertEqual(m.candidates({"training": {"marks": [500, 1000, 1500]}}), ["e500", "e1000", "final"])


if __name__ == "__main__":
    unittest.main()
