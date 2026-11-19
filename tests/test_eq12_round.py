"""EQ12R1(5-2 라운드 1번): 판단 미리 보기 = 신호 실행, 곳 지연 셈, 라운드 학생 선택·학습, 이름표·이득, 판 목록."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import eq12_common as ec  # noqa: E402
import eq12_round as rd  # noqa: E402
from test_eq12_common import FakeConn, FakeMeter  # noqa: E402


class Peek(unittest.TestCase):
    def test_peek_matches_tick(self):
        """12곳 × 무작위 선택: peek가 허용 2개 이상을 돌려준 시각에만 chooser가 불리고, 그 허용이 같다. peek는 상태를 바꾸지 않는다."""
        for tls in ec.TLS:
            lay = ec.Layout(tls)
            rng = random.Random(f"peek:{tls}")
            calls = []

            def choose(sig, t, allowed, rng=rng, calls=calls):
                calls.append((t, sorted(allowed)))
                return rng.choice(allowed)
            sig = ec.Signal(lay, 0, chooser=choose, meter=FakeMeter(tls))
            conn = FakeConn(lay.greens[0])
            expected = []
            for t in range(6000):
                before = (sig.cur, sig.since, sig.switch_at, list(sig.served), dict(sig.log))
                opts = rd.peek(sig, t)
                self.assertEqual(before, (sig.cur, sig.since, sig.switch_at, list(sig.served), dict(sig.log)), f"{tls}: peek가 상태를 바꿈")
                if opts is not None and len(opts) >= 2:
                    expected.append((t, sorted(opts)))
                sig.tick(conn, t)
            self.assertEqual(calls, expected, tls)
            self.assertGreater(len(calls), 50, tls)


class Cost(unittest.TestCase):
    def test_zone_cost(self):
        """시간 손실 증가분은 직전 초의 곳에, 진입 대기는 1초에 1대씩 그 곳에."""
        lays = {"A": None, "B": None}
        m = type("M", (), {})()
        m.lays = lays
        m.state = {"v1": {"tl": 0.0, "cur": {"tls": "A"}}, "v2": {"tl": 5.0}}
        m.pending = {"A": [], "B": [1, 2]}
        z = rd.ZoneCost(m)
        m.state["v1"]["tl"] = 1.5                         # A에서 1.5
        m.state["v2"]["tl"] = 6.0
        m.state["v2"]["cur"] = {"tls": "B"}              # 구간 밖 → B로 들어옴(이번 증가분은 붙지 않음)
        z.update(m)
        self.assertEqual(z.cum, {"A": 1.5, "B": 2.0})
        m.state["v1"]["tl"] = 2.0
        m.state["v1"]["cur"] = {"tls": "B"}              # A → B: 이번 증가분 0.5는 직전 곳 A
        m.state["v2"]["tl"] = 9.0                          # B에서 3
        m.pending = {"A": [1], "B": []}
        z.update(m)
        self.assertEqual(z.cum, {"A": 2.0 + 1, "B": 2.0 + 3.0})
        del m.state["v2"]                                 # 도착
        m.state["v1"]["tl"] = 4.0
        m.pending = {"A": [], "B": []}
        z.update(m)
        self.assertEqual(z.cum, {"A": 3.0, "B": 7.0})

    def test_label_and_gains(self):
        lab = rd.label_of({"A": 100.0}, {"A": 4}, 25.0)
        self.assertEqual(lab, {"A": 200.0})
        cost = np.array([[10.0, 7.0, np.nan, 12.0], [5.0, 6.0, 1.0, np.nan]])
        mask = np.array([[1, 1, 0, 1], [1, 1, 1, 0]], bool)
        g = rd.gains_of(cost, np.array([0, 1]), mask)
        np.testing.assert_allclose(g[0], [0.0, 3.0, np.nan, -2.0])
        np.testing.assert_allclose(g[1], [1.0, 0.0, 5.0, np.nan])

    def test_sampled_fixed(self):
        a = [rd.sampled("s", "204820", "20220811_08", e, 0.1) for e in range(0, 3600, 5)]
        b = [rd.sampled("s", "204820", "20220811_08", e, 0.1) for e in range(0, 3600, 5)]
        self.assertEqual(a, b)
        self.assertTrue(0.05 < np.mean(a) < 0.15)
        self.assertNotEqual(a, [rd.sampled("s", "204822", "20220811_08", e, 0.1) for e in range(0, 3600, 5)])


class RoundStudent(unittest.TestCase):
    def test_pick(self):
        g = np.array([0.0, 5.0, 9.0, 9.0])
        self.assertEqual(rd.round_pick(g, [0, 1, 2], 0, 4.0), (2, 9.0))
        self.assertEqual(rd.round_pick(g, [0, 1, 2], 0, 10.0), (0, 9.0))
        self.assertEqual(rd.round_pick(g, [0, 2, 3], 0, 1.0)[0], 2)          # 같으면 작은 번호
        self.assertEqual(rd.round_pick(g, [1, 3], 3, 1.0), (1, 5.0))         # base 칸은 고르지 않음
        self.assertEqual(rd.round_pick(np.array([0.0, -3.0, -1.0, 0.0]), [0, 1, 2], 0, -5.0)[0], 0)   # 문턱이 음수여도 IM보다 나쁘다고 본 녹색은 고르지 않음
        with self.assertRaises(ValueError):
            rd.round_pick(g, [1, 2], 0, 1.0)

    def test_numpy_equals_torch_and_learns(self):
        """심은 규칙(입력 0칸 > 0이면 녹색 1이 IM 선택 0보다 100 짧음, 아니면 50 김)을 배우고, numpy 앞 계산이 학습한 신경망과 같다."""
        rng = np.random.default_rng(0)
        n = 4000
        x = rng.normal(size=(n, ec.OBS_SIZE)).astype(np.float32)
        base = np.zeros(n, np.int64)
        cost = np.full((n, 4), np.nan)
        cost[:, 0] = 500.0
        cost[:, 1] = np.where(x[:, 0] > 0, 400.0, 550.0) + rng.normal(0, 10, n)
        mask = np.zeros((n, 4), bool)
        mask[:, [0, 1]] = True
        g = rd.gains_of(cost, base, mask)
        st = {**rd.TRAINING, "epochs": 8}
        w = rd.fit_gain(x, base, g, 42, st)
        pred = rd.gain_forward(w, x[:200], base[:200])
        self.assertTrue(np.all(pred[:, 0] == 0))
        hit = (pred[:, 1] > 25) == (x[:200, 0] > 0)
        self.assertGreater(hit.mean(), 0.95)
        import torch
        net = torch.nn.Sequential(torch.nn.Linear(ec.OBS_SIZE + 4, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))
        for k, i in enumerate((0, 2, 4), 1):
            net[i].weight.data = torch.from_numpy(w[f"w{k}"])
            net[i].bias.data = torch.from_numpy(w[f"b{k}"])
        zz = np.concatenate([(x[:50] - w["mean"]) / w["std"], np.eye(4, dtype=np.float32)[base[:50]]], axis=1)
        adv = net(torch.from_numpy(zz)).detach().numpy()
        ref = (adv - adv[:, :1]) * float(w["scale"])
        np.testing.assert_allclose(rd.gain_forward(w, x[:50], base[:50]), ref, rtol=1e-4, atol=1e-3)
        bo = rd.best_other(rd.gain_forward(w, x, base), mask, base)
        tau = rd.thresholds_of(bo, rd.THRESHOLDS)
        self.assertGreater(tau["R05"], tau["R20"])
        self.assertAlmostEqual(float((bo >= tau["R20"]).mean()), 0.20, delta=0.01)


class Jobs(unittest.TestCase):
    def test_jobs(self):
        cfg = rd.config()
        data = rd.data_jobs(cfg, Path("/x"), Path("/o"), Path("/w"))
        self.assertEqual(len(data), 253)
        self.assertEqual(len({j["sid"] for j in data}), 253)
        sj = rd.screen_jobs(cfg, Path("/o"), Path("/w"), Path("/x"))
        self.assertEqual(len(sj), 46 * (3 * 3 + 2 * 2))
        self.assertEqual(len({j["name"] for j in sj}), len(sj))
        self.assertFalse(any(j["policy"] in ("im", "fixc") and j["seed"] == 42 for j in sj))
        self.assertEqual(cfg["base"]["seed"], 42)
        self.assertEqual(set(cfg["base"]["models_sha256"]), set(ec.TLS))


if __name__ == "__main__":
    unittest.main()
