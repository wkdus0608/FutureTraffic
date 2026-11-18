"""EQ12 선생님: 계획의 규칙이 신호 실행과 같은지, 합치기가 모든 계획을 따진 결과와 같은지, 통과 속도가 차로 수대로인지."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_teacher as et  # noqa: E402
import explore_pred as ep  # noqa: E402


def signal_at(lay, cur, el, served_ago, t=10_000):
    sig = ec.Signal(lay, 0)
    sig.cur, sig.since = cur, t - el
    sig.served = [float(t - a) for a in served_ago]
    return sig, t


class Rates(unittest.TestCase):
    def test_protected_lanes(self):
        for x in ec.TLS:
            lay, m = ec.layout(x), et.Model(ec.layout(x))
            self.assertGreater(len(m.pairs), 0, x)
            lanes = et.tl_lanes(x)
            for g, rates in zip(lay.greens, m._rates):
                for p, i in m.index.items():
                    n = len({lanes[l] for l in lay.pairs[p]["links"] if g[l] == "G"})
                    self.assertAlmostEqual(rates.get(i, 0.0), n / ep.SAT_HEADWAY_S)


class SameRules(unittest.TestCase):
    def test_actions_equal_signal_allowed(self):
        """차량 규칙이 없을 때 계획의 첫 판단 선택지 = 신호 실행 허용(12곳, 무작위 상태 300개씩)."""
        rng = random.Random(7)
        for x in ec.TLS:
            lay = ec.layout(x)
            m = et.Model(lay)
            for _ in range(300):
                cur = rng.randrange(lay.n)
                el = lay.phase_min[cur] + ec.DECISION_S * rng.randrange(0, 25)
                ago = [0.0 if cur in ph else rng.uniform(0, mw * 1.1) for ph, mw, _ in lay.crosswalks]
                sig, t = signal_at(lay, cur, el, ago)
                want = sig.allowed(t, el)[0]
                got = m.actions(et.state_of(sig, t), float(t))
                self.assertEqual(sorted(got), sorted(want), (x, cur, el, ago))


class Merge(unittest.TestCase):
    def test_merge_same_as_all_plans(self):
        """합치기는 모든 계획을 따진 결과와 같은 점수·첫 녹색(짧은 내다보기 8단계, 12곳)."""
        rng = random.Random(11)
        for x in ec.TLS:
            lay = ec.layout(x)
            m = et.Model(lay)
            for _ in range(6):
                cur = rng.randrange(lay.n)
                el = lay.phase_min[cur] + ec.DECISION_S * rng.randrange(0, 6)
                ago = [0.0 if cur in ph else rng.uniform(0, mw * 0.8) for ph, mw, _ in lay.crosswalks]
                sig, t = signal_at(lay, cur, el, ago)
                allowed = sig.allowed(t, el)[0]
                q0 = [float(rng.randrange(0, 12)) for _ in m.pairs]
                arr = [[0.0] * len(m.pairs) for _ in range(8)]
                a1, i1 = ep.plan(m, et.state_of(sig, t), float(t), q0, arr, allowed, merge=True)
                a2, i2 = ep.plan(m, et.state_of(sig, t), float(t), q0, arr, allowed, merge=False)
                self.assertAlmostEqual(i1["cost"], i2["cost"], places=6)
                self.assertEqual(a1, a2, x)
                self.assertLessEqual(i1["nodes"], i2["nodes"])

    def test_empty_keeps(self):
        lay = ec.layout(ec.TARGET)
        m = et.Model(lay)
        sig, t = signal_at(lay, 1, lay.phase_min[1] + 5, [0.0 for _ in lay.crosswalks])
        allowed = sig.allowed(t, lay.phase_min[1] + 5)[0]
        a, info = ep.plan(m, et.state_of(sig, t), float(t), [0.0] * len(m.pairs), [[0.0] * len(m.pairs)] * 24, allowed)
        self.assertEqual(a, 1)
        self.assertEqual(info["cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
