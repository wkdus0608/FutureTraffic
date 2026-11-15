"""[추가 탐색] NETM1A 검사 — SUMO 실행 없음(지도 파일만 읽음)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_joint2 as ej  # noqa: E402
import explore_netm1 as m  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_netr2 import B, PEAK, FakeTLS, fake_control  # noqa: E402

w.configure()


def decision_at(phases, seconds):
    """NETR2 조정기로 seconds초까지 돌려 처음 나온 고를 수 있는 판단 지점."""
    conn, ctl = FakeTLS(phases), fake_control(phases)
    for _ in range(seconds):
        conn.step()
        if int(conn.t) % 5 == 0:
            d = ctl.tick(conn, conn.t)
            if d is not None and len(d.options) >= 2:
                return d, ctl
    raise AssertionError("판단 지점이 없습니다.")


class LayoutTest(unittest.TestCase):
    def test_204822_matches_joint2(self):
        mine, theirs = m.teacher_layout("204822"), ej.neighbor_layout()
        self.assertEqual(mine["groups"], [tuple(g) for g in theirs["groups"]])
        self.assertEqual(mine["group_of_link"], {int(k): v for k, v in theirs["group_of_link"].items()})
        self.assertEqual({k: round(v, 6) for k, v in mine["travel"].items()}, {k: round(v, 6) for k, v in theirs["travel"].items()})

    def test_targets_have_groups(self):
        for tls in m.TARGETS:
            lay = m.teacher_layout(tls)
            self.assertGreater(len(lay["groups"]), 3, tls)
            self.assertEqual(set(lay["travel"]), set(lay["approaches"]), tls)


class TimelineTest(unittest.TestCase):
    def test_zero_follows_program_and_shift_returns(self):
        d, ctl = decision_at(PEAK, 400)
        H = 300
        base = m.timeline(d, 0, ctl.durations, ctl.states, H)
        prog = [s for dur, s in PEAK for _ in range(int(dur))]
        self.assertEqual([s for s, _ in base], prog[int(d.now):int(d.now) + H])
        for s in (x for x in d.options if x != 0):
            line = m.timeline(d, s, ctl.durations, ctl.states, H)
            cur = d.states[d.idx] if hasattr(d, "states") else ctl.states[d.idx]
            green = sum(1 for st, _ in line[:40] if st == cur)
            self.assertEqual(green, int(round(d.r + s)), s)                      # 지금 녹색이 r + s초 더 간다
            target = d.positions[d.options[s]]
            end = d.end + sum(ctl.durations[j] for j in range(d.idx + 1, target + 1))
            k = int(end - d.now)
            self.assertEqual([x for x, _ in line[k:]], [x for x, _ in base[k:]], s)   # 받는 녹색 끝부터는 실제 신호와 같다


class CostTest(unittest.TestCase):
    def rates(self, state):
        return {0: 0.5} if state == "G0" else ({1: 0.5} if state == "G1" else {})

    def test_longer_green_for_long_queue(self):
        d, ctl = decision_at(PEAK, 400)                          # 첫 고를 수 있는 지점은 주 녹색(G0)
        self.assertEqual(ctl.states[d.idx], "G0")
        H = 240
        arrivals = [[0.0, 0.0] for _ in range(H)]
        costs = {s: m.plan_cost([40.0, 0.0], arrivals, m.timeline(d, s, ctl.durations, ctl.states, H), d.now, self.rates) for s in d.options}
        self.assertEqual(m.best_shift(costs), max(d.options))   # G0에 긴 줄만 있으면 가장 길게
        costs = {s: m.plan_cost([0.0, 40.0], arrivals, m.timeline(d, s, ctl.durations, ctl.states, H), d.now, self.rates) for s in d.options}
        self.assertEqual(m.best_shift(costs), min(d.options))   # 다음 녹색(G1)에 줄이 있으면 가장 짧게

    def test_tie_prefers_zero(self):
        self.assertEqual(m.best_shift({-5: 1.0, 0: 1.0, 5: 1.0}), 0)
        self.assertEqual(m.best_shift({-5: 1.0, 5: 1.0, 10: 2.0}), -5)

    def test_startup_loss(self):
        rate, eff = m.service("G0", 100.0, 100.0, self.rates)
        self.assertEqual(eff, 0.0)
        self.assertEqual(m.service("G0", 100.0, 102.0, self.rates)[1], 1.0)
        self.assertEqual(m.service("Y0", 0.0, 50.0, self.rates), ({}, 0.0))


class ImitationTest(unittest.TestCase):
    def test_fit_and_choice(self):
        rng = np.random.default_rng(0)
        n = 600
        x = rng.normal(size=(n, 147)).astype(np.float32)
        y = np.where(x[:, 0] > 0.3, c2.SHIFTS.index(5), c2.BASE)
        mask = np.ones((n, c2.K), bool)
        net = m.fit_imitation(x, y, mask, 42, {**m.TRAINING, "epochs": 40})
        pred = np.array([m.imit_choice(net, z, mk) for z, mk in zip(x, mask)])
        self.assertGreater(float(np.mean(pred == y)), 0.85)
        only = np.array([True, False, True, False, False])
        self.assertIn(m.imit_choice(net, x[0], only), (0, 2))


class NameTest(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(set(m.modes_of("TEACH").values()), {"teacher"})
        self.assertEqual(m.modes_of("T_cluster")["cluster_204796_205202"], "teacher")
        self.assertEqual(m.modes_of("T_cluster")["204822"], "zero")
        self.assertEqual(set(m.modes_of("IM").values()), {"student"})
        with self.assertRaises(ValueError):
            m.modes_of("X")

    def test_config(self):
        cfg = m.config()
        self.assertEqual(cfg["targets"], list(m.TARGETS))
        self.assertEqual(cfg["data_windows"], __import__("explore_netr2").config()["data_windows"])
        self.assertEqual(cfg["teacher"]["horizon_s"], 240)


class CheckJobTest(unittest.TestCase):
    """정정 2: 점검 판은 전체 목록에서 그 조각·seed 하나를 고른다(운전 모델이 저장 판과 같게)."""

    def test_picks_exactly_one(self):
        jobs = [{"date": d, "hour": h, "eval_seed": s, "model_seed": k} for k, (d, h, s) in enumerate([("20220928", 8, 41), ("20220928", 8, 42), ("20220928", 9, 42), ("20220813", 8, 42)])]
        self.assertEqual(m.check_job(["20220928", 8], 42, jobs)["model_seed"], 1)
        with self.assertRaises(ValueError):
            m.check_job(["20220928", 7], 42, jobs)
        with self.assertRaises(ValueError):
            m.check_job(["20220928", 8], 42, jobs + [dict(jobs[1])])


if __name__ == "__main__":
    unittest.main()
