"""[추가 탐색] NETH1 검사 — SUMO 실행 없음(가짜 신호와 지도 파일만)."""
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_neth0_core as h0  # noqa: E402
import explore_neth1 as n  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_netr2 import B, PEAK, FakeTLS, fake_control  # noqa: E402

w.configure()


def wide_control(phases, variant):
    ctl = fake_control(phases)
    ctl.__class__ = n.WideShift204822
    ctl.var = n.VARIANTS[variant]
    return ctl


def run(ctl, phases, choose, seconds=1100, every=5):
    """5초 판단마다 tick·apply, 매초 시간표 대조(NN12의 1초 늦춤 칸). 판단 기록을 돌려준다."""
    conn = FakeTLS(phases)
    record, seen = Counter(), []
    for _ in range(seconds):
        conn.step()
        now = conn.t
        record["checked"] += 1
        record["mismatch"] += int(conn.getRedYellowGreenState("x") != ctl.tt[int(now) - 1])
        if int(now) % every == 0:
            d = ctl.tick(conn, now)
            if d is not None and len(d.options) >= 2:
                s = choose(d)
                seen.append((now, d.g, dict(d.options), s))
                ctl.apply(conn, now, d, s)
    return record, seen, conn


def biggest(d):
    return max(d.options)


def smallest(d):
    return min(d.options)


def swing(d):
    return max(d.options) if int(d.now) % 2 else min(d.options)


class OptionsTest(unittest.TestCase):
    def test_keep10_matches_netr2(self):
        rng = random.Random(7)
        var = n.VARIANTS["KEEP10"]
        for _ in range(3000):
            g = rng.randrange(4)
            length = rng.uniform(15, 100)
            r = rng.uniform(10.01, 15)
            ahead, until = [], r
            for k in range(rng.randrange(0, 5)):
                L = rng.choice([2.0, 8.0, 15.0, 22.0, 30.0, 46.0, 60.0, 84.0])
                until += 4 + L
                ahead.append(((g + 1 + k) % 4, L, until))
            self.assertEqual(n.options_x(var, B, g, length, r, ahead), c2.shift_options(B, g, length, r, ahead))

    def test_wide_and_free(self):
        ahead = [(1, 28.0, 50.0), (2, 46.0, 100.0)]
        wide = n.options_x(n.VARIANTS["W20"], B, 0, 80.0, 22.0, ahead)
        self.assertIn(-20, wide)                                              # 받는 녹색 1: 28 + 20 = 48 ≤ 31 + 20
        self.assertNotIn(20, wide)                                            # 28 − 20, 46 − 20은 아래 한도 밑이라 받을 곳 없음
        self.assertTrue(all(k is not None for s, k in wide.items() if s))
        free = n.options_x(n.VARIANTS["FREE20"], B, 0, 80.0, 22.0, ahead)
        self.assertEqual(set(free), set(n.SHIFTS20))                          # 돌려받기 없으면 지금 녹색 한도만 본다
        self.assertNotIn(-20, n.options_x(n.VARIANTS["FREE20"], B, 0, 70.0, 22.0, ahead))   # 아래 한도 54초: 70 − 20 = 50은 못 감
        self.assertTrue(all(v is None for v in free.values()))
        self.assertEqual(n.options_x(n.VARIANTS["FREE20"], B, 0, 70.0, 12.0, ahead).keys() & {-15, -20}, set())   # 남은 12초에서 −15·−20 불가


class ControlTest(unittest.TestCase):
    def test_keep10_same_decisions_as_netr2(self):
        for choose in (biggest, smallest, swing):
            a, b = fake_control(PEAK), wide_control(PEAK, "KEEP10")
            ra, sa, _ = run(a, PEAK, choose)
            rb, sb, _ = run(b, PEAK, choose)
            self.assertEqual(sa, sb)
            self.assertEqual(a.tt, b.tt)
            self.assertEqual(ra, rb)
            self.assertEqual(rb["mismatch"], 0)

    def test_w20_returns_to_program(self):
        ctl = wide_control(PEAK, "W20")
        record, seen, conn = run(ctl, PEAK, swing)
        self.assertEqual(record["mismatch"], 0)
        self.assertTrue(any(abs(s) >= 15 for *_, s in seen))
        self.assertLessEqual(ctl.log["shifted"] - ctl.log["absorbed"], 1)
        program = [s for d, s in PEAK for _ in range(int(d))]
        # 마지막 받기가 끝난 뒤의 표는 원래 프로그램과 같다(주기 유지)
        last = max(a["t"] for a in ctl.applied) + 400
        self.assertEqual(ctl.tt[int(last):len(program)], program[int(last):])

    def test_free_shifts_tail(self):
        for choose in (biggest, smallest, swing):
            ctl = wide_control(PEAK, "FREE20")
            record, seen, conn = run(ctl, PEAK, choose, seconds=1000)
            self.assertEqual(record["mismatch"], 0, choose.__name__)
            drift = sum(s for *_, s in seen)
            self.assertEqual(ctl.log["drift_s"], drift)
            self.assertNotEqual(drift, 0)
            self.assertIsNone(ctl.pending)
            program = [s for d, s in PEAK for _ in range(int(d))]
            t = int(conn.t) - 1
            self.assertEqual(ctl.tt[t], program[t - drift], choose.__name__)    # 마지막 조정 뒤 신호 = 원래 프로그램을 drift초 민 것

    def test_shift_tail(self):
        tt = list("aaabbbcccddd")
        n.shift_tail(tt, 0.0, 3.0, 2, "a")
        self.assertEqual("".join(tt), "aaaaabbbcccd")
        tt = list("aaabbbcccddd")
        n.shift_tail(tt, 0.0, 3.0, -2, "a")
        self.assertEqual("".join(tt), "abbbcccddddd")


class TeacherTest(unittest.TestCase):
    def decision(self, variant):
        ctl = wide_control(PEAK, variant)
        conn = FakeTLS(PEAK)
        for _ in range(500):
            conn.step()
            if int(conn.t) % 5 == 0:
                d = ctl.tick(conn, conn.t)
                if d is not None and len(d.options) >= 3:
                    return d, ctl
        raise AssertionError("판단 지점 없음")

    def test_line_matches_netm1_when_paid_back(self):
        for variant in ("KEEP10", "W20"):
            d, ctl = self.decision(variant)
            for s in d.options:
                self.assertEqual(n.line_x(d, s, ctl.durations, ctl.states, 300), m1.timeline(d, s, ctl.durations, ctl.states, 300), (variant, s))

    def test_free_line_is_shifted_program(self):
        d, ctl = self.decision("FREE20")
        program = [s for dur, s in PEAK for _ in range(int(dur))]
        for s in d.options:
            line = [x for x, _ in n.line_x(d, s, ctl.durations, ctl.states, 300)]
            k = int(round(d.r + s))
            self.assertTrue(all(x == ctl.states[d.idx] for x in line[:k]), s)
            end = int(round(d.end))
            self.assertEqual(line[k:], program[end:end + 300 - k], s)


class SetupTest(unittest.TestCase):
    def test_all_neighbors_have_teacher_layout(self):
        tls = h0.neighbor_ids("20220928")
        self.assertEqual(len(tls), 11)
        self.assertIn(n.REFERENCE, tls)
        for t in tls:
            lay = m1.teacher_layout(t)
            self.assertGreater(len(lay["groups"]), 3, t)
            self.assertEqual(set(lay["travel"]), set(lay["approaches"]), t)

    def test_targets_of(self):
        self.assertEqual(n.targets_of("W20", "20220928"), m1.TARGETS)
        self.assertEqual(len(n.targets_of("ALLF20", "20220813")), 11)
        self.assertEqual(n.FINAL_NAMES, ("W20", "FREE20", "ALL10", "ALLF20"))

    def test_word(self):
        rules = n.RULES
        self.assertEqual(n.word_of({"mean": 0.6, "t95": [0.1, 1.1]}, rules), "여지 있음")
        self.assertEqual(n.word_of({"mean": 0.3, "t95": [0.1, 0.5]}, rules), "작은 여지")
        self.assertEqual(n.word_of({"mean": 0.9, "t95": [-0.1, 1.9]}, rules), "구분 안 됨")
        self.assertEqual(n.word_of({"mean": -0.5, "t95": [-0.9, -0.1]}, rules), "나빠짐")


if __name__ == "__main__":
    unittest.main()
