"""EQ12 공통 부품: 12곳이 같은 정의(감지 구간·운영 규칙·신호 실행·입력 68칸)를 쓰는지, 규칙을 지키는지 확인."""
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402


class FakeConn:
    def __init__(self, state: str):
        self.state = state
        self.trafficlight = self

    def getRedYellowGreenState(self, tls):
        return self.state

    def setRedYellowGreenState(self, tls, s):
        self.state = s

    def getSpentDuration(self, tls):
        return 0.0


class FakeMeter:
    def __init__(self, tls):
        self.now_in = {tls: []}
        self.pending = {tls: []}


class LayoutDefinitions(unittest.TestCase):
    def test_twelve_same_shape(self):
        for t in ec.TLS:
            lay = ec.layout(t)
            self.assertEqual(lay.n, 4)
            self.assertEqual(len(lay.legs), 4)
            for g in lay.legs:
                self.assertEqual(lay.zone[lay.in_edge[g]], (g, 0.0))
            self.assertTrue(all(p["greens"] for p in lay.pairs.values()), t)

    def test_all_red_from_decision_a(self):
        a = json.loads(ec.ALL_RED.read_text())
        self.assertIn("A", a["decision"])
        for t in ec.TLS:
            src = a["seokcheon"] if t == ec.TARGET else a["neighbors"][t]
            self.assertEqual(ec.layout(t).all_red, {(int(k[0]), int(k[2])): v["pet1"] for k, v in src.items()})

    def test_seokcheon_min_green_locked(self):
        """석천 규칙 정의 값은 v6 잠근 값과 같다(쓰는 값은 아래 12곳 같은 줄이기를 거친다)."""
        import focused_rl as frl
        import focused_scenario as fs
        self.assertEqual(ec.layout(ec.TARGET).phase_min_rule, frl.phase_rules(fs.signal_greens())[0])
        self.assertEqual(ec.layout(ec.TARGET).greens, fs.signal_greens())

    def test_min_green_reduced_to_real(self):
        """쓰는 최소 녹색 = min(규칙 값, 실제 운영 1% 값 내림), 12곳 같은 정의(사전 등록 6절 2번)."""
        m = json.loads(ec.MIN_GREEN.read_text())
        self.assertEqual(sorted(m["tls"]), sorted(ec.TLS))
        for t in ec.TLS:
            lay = ec.layout(t)
            for k, ph in enumerate(m["tls"][t]["phases"]):
                self.assertEqual(ph["rule_s"], lay.phase_min_rule[k])
                self.assertEqual(lay.phase_min[k], min(lay.phase_min_rule[k], math.floor(ph["real_p01_s"])), f"{t} g{k}")

    def test_zone_same_as_neth0(self):
        """감지 구간은 이웃 실험(explore_neth0_core.tls_layout)과 같은 셈(12곳 모두)."""
        import explore_neth0_core as n0
        for t in ec.TLS:
            lay, z = ec.layout(t), n0.tls_layout(t)
            a = {e: (lay.in_edge[g], round(o, 3)) for e, (g, o) in lay.zone.items()}
            b = {e: (x, round(o, 3)) for e, (x, o) in z["zone"].items()}
            self.assertEqual(a, b, t)


class SignalRules(unittest.TestCase):
    def drive(self, tls, seconds=20000, seed=42, start=0, vehicle=None):
        lay = ec.Layout(tls, vehicle_max_wait=vehicle)
        rng = random.Random(f"{seed}:{tls}")
        conn = FakeConn(lay.greens[start])
        meter = FakeMeter(tls)
        sig = ec.Signal(lay, 0, chooser=lambda s, t, allowed: rng.choice(allowed), meter=meter)
        states = []
        for t in range(seconds):
            sig.tick(conn, t)
            states.append(conn.state)
        return lay, sig, states

    def test_rules_twelve(self):
        """무작위로 골라도(허용 안에서) 최소 녹색·황색 4초·전환별 전적색·최대 녹색·보행 최대 대기를 지킨다(12곳)."""
        for tls in ec.TLS:
            for seed in (42, 43):
                lay, sig, states = self.drive(tls, seed=seed)
                runs, cur, n = [], states[0], 0
                for s in states + ["END"]:
                    if s == cur:
                        n += 1
                        continue
                    runs.append((cur, n))
                    cur, n = s, 1
                g = lay.greens
                prev_green = None
                for k, (s, n) in enumerate(runs[:-1]):
                    nxt = runs[k + 1][0]
                    if s in g:
                        if k > 0:
                            self.assertGreaterEqual(n, lay.phase_min[g.index(s)], f"{tls}: 최소 녹색")
                        self.assertLessEqual(n, ec.MAX_GREEN_S + ec.DECISION_S, f"{tls}: 최대 녹색")
                        prev_green = g.index(s)
                    elif "y" in s:
                        self.assertEqual(n, ec.YELLOW_S, f"{tls}: 황색")
                        j = g.index(nxt) if nxt in g else g.index(runs[k + 2][0])
                        ar = lay.all_red.get((prev_green, j), 0)
                        if ar:
                            self.assertEqual(runs[k + 1], (s.replace("y", "r"), ar), f"{tls}: 전적색 {prev_green}>{j}")
                        else:
                            self.assertIn(nxt, g)
                for ph, mw, _ in lay.crosswalks:
                    open_states = {g[k] for k in ph}
                    closed = worst = 0
                    for s in states:
                        closed = 0 if s in open_states else closed + 1
                        worst = max(worst, closed)
                    self.assertLessEqual(worst, mw, f"{tls}: 보행 최대 대기")
                self.assertEqual(sig.summary()["min_green_violations"], 0)
                self.assertEqual(sig.log.get("ped_infeasible", 0), 0, tls)

    def test_vehicle_rule(self):
        """기준 이상 기다린 차가 다른 녹색에 있으면(보행 규칙을 지킬 수 있을 때) 그 녹색만 허용."""
        for tls in ec.TLS:
            lay = ec.Layout(tls, vehicle_max_wait=100.0)
            meter = FakeMeter(tls)
            sig = ec.Signal(lay, 0, meter=meter)
            conn = FakeConn(lay.greens[0])
            sig.tick(conn, 0)
            t = lay.phase_min[0]
            for s in range(1, t + 1):
                sig.tick(conn, s) if s < t else None
            other = next(p["greens"] for p in lay.pairs.values() if 0 not in p["greens"])
            meter.now_in[tls] = [(lay.legs[0], "s", 10.0, True, 150.0, other)]
            options, why = sig.allowed(t, t)
            late = sig.lateness(t, t)
            target = other[0] if len(other) == 1 else max(other, key=lambda k: 1)
            if late[target] <= 0:
                self.assertEqual((options, why), ([target], "vehicle"), tls)
            meter.now_in[tls] = [(lay.legs[0], "s", 10.0, True, 50.0, other)]
            self.assertNotEqual(sig.allowed(t, t)[1], "vehicle")


class Observation(unittest.TestCase):
    def test_size_and_range(self):
        for tls in ec.TLS:
            lay = ec.Layout(tls, vehicle_max_wait=165.0)
            meter = FakeMeter(tls)
            meter.now_in[tls] = [(lay.legs[1], "l", 30.0, True, 120.0, (1,)), (lay.legs[1], "s", 200.0, False, 0.0, (0,)),
                                 (lay.legs[2], "r", 400.0, False, 0.0, (0,))]
            meter.pending[tls] = [(lay.legs[3], 90.0, (2,))]
            sig = ec.Signal(lay, 0, meter=meter)
            sig.tick(FakeConn(lay.greens[0]), 0)
            z = sig.obs(lay.phase_min[0], [0, 1])
            self.assertEqual(z.shape, (ec.OBS_SIZE,))
            self.assertEqual(ec.OBS_SIZE, 68)
            leg1 = z[12:24] * ec.COUNT_SCALE
            self.assertEqual(list(leg1[:6]), [1, 1, 1, 0, 0, 0])
            self.assertEqual(list(leg1[6:10]), [0, 0, 1, 0])       # 움직이는 직진 차 200 m → 셋째 칸
            self.assertEqual(leg1[11], 1)                         # 120초 ≥ 165 × 0.5
            leg2 = z[24:36] * ec.COUNT_SCALE
            self.assertEqual(leg2[9], 1)                          # 400 m → 넷째 칸
            leg3 = z[36:48] * ec.COUNT_SCALE
            self.assertEqual((leg3[10], leg3[11]), (1, 1))        # 진입 대기 1대, 90초 ≥ 82.5
            self.assertEqual(list(z[48:60:3]), [1, 0, 0, 0])      # 지금 녹색 0
            self.assertEqual(list(z[49:60:3]), [1, 1, 0, 0])      # 허용 0·1
            self.assertTrue(((z >= -1.0) & (z <= 2.0)).all())
            self.assertEqual(ec.one_hot(tls).sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
