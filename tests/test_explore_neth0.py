"""[추가 탐색] NETH0 검사 — SUMO 실행 없음(지도 파일만 읽음)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_joint2 as ej  # noqa: E402
import explore_neth0 as m  # noqa: E402
import explore_neth0_core as core  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_netr2 as x2  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_netr2 import B, PEAK, FakeTLS, fake_control  # noqa: E402

w.configure()
CFG = m.config()


def run_both(phases, choose, seconds=900, every=5):
    """같은 프로그램·같은 선택으로 NETR2 ShiftControl과 TlsShift를 돌려 매초 신호 상태를 남긴다."""
    out = []
    for kind in ("netr2", "neth0"):
        conn = FakeTLS(phases)
        if kind == "netr2":
            ctl = fake_control(phases)
        else:
            ctl = core.TlsShift("X", B)
        seen, shifted = [], []
        for _ in range(seconds):
            conn.step()
            now = conn.t
            seen.append((conn.getRedYellowGreenState("x"), conn.getNextSwitch("x")))
            if int(now) % every == 0:
                d = ctl.tick(conn, now)
                if d is not None and len(d.options) >= 2:
                    s = choose(d)
                    ctl.apply(conn, now, d, s)
                    shifted.append((now, d.g, s, dict(d.options)))
        out.append((ctl, seen, shifted))
    return out


class ShiftTest(unittest.TestCase):
    def test_same_as_netr2_control_for_every_shift(self):
        for want in (0, -10, -5, 5, 10):
            (a, sa, ha), (b, sb, hb) = run_both(PEAK, lambda d, want=want: want if want in d.options else 0)
            self.assertEqual(sa, sb, want)
            self.assertEqual(ha, hb, want)
            self.assertEqual(a.log["decision_points"], b.log["decision_points"], want)

    def test_cycle_returns_to_real_signal(self):
        (_, base, _), _ = run_both(PEAK, lambda d: 0)
        for want in (-10, -5, 5, 10):
            _, (_, seen, shifted) = run_both(PEAK, lambda d, want=want: want if want in d.options and d.now < 400 else 0)
            self.assertGreaterEqual(len(shifted), 2)
            self.assertEqual(seen[700:], base[700:], want)

    def test_reference_is_refused(self):
        with self.assertRaises(ValueError):
            core.TlsShift(core.REFERENCE, B)

    def test_export_import(self):
        ctl = core.TlsShift("X", B)
        ctl.decided, ctl.pending = {3, 5}, {"phase": 7, "end": 99.0, "shift": 5}
        other = core.TlsShift("X", B)
        other.import_state(ctl.export_state())
        self.assertEqual((other.decided, other.pending), (ctl.decided, ctl.pending))


class LayoutTest(unittest.TestCase):
    def test_204822_layout_matches_joint2(self):
        mine, theirs = core.tls_layout(core.REFERENCE), ej.neighbor_layout()
        self.assertEqual(mine["zone"], theirs["zone"])
        self.assertEqual(mine["edge_pairs"], [tuple(p) for p in theirs["edge_pairs"]])
        self.assertEqual(mine["nodes"], theirs["nodes"])
        approaches = tuple(sorted({a for a, _ in theirs["zone"].values()}))
        self.assertEqual(mine["approaches"], approaches)
        self.assertEqual({a: mine["zone_of"][a] for a in approaches}, {a: tuple(sorted(e for e, (x, _) in theirs["zone"].items() if x == a)) for a in approaches})

    def test_every_target_has_four_approaches(self):
        for t in CFG["targets"]:
            lay = core.tls_layout(t)
            self.assertEqual(len(lay["approaches"]), 4, t)
            self.assertEqual(len(lay["nodes"]), 1, t)
        self.assertEqual(core.neighbor_ids_cached(), tuple(sorted([*CFG["targets"], core.REFERENCE])))


class ConfigTest(unittest.TestCase):
    def test_targets_windows_and_rollout(self):
        self.assertEqual(len(CFG["targets"]), 10)
        self.assertNotIn(core.REFERENCE, CFG["targets"])
        netr2 = x2.config()
        self.assertEqual(CFG["data_windows"], netr2["data_windows"])                # 같은 조각·운전 모델·SUMO seed
        self.assertEqual(CFG["rollout"]["fraction"], 0.25)
        self.assertEqual(CFG["rollout"]["salt"], "NETH0_POINTS")
        self.assertEqual({k: v for k, v in CFG["rollout"].items() if k not in ("salt", "fraction")}, {k: v for k, v in netr2["rollout"].items() if k not in ("salt", "fraction")})
        self.assertEqual(CFG["label"], netr2["label"])
        self.assertEqual(CFG["training"], netr2["training"])
        self.assertEqual(CFG["shift"], netr2["shift"])

    def test_sampling_rule_is_per_signal_and_about_a_quarter(self):
        hits = Counter()
        for t in [*CFG["targets"], core.REFERENCE]:
            for e in range(0, 3290, 5):
                hits[t] += c1.sampled(f"NETH0_POINTS|{t}", "20220811_08", e, 0.25)
        for t, n in hits.items():
            self.assertTrue(0.18 < n / 659 < 0.32, (t, n))
        self.assertTrue(m.reference_sampled("20220811_08", 70.0, CFG) == c1.sampled("NETH0_POINTS|204822", "20220811_08", 70.0, 0.25))


def cell(d, r):
    return {"net": {"delay": d, "residual": r}, "via": {"delay": d / 2, "residual": r}, "thru": {"delay": 0.0, "residual": 0}}


def point(costs, ok=True, coll=None, c_tls=None, absorbed=True):
    coll, c_tls = coll or {}, c_tls or {}
    rolls = {str(s): {"marks": {"300": cell(c, 0)}, "collisions_in_204820": coll.get(s, 0), "collisions_tls": c_tls.get(s, 0), "absorbed": absorbed} for s, c in costs.items()}
    return {"state": "s", "tls": "201292", "g": 0, "z": [0.0] * core.INPUT_SIZE, "options": {str(s): None for s in costs}, "rollouts": rolls, "restore_check": {"ok": ok}}


class PointTest(unittest.TestCase):
    def test_point_row_costs_and_skips(self):
        got, why = m.point_row(point({0: 1000.0, 5: 800.0, -5: 1200.0}), CFG)
        self.assertIsNone(why)
        self.assertAlmostEqual(got["costs"]["net"][core.SHIFTS.index(5)], 0.8)
        self.assertTrue(np.isnan(got["costs"]["net"][core.SHIFTS.index(10)]))
        self.assertEqual(m.point_row(point({0: 1.0, 5: 1.0}, ok=False), CFG)[1], "restore_mismatch")
        self.assertEqual(m.point_row(point({0: 1.0, 5: 1.0}, absorbed=False), CFG)[1], "unabsorbed")
        self.assertEqual(m.point_row(point({0: 1.0, 5: 1.0}, c_tls={0: 1}), CFG)[1], "collision_base")
        self.assertEqual(m.point_row(point({0: 1.0, 5: 1.0}, c_tls={5: 1}), CFG)[1], "collision_all")
        got, _ = m.point_row(point({0: 1.0, 5: 1.0, 10: 1.0}, coll={10: 1}), CFG)
        self.assertEqual(got["removed"], 1)
        self.assertFalse(got["allowed"][core.SHIFTS.index(10)])


class PickTest(unittest.TestCase):
    def row(self, h10, h05=0.0, spread=0.1):
        return {"H10": h10, "H05": h05, "H10_spread": spread}

    def test_top_three_and_ties(self):
        table = {"a": self.row(3.0), "b": self.row(2.0, 1.0), "c": self.row(2.0, 2.0), "d": self.row(1.0), "e": self.row(-0.5)}
        p = m.pick(table, 3)
        self.assertEqual(p["order"][:4], ["a", "c", "b", "d"])
        self.assertEqual(p["chosen"], ["a", "c", "b"])
        self.assertTrue(p["enough"])
        self.assertFalse(p["edge_weak"])
        self.assertTrue(m.pick({**table, "d": self.row(1.95, spread=0.2)}, 3)["edge_weak"])

    def test_not_enough_positive(self):
        p = m.pick({"a": self.row(1.0), "b": self.row(0.0), "c": self.row(-1.0)}, 3)
        self.assertEqual(p["chosen"], ["a"])
        self.assertFalse(p["enough"])


class ScoreTest(unittest.TestCase):
    def test_score_task_runs_and_finds_planted_gain(self):
        rng = np.random.default_rng(0)
        n = 600
        x = rng.normal(size=(n, core.INPUT_SIZE)).astype(np.float32)
        costs = np.full((n, core.K), np.nan)
        costs[:, core.BASE] = 1.0
        good = x[:, 0] > 0.5                                     # 이런 지점에서만 +5가 낫다
        costs[:, core.SHIFTS.index(5)] = np.where(good, 0.0, 1.3)
        allowed = ~np.isnan(costs)
        d = {"x": x, "base": np.full(n, core.BASE), "allowed": allowed, "dates": np.asarray([f"d{i % 4}" for i in range(n)]), "hours": np.full(n, 8), "greens": np.zeros(n, int),
             "costs": {"net": costs, "via": costs}, "choices_per_run": 50.0}
        st = {**CFG["training"], "epochs_student": 40}
        got = m._score_task(("t", "net", 42, d, st, CFG["shares"], 0.10, CFG["bands"]))
        self.assertGreater(got["shares"]["0.10"]["per_run_k"], 0.0)
        self.assertGreater(got["shares"]["0.10"]["win_rate"], 0.5)
        self.assertGreaterEqual(got["oracle_per_run_k"], got["shares"]["0.10"]["per_run_k"])


class NotebookTest(unittest.TestCase):
    def test_notebooks_and_drive_folders(self):
        import explore_neth0_package as p
        for name in p.NOTEBOOKS:
            nb = p.notebook(name)
            code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
            for i, text in enumerate(code):
                compile(text, f"{name}[{i}]", "exec")
            joined = "\n".join(code)
            self.assertIn("test_explore_neth0.py", joined)
            self.assertIn('"NETH0_V1"', joined)
            if name != "judge":
                self.assertIn(f"SHARD = {int(name.removeprefix('shard'))}", joined)
                self.assertIn('"--shards", "4"', joined)
        self.assertIn("data/runs", p.drive_folders())


if __name__ == "__main__":
    unittest.main()
