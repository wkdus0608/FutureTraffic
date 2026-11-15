"""[추가 탐색] NETR1 검사 — SUMO 실행 없음."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_netr1 as m  # noqa: E402
import explore_netr1_core as core  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
CFG = m.config()


def cell(delay, residual, thru=None, we=None):
    thru = thru if thru is not None else (delay / 2, residual)
    we = we if we is not None else (delay / 4, 0)
    return {"net": {"delay": delay, "residual": residual}, "thru": {"delay": thru[0], "residual": thru[1]}, "we": {"delay": we[0], "residual": we[1]}, "vehicles": 10}


def point(costs: dict, executed: int, ok=True, collision=None, x=None):
    """costs = 녹색 → (300초 지연, 남은 정체)."""
    rolls = {}
    for g, (d, r) in costs.items():
        rolls[str(g)] = None if d is None else {"collisions_total": 0, "collisions_in_204820": int(collision == g), "seconds": 1.0, "x_gap": 0.0,
                                               "marks": {"60": cell(d / 5, r), "150": cell(d / 2, r), "300": cell(d, r)}}
    return {"state": "S_p000", "t0": 100.0, "elapsed_s": 20.0, "allowed": sorted(costs), "executed": executed, "x": list(x if x is not None else np.zeros(m.n3.INPUT_SIZE)), "rollouts": rolls,
            "restore_check": {"ok": ok, "by": {"0": ok, "5": False, "300": False}}}


class SampleTest(unittest.TestCase):
    def test_sampled_is_deterministic_and_close_to_fraction(self):
        a = [core.sampled("S", "20220811_08", t, 0.35) for t in range(0, 3600, 5)]
        b = [core.sampled("S", "20220811_08", t, 0.35) for t in range(0, 3600, 5)]
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(a) / len(a), 0.35, delta=0.06)
        self.assertNotEqual(a, [core.sampled("S", "20220811_09", t, 0.35) for t in range(0, 3600, 5)])

    def test_collector_rejects_bad_marks(self):
        bad = {"rollout": {**CFG["rollout"], "check_mark": 7}}
        with self.assertRaises(ValueError):
            core.Collector(None, bad, {"sid": "x", "run_dir": "."}, Path("."), "{}")
        late = {"rollout": {**CFG["rollout"], "last_start_s": 3400}}
        with self.assertRaises(ValueError):
            core.Collector(None, late, {"sid": "x", "run_dir": "."}, Path("."), "{}")
        core.Collector(None, CFG, {"sid": "x", "run_dir": "."}, Path("."), "{}")


class MeterTest(unittest.TestCase):
    def test_mark_costs_matches_hand_count(self):
        t0, M = 100.0, 400.0
        tl0 = {"a": 5.0, "b": 2.0}                       # t0에 도로 위
        on_road = {"a": 25.0, "c": 3.0}                  # a는 아직 도로 위, c는 t0 뒤 진입
        arrived = {"b": (250.0, 12.0), "z": (90.0, 50.0)}    # b는 t0 뒤 도착, z는 t0 전 도착(셈에서 빠져야 함 → 넘기는 쪽이 거름)
        arrived = {k: v for k, v in arrived.items() if v[0] > t0}
        departed = {"c": 130.0}
        desired = {"a": 0.0, "b": 0.0, "c": 110.0, "d": 300.0}
        groups = {"thru": {"a", "c"}, "we": {"c"}}
        got = core.mark_costs(t0, M, tl0, on_road, halting={"a"}, pending=["d"], departed=departed, arrived=arrived, desired=desired, groups=groups)
        # a: 25 − 5 = 20, b: 12 − 2 = 10, c: 3 + (130 − 110) = 23, d: 400 − 300 = 100
        self.assertAlmostEqual(got["net"]["delay"], 153.0)
        self.assertEqual(got["net"]["residual"], 2)            # 멈춘 a + 못 들어온 d
        self.assertAlmostEqual(got["thru"]["delay"], 43.0)
        self.assertEqual(got["thru"]["residual"], 1)
        self.assertAlmostEqual(got["we"]["delay"], 23.0)
        self.assertEqual(got["vehicles"], 4)

    def test_pending_before_t0_waits_from_t0(self):
        got = core.mark_costs(100.0, 160.0, {}, {}, set(), ["p"], {}, {}, {"p": 40.0}, {"thru": set(), "we": set()})
        self.assertAlmostEqual(got["net"]["delay"], 60.0)

    def test_table_gap(self):
        a = {"time": 5.0, "tls": "GG", "pending": [], "vehicles": [("v1", "e_0", 1.0, 2.0), ("v2", "e_0", 3.0, 0.0)]}
        b = {"time": 5.0, "tls": "GG", "pending": [], "vehicles": [("v1", "e_0", 1.5, 2.0), ("v2", "f_0", 3.0, 0.0)]}
        g = core.table_gap(a, b, 1e-6)
        self.assertFalse(g["same"])
        self.assertEqual((g["differ"], g["lane_differ"], g["only_a"], g["only_b"]), (2, 1, 0, 0))
        self.assertAlmostEqual(g["max_pos_m"], 0.5)
        self.assertTrue(core.table_gap(a, a, 1e-6)["same"])


class LabelTest(unittest.TestCase):
    def test_point_row_costs_and_skips(self):
        p = point({0: (100_000.0, 400), 1: (98_000.0, 380), 3: (101_000.0, 420)}, executed=0)
        row, why = m.point_row(p, CFG)
        self.assertIsNone(why)
        self.assertAlmostEqual(row["costs"]["net"][0], (100_000 + 25 * 400) / 1000)
        self.assertAlmostEqual(row["costs"]["net"][1], (98_000 + 25 * 380) / 1000)
        self.assertTrue(math.isnan(row["costs"]["net"][2]))
        self.assertAlmostEqual(row["costs"]["thru"][1], (49_000 + 25 * 380) / 1000)
        self.assertEqual(list(row["allowed"]), [True, True, False, True])
        self.assertEqual(m.point_row(point({0: (1.0, 0), 1: (1.0, 0)}, 0, ok=False), CFG), (None, "restore_mismatch"))
        self.assertEqual(m.point_row(point({0: (1.0, 0), 1: (None, 0)}, 0), CFG), (None, "rollout_failed"))
        self.assertEqual(m.point_row(point({0: (1.0, 0), 1: (2.0, 0)}, 0, collision=1), CFG), (None, "collision_204820"))
        with self.assertRaises(ValueError):
            m.point_row(point({0: (1.0, 0), 1: (2.0, 0)}, executed=2), CFG)
        with self.assertRaises(ValueError):
            m.point_row(point({0: (1.0, 0), 1: (2.0, 0)}, 0, x=np.zeros(5)), CFG)

    def test_gains_and_heldout_score(self):
        costs = np.array([[10.0, 8.0, np.nan, 12.0], [5.0, 6.0, 7.0, np.nan]])
        base = np.array([0, 1])
        allowed = np.isfinite(costs)
        g, se = m.gains_of(costs, base, allowed)
        np.testing.assert_allclose(g, [[0.0, 2.0, 0.0, -2.0], [1.0, 0.0, -1.0, 0.0]])
        self.assertTrue((se == 0).all())
        s = m.heldout_score(np.array([1, 0]), np.array([3.0, 0.5]), base, g, 1.0)
        self.assertEqual((s["changes"], s["gain_per_change"], s["win_rate"]), (1, 2.0, 1.0))
        self.assertAlmostEqual(s["gain_per_decision"], 1.0)

    def test_label_cost(self):
        self.assertAlmostEqual(m.label_cost({"300": cell(1000.0, 4)}, "net", 300, 25.0), 1.1)


class CandidateTest(unittest.TestCase):
    def test_names_and_finalists(self):
        names = m.candidates(CFG)
        self.assertEqual(names, ["net_s03", "net_s05", "net_s10", "thru_s03", "thru_s05", "thru_s10"])
        self.assertEqual(m.parse_candidate("thru_s05"), ("thru", 0.05))
        with self.assertRaises(ValueError):
            m.parse_candidate("zone_s05")
        self.assertEqual(m.finalists({"net_s10": 0.5, "net_s03": 0.5, "thru_s05": 0.9, "thru_s03": -1.0}, 2), ["thru_s05", "net_s03"])

    def test_clipped_gain(self):
        base = {"a": 100.0, "b": 200.0, "c": 90.0}
        cand = {"a": 99.0, "b": 120.0, "c": 92.0}
        self.assertAlmostEqual(m.clipped_gain(cand, base, 5.0), (1.0 + 5.0 - 2.0) / 3)
        with self.assertRaises(ValueError):
            m.clipped_gain({"a": 1.0}, base, 5.0)

    def test_candidate_stack_adds_one_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (42, 43):
                folder = Path(tmp) / "net" / f"seed_{seed}"
                folder.mkdir(parents=True)
                (folder / "manifest.json").write_text(json.dumps({"training": {"taus": {"0.03": 1.5, "0.05": 1.0, "0.10": 0.5}}}))
            stacks = {42: [["a", 0.1]], 43: [["b", 0.2], ["c", 0.3]]}
            got = m.candidate_stacks(Path(tmp), "net_s05", stacks)
            self.assertEqual(got[42], [["a", 0.1], [str(Path(tmp) / "net" / "seed_42"), 1.0]])
            self.assertEqual(len(got[43]), 3)

    def test_reading(self):
        r = CFG["rules"]
        self.assertTrue(m.reading_of({"mean": 0.3, "t95": [0.1, 0.5]}, r)["adopted"])
        self.assertEqual(m.reading_of({"mean": 0.15, "t95": [0.05, 0.25]}, r)["word"], "작은 효과(채택 기준 미달)")
        self.assertEqual(m.reading_of({"mean": 0.3, "t95": [-0.1, 0.7]}, r)["word"], "구분 안 됨")
        self.assertEqual(m.reading_of({"mean": -0.5, "t95": [-0.9, -0.1]}, r)["word"], "나빠짐")


class StudentTest(unittest.TestCase):
    def test_tiny_student_saves_taus_and_scores(self):
        rng = np.random.default_rng(0)
        n = 40
        x = rng.normal(size=(n, m.n3.INPUT_SIZE)).astype(np.float32)
        costs = rng.normal(size=(n, 4)) + 5.0
        costs[:, 3] = np.nan
        allowed = np.isfinite(costs)
        d = {"x": x, "base": np.zeros(n, np.int64), "allowed": allowed, "dates": np.asarray(["20220811"] * 20 + ["20220812"] * 20), "costs": {"net": costs}, "fingerprint": "TEST"}
        st = {**CFG["training"], "epochs_student": 2}
        with tempfile.TemporaryDirectory() as tmp:
            got = m._student_task((d, "net", 42, str(Path(tmp) / "net" / "seed_42"), st, CFG["shares"]))
            self.assertEqual(set(got["taus"]), {"0.03", "0.05", "0.10"})
            self.assertGreaterEqual(got["taus"]["0.03"], got["taus"]["0.10"])
            manifest = w.read(Path(tmp) / "net" / "seed_42" / "manifest.json")
            self.assertEqual(manifest["label"], "net")
            self.assertEqual(manifest["dataset_fingerprint"], "TEST")
            net, _ = nn.load_model(Path(tmp) / "net" / "seed_42")
            self.assertEqual(net.mean.shape[0], m.n3.INPUT_SIZE)


class ConfigTest(unittest.TestCase):
    def test_windows_and_dates(self):
        rows = CFG["data_windows"]
        self.assertEqual(len(rows), 253)
        self.assertEqual(len(CFG["screen_windows"]), 46)
        dates = {r["date"] for r in rows}
        self.assertFalse(dates & set(m.SCREEN_DATES))
        self.assertFalse(dates & set(n12.DATES))
        self.assertEqual({d for d, _ in CFG["screen_windows"]}, set(m.SCREEN_DATES))
        self.assertEqual(rows, m.data_windows())
        self.assertEqual([r["driver_seed"] for r in rows[:4]], [42, 43, 44, 42])
        self.assertEqual(len({r["sid"] for r in rows}), 253)
        self.assertEqual(CFG["evaluation"]["windows"], n12.config()["windows"])
        self.assertEqual(CFG["rollout"]["check_mark"], 0)
        self.assertLessEqual(CFG["rollout"]["last_start_s"] + max(CFG["rollout"]["trace_main"]), 3595)

    def test_notebooks_and_drive_folders(self):
        import explore_netr1_package as pkg
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            for i, c in enumerate(code):
                compile(c, f"{name}[{i}]", "exec")
            text = "\n".join(code)
            self.assertIn("NETR1_V1", text)
            if name.startswith("shard"):
                self.assertIn(f"SHARD = {name.removeprefix('shard')}", text)
                self.assertIn('"--shards", "4"', text)
        folders = pkg.drive_folders(m.candidates(CFG))
        for n in m.candidates(CFG):
            self.assertIn(f"screen/{n}/runs", folders)
            self.assertIn(f"final/{n}/runs", folders)
        self.assertIn("screen/R3W/runs", folders)

    def test_report_before_students(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(m.collect_report(Path(tmp), Path(tmp), Path(tmp), Path(tmp), CFG)["status"], "before_students")


if __name__ == "__main__":
    unittest.main()
