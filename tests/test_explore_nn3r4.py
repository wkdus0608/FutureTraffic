"""[추가 탐색] NN3R4 검사 — SUMO 실행 없음."""
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_common as ac  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_nn3r2 as r2  # noqa: E402
import explore_nn3r3 as r3  # noqa: E402
import explore_nn3r4 as r4  # noqa: E402
import explore_nn3r4_package as pkg  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
CFG = r4.config()
N3 = n3.config()
R3 = r3.config()


def strip(rows):
    return [{k: s[k] for k in ("date", "period", "tag", "sumo_seed")} for s in rows]


class ConfigTest(unittest.TestCase):
    def test_config_is_what_the_rule_makes(self):
        self.assertEqual(strip(CFG["situations_round"]), strip(r4.round_situations()))
        self.assertEqual(strip(CFG["situations_screen"]), strip(r4.screen_situations(N3)))
        self.assertEqual(strip(CFG["situations_final"]), strip(r4.final_situations()))
        self.assertEqual(strip(CFG["situations_low"]), strip(r4.low_situations()))

    def test_sizes_match_the_prereg(self):
        self.assertEqual(len(CFG["situations_round"]), 120)
        self.assertEqual(len(CFG["situations_screen"]), 24)
        self.assertEqual(len(CFG["situations_final"]), 84)
        self.assertEqual(len(CFG["situations_low"]), 12)
        self.assertEqual(len(r4.screen_candidates(CFG)), 7)
        self.assertEqual({s["tag"][:2] for s in CFG["situations_final"]}, {"VX"})

    def test_dates_stay_apart(self):
        train = {s["date"] for s in CFG["situations_round"]}
        valid = {s["date"] for part in ("situations_screen", "situations_final", "situations_low") for s in CFG[part]}
        self.assertEqual(train, set(n3.TRAIN_DATES))
        self.assertEqual(valid, set(n3.VALID_DATES))

    def test_every_date_has_twenty_slots(self):
        for date in n3.TRAIN_DATES:
            self.assertEqual(dict(Counter(s["band"] for s in CFG["situations_round"] if s["date"] == date)), r4.BAND_COUNTS)

    def test_routes_are_new(self):
        rows = [s["route_sha256"] for part in ("situations_round", "situations_screen", "situations_final", "situations_low") for s in CFG[part]]
        self.assertEqual(len(rows), len(set(rows)))
        self.assertFalse(set(rows) & r4.previous_routes(N3, r2.config()))
        self.assertFalse(set(rows) & {s["route_sha256"] for s in R3["situations_round"]})

    def test_settings_are_pinned(self):
        self.assertEqual(CFG["rollout"]["horizon_s"], 300)
        self.assertEqual(CFG["learn"]["label_marks"], [300])
        self.assertEqual(CFG["learn"]["label_weights"], [25.0])
        self.assertEqual(CFG["points"]["fraction"], 0.25)
        self.assertNotEqual(CFG["points"]["salt"], R3["points"]["salt"])
        self.assertNotEqual(CFG["rollout"]["future_salt"], R3["rollout"]["future_salt"])
        self.assertEqual(CFG["rules"]["adopt_gain_s"], 0.2)
        self.assertEqual(CFG["training"], R3["training"])

    def test_only_the_restore_stop_rule_changed(self):
        a, b = dict(CFG["rollout"]), dict(R3["rollout"])
        self.assertEqual(a.pop("restore_check")["min_points"], 1000)
        self.assertEqual(b.pop("restore_check")["min_points"], 200)
        self.assertEqual(CFG["rollout"]["restore_check"]["max_mismatch_rate"], R3["rollout"]["restore_check"]["max_mismatch_rate"])
        for k in ("future_salt", "long_salt"):
            a.pop(k), b.pop(k)
        self.assertEqual(a, b)

    def test_base_is_round_three_policy(self):
        frozen = CFG["base"]["frozen"]
        self.assertEqual(set(frozen), {"42", "43", "44"})
        self.assertEqual(CFG["base"]["round3"]["winner"], "recent_s10")
        for key, row in frozen.items():
            self.assertEqual([s["round"] for s in row["students"]], [1, 2, 3])
            self.assertEqual(row["students"][:2], R3["base"]["frozen"][key]["students"])
            self.assertEqual(row["n5_sha256"], R3["base"]["frozen"][key]["n5_sha256"])
            self.assertEqual(row["students"][2]["folder"], f"r3/students/recent/seed_{key}")

    def test_folder_points_inside_explore_nn3(self):
        self.assertEqual(r4.student_folder({"round": 3, "folder": "r3/students/recent/seed_42"}, Path("/n3")), Path("/n3/r3/students/recent/seed_42"))


class CandidateTest(unittest.TestCase):
    def test_new_cannot_be_a_finalist(self):
        self.assertEqual(r4.finalists({"new_s05": 1.0, "recent_s05": 2.0, "all_s05": 3.0, "all_s03": 4.0}, CFG), ["recent_s05", "all_s05"])

    def test_final_names_are_stable(self):
        names = r4.final_names(["all_s10", "recent_s05"], CFG)
        self.assertEqual(names[:2], [r4.BASE, r4.N5])
        self.assertEqual(names, r4.final_names(["recent_s05", "all_s10"], CFG))


def fake_points(n, drivers, base=0):
    allowed = np.zeros((n, 4), bool)
    allowed[:, [0, 2]] = True
    return {"x": np.zeros((n, n3.INPUT_SIZE), np.float32), "allowed": allowed, "base": np.full(n, base, np.int64), "dates": np.asarray(["20220812"] * n), "delay": np.zeros((n, 1, 4, 8)), "residual": np.zeros((n, 1, 4, 8)), "drivers": np.asarray(drivers), "sids": np.asarray([f"x{i}" for i in range(n)]), "fingerprint": f"fp{n}", "skipped": {}, "runs": []}


class DataTest(unittest.TestCase):
    def test_datasets_have_the_registered_sizes_and_rebased_old_points(self):
        new, three, two = fake_points(4, [42] * 4), fake_points(3, [42, 43, 44]), fake_points(2, [42, 43])
        sets = r4.build_datasets(new, three, two, lambda seed, x, allowed: 2)
        changed = sets.pop("_changed")
        self.assertEqual({k: len(v["x"]) for k, v in sets.items()}, {"new": 4, "recent": 7, "all": 9})
        self.assertEqual(sets["all"]["base"].tolist(), [0] * 4 + [2] * 5)
        self.assertEqual(three["base"].tolist(), [0, 0, 0], "앞 라운드 표를 고치면 안 된다")
        self.assertEqual(changed, {"round3": 1.0, "round2": 1.0})

    def test_collect_writes_this_round(self):
        seen = []
        original = r2.collect
        r2.collect = lambda *a, **k: seen.append(r2.ROUND) or 0
        try:
            self.assertEqual(r4.collect({}, {}, CFG, Path("o"), Path("w"), 0, 1, 1, "fp"), 0)
        finally:
            r2.collect = original
        self.assertEqual(seen, [4])
        self.assertEqual(r2.ROUND, 2)


class ReportTest(unittest.TestCase):
    def _report(self, tmp: Path, gain: float):
        root = tmp / "r4"
        evaluation = root / "eval"
        evaluation.mkdir(parents=True)
        w.write(evaluation / "experiment.json", {"fingerprint": "fp"})
        (root / "students").mkdir()
        w.write(root / "students" / "done.json", {"points": {"new": 1, "recent": 2, "all": 3}, "skipped_new": {}, "skipped_round3": {}, "skipped_round2": {}, "old_base_changed_share": {"round3": 0.05, "round2": 0.1}, "runs": [{"cpu_seconds": 3600.0}], "students": [{"data": "new", "seed": 42, "scores": {}}]})
        delays = {r4.BASE: 31.8, r4.N5: 33.3, "all_s05": 31.8 - gain, "all_s03": 32.0, "all_s10": 32.3, "recent_s05": 32.1, "recent_s03": 32.2, "recent_s10": 32.4, "new_s05": 32.05}
        for k, s in enumerate([*CFG["situations_screen"], *CFG["situations_final"], *CFG["situations_low"]]):
            sid = ac.situation_id(s)
            jitter = 0.05 * (k % 3 - 1)
            for name, value in delays.items():
                for i in range(3):
                    folder = evaluation / "runs" / f"{name}_m{i}" / sid
                    folder.mkdir(parents=True)
                    w.write(folder / "metrics.json", self._metrics(value + jitter if name == "all_s05" else value))
            folder = evaluation / "runs" / r4.FIXC / sid
            folder.mkdir(parents=True)
            w.write(folder / "metrics.json", self._metrics(47.0))
        return r4.collect_report(root, CFG)

    @staticmethod
    def _metrics(delay):
        return {"fingerprint": "fp", "vehicles": 100, "actual_total_delay": delay * 100, "long_waits": 0, "left_east": 80.0, "left_south": 80.0, "collisions_unexplained": 0, "collisions_at_204820": 0, "changed_by_rules": 0, "job_seconds": 1.0, "information": {"planned": 100, "student_changed": 7, "pairs": {}}, "cost_check_passed": True}

    def test_whole_report_on_fake_results(self):
        with tempfile.TemporaryDirectory() as d:
            report = self._report(Path(d), 0.5)
            self.assertEqual(report["status"], "done")
            self.assertEqual(report["reading"]["winner"], "all_s05")
            self.assertTrue(report["reading"]["adopted"])
            self.assertAlmostEqual(report["reading"]["round3_replication"]["gain_s"], 1.5, places=6)
            text = r4.render(report)
            self.assertIn("라운드 4", text)
            self.assertIn("채택", text)

    def test_small_gain_is_not_adopted(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(self._report(Path(d), 0.1)["reading"]["adopted"])


class PackageTest(unittest.TestCase):
    def test_notebooks(self):
        self.assertEqual(pkg.SHARDS, 4)
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            self.assertEqual(nb["metadata"]["colab"]["machine_shape"], "hm")
            text = "".join("".join(c["source"]) for c in nb["cells"])
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), name, "exec")
            self.assertIn("FutureTraffic_NN3R4.zip", text)
        for s in range(pkg.SHARDS):
            text = "".join("".join(c["source"]) for c in pkg.notebook(f"R4_shard{s}")["cells"])
            self.assertIn(f"SHARD = {s}", text)
            self.assertIn('"discover"', text)

    def test_old_packages_are_protected(self):
        self.assertIn("FutureTraffic_NN3R3.zip", pkg.PROTECTED_NAMES)
        self.assertNotIn("FutureTraffic_NN3R4.zip", pkg.PROTECTED_NAMES)


if __name__ == "__main__":
    unittest.main()
