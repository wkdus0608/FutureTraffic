"""[추가 탐색] RELAX1 검사 — SUMO 실행 없음."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explore_nn3r4 as r4  # noqa: E402
import explore_relax0 as rx  # noqa: E402
import explore_relax1 as x1  # noqa: E402
import explore_relax1_package as pkg  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
CFG = x1.config()


class ConfigTest(unittest.TestCase):
    def test_rules_are_relax0_a_b_c(self):
        self.assertEqual(set(CFG["rules"]), {"A", "B", "C"})
        for k in ("A", "B", "C"):
            self.assertEqual(CFG["rules"][k], rx.RULES[k])
        self.assertEqual(CFG["rules"]["B"]["ped_wait"], {"길주로 횡단": 200, "석천로 횡단": 155})
        self.assertNotIn("walk_min", CFG["rules"]["C"])

    def test_situations_are_round_four_final(self):
        self.assertEqual(CFG["situations"], r4.config()["situations_final"])
        self.assertEqual(len(CFG["situations"]), 84)

    def test_policies(self):
        self.assertEqual(CFG["policies"], ["N5", "BASE", "all_s05"])
        self.assertEqual(set(CFG["r4_student"]["frozen"]), {"42", "43", "44"})


class RuleTest(unittest.TestCase):
    def test_apply_rule_changes_and_restores(self):
        import focused_rl as fr
        rx.apply_rule({})
        before = x1.rule_values()
        rx.apply_rule(rx.RULES["C"])
        after = x1.rule_values()
        self.assertEqual(after["veh_min"], 10)
        self.assertEqual(after["ped_wait"], rx.PED_LONGER)
        rx.apply_rule({})
        self.assertEqual(x1.rule_values(), before)
        self.assertEqual(fr.VEHICLE_MIN_GREEN, 15)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            report = x1.collect_report(Path(d), Path(d), CFG)
            self.assertEqual(report["status"], "incomplete")
            self.assertIn("아직", x1.render(report))


class PackageTest(unittest.TestCase):
    def test_notebooks(self):
        self.assertEqual(set(pkg.NOTEBOOKS), {"A", "B", "C", "judge"})
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            self.assertEqual(nb["metadata"]["colab"]["machine_shape"], "hm")
            text = "".join("".join(c["source"]) for c in nb["cells"])
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), name, "exec")
            self.assertIn("FutureTraffic_RELAX1.zip", text)
            self.assertIn('"discover"', text)
            if name != "judge":
                self.assertIn(f'RULE = "{name}"', text)


if __name__ == "__main__":
    unittest.main()
