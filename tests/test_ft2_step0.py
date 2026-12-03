"""Unit tests for Phase 2 Step 0 (splits, leakage guard, downstream chains, and 12-intersection baselines)."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.baselines import (  # noqa: E402
    ActuatedChooser,
    MaxPressureChooser,
    QueueFirstChooser,
    make_chooser_factory,
    protected_pairs_by_phase,
    summarize_policy_runs,
)
from ft2.downstream import build_downstream_chains  # noqa: E402
from ft2.splits import (  # noqa: E402
    ALL_19_DATES,
    DEV_EVAL_DATES,
    LOCKED_TEST_DATES,
    POC4_TLS,
    POC4_TRAIN_TLS,
    POC4_UNSEEN_TLS,
    RULE_FIT_DATES,
    SCREEN_DATES,
    TRAIN_DATES,
    assert_no_test_leakage,
    split_windows,
)
from ft2.step0_compare import compare_step0, load_eq12final_reference  # noqa: E402


class SplitsGuardTest(unittest.TestCase):
    def test_mutually_exclusive_19_dates(self):
        groups = [set(TRAIN_DATES), set(SCREEN_DATES), set(DEV_EVAL_DATES), set(LOCKED_TEST_DATES)]
        total = sum(len(g) for g in groups)
        union = set().union(*groups)
        self.assertEqual(total, 19)
        self.assertEqual(len(union), 19)
        self.assertEqual(sorted(union), list(ALL_19_DATES))
        self.assertEqual(len(RULE_FIT_DATES), 13)

    def test_leakage_guards(self):
        assert_no_test_leakage(RULE_FIT_DATES)
        with self.assertRaises(ValueError):
            assert_no_test_leakage(["20220811", "20220810"])
        with self.assertRaises(ValueError):
            assert_no_test_leakage(["20220811", "20220813"])
        assert_no_test_leakage(["20220811", "20220813"], allow_dev_eval=True)
        with self.assertRaises(PermissionError):
            split_windows("locked_test")
        self.assertEqual(len(split_windows("locked_test", allow_locked_test=True)), 4 * 23)

    def test_poc4_corridor_valid(self):
        self.assertEqual(set(POC4_TRAIN_TLS) | set(POC4_UNSEEN_TLS), set(POC4_TLS))
        self.assertEqual(set(POC4_TRAIN_TLS) & set(POC4_UNSEEN_TLS), set())
        for tls in POC4_TLS:
            self.assertIn(tls, ec.TLS)
        self.assertEqual(len(split_windows("poc_train")), 36)
        self.assertEqual(len(split_windows("poc_screen")), 14)


class DownstreamAndBaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lays = ec.layouts()
        cls.net = ec._sumo_net()

    def test_downstream_chains_for_all_12_tls(self):
        chains = build_downstream_chains(self.net, self.lays, max_m=100.0)
        self.assertGreater(len(chains), 40)
        for root_e, ch in chains.items():
            self.assertEqual(ch[0], root_e)
            self.assertEqual(len(ch), len(set(ch)))
            for eid in ch:
                self.assertGreater(self.net.getEdge(eid).getLength(), 0.0)

    def test_queue_first_and_max_pressure_behavior(self):
        lay = self.lays["204820"]
        served = protected_pairs_by_phase(lay)
        self.assertEqual(len(served), 4)
        self.assertTrue(all(len(p) > 0 for p in served))

        # Construct synthetic queue: phase 1 has 10 cars upstream, phase 3 has 8 cars upstream
        pair_p1 = served[1][0]
        pair_p3 = served[3][0]
        q = Counter({pair_p1: 10, pair_p3: 8})
        # Downstream of phase 1 is heavily congested (9 halted), downstream of phase 3 is free (0 halted)
        ds = {pair_p1[1]: 9, pair_p3[1]: 0}
        sig = SimpleNamespace(lay=lay, cur=0, meter=SimpleNamespace(queue={"204820": q}, ds_halting=ds))

        qf = QueueFirstChooser(lay)
        mp = MaxPressureChooser(lay)
        # QueueFirst ignores downstream -> picks phase 1 (10 > 8)
        self.assertEqual(qf(sig, 100, [0, 1, 2, 3]), 1)
        # MaxPressure accounts for downstream spillback -> phase 1 score 10-9=1 < phase 3 score 8-0=8 -> picks phase 3
        self.assertEqual(mp(sig, 100, [0, 1, 2, 3]), 3)
        # Action masking strictly respected: phase 0 (EW left) exits into the same congested NS outgoing edge as phase 1 -> score -9 < phase 2 score 0 -> picks 2
        self.assertEqual(mp(sig, 100, [0, 2]), 2)
        # Tie-break keeps current green when pressures are equal
        sig_tie = SimpleNamespace(lay=lay, cur=0, meter=SimpleNamespace(queue={"204820": Counter()}, ds_halting={}))
        self.assertEqual(mp(sig_tie, 100, [0, 2]), 0)

    def test_actuated_gap_out_and_skip(self):
        lay = self.lays["204820"]
        act = ActuatedChooser(lay, gap_dist_m=75.0)
        # Find one (leg, move) protected by phase 0 and one protected by phase 2
        served = protected_pairs_by_phase(lay)
        fr0, _ = served[0][0]
        leg0, mv0 = lay.leg_of_in[fr0], lay.pairs[served[0][0]]["move"]
        fr2, _ = served[2][0]
        leg2, mv2 = lay.leg_of_in[fr2], lay.pairs[served[2][0]]["move"]

        # Case 1: Vehicle 40m from stop line on phase 0 -> extend phase 0
        now_in_ext = {"204820": [(leg0, mv0, 40.0, False, 0.0, (0,)), (leg2, mv2, 10.0, True, 20.0, (2,))]}
        sig1 = SimpleNamespace(lay=lay, cur=0, meter=SimpleNamespace(now_in=now_in_ext, pending={"204820": []}))
        self.assertEqual(act(sig1, 100, [0, 1, 2, 3]), 0)

        # Case 2: Vehicle on phase 0 is 200m away (past 75m gap), phase 1 is empty, phase 2 has queue -> skip phase 1, switch to phase 2
        now_in_gap = {"204820": [(leg0, mv0, 200.0, False, 0.0, (0,)), (leg2, mv2, 15.0, True, 25.0, (2,))]}
        sig2 = SimpleNamespace(lay=lay, cur=0, meter=SimpleNamespace(now_in=now_in_gap, pending={"204820": []}))
        self.assertEqual(act(sig2, 105, [0, 1, 2, 3]), 2)

        # Case 3: Action mask forbids phase 2 -> must choose inside allowed
        choice = act(sig2, 105, [0, 1])
        self.assertIn(choice, [0, 1])

    def test_summarize_policy_runs_metrics(self):
        base = [
            {"date": "20220820", "hour": 8, "network": {"mean_delay_s": 100.0, "vehicles": 2000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
            {"date": "20220820", "hour": 12, "network": {"mean_delay_s": 80.0, "vehicles": 1000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
            {"date": "20220823", "hour": 8, "network": {"mean_delay_s": 110.0, "vehicles": 2000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
        ]
        cand = [
            {"date": "20220820", "hour": 8, "network": {"mean_delay_s": 80.0, "vehicles": 2000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
            {"date": "20220820", "hour": 12, "network": {"mean_delay_s": 70.0, "vehicles": 1000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
            {"date": "20220823", "hour": 8, "network": {"mean_delay_s": 90.0, "vehicles": 2000}, "place_collisions": {"204820": 0}, "collisions_total": 0, "signals": {}},
        ]
        s = summarize_policy_runs(cand, base)
        # Vehicle-weighted delay = (80*2000 + 70*1000 + 90*2000)/5000 = 82.0
        self.assertAlmostEqual(s["vehicle_weighted_delay_s"], 82.0, places=3)
        self.assertAlmostEqual(s["window_mean_delay_s"], 80.0, places=3)
        self.assertAlmostEqual(s["worst10pct_window_delay_s"], 90.0, places=3)
        self.assertGreater(s["paired_window_gain_s"][0], 15.0)
        self.assertGreater(s["paired_date_veh_gain_s"][0], 15.0)


class Step0ArtifactsAndCompareTest(unittest.TestCase):
    def test_generated_configs_integrity(self):
        splits_cfg = json.loads((ROOT / "config/ft2_splits_v1.json").read_text())
        rules_cfg = json.loads((ROOT / "config/ft2_rules_13d_v1.json").read_text())

        self.assertEqual(len(splits_cfg["train_dates"]), 11)
        self.assertEqual(len(splits_cfg["screen_dates"]), 2)
        self.assertEqual(len(splits_cfg["dev_eval_dates"]), 2)
        self.assertEqual(len(splits_cfg["locked_test_dates"]), 4)
        self.assertEqual(len(splits_cfg["rule_fit_dates"]), 13)

        # Strict 13-day rule provenance: no locked test or dev_eval date allowed
        assert_no_test_leakage(rules_cfg["dates"])
        self.assertEqual(len(rules_cfg["dates"]), 13)
        self.assertEqual(len(rules_cfg["excluded_dates"]), 6)
        self.assertEqual(len(rules_cfg["tls"]), 12)
        self.assertEqual(rules_cfg["comparison_vs_19d"]["unchanged_phases"], 47)
        self.assertEqual(rules_cfg["comparison_vs_19d"]["crosswalk_max_wait_diffs"], [])

    def test_compare_step0_and_eq12_ref(self):
        refs = load_eq12final_reference()
        self.assertEqual(len(refs), 4)
        self.assertAlmostEqual(refs[0]["vehicle_weighted_delay_s"], 99.4043, places=2)
        self.assertAlmostEqual(refs[3]["vehicle_weighted_delay_s"], 75.8948, places=2)
        self.assertEqual(refs[2]["in_intersection_collisions"], 3)
        self.assertEqual(refs[3]["in_intersection_collisions"], 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp_runs = root / "max_pressure_dev_eval" / "runs"
            mp_runs.mkdir(parents=True)
            sample = {
                "date": "20220813", "hour": 8, "seed": 42,
                "network": {"mean_delay_s": 82.5, "vehicles": 5000},
                "place_collisions": {"204820": 0}, "collisions_total": 1,
                "signals": {"204820": {"min_green_violations": 0}},
            }
            (mp_runs / "20220813_08_max_pressure_42.json.gz").write_bytes(gzip.compress(json.dumps(sample).encode()))
            rows, md = compare_step0(root, split="dev_eval")
            self.assertEqual(len(rows), 5)
            self.assertIn("Max-Pressure (하류 100m)", md)
            self.assertIn("방법 2 (공유 PPO 80칸)", md)
            self.assertTrue((root / "step0_comparison_dev_eval.md").exists())
            self.assertTrue((root / "step0_comparison_dev_eval.json").exists())

    def test_chooser_factory_all_policies(self):
        self.assertIsNone(make_chooser_factory("fixc"))
        for pol in ("queue_first", "max_pressure", "actuated"):
            fac = make_chooser_factory(pol)
            self.assertTrue(callable(fac("204820")))


if __name__ == "__main__":
    unittest.main()
