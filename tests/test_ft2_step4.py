"""Unit tests for Phase 2 Step 4 (Sealed 4-Day Blind Test, 13d Rules, Extra Metrics, Stress & Fallback)."""
from __future__ import annotations

import ast
import gzip
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.shield import CongestionFallbackGuard  # noqa: E402
from ft2.splits import DEV_EVAL_DATES, LOCKED_TEST_DATES, split_windows  # noqa: E402
from ft2.step4_compare import compare_blind_test, compare_stress_suite  # noqa: E402
from ft2.step4_eval import (  # noqa: E402
    NoisyDownstreamMeter,
    apply_demand_surge_xml,
    apply_driver_shift_xml,
    parse_tripinfo_extra,
    use_13d_rules,
)


class TestStep4RulesAndSplits(unittest.TestCase):
    def test_use_13d_rules_patch_and_restore(self):
        ec.layout.cache_clear()
        orig_201306 = list(ec.min_greens()["201306"])
        self.assertEqual(orig_201306[2], 18)

        with use_13d_rules(True):
            mg13 = ec.min_greens()
            self.assertEqual(mg13["201306"][2], 17)
            lay = ec.layout("201306")
            self.assertEqual(lay.phase_min[2], 17)
            self.assertLessEqual(lay.phase_min[2], lay.phase_min_rule[2])

        # Clean restoration
        self.assertEqual(ec.min_greens()["201306"][2], 18)
        self.assertEqual(ec.layout("201306").phase_min[2], 18)

    def test_locked_test_guard_and_dev_stress_split(self):
        with self.assertRaises(PermissionError):
            split_windows("locked_test")
        locked = split_windows("locked_test", allow_locked_test=True)
        self.assertEqual(len(locked), 92)
        self.assertEqual(sorted({d for d, _ in locked}), sorted(LOCKED_TEST_DATES))

        stress_wins = split_windows("dev_stress")
        self.assertEqual(len(stress_wins), 14)
        self.assertEqual(sorted({d for d, _ in stress_wins}), sorted(DEV_EVAL_DATES))
        self.assertIn(("20220928", 8), stress_wins)


class TestStep4ExtraMetricsAndStressXML(unittest.TestCase):
    def test_parse_tripinfo_extra_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            routes = td_p / "routes.rou.xml"
            tripinfo = td_p / "tripinfo.xml"
            routes.write_text(
                """<?xml version="1.0" encoding="utf-8"?>
<routes>
  <vehicle id="w0" depart="100.0" />
  <vehicle id="v1" depart="1800.0" />
  <vehicle id="v2" depart="1900.0" />
  <vehicle id="v3" depart="2000.0" />
  <vehicle id="v4" depart="5300.0" />
</routes>""",
                encoding="utf-8",
            )
            # v1 arrived (delay=10+2=12), v2 arrived (delay=40+0=40), v3 unfinished (delay=90+10=100), v4 not inserted (5400-5300=100)
            tripinfo.write_text(
                """<?xml version="1.0" encoding="utf-8"?>
<tripinfos>
  <tripinfo id="w0" depart="100" arrival="200" duration="100" waitingTime="5" timeLoss="5" departDelay="0"><emissions CO2_abs="50000" fuel_abs="20"/></tripinfo>
  <tripinfo id="v1" depart="1802" arrival="1862" duration="60" waitingTime="8" timeLoss="10" departDelay="2"><emissions CO2_abs="100000" fuel_abs="40"/></tripinfo>
  <tripinfo id="v2" depart="1900" arrival="2000" duration="100" waitingTime="30" timeLoss="40" departDelay="0"><emissions CO2_abs="200000" fuel_abs="80"/></tripinfo>
  <tripinfo id="v3" depart="2010" arrival="-1" duration="3390" waitingTime="80" timeLoss="90" departDelay="10"><emissions CO2_abs="300000" fuel_abs="120"/></tripinfo>
</tripinfos>""",
                encoding="utf-8",
            )
            extra = parse_tripinfo_extra(routes, tripinfo, 1800.0, 5400.0)
            self.assertEqual(extra["arrived_vehicles"], 2)
            self.assertEqual(extra["inserted_vehicles"], 3)
            self.assertAlmostEqual(extra["throughput_pct"], 50.0, places=2)
            self.assertAlmostEqual(extra["co2_kg"], 0.6, places=3)  # (100k+200k+300k) mg = 0.6 kg
            self.assertAlmostEqual(extra["co2_per_veh_g"], 200.0, places=2)  # 600g / 3 inserted
            self.assertAlmostEqual(extra["fuel_l"], 0.24, places=3)  # (40+80+120) ml = 0.24 L
            self.assertAlmostEqual(extra["p50_delay_s"], 70.0, places=2)  # median of [12, 40, 100, 100]
            self.assertAlmostEqual(extra["p95_delay_s"], 100.0, places=2)
            self.assertAlmostEqual(extra["mean_waiting_s"], 19.0, places=2)
            self.assertAlmostEqual(extra["mean_duration_s"], 80.0, places=2)

    def test_apply_demand_surge_xml_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            rf = Path(td) / "routes.rou.xml"
            vehs = "\n".join(
                f'  <vehicle id="v{i}" type="passenger" route="r0" depart="{i * 10.0:.2f}" />'
                for i in range(100)
            )
            rf.write_text(
                f'<?xml version="1.0" encoding="utf-8"?>\n<routes>\n  <vType id="passenger" vClass="passenger" sigma="0"/>\n'
                f'  <route id="r0" edges="e0 e1"/>\n{vehs}\n</routes>',
                encoding="utf-8",
            )
            n_tot, new_local = apply_demand_surge_xml(rf, {"v0", "v1", "v2", "v3"}, length_s=5400.0, surge_fraction=0.25, rng_seed=123)
            self.assertGreater(n_tot, 110)
            self.assertLess(n_tot, 145)
            root = ET.parse(rf).getroot()
            all_v = root.findall("vehicle")
            self.assertEqual(len(all_v), n_tot)
            ids = [v.get("id") for v in all_v]
            self.assertEqual(len(ids), len(set(ids)))
            deps = [float(v.get("depart")) for v in all_v]
            self.assertEqual(deps, sorted(deps))
            self.assertTrue(all(0.0 <= d < 5400.0 for d in deps))
            # Cloned local vehicles are tracked in new_local
            for base_id in ("v0", "v1", "v2", "v3"):
                if f"{base_id}_s25" in ids:
                    self.assertIn(f"{base_id}_s25", new_local)

    def test_apply_driver_shift_xml(self):
        with tempfile.TemporaryDirectory() as td:
            rf = Path(td) / "routes.rou.xml"
            rf.write_text(
                """<?xml version="1.0" encoding="utf-8"?>
<routes>
  <vType id="passenger" vClass="passenger" sigma="0" />
  <vType id="bus" vClass="bus" sigma="0" />
  <vType id="10" vClass="truck" sigma="0" />
</routes>""",
                encoding="utf-8",
            )
            apply_driver_shift_xml(rf)
            vts = {vt.get("id"): vt for vt in ET.parse(rf).getroot().findall("vType")}
            self.assertEqual(vts["passenger"].get("sigma"), "0.5")
            self.assertEqual(vts["passenger"].get("tau"), "1.25")
            self.assertEqual(vts["passenger"].get("minGap"), "3.0")
            self.assertEqual(vts["passenger"].get("accel"), "2.1")
            self.assertEqual(vts["bus"].get("accel"), "1.1")
            self.assertEqual(vts["10"].get("accel"), "1.1")
            self.assertIn("normc", vts["passenger"].get("speedFactor", ""))


class TestStep4NoisyMeterAndFallback(unittest.TestCase):
    def test_noisy_meter_preserves_ground_truth_records(self):
        # Construct NoisyDownstreamMeter without touching SUMO via __new__
        m = NoisyDownstreamMeter.__new__(NoisyDownstreamMeter)
        m.drop_prob = 0.20
        m.sensor_seed = 777
        m.ds_chains = {"out_a": ["out_a"], "out_b": ["out_b"]}
        m.state = {"v1": {"tl": 12.5}}
        m.records = [{"tls": "204820", "delay": 25.0}]
        m.now_in = {"204820": [("N", "s", 50.0, True, 10.0, (0,)) for _ in range(200)]}
        m.pending = {"204820": [("N", 15.0, (0,)) for _ in range(100)]}
        m.queue = {"204820": Counter({("in_n", "out_s"): 200})}
        m.ds_halting = {"out_a": 100, "out_b": 100}
        m.ds_occupancy = {"out_a": 0.5, "out_b": 0.5}
        m.ds_vehicles = {"out_a": 120, "out_b": 120}

        # Run only the noise injection portion by stubbing super().tick
        from unittest.mock import patch
        from ft2.downstream import DownstreamMeter

        with patch.object(DownstreamMeter, "tick", return_value=None):
            m.tick(None, 2000)

        # Ground-truth state & records strictly untouched
        self.assertEqual(m.state, {"v1": {"tl": 12.5}})
        self.assertEqual(m.records, [{"tls": "204820", "delay": 25.0}])
        # Roughly 80% kept (20% dropout)
        self.assertGreater(len(m.now_in["204820"]), 130)
        self.assertLess(len(m.now_in["204820"]), 185)
        self.assertGreater(len(m.pending["204820"]), 60)
        self.assertLess(len(m.pending["204820"]), 96)
        self.assertGreater(m.queue["204820"][("in_n", "out_s")], 130)
        self.assertLess(m.queue["204820"][("in_n", "out_s")], 185)

    def test_congestion_fallback_guard_trigger_and_hysteresis(self):
        lay = ec.layout("204820")
        out_edges = sorted({to_e for _, to_e in lay.pairs})

        def make_sig(q_cnt: int, occ: float, wait: float, cur: int = 0, since: int = 1800):
            meter = SimpleNamespace(
                queue={"204820": Counter({("a", "b"): q_cnt})},
                ds_occupancy={e: occ for e in out_edges},
                now_in={"204820": [("leg0", "s", 20.0, True, wait, (0,)), ("leg1", "s", 20.0, True, wait, (1,))]},
                pending={"204820": []},
            )
            return SimpleNamespace(lay=lay, meter=meter, cur=cur, since=since, log=Counter())

        inner_calls = []

        def fake_inner(sig, t, allowed):
            inner_calls.append(t)
            return allowed[-1]

        guard = CongestionFallbackGuard(fake_inner, persist_ticks=3, min_hold_s=60)

        # Normal traffic -> inner always called
        sig_ok = make_sig(q_cnt=10, occ=0.10, wait=10.0)
        self.assertEqual(guard(sig_ok, 1850, [0, 1, 2]), 2)
        self.assertEqual(sig_ok.log["fallback_triggers"], 0)
        self.assertEqual(len(inner_calls), 1)

        # Severe congestion for 3 consecutive ticks -> triggers on 3rd tick
        sig_jam = make_sig(q_cnt=45, occ=0.60, wait=10.0, cur=0, since=1800)
        guard(sig_jam, 1855, [0, 1, 2])
        guard(sig_jam, 1860, [0, 1, 2])
        self.assertEqual(sig_jam.log["fallback_triggers"], 0)
        choice = guard(sig_jam, 1865, [0, 1, 2])
        self.assertIn(choice, [0, 1, 2])
        self.assertEqual(sig_jam.log["fallback_triggers"], 1)
        self.assertEqual(sig_jam.log["fallback_decisions"], 1)

        # Even if traffic clears immediately, min_hold_s=60 keeps fallback active at t=1890
        sig_clear_early = make_sig(q_cnt=5, occ=0.05, wait=5.0, cur=0, since=1860)
        prev_inner = len(inner_calls)
        guard(sig_clear_early, 1890, [0, 1, 2])
        self.assertEqual(len(inner_calls), prev_inner)
        self.assertEqual(sig_clear_early.log["fallback_decisions"], 1)

        # After min_hold_s (t=1930 >= 1865 + 60) with low congestion -> releases back to inner
        guard(sig_clear_early, 1930, [0, 1, 2])
        self.assertEqual(len(inner_calls), prev_inner + 1)


class TestStep4CompareAndNotebooks(unittest.TestCase):
    def _write_fake_run(self, folder: Path, date: str, hour: int, seed: int, delay: float, co2_kg: float, col: int = 0, pet1: int = 1, fb: int = 0):
        runs_dir = folder / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "date": date,
            "hour": hour,
            "seed": seed,
            "network": {
                "vehicles": 1000,
                "mean_delay_s": delay,
                "total_delay_s": delay * 1000.0,
                "p95_delay_s": delay * 2.2,
                "arrived_vehicles": 940,
                "throughput_pct": 94.0,
                "co2_kg": co2_kg,
                "fuel_l": co2_kg * 0.42,
            },
            "place_collisions": {"204820": col},
            "collisions_total": col,
            "signals": {
                "204820": {
                    "min_green_violations": 0,
                    "ped_infeasible": 0,
                    "shield_triggers": 3,
                    "shield_ext_s": 4,
                    "fallback_triggers": fb,
                    "fallback_decisions": fb * 10,
                }
            },
            "pet": {"204820": {"pet_lt_0": 0, "pet_lt_1": pet1, "pet_min": 0.85}},
        }
        out = runs_dir / f"{date}_{hour:02d}_fake_{seed}.json.gz"
        out.write_bytes(gzip.compress(json.dumps(payload).encode()))

    def test_compare_blind_and_stress_reports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = ("20220810", "20220821", "20220910", "20221028")
            hours = (8, 12, 17)
            for d_idx, d in enumerate(dates):
                for h in hours:
                    base = 95.0 + d_idx * 4.0 + (h - 8)
                    self._write_fake_run(root / "blind_fixc", d, h, 42, base, 520.0, col=0, pet1=3)
                    self._write_fake_run(root / "blind_m2", d, h, 42, base - 20.0, 470.0, col=1, pet1=2)
                    self._write_fake_run(root / "blind_champ12_s44_unshielded", d, h, 42, base - 27.0, 445.0, col=0, pet1=2)
                    for k, off in (("blind_champ12_s42_sh3", 26.8), ("blind_champ12_s43_sh3", 26.5), ("blind_champ12_s44_sh3", 27.1)):
                        self._write_fake_run(root / k, d, h, 42, base - off, 444.0, col=0, pet1=1)

            rep, md = compare_blind_test(root)
            self.assertIn("champion_3seed_shield_agg", rep)
            self.assertEqual(rep["champion_3seed_shield_agg"]["n_seeds"], 3)
            self.assertEqual(rep["champion_3seed_shield_agg"]["ped_infeasible_total"], 0)
            g = rep["paired_comparisons"]["champ3_sh_vs_fixc"]
            self.assertEqual(g["n_dates"], 4)
            self.assertEqual(g["n_windows"], 12)
            self.assertGreater(g["date_gain_mean_s"], 25.0)
            self.assertGreater(g["date_ci95"][0], 20.0)
            self.assertIn("CO₂", md)
            self.assertIn("추석", md)

            # Stress suite synthetic check
            for d in ("20220813", "20220928"):
                for h in (8, 17):
                    self._write_fake_run(root / "stress_demand_plus25_fixc", d, h, 42, 160.0, 700.0)
                    self._write_fake_run(root / "stress_demand_plus25_champ12_s44_sh3", d, h, 42, 110.0, 610.0)
                    self._write_fake_run(root / "stress_demand_plus25_champ12_s44_sh3_fb", d, h, 42, 108.0, 605.0, fb=2)

            s_rep, s_md = compare_stress_suite(root)
            self.assertIn("demand_plus25", s_rep["scenarios"])
            self.assertEqual(s_rep["scenarios"]["demand_plus25"]["policies"]["champ12_s44_sh3_fb"]["fallback_triggers"], 8)
            self.assertIn("비상폴백", s_md)

    def test_step4_notebooks_generate_and_parse(self):
        from unittest.mock import patch
        import ft2.make_step4_notebooks as nb_mod

        with tempfile.TemporaryDirectory() as td:
            with patch.object(nb_mod, "NB_DIR", Path(td)):
                self.assertEqual(nb_mod.main(), 0)
                for name in (
                    "FT2_Step4_1_Blind_Baselines_M2.ipynb",
                    "FT2_Step4_2_Blind_FT2_Champions.ipynb",
                    "FT2_Step4_3_Blind_Shield_and_Stress.ipynb",
                ):
                    p = Path(td) / name
                    self.assertTrue(p.exists(), f"Missing generated notebook: {p}")
                    nb = json.loads(p.read_text(encoding="utf-8"))
                    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
                    self.assertGreaterEqual(len(code_cells), 5)
                    for idx, cell in enumerate(code_cells):
                        ast.parse("".join(cell["source"]), filename=f"{name}:cell{idx}")


if __name__ == "__main__":
    unittest.main()
