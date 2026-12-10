"""FT3 Stage 0 Unit & Real-SUMO Equivalence Tests."""
from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
import eq12_run as er  # noqa: E402
from ft2.baselines import QueueFirstChooser  # noqa: E402
from ft2.splits import DEV_EVAL_DATES, LOCKED_TEST_DATES, RULE_FIT_DATES  # noqa: E402
from ft3.baselines import CalibratedActuatedChooser, WeightedMaxPressureChooser  # noqa: E402
from ft3.rules_13d import RULES_13D_V2_PATH, load_ft3_rules_13d, use_ft3_13d_rules  # noqa: E402
from ft3.sim_fast import (  # noqa: E402
    DRIVER_SHIFT_PRESET,
    apply_driver_params_xml,
    build_handover_snapshot,
    run_window_fast,
    sample_domain_randomization_params,
)


class _DummyMeter:
    def __init__(self, tls: str):
        self.now_in = {tls: []}
        self.pending = {tls: []}
        self.queue = {tls: Counter()}
        self.ds_halting = {}
        self.ds_occupancy = {}


class _DummySignal:
    def __init__(self, lay: ec.Layout, cur: int, since: int, meter: _DummyMeter):
        self.lay = lay
        self.cur = cur
        self.since = since
        self.meter = meter


class TestFt3Stage0RulesAndBaselines(unittest.TestCase):
    def test_rules_13d_v2_zero_leakage_and_context_restore(self):
        self.assertTrue(RULES_13D_V2_PATH.exists(), "config/ft3_rules_13d_v2.json must exist")
        cfg = load_ft3_rules_13d()
        self.assertEqual(cfg["schema"], "FT3_RULES_13D_V2")
        self.assertEqual(set(cfg["dates"]), set(RULE_FIT_DATES))
        excluded = set(cfg["excluded_dates"])
        self.assertTrue(set(DEV_EVAL_DATES).issubset(excluded))
        self.assertTrue(set(LOCKED_TEST_DATES).issubset(excluded))

        # Verify legacy values before patching
        legacy_mg = ec.min_greens()["201306"][2]
        legacy_vw = ec.vehicle_waits()["204820"]
        legacy_ar = ec.all_red_all()["204920"]["1>2"]["pet1"]
        self.assertEqual(legacy_mg, 18)
        self.assertEqual(legacy_vw, 170.0)
        self.assertEqual(legacy_ar, 3)

        with use_ft3_13d_rules(True):
            self.assertEqual(ec.min_greens()["201306"][2], 17)
            self.assertEqual(ec.vehicle_waits()["204820"], 175.0)
            self.assertEqual(ec.all_red_all()["204920"]["1>2"]["pet1"], 1)
            lay = ec.layout("204820")
            self.assertEqual(lay.vehicle_max_wait, 175.0)
            lay2 = ec.layout("204920")
            self.assertEqual(lay2.all_red[(1, 2)], 1)

        # Verify clean restoration after context exit
        self.assertEqual(ec.min_greens()["201306"][2], 18)
        self.assertEqual(ec.vehicle_waits()["204820"], 170.0)
        self.assertEqual(ec.all_red_all()["204920"]["1>2"]["pet1"], 3)
        self.assertEqual(ec.layout("204820").vehicle_max_wait, 170.0)

    def test_calibrated_actuated_fixes_300m_halted_bug_and_caps_max_green(self):
        lay = ec.layout("204820")
        chooser = CalibratedActuatedChooser(lay, gap_dist_m=40.0, max_green_mult=1.2)
        meter = _DummyMeter("204820")
        # Find a leg/move served as protected 'G' by phase 0 and another by phase 1
        lm0 = next(lm for lm, ks in chooser._protected_greens.items() if 0 in ks)
        lm1 = next(lm for lm, ks in chooser._protected_greens.items() if 1 in ks and 0 not in ks)

        # Case 1: Halted vehicle at 200m on phase 0 MUST NOT extend green when phase 1 has demand!
        meter.now_in["204820"] = [
            (lm0[0], lm0[1], 200.0, True, 10.0, (0,)),
            (lm1[0], lm1[1], 20.0, True, 5.0, (1,)),
        ]
        sig = _DummySignal(lay, cur=0, since=100, meter=meter)
        choice = chooser(sig, t=125, allowed=[0, 1, 2, 3])
        self.assertNotEqual(choice, 0, "CalibratedActuated must NOT extend for a halted car 200m away")

        # Case 2: Vehicle within 40m DOES extend when elapsed < phase_max_green[0]
        meter.now_in["204820"] = [
            (lm0[0], lm0[1], 25.0, False, 0.0, (0,)),
            (lm1[0], lm1[1], 20.0, True, 5.0, (1,)),
        ]
        choice2 = chooser(sig, t=120, allowed=[0, 1, 2, 3])
        self.assertEqual(choice2, 0)

        # Case 3: Even with a car at 25m, once elapsed >= phase_max_green[0], it MUST switch!
        max_g0 = chooser._phase_max_green[0]
        self.assertLess(max_g0, ec.MAX_GREEN_S)
        choice3 = chooser(sig, t=100 + max_g0, allowed=[0, 1, 2, 3])
        self.assertNotEqual(choice3, 0)

    def test_weighted_max_pressure_hysteresis_and_lane_scaling(self):
        lay = ec.layout("204820")
        chooser = WeightedMaxPressureChooser(lay, ds_weight=0.5, switch_margin=4.0)
        meter = _DummyMeter("204820")
        p0_pair = chooser._served[0][0]
        p1_pair = chooser._served[1][0]

        # Small advantage (+2 < margin 4.0): stay on cur=0
        meter.queue["204820"] = Counter({p0_pair: 8, p1_pair: 10})
        sig = _DummySignal(lay, cur=0, since=100, meter=meter)
        self.assertEqual(chooser(sig, t=120, allowed=[0, 1]), 0)

        # Advantage >= margin (+5 >= 4.0): switch to 1
        meter.queue["204820"] = Counter({p0_pair: 8, p1_pair: 13})
        self.assertEqual(chooser(sig, t=120, allowed=[0, 1]), 1)

        # Heavy downstream halting on p1's outgoing edge pulls p1 score back down -> stay on 0
        out_e1 = p1_pair[1]
        meter.ds_halting[out_e1] = 30
        self.assertEqual(chooser(sig, t=120, allowed=[0, 1]), 0)

    def test_driver_params_domain_randomization_xml(self):
        rng = random.Random(123)
        params = sample_domain_randomization_params(rng)
        self.assertGreaterEqual(params["sigma"], 0.0)
        self.assertLessEqual(params["sigma"], 0.5)

        xml_str = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<routes>'
            '<vType id="car" vClass="passenger" sigma="0" accel="2.6"/>'
            '<vType id="bus" vClass="bus" sigma="0" accel="1.2"/>'
            '</routes>'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.rou.xml"
            p.write_text(xml_str, encoding="utf-8")
            apply_driver_params_xml(p, DRIVER_SHIFT_PRESET)
            vts = {e.get("id"): e for e in ET.parse(p).getroot().findall("vType")}
            self.assertEqual(vts["car"].get("sigma"), "0.5000")
            self.assertEqual(vts["car"].get("accel"), "2.1000")
            self.assertEqual(vts["bus"].get("accel"), "1.1000")

    def test_eval_suite_policies_sharding_and_auto_merge(self):
        import ft3.baselines as fb

        fake_wins = [("20220820", 8), ("20220823", 17)]
        delays = {
            "fixc": 100.0,
            "actuated_legacy": 102.0,
            "actuated_cal": 95.0,
            "queue_first": 82.0,
            "max_pressure_legacy": 81.0,
            "hysteresis_qf": 80.5,
            "weighted_mp": 79.0,
        }

        def _fake_eval_split(*, policy, label, split, seeds, out_dir, **kwargs):
            runs_dir = Path(out_dir) / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            rs = []
            for d, h in fake_wins:
                for s in seeds:
                    r = {
                        "date": d, "hour": h, "seed": s, "policy": label, "seconds": 10.0,
                        "network": {"vehicles": 1000, "mean_delay_s": delays[label] + (h == 17) * 5.0},
                        "place_collisions": {}, "collisions_total": 0, "signals": {},
                    }
                    (runs_dir / f"{d}_{h:02d}_{label}_{s}.json.gz").write_bytes(
                        gzip.compress(json.dumps(r).encode())
                    )
                    rs.append(r)
            summ = fb.summarize_runs(rs, label)
            summ["policy"] = policy
            summ["params"] = kwargs.get("params") or {}
            (Path(out_dir) / f"summary_{split}.json").write_text(json.dumps(summ))
            return summ, rs

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "out"
            work_root = Path(td) / "work"
            out_root.mkdir()
            with mock.patch.object(fb, "split_windows", return_value=fake_wins), \
                 mock.patch.object(fb, "eval_baseline_split", side_effect=_fake_eval_split):
                # Shard 1: first 3 policies -> combined table must NOT be written yet
                args1 = types.SimpleNamespace(
                    split="screen", seeds=[42], workers=1, backend="auto", emissions=False,
                    allow_locked_test=False, tuning_json=None, work=work_root, out=out_root,
                    policies=["fixc", "actuated_legacy", "actuated_cal"],
                )
                self.assertEqual(fb.cmd_eval_suite(args1), 0)
                self.assertFalse((out_root / "stage0_baselines_screen.json").exists())

                # Shard 2: remaining 4 policies -> combined table MUST auto-generate with all 7!
                args2 = types.SimpleNamespace(
                    split="screen", seeds=[42], workers=1, backend="auto", emissions=False,
                    allow_locked_test=False, tuning_json=None, work=work_root, out=out_root,
                    policies=["queue_first", "max_pressure_legacy", "hysteresis_qf", "weighted_mp"],
                )
                self.assertEqual(fb.cmd_eval_suite(args2), 0)
                self.assertTrue((out_root / "stage0_baselines_screen.json").exists())
                self.assertTrue((out_root / "stage0_baselines_screen.md").exists())
                rep = json.loads((out_root / "stage0_baselines_screen.json").read_text())
                self.assertEqual(set(rep["summaries"].keys()), set(delays.keys()))
                self.assertAlmostEqual(rep["summaries"]["weighted_mp"]["network_vw_s"], 81.5, places=2)


class TestFt3Stage0SumoEquivalence(unittest.TestCase):
    """Real SUMO 1.27.1 equivalence: `sim_fast` vs legacy `eq12_run`, AND handover snapshot vs full warmup."""

    def test_sim_fast_matches_legacy_eq12_run_and_snapshot(self):
        date, hour, seed = "20220823", 3, 42
        demand_file = PROJECT / f"results/network_demand/{date}_drop_bg80/routes.rou.xml"
        if not demand_file.exists():
            self.skipTest(f"Demand file not present locally: {demand_file}")

        ho = er.handover_of(date, hour)
        until = ho + 300  # 5-minute control check (fast on Mac, ~10-15s total)

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            # 1. Legacy eq12_run (uses 19d/15d rules)
            leg = er.run_window(
                {
                    "name": "leg_qf", "date": date, "hour": hour, "seed": seed,
                    "policy": "queue_first", "handover": ho, "work": str(work / "leg"),
                    "until": until,
                },
                lambda tls: QueueFirstChooser(),
            )

            # 2. FT3 sim_fast (rules_13d_v2=False to match legacy rules identically)
            z_full: dict[int, np.ndarray] = {}
            fast = run_window_fast(
                {
                    "name": "fast_qf", "date": date, "hour": hour, "seed": seed,
                    "policy": "queue_first", "work": str(work / "fast"), "until": until,
                },
                lambda tls: QueueFirstChooser(),
                backend="auto",
                rules_13d_v2=False,
                zone_series=z_full,
                track_tls=tuple(ec.TLS),
            )

            self.assertEqual(fast["handover"], leg["handover"])
            self.assertEqual(fast["places"]["204820"]["vehicles"], leg["places"]["204820"]["vehicles"])
            self.assertAlmostEqual(
                fast["places"]["204820"]["mean_delay_s"],
                leg["places"]["204820"]["mean_delay_s"],
                places=4,
            )
            self.assertEqual(fast["place_collisions"], leg["place_collisions"])
            self.assertEqual(fast["signals"]["204820"]["decisions"], leg["signals"]["204820"]["decisions"])

            # 3. Handover snapshot restore equivalence (skipping 30-min warmup!)
            cache_dir = work / "snap_cache"
            build_handover_snapshot(date, hour, seed, cache_dir, backend="auto", rules_13d_v2=False)
            z_snap: dict[int, np.ndarray] = {}
            snap = run_window_fast(
                {
                    "name": "snap_qf", "date": date, "hour": hour, "seed": seed,
                    "policy": "queue_first", "work": str(work / "snap"), "until": until,
                },
                lambda tls: QueueFirstChooser(),
                backend="auto",
                rules_13d_v2=False,
                zone_series=z_snap,
                track_tls=tuple(ec.TLS),
                handover_cache_dir=cache_dir,
            )

            self.assertTrue(snap["used_snapshot"])
            self.assertEqual(snap["signals"]["204820"]["decisions"], fast["signals"]["204820"]["decisions"])
            # Check ZoneCost series parity between full warmup and snapshot restore
            self.assertEqual(sorted(z_snap.keys()), sorted(z_full.keys()))
            max_zc_diff = max(
                float(np.max(np.abs(z_snap[t] - z_full[t])))
                for t in z_full
            )
            self.assertLess(max_zc_diff, 1e-2, f"Snapshot ZoneCost diverged from full warmup: max_diff={max_zc_diff}")
            self.assertAlmostEqual(
                snap["network"]["mean_delay_s"],
                fast["network"]["mean_delay_s"],
                places=2,
            )


if __name__ == "__main__":
    unittest.main()
