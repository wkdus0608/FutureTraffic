"""Unit tests for Phase 2 Step 2-B (Pedestrian-Safe Shield fix & 3-seed / 12-TLS comparator)."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.ppo import ft2_runtime_hooks  # noqa: E402
from ft2.shield import can_extend_all_red_safely  # noqa: E402
from ft2.step2b_compare import compare_step2b  # noqa: E402


class _FakeEdgeApi:
    def __init__(self, n_veh: int, n_halt: int):
        self.n_veh = n_veh
        self.n_halt = n_halt

    def getLastStepVehicleNumber(self, _eid: str) -> int:
        return self.n_veh

    def getLastStepHaltingNumber(self, _eid: str) -> int:
        return self.n_halt


class _FakeTlApi:
    def __init__(self):
        self.states: list[tuple[str, str]] = []

    def setRedYellowGreenState(self, tls: str, state: str):
        self.states.append((tls, state))


class _FakeConn:
    def __init__(self, n_veh: int, n_halt: int):
        self.edge = _FakeEdgeApi(n_veh, n_halt)
        self.trafficlight = _FakeTlApi()


class PedestrianSafeShieldTest(unittest.TestCase):
    def test_shield_refuses_extension_when_ped_deadline_would_violate(self):
        lay = ec.layout("201305")
        # Construct served times so that phase 0 -> 1 is EXACTLY feasible at t=1900,
        # has 1s slack (so t=1901 is STILL feasible), and t=1902 is INFEASIBLE!
        # Verify first via ec.ped_late:
        served = [1900.0 - mw + 1.0 for (_ph, mw, _legs) in lay.crosswalks]
        # Give target phase 1's own crosswalks plenty of slack, keep one non-target crosswalk tight:
        for k, (ph, mw, _legs) in enumerate(lay.crosswalks):
            if 1 in ph:
                served[k] = 1880.0
            else:
                # Needs to open by served[k] + mw; after phase 1 starts at S and runs phase_min[1],
                # earliest next open is S + phase_min[1] + intergreen(1, next).
                # Find the tightest exact boundary where ped_late == 0 at S=1901 and >0 at S=1902:
                served[k] = 1900.0 - mw  # initial candidate, adjust below

        # Binary/linear scan a boundary `base_s` where can_extend_all_red_safely is True at t=1900 and False at t=1901
        other_k = next(k for k, (ph, _, _) in enumerate(lay.crosswalks) if 1 not in ph)
        mw_other = lay.crosswalks[other_k][1]
        # At S = 1901 + lag, adjust served[other_k] so boundary falls right between t=1900 (S=1901) and t=1901 (S=1902)
        test_served = [1895.0] * len(lay.crosswalks)
        # Find minimum delta where ped_late at S=1901 is <= 0
        feasible_at_1901 = None
        for d in range(0, 200):
            cand = list(test_served)
            cand[other_k] = float(1901 + d - mw_other)
            if ec.ped_late(lay, 1901.0, 0, 1, cand) <= 0.0:
                feasible_at_1901 = cand
                break
        self.assertIsNotNone(feasible_at_1901)
        # Right at boundary d: S=1901 has ped_late == 0, so S=1902 has ped_late > 0!
        # Wait: set cand one second tighter (wait: check both t=1900 -> S=1901 OK, t=1901 -> S=1902 NOT OK)
        # Subtract 1 from other_k served if needed? Notice if S=1901 gives ped_late == 0, then S=1902 adds +1s to all opens -> ped_late == +1 > 0!
        self.assertTrue(can_extend_all_red_safely(lay, 1900, 0, 1, feasible_at_1901))
        self.assertFalse(can_extend_all_red_safely(lay, 1901, 0, 1, feasible_at_1901))

        sigs_reg: dict[str, ec.Signal] = {}
        with ft2_runtime_hooks(set(), sigs_reg, shield_max_extra_s=3):
            sig = ec.Signal(lay, 1800, None, None, 28800.0)
            sig.cur = 0
            sig.since = 1800
            sig.target = 1
            sig.phase_state = ec.yellow_state(lay.greens[0], lay.greens[1])
            sig.switch_at = 1900
            sig.served = list(feasible_at_1901)

            conn = _FakeConn(n_veh=2, n_halt=0)  # moving cars stay in box every second!
            # t=1900: 1s slack remains -> extends once to 1901
            sig.tick(conn, 1900)
            self.assertEqual(sig.switch_at, 1901)
            self.assertEqual(sig.log["shield_ext_s"], 1)

            # t=1901: extending to 1902 would violate pedestrian deadline -> refuses extension & switches immediately!
            sig.tick(conn, 1901)
            self.assertIsNone(sig.switch_at)
            self.assertEqual(sig.cur, 1)
            self.assertEqual(sig.log["shield_ext_s"], 1)

            # Fast-forward phase_min[1] and verify Signal.allowed NEVER triggers ped_infeasible!
            el = lay.phase_min[1]
            for step in range(1902, 1901 + el + 1):
                for k, (ph, _, _) in enumerate(lay.crosswalks):
                    if sig.cur in ph:
                        sig.served[k] = float(step)
            opts, why = sig.allowed(1901 + el, el)
            self.assertGreater(len(opts), 0)
            self.assertEqual(sig.log["ped_infeasible"], 0)


class Step2BCompareTest(unittest.TestCase):
    def test_step2b_compare_multiseed_all12_and_fixed_shield(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s2a = root / "ft2_step2a"
            s2b = root / "ft2_step2b"
            s1 = root / "ft2_step1"

            def _mk_run(folder: Path, net_d: float, ped_inf: int = 0, p0: int = 0, p1: int = 10, sh_ext: int = 0):
                rd = folder / "runs"
                rd.mkdir(parents=True, exist_ok=True)
                obj = {
                    "date": "20220813", "hour": 8, "seed": 42,
                    "network": {"mean_delay_s": net_d, "vehicles": 10000},
                    "places": {x: {"total_delay_s": 28000.0, "vehicles": 1000} for x in ec.TLS},
                    "place_collisions": {x: 0 for x in ec.TLS},
                    "signals": {x: {"min_green_violations": 0, "ped_infeasible": ped_inf if x == "201305" else 0, "shield_ext_s": sh_ext if x == "204920" else 0} for x in ec.TLS},
                    "pet": {x: {"transitions": 100, "blocked": 0, "pet_lt_0": p0 if x == "204920" else 0, "pet_lt_1": p1 if x == "204920" else 0, "pet_min": 0.5} for x in ec.TLS},
                }
                (rd / "20220813_08_run_42.json.gz").write_bytes(gzip.compress(json.dumps(obj).encode()))

            _mk_run(s2a / "attn_zero12_dev_eval", 75.3)
            _mk_run(s2a / "gnn_zero12_dev_eval", 73.5)
            for s, da, dg in [(43, 75.8, 73.9), (44, 75.1, 73.2)]:
                _mk_run(s2b / f"attn_poc4_all_s{s}/eval12_dev_eval", da)
                _mk_run(s2b / f"gnn_poc4_all_s{s}/eval12_dev_eval", dg)
            _mk_run(s2b / "gnn_all12_250_s42/eval12_dev_eval", 72.1)
            _mk_run(s2b / "gnn_fixed_shield_zero12_dev_eval", 73.6, ped_inf=0, p0=0, p1=6, sh_ext=15)

            rep, md = compare_step2b(s2b, step2a_root=s2a, step1_root=s1, split="dev_eval")
            self.assertEqual(rep["multiseed_summary"]["attn"]["n_seeds"], 3)
            self.assertEqual(rep["multiseed_summary"]["gnn"]["n_seeds"], 3)
            self.assertLess(rep["multiseed_summary"]["gnn"]["network_vw_mean_s"], rep["multiseed_summary"]["attn"]["network_vw_mean_s"])
            self.assertIn("12곳 동시 GNN 250판", md)
            self.assertIn("수정된 보행-안전 쉴드", md)
            self.assertEqual(rep["fixed_shield"]["gnn_fixed_shield_zero12"]["ped_infeasible"], 0)


if __name__ == "__main__":
    unittest.main()
