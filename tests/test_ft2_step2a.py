"""Unit tests for Phase 2 Step 2-A (Dynamic Clearance Safety Shield & 4-to-12 Zero-Shot Comparator)."""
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
from ft2.shield import cached_clearing_edges, count_moving_clearing_vehicles  # noqa: E402
from ft2.step2a_compare import SEEN4_TLS, UNSEEN8_TLS, compare_step2a  # noqa: E402


class _FakeEdgeApi:
    def __init__(self, veh_fn):
        self._veh_fn = veh_fn

    def getLastStepVehicleNumber(self, eid: str) -> int:
        return self._veh_fn(eid)[0]

    def getLastStepHaltingNumber(self, eid: str) -> int:
        return self._veh_fn(eid)[1]


class _FakeTlApi:
    def __init__(self):
        self.states: list[tuple[str, str]] = []

    def setRedYellowGreenState(self, tls: str, state: str):
        self.states.append((tls, state))


class _FakeConn:
    def __init__(self, veh_fn):
        self.edge = _FakeEdgeApi(veh_fn)
        self.trafficlight = _FakeTlApi()


class DynamicClearanceShieldTest(unittest.TestCase):
    def test_clearing_edges_exist_for_all_12_tls_transitions(self):
        cmap = cached_clearing_edges()
        self.assertEqual(set(cmap.keys()), set(ec.TLS))
        for tls, trans in cmap.items():
            self.assertEqual(len(trans), 12)  # 4 * 3 ordered transitions
            for (i, j), edges in trans.items():
                self.assertGreater(len(edges), 0, f"{tls} {i}>{j} missing clearing edges")
                self.assertTrue(all(e.startswith(":") for e in edges))

    def test_shield_extends_for_moving_vehicle_and_ignores_halted_gridlock(self):
        lay = ec.layout("204920")
        sigs_reg: dict[str, ec.Signal] = {}
        with ft2_runtime_hooks(set(), sigs_reg, shield_max_extra_s=3):
            sig = ec.Signal(lay, 1800, None, None, 28800.0)
            sig.cur = 0
            sig.since = 1800
            sig.target = 3
            sig.phase_state = ec.yellow_state(lay.greens[0], lay.greens[3])
            sig.switch_at = 1850
            sig.served = [1840.0] * len(lay.crosswalks)

            # Case 1: Moving vehicle inside box at t=1850 and t=1851, clears by t=1852
            state = {"t": 1850}

            def moving_then_clear(_eid):
                return (1, 0) if state["t"] < 1852 else (0, 0)

            conn = _FakeConn(moving_then_clear)
            sig.tick(conn, 1850)
            self.assertEqual(sig.switch_at, 1851)
            self.assertEqual(sig.cur, 0)
            self.assertEqual(sig.log["shield_triggers"], 1)
            self.assertEqual(sig.log["shield_ext_s"], 1)
            self.assertNotIn("y", conn.trafficlight.states[-1][1])  # forced to all-red

            state["t"] = 1851
            sig.tick(conn, 1851)
            self.assertEqual(sig.switch_at, 1852)
            self.assertEqual(sig.log["shield_triggers"], 1)  # still 1 trigger event
            self.assertEqual(sig.log["shield_ext_s"], 2)

            state["t"] = 1852
            sig.tick(conn, 1852)
            self.assertIsNone(sig.switch_at)
            self.assertEqual(sig.cur, 3)
            self.assertEqual(conn.trafficlight.states[-1][1], lay.greens[3])

            # Case 2: Permanently gridlocked/halted vehicles (n_veh == n_halt == 2) -> NO extension!
            sig.cur = 0
            sig.target = 3
            sig.phase_state = ec.yellow_state(lay.greens[0], lay.greens[3])
            sig.switch_at = 1900
            conn_halt = _FakeConn(lambda _eid: (2, 2))
            self.assertEqual(count_moving_clearing_vehicles(conn_halt, cached_clearing_edges()["204920"][(0, 3)]), 0)
            sig.tick(conn_halt, 1900)
            self.assertIsNone(sig.switch_at)
            self.assertEqual(sig.cur, 3)
            self.assertEqual(sig.log["shield_ext_s"], 2)  # unchanged!

            # Case 3: Cap strictly respected at max_extra_s = 3 even if vehicle keeps moving (with fresh served margin)
            sig.cur = 0
            sig.target = 3
            sig.served = [1995.0] * len(lay.crosswalks)
            sig.phase_state = ec.yellow_state(lay.greens[0], lay.greens[3])
            sig.switch_at = 2000
            conn_always = _FakeConn(lambda _eid: (1, 0))
            for step in range(2000, 2004):
                sig.tick(conn_always, step)
            self.assertIsNone(sig.switch_at)
            self.assertEqual(sig.cur, 3)
            self.assertEqual(sig.log["shield_ext_s"], 5)  # +3 capped


class Step2ACompareTest(unittest.TestCase):
    def test_step2a_compare_seen4_unseen8_and_pet(self):
        self.assertEqual(len(SEEN4_TLS), 4)
        self.assertEqual(len(UNSEEN8_TLS), 8)
        self.assertEqual(set(SEEN4_TLS) | set(UNSEEN8_TLS), set(ec.TLS))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for key, net_d, p0, sh in [("gnn_zero12", 75.2, 1, 0), ("gnn_shield_zero12", 75.5, 0, 12)]:
                rd = root / f"{key}_dev_eval" / "runs"
                rd.mkdir(parents=True)
                obj = {
                    "date": "20220813", "hour": 8, "seed": 42,
                    "network": {"mean_delay_s": net_d, "vehicles": 10000},
                    "places": {x: {"total_delay_s": 30000.0, "vehicles": 1000} for x in ec.TLS},
                    "place_collisions": {x: 0 for x in ec.TLS},
                    "signals": {x: {"min_green_violations": 0, "shield_triggers": sh, "shield_ext_s": sh} for x in ec.TLS},
                    "pet": {x: {"transitions": 100, "blocked": 0, "pet_lt_0": p0 if x == "204920" else 0, "pet_lt_1": p0 * 5, "pet_min": 0.5} for x in ec.TLS},
                }
                (rd / "20220813_08_run_42.json.gz").write_bytes(gzip.compress(json.dumps(obj).encode()))
            rep, md = compare_step2a(root, split="dev_eval")
            self.assertIn("4곳 GNN + 안전쉴드 → 12곳 0판", md)
            self.assertEqual(rep["candidates"]["gnn_zero12"]["pet_lt_0"], 1)
            self.assertEqual(rep["candidates"]["gnn_shield_zero12"]["pet_lt_0"], 0)
            self.assertGreater(rep["candidates"]["gnn_shield_zero12"]["shield_ext_s"], 0)


if __name__ == "__main__":
    unittest.main()
