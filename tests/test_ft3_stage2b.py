"""FT3 Stage 2-B Unit Tests (dir_gnn --no-downstream & 3-Seed/Stress Comparator)."""
from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
from ft3.features import DOWNSTREAM_CARD_SLICE, extract_ft3_obs  # noqa: E402
from ft3.graph import build_directional_road_graph  # noqa: E402
from ft3.models import build_ft3_actor_critic  # noqa: E402
from ft3.stage2b_compare import compare_stage2b  # noqa: E402


class _FakeMeter:
    def __init__(self, lays: dict[str, ec.Layout]):
        self.now_in = {x: [] for x in lays}
        self.pending = {x: [] for x in lays}
        self.queue = {x: Counter() for x in lays}
        # Put non-zero downstream occupancy/halting on EVERY outgoing edge to verify zeroing
        self.ds_halting = {to_e: 15 for lay in lays.values() for _, to_e in lay.pairs}
        self.ds_occupancy = {to_e: 0.75 for lay in lays.values() for _, to_e in lay.pairs}
        self.ds_vehicles = {to_e: 20 for lay in lays.values() for _, to_e in lay.pairs}


class _FakeSignal:
    def __init__(self, lay: ec.Layout, cur: int, since: int, meter: _FakeMeter):
        self.lay = lay
        self.cur = cur
        self.since = since
        self.switch_at = None
        self.target = None
        self.served = []
        self.log = {}
        self.last_end = [float(since)] * lay.n
        self.meter = meter
        self.origin = 28800.0
        self.handover = 1800

    def allowed(self, t: int, el: int = 0) -> tuple[list[int], str]:
        return list(range(self.lay.n)), "ok"


class TestFt3Stage2B(unittest.TestCase):
    def test_dir_gnn_no_downstream_zeros_self_and_neighbor_ds_and_keeps_directionality(self):
        lays = ec.layouts()
        graph = build_directional_road_graph(ec._sumo_net(), lays, active_tls=tuple(ec.TLS))
        meter = _FakeMeter(lays)
        sigs = {x: _FakeSignal(lays[x], cur=0, since=100, meter=meter) for x in lays}

        obs_with = extract_ft3_obs(
            "dir_gnn", "204820", sigs, lays, meter, t=120, allowed=[0, 1, 2, 3],
            graph=graph, include_downstream=True,
        )
        obs_nods = extract_ft3_obs(
            "dir_gnn", "204820", sigs, lays, meter, t=120, allowed=[0, 1, 2, 3],
            graph=graph, include_downstream=False,
        )

        # With downstream enabled, downstream slice must be non-zero
        self.assertGreater(float(np.abs(obs_with["self_cards"][:, DOWNSTREAM_CARD_SLICE]).max()), 0.1)
        self.assertGreater(float(np.abs(obs_with["nbr_cards"][:, :, DOWNSTREAM_CARD_SLICE]).max()), 0.1)

        # With include_downstream=False, BOTH self and neighbor downstream slices must be identically 0
        self.assertEqual(float(np.abs(obs_nods["self_cards"][:, DOWNSTREAM_CARD_SLICE]).max()), 0.0)
        self.assertEqual(float(np.abs(obs_nods["nbr_cards"][:, :, DOWNSTREAM_CARD_SLICE]).max()), 0.0)

        # Forward pass on dir_gnn must remain finite and sensitive to nbr_p2self
        torch.manual_seed(7)
        actor, critic = build_ft3_actor_critic("dir_gnn")
        actor.eval()
        t_obs = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs_nods.items()}
        with torch.no_grad():
            h1 = actor.backbone(t_obs)[0]
            t_flip = dict(t_obs)
            t_flip["nbr_p2self"] = torch.zeros_like(t_obs["nbr_p2self"])
            h2 = actor.backbone(t_flip)[0]
        self.assertTrue(torch.isfinite(h1).all())
        self.assertGreater(float((h1 - h2).abs().max().item()), 1e-3)

    def test_stage2b_compare_aggregates_stage2a_s42_and_stage2b_seeds_and_stress(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s2a = root / "stage2a"
            s2b = root / "stage2b"
            s0 = root / "stage0"
            s0.mkdir()
            (s0 / "stage0_baselines_dev_eval.json").write_text(
                json.dumps({"summaries": {"fixc": {"network_vw_s": 100.0}}})
            )

            def _write_runs(folder: Path, wins: list[tuple[str, int]], base_delay: float, col: int = 0):
                rdir = folder / "runs"
                rdir.mkdir(parents=True, exist_ok=True)
                for idx, (d, h) in enumerate(wins):
                    r = {
                        "date": d, "hour": h, "seed": 42,
                        "network": {
                            "vehicles": 1000,
                            "arrived_vehicles": 970,
                            "mean_delay_s": base_delay + (3.0 if h in (8, 18) else 0.0) + 0.1 * idx,
                            "p95_delay_s": base_delay * 2.2,
                        },
                        "place_collisions": {"204820": col if idx == 0 else 0},
                        "collisions_total": col if idx == 0 else 0,
                        "signals": {"204820": {"min_green_violations": 0, "ped_infeasible": 0}},
                    }
                    (rdir / f"{d}_{h:02d}_ft3_e250_42.json.gz").write_bytes(
                        gzip.compress(json.dumps(r).encode())
                    )

            dev_wins = [("20220813", 3), ("20220813", 8), ("20220928", 12), ("20220928", 18)]
            # Put s42 normal dev_eval in stage2a for A1 & A4; put s43/s44 + stress + A4_nods in stage2b
            _write_runs(s2a / "A1_attn_nods_s42/eval_dev_eval", dev_wins, 72.0, col=1)
            _write_runs(s2b / "A1_attn_nods_s43/eval_dev_eval", dev_wins, 72.5, col=0)
            _write_runs(s2b / "A1_attn_nods_s44/eval_dev_eval", dev_wins, 71.5, col=1)
            for s in (42, 43, 44):
                _write_runs(s2b / f"A1_attn_nods_s{s}/eval_dev_stress_detector_blackout", dev_wins, 85.0)

            _write_runs(s2a / "A4_dir_gnn_s42/eval_dev_eval", dev_wins, 71.0, col=0)
            _write_runs(s2b / "A4_dir_gnn_s43/eval_dev_eval", dev_wins, 71.2, col=0)
            _write_runs(s2b / "A4_dir_gnn_s44/eval_dev_eval", dev_wins, 70.8, col=0)
            for s in (42, 43, 44):
                _write_runs(s2b / f"A4_dir_gnn_s{s}/eval_dev_stress_detector_blackout", dev_wins, 78.0)

            for s, dly in ((42, 70.0), (43, 70.2), (44, 69.8)):
                _write_runs(s2b / f"A4_dir_gnn_nods_s{s}/eval_dev_eval", dev_wins, dly, col=0)
                _write_runs(s2b / f"A4_dir_gnn_nods_s{s}/eval_dev_stress_detector_blackout", dev_wins, 77.0)

            rep, md = compare_stage2b(s2b, stage2a_root=s2a, stage0_root=s0)
            self.assertTrue((s2b / "stage2b_3seed_summary.json").exists())
            self.assertTrue((s2b / "stage2b_3seed_summary.md").exists())
            dev_m = rep["tasks"]["dev_eval"]["models"]
            self.assertEqual(dev_m["A1_attn_nods"]["n_seeds"], 3)
            self.assertEqual(dev_m["A4_dir_gnn"]["n_seeds"], 3)
            self.assertEqual(dev_m["A4_dir_gnn_nods"]["n_seeds"], 3)
            self.assertEqual(dev_m["A1_attn_nods"]["collisions_in_sum"], 2)
            self.assertEqual(dev_m["A4_dir_gnn_nods"]["collisions_in_sum"], 0)
            # Pure Directional-GNN (A4_nods vs A1) should show +2.0s improvement
            self.assertAlmostEqual(
                rep["tasks"]["dev_eval"]["paired"]["A4_dir_gnn_nods_vs_A1_attn_nods"]["mean_s"],
                2.0,
                places=2,
            )
            self.assertAlmostEqual(
                rep["tasks"]["dev_stress_detector_blackout"]["paired"]["A4_dir_gnn_nods_vs_A1_attn_nods"]["mean_s"],
                8.0,
                places=2,
            )
            self.assertIn("검지기 25% 지속 먹통", md)


if __name__ == "__main__":
    unittest.main()
