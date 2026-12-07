"""Unit tests for Phase 2 Step 3 (15-TLS V3 regime integration, 12->15 GNN zero-shot forward, & comparator)."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.downstream import build_downstream_chains  # noqa: E402
from ft2.features import PHASE_DIM, extract_ego_graph, phase_spec_of  # noqa: E402
from ft2.graph import MAX_NEIGHBORS, build_road_graph  # noqa: E402
from ft2.models import build_actor_critic  # noqa: E402
from ft2.ppo import ensure_map_env, obs_item_to_torch, resolve_regime  # noqa: E402
from ft2.shield import cached_clearing_edges  # noqa: E402
from ft2.step3_compare import ALL15_TLS, NEW3_TLS, compare_step3  # noqa: E402


class _FakeMeter:
    def __init__(self):
        self.now_in = {}
        self.pending = {}
        self.ds_occupancy = {}
        self.ds_halting = {}


class _FakeSig:
    def __init__(self, lay: ec.Layout):
        self.lay = lay
        self.cur = 0
        self.since = 1800
        self.switch_at = None
        self.target = None
        self.origin = 28800.0
        self.last_end = [1750.0] * lay.n
        self.served = [1800.0] * len(lay.crosswalks)
        self.log = {"ped_infeasible": 0}

    def served_now(self, _t: int) -> list[float]:
        return list(self.served)

    def allowed(self, _t: int, _el: int) -> tuple[list[int], str]:
        return list(range(self.lay.n)), "ok"


class V3FifteenRegimeTest(unittest.TestCase):
    def tearDown(self):
        ensure_map_env("all12")

    @unittest.skipUnless(
        (ROOT / "results/explore/eq12_20261118/n13/net15.net.xml").exists(),
        "net15.net.xml not unpacked in 12-TLS-only runtime",
    )
    def test_v3_15_install_graph_shield_gnn_zeroshot_and_clean_restore(self):
        self.assertEqual(len(ec.TLS), 12)
        tr_tls, ev_tls = resolve_regime("v3_15")
        self.assertEqual(len(tr_tls), 15)
        self.assertEqual(tr_tls, ev_tls)
        for t in NEW3_TLS:
            self.assertIn(t, tr_tls)

        lays = ec.layouts()
        net = ec._sumo_net()
        graph = build_road_graph(net, lays, active_tls=tr_tls, max_neighbors=MAX_NEIGHBORS)
        self.assertLessEqual(graph.max_degree(), MAX_NEIGHBORS)
        self.assertEqual(set(graph.neighbors["204817"]), {"201292", "204820"})
        self.assertEqual(set(graph.neighbors["203037"]), {"201301", "cluster_634204_634264"})
        self.assertEqual(set(graph.neighbors["cluster_634204_634264"]), {"201305", "203037"})

        specs = {t: phase_spec_of(t) for t in tr_tls}
        self.assertEqual(len(specs), 15)
        ds = build_downstream_chains(net, lays)
        self.assertEqual(len(ds), 60)

        ce = cached_clearing_edges()
        for t in NEW3_TLS:
            self.assertEqual(len(ce[t]), 12)

        # Verify a 12-TLS GNN actor runs cleanly zero-shot on every new 15-TLS intersection
        actor, _ = build_actor_critic("gnn")
        actor.eval()
        meter = _FakeMeter()
        sigs = {t: _FakeSig(lays[t]) for t in tr_tls}
        for t in NEW3_TLS:
            ego = extract_ego_graph(t, sigs, lays, meter, 1850, 28800.0 + 1850, [0, 1, 2, 3], graph, specs=specs)
            self.assertEqual(ego["self_cards"].shape, (4, PHASE_DIM))
            self.assertEqual(int(ego["nbr_mask"].sum()), 2)
            with torch.no_grad():
                logits = actor(obs_item_to_torch(ego))
            self.assertEqual(logits.shape, (1, 4))
            self.assertTrue(torch.isfinite(logits).all())

        # Clean restore to 12 TLS
        tr12, _ = resolve_regime("all12")
        self.assertEqual(len(tr12), 12)
        self.assertEqual(len(ec.TLS), 12)


class Step3CompareTest(unittest.TestCase):
    def test_step3_compare_zero15_ft15_scratch15_and_shield(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _mk_runs(folder: Path, net_d: float, d204817: float, col_new: int = 0, p1: int = 12, sh_ext: int = 0):
                rd = folder / "runs"
                rd.mkdir(parents=True, exist_ok=True)
                for hour, mult in [(8, 1.15), (12, 0.90)]:
                    places = {}
                    for x in ALL15_TLS:
                        val = (d204817 * mult) if x == "204817" else (14.5 if x in NEW3_TLS else 27.0)
                        places[x] = {"total_delay_s": val * 1000.0, "mean_delay_s": val, "vehicles": 1000}
                    obj = {
                        "date": "20220928",
                        "hour": hour,
                        "seed": 42,
                        "network": {"mean_delay_s": net_d * mult, "vehicles": 12000},
                        "places": places,
                        "place_collisions": {x: (col_new if x == "204817" and hour == 8 else 0) for x in ALL15_TLS},
                        "signals": {
                            x: {"min_green_violations": 0, "ped_infeasible": 0, "shield_ext_s": sh_ext if x == "204920" else 0}
                            for x in ALL15_TLS
                        },
                        "pet": {
                            x: {"transitions": 100, "blocked": 0, "pet_lt_0": 0, "pet_lt_1": p1 if x == "204920" else 0, "pet_min": 0.6}
                            for x in ALL15_TLS[:12]
                        },
                    }
                    (rd / f"20220928_{hour:02d}_run_42.json.gz").write_bytes(gzip.compress(json.dumps(obj).encode()))

            _mk_runs(root / "baseline_queue_first_dev_eval", 84.0, 22.0)
            for s, nd, d17 in [(42, 74.5, 17.0), (43, 75.0, 17.5), (44, 74.0, 16.8)]:
                _mk_runs(root / f"gnn_zero15_s{s}_dev_eval", nd, d17, p1=15)
            _mk_runs(root / "gnn_zero15_s44_shield_dev_eval", 74.1, 16.9, p1=9, sh_ext=25)
            for s, nd, d17 in [(42, 73.2, 16.0), (44, 72.9, 15.8)]:
                _mk_runs(root / f"gnn_ft15_120_s{s}/eval15_dev_eval", nd, d17, p1=14)
            _mk_runs(root / "gnn_ft15_120_s44/eval15_shield_dev_eval", 73.0, 15.9, p1=8, sh_ext=20)
            _mk_runs(root / "gnn_scratch15_stab_250_s42/eval15_dev_eval", 72.8, 15.7, p1=14)
            _mk_runs(root / "gnn_scratch15_stab_250_s42/eval15_shield_dev_eval", 72.9, 15.7, p1=9, sh_ext=22)

            rep, md = compare_step3(root, split="dev_eval")
            self.assertEqual(rep["summaries"]["zero15"]["n_seeds"], 3)
            self.assertEqual(rep["summaries"]["ft15"]["n_seeds"], 2)
            self.assertLess(rep["summaries"]["zero15"]["network_vw_mean_s"], rep["baselines"]["queue_first"]["network_vw_s"])
            self.assertLess(rep["summaries"]["ft15"]["network_vw_mean_s"], rep["summaries"]["zero15"]["network_vw_mean_s"])
            self.assertIn("ft15_s42_vs_scratch15_stab_s42", rep["pairwise"])
            self.assertIn("12곳 챔피언 → 15곳 0판 평균", md)
            self.assertIn("12→15 짧은 FT 120판 평균", md)


if __name__ == "__main__":
    unittest.main()
