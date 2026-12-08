"""FT3 Stage 1 Mathematical Property, PopArt, Heterogeneous-P, CoLight, and Real-SUMO Integration Tests."""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

os.environ.setdefault("FOCUSED_RULESET", "pet1")
os.environ.setdefault("FOCUSED_NORTH_EXT", "240")

import eq12_common as ec  # noqa: E402
from ft2.features import PHASE_DIM  # noqa: E402
from ft2.graph import EDGE_DIM, MAX_NEIGHBORS  # noqa: E402
from ft3.features import COLIGHT_NODE_DIM, GLOBAL_CTX_DIM  # noqa: E402
from ft3.graph import MAX_PHASES, build_directional_road_graph  # noqa: E402
from ft3.models import (  # noqa: E402
    ARCHS,
    Ft3AttentionActor,
    Ft3GnnActor,
    MaskedPhaseCardEncoder,
    PopArtValueHead,
    _masked_pool_phases,
    build_ft3_actor_critic,
)
from ft3.ppo import (  # noqa: E402
    DEFAULT_FT3_PPO,
    Ft3Learner,
    load_checkpoint,
    load_mark,
    save_checkpoint,
    save_mark,
    train_ft3,
)


def _make_synthetic_gnn_obs(bsz: int = 2, seed: int = 0, n_phases_list: list[int] | None = None) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    self_cards = torch.randn((bsz, MAX_PHASES, PHASE_DIM), generator=g)
    self_pm = torch.zeros((bsz, MAX_PHASES), dtype=torch.bool)
    nbr_cards = torch.randn((bsz, MAX_NEIGHBORS, MAX_PHASES, PHASE_DIM), generator=g)
    nbr_pm = torch.zeros((bsz, MAX_NEIGHBORS, MAX_PHASES), dtype=torch.bool)
    nbr_mask = torch.zeros((bsz, MAX_NEIGHBORS), dtype=torch.bool)
    nbr_edge = torch.rand((bsz, MAX_NEIGHBORS, EDGE_DIM), generator=g)
    self_p2n = torch.zeros((bsz, MAX_PHASES, MAX_NEIGHBORS, 2))
    nbr_p2self = torch.zeros((bsz, MAX_NEIGHBORS, MAX_PHASES, 2))
    global_ctx = torch.randn((bsz, GLOBAL_CTX_DIM), generator=g)

    for b in range(bsz):
        p_b = n_phases_list[b] if n_phases_list else 4
        self_pm[b, :p_b] = True
        self_cards[b, p_b:] = 0.0
        n_nb = min(MAX_NEIGHBORS, 2 + (b % 2))
        for k in range(n_nb):
            nbr_mask[b, k] = True
            p_nb = 3 if (n_phases_list and k == 0) else 4
            nbr_pm[b, k, :p_nb] = True
            nbr_cards[b, k, p_nb:] = 0.0
            self_p2n[b, k % p_b, k, 0] = 1.0
            self_p2n[b, (k + 1) % p_b, k, 1] = 1.0
            nbr_p2self[b, k, 0, 0] = 1.0
            nbr_p2self[b, k, 1 % p_nb, 1] = 1.0

    return {
        "obs": torch.randn((bsz, COLIGHT_NODE_DIM), generator=g),
        "nbr_obs": torch.randn((bsz, MAX_NEIGHBORS, COLIGHT_NODE_DIM), generator=g),
        "self_cards": self_cards,
        "self_phase_mask": self_pm,
        "nbr_cards": nbr_cards,
        "nbr_phase_mask": nbr_pm,
        "nbr_mask": nbr_mask,
        "nbr_edge": nbr_edge,
        "self_p2n": self_p2n,
        "nbr_p2self": nbr_p2self,
        "global_ctx": global_ctx,
    }


class TestFt3Stage1ArchitectureAndMath(unittest.TestCase):
    def test_directional_road_graph_12tls_has_neighbor_phase_incidence(self):
        graph = build_directional_road_graph(ec._sumo_net(), ec.layouts(), active_tls=tuple(ec.TLS))
        self.assertEqual(len(graph.active_tls), 12)
        self.assertLessEqual(graph.max_degree(), MAX_NEIGHBORS)
        # Seokcheon (204820) <-> 204822 must have active bidirectional phase-to-self incidence
        self.assertIn("204822", graph.neighbors["204820"])
        k_22 = graph.neighbors["204820"].index("204822")
        np2s = graph.nbr_p2self["204820"][k_22]
        self.assertGreater(float(np2s[:, 0].sum()), 0.0, "204822 must have >=1 phase feeding 204820")
        self.assertGreater(float(np2s[:, 1].sum()), 0.0, "204822 must have >=1 phase receiving from 204820")
        # 2-hop neighbors must exclude self and strictly expand 1-hop on central hubs
        self.assertNotIn("204820", graph.two_hop_neighbors["204820"])
        self.assertGreater(len(graph.two_hop_neighbors["204820"]), len(graph.neighbors["204820"]))

    def test_directional_gnn_distinguishes_neighbor_green_direction_while_legacy_is_blind(self):
        """Core FT3 architectural proof: swapping which neighbor phase is green (toward ego vs perpendicular)."""
        torch.manual_seed(7)
        leg_actor = Ft3GnnActor(directional=False).eval()
        dir_actor = Ft3GnnActor(directional=True).eval()

        # Construct two observations identical everywhere EXCEPT at neighbor 0:
        # Phase 0 of neighbor 0 has feeds_self=1 (discharging INTO ego); Phase 2 has feeds_self=0 (perpendicular).
        obs_toward = _make_synthetic_gnn_obs(bsz=1, seed=11)
        obs_toward["nbr_mask"][0] = False
        obs_toward["nbr_mask"][0, 0] = True
        obs_toward["nbr_phase_mask"][0] = False
        obs_toward["nbr_phase_mask"][0, 0, :4] = True
        obs_toward["nbr_p2self"][0].zero_()
        obs_toward["nbr_p2self"][0, 0, 0, 0] = 1.0  # neighbor phase 0 feeds ego
        obs_toward["nbr_p2self"][0, 0, 1, 1] = 1.0  # neighbor phase 1 receives from ego
        obs_toward["self_p2n"][0].zero_()
        obs_toward["self_p2n"][0, 0, 0, 1] = 1.0    # ego phase 0 receives from neighbor 0

        # Case A: Neighbor phase 0 (feeding ego) is GREEN with heavy platoon; phase 2 (perpendicular) is RED empty
        c_green = torch.zeros(PHASE_DIM)
        c_green[0] = 1.2; c_green[1] = 1.0; c_green[16] = 1.0  # active green + heavy queue
        c_red = torch.zeros(PHASE_DIM)
        c_red[0] = 0.1; c_red[16] = 0.0
        obs_toward["nbr_cards"][0, 0].zero_()
        obs_toward["nbr_cards"][0, 0, 0] = c_green
        obs_toward["nbr_cards"][0, 0, 1] = c_red
        obs_toward["nbr_cards"][0, 0, 2] = c_red
        obs_toward["nbr_cards"][0, 0, 3] = c_red

        # Case B: Exact same phase card multiset, but phase 2 (PERPENDICULAR!) is green and phase 0 (toward ego) is red
        obs_perp = {k: v.clone() for k, v in obs_toward.items()}
        obs_perp["nbr_cards"][0, 0, 0] = c_red
        obs_perp["nbr_cards"][0, 0, 2] = c_green

        with torch.no_grad():
            leg_h_a, _, _ = leg_actor.backbone(obs_toward)
            leg_h_b, _, _ = leg_actor.backbone(obs_perp)
            dir_h_a, _, _ = dir_actor.backbone(obs_toward)
            dir_h_b, _, _ = dir_actor.backbone(obs_perp)
            leg_diff = float((leg_h_a[0, :4] - leg_h_b[0, :4]).abs().max())
            dir_diff = float((dir_h_a[0, :4] - dir_h_b[0, :4]).abs().max())

        self.assertLess(leg_diff, 1e-5, f"Legacy GNN backbone should be mathematically blind to neighbor green axis (got {leg_diff})")
        self.assertGreater(dir_diff, 1e-2, f"Directional GNN backbone MUST strongly distinguish neighbor green axis (got {dir_diff})")

    def test_equivariance_invariance_and_zero_neighbor_nan_safety(self):
        torch.manual_seed(42)
        actor = Ft3GnnActor(directional=True).eval()
        obs = _make_synthetic_gnn_obs(bsz=1, seed=3, n_phases_list=[4])

        with torch.no_grad():
            base = actor(obs)[0, :4]

            # 1. Self phase permutation equivariance
            perm = [2, 0, 3, 1]
            obs_sp = {k: v.clone() for k, v in obs.items()}
            obs_sp["self_cards"][0, :4] = obs["self_cards"][0, perm]
            obs_sp["self_p2n"][0, :4] = obs["self_p2n"][0, perm]
            out_sp = actor(obs_sp)[0, :4]
            self.assertLess(float((out_sp - base[perm]).abs().max()), 1e-5)

            # 2. Neighbor slot permutation invariance
            nperm = [2, 0, 3, 1]
            obs_np = {k: v.clone() for k, v in obs.items()}
            for key in ("nbr_cards", "nbr_phase_mask", "nbr_mask", "nbr_edge", "nbr_p2self"):
                obs_np[key][0] = obs[key][0, nperm]
            obs_np["self_p2n"][0] = obs["self_p2n"][0, :, nperm]
            out_np = actor(obs_np)[0, :4]
            self.assertLess(float((out_np - base).abs().max()), 1e-5)

            # 3. Neighbor internal phase permutation invariance (permuting nbr_cards + nbr_p2self together)
            qperm = [3, 1, 0, 2]
            obs_qp = {k: v.clone() for k, v in obs.items()}
            obs_qp["nbr_cards"][0, 0, :4] = obs["nbr_cards"][0, 0, qperm]
            obs_qp["nbr_p2self"][0, 0, :4] = obs["nbr_p2self"][0, 0, qperm]
            obs_qp["nbr_phase_mask"][0, 0, :4] = obs["nbr_phase_mask"][0, 0, qperm]
            out_qp = actor(obs_qp)[0, :4]
            self.assertLess(float((out_qp - base).abs().max()), 1e-5)

        # 4. Zero-neighbor NaN-free forward & backward
        obs_zero = {k: v.clone() for k, v in obs.items()}
        obs_zero["nbr_mask"].zero_()
        obs_zero["nbr_phase_mask"].zero_()
        logits = actor(obs_zero)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        logits.sum().backward()
        for p in actor.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()))

    def test_heterogeneous_phase_padding_exact_equivalence(self):
        """3-phase T-junction padded into MAX_PHASES=6 MUST match native 3-phase execution identically."""
        torch.manual_seed(99)
        enc = MaskedPhaseCardEncoder().eval()
        raw3 = torch.randn(2, 3, PHASE_DIM)
        mask3 = torch.ones(2, 3, dtype=torch.bool)

        pad6 = torch.zeros(2, MAX_PHASES, PHASE_DIM)
        pad6[:, :3, :] = raw3
        # Deliberately put garbage in padded slots to verify strict masking!
        pad6[:, 3:, :] = 999.0
        mask6 = torch.zeros(2, MAX_PHASES, dtype=torch.bool)
        mask6[:, :3] = True

        with torch.no_grad():
            h3, _ = enc(raw3, mask3)
            h6, _ = enc(pad6, mask6)
            self.assertLess(float((h6[:, :3] - h3).abs().max()), 1e-5)
            self.assertEqual(float(h6[:, 3:].abs().max()), 0.0)
            p3 = _masked_pool_phases(h3, mask3)
            p6 = _masked_pool_phases(h6, mask6)
            self.assertLess(float((p6 - p3).abs().max()), 1e-5)

        # Mixed batch: 3-phase + 4-phase + 5-phase intersections in ONE batch
        mixed = _make_synthetic_gnn_obs(bsz=3, seed=5, n_phases_list=[3, 4, 5])
        actor, critic = build_ft3_actor_critic("dir_gnn", ctde_critic=True, use_popart=True)
        logits = actor(mixed)
        vals = critic(mixed)
        self.assertEqual(tuple(logits.shape), (3, MAX_PHASES))
        self.assertEqual(tuple(vals.shape), (3,))
        self.assertTrue(bool(torch.isfinite(logits).all() and torch.isfinite(vals).all()))
        (logits.sum() + vals.sum()).backward()

    def test_popart_preserves_unnormalized_value_predictions_exactly(self):
        torch.manual_seed(13)
        head = PopArtValueHead(64, enabled=True, beta=0.2)
        feat = torch.randn(32, 64)
        with torch.no_grad():
            v_before = head(feat).clone()
        # Shift returns drastically to simulate busy intersection returns (-120 +- 45)
        returns = torch.randn(256) * 45.0 - 120.0
        mu, sigma = head.update_stats(returns)
        self.assertAlmostEqual(mu, float(returns.mean()), places=2)
        self.assertGreater(sigma, 30.0)
        with torch.no_grad():
            v_after = head(feat)
            max_diff = float((v_after - v_before).abs().max())
        self.assertLess(max_diff, 1e-4, f"PopArt update broke output preservation: max_diff={max_diff}")
        norm_t = head.normalize_targets(returns)
        self.assertLess(abs(float(norm_t.mean())), 1e-3)
        self.assertLess(abs(float(norm_t.std()) - 1.0), 0.05)

    def test_all_five_archs_ppo_update_and_checkpoint_roundtrip(self):
        obs = _make_synthetic_gnn_obs(bsz=16, seed=21)
        obs_np = {k: v.numpy() for k, v in obs.items()}
        mask = np.zeros((16, MAX_PHASES), dtype=bool)
        mask[:, :4] = True
        act = np.arange(16, dtype=np.int64) % 4
        logp = np.full(16, -math.log(4.0), dtype=np.float64)
        adv = np.linspace(-1.0, 1.0, 16, dtype=np.float64)
        ret = adv * 20.0 - 50.0
        vals = ret - adv
        batch = {"obs": obs_np, "act": act, "mask": mask, "logp": logp, "advantages": adv, "returns": ret, "values": vals}

        with tempfile.TemporaryDirectory() as td:
            for arch in ARCHS:
                settings = {**DEFAULT_FT3_PPO, "ctde_critic": (arch == "dir_gnn"), "use_popart": True, "batch_size": 8, "n_epochs": 2}
                learner = Ft3Learner(arch, 42, settings)
                info = learner.update(batch, update_actor=True)
                self.assertTrue(info["actor_updated"])
                self.assertTrue(np.isfinite(info["policy_loss"]))
                self.assertTrue(np.isfinite(info["value_loss"]))
                self.assertGreater(info["popart_sigma"], 1.0)

                run_dir = Path(td) / arch
                run_dir.mkdir()
                ident = {"arch": arch}
                save_checkpoint(run_dir, learner, {"episodes": 8}, ident)
                loaded = load_checkpoint(run_dir, 42, ident, lambda a=arch, s=settings: Ft3Learner(a, 42, s))
                self.assertIsNotNone(loaded)

                mdir = run_dir / "mark"
                save_mark(mdir, learner.actor, {"arch": arch, "hidden_dim": 64, "num_heads": 4})
                restored_actor, man = load_mark(mdir)
                self.assertEqual(man["arch"], arch)
                with torch.no_grad():
                    self.assertLess(float((restored_actor(obs) - learner.actor(obs)).abs().max()), 1e-6)


class TestFt3Stage1RealSumoSmoke(unittest.TestCase):
    def test_dir_gnn_coop_ctde_popart_real_sumo_train_smoke(self):
        demand_file = PROJECT / "results/network_demand/20220823_drop_bg80/routes.rou.xml"
        if not demand_file.exists():
            self.skipTest("20220823 demand file not present locally")
        import eq12_run as er
        from ft3.ppo import run_training_episode, state_dict_bytes

        ho = er.handover_of("20220823", 3)
        settings = {
            **DEFAULT_FT3_PPO,
            "episodes_per_update": 1,
            "critic_warmup_updates": 0,
            "coop_alpha": 0.25,
            "collision_penalty": 0.5,
            "ctde_critic": True,
            "use_popart": True,
            "n_epochs": 2,
            "batch_size": 32,
        }
        learner = Ft3Learner("dir_gnn", 42, settings)
        with tempfile.TemporaryDirectory() as td:
            job = {
                "name": "smoke_dir_gnn",
                "date": "20220823",
                "hour": 3,
                "seed": 42,
                "policy": "ft3_dir_gnn_train",
                "handover": ho,
                "work": str(Path(td) / "work"),
                "until": ho + 120,
                "arch": "dir_gnn",
                "regime": "all12",
                "active_tls": list(ec.TLS),
                "hidden_dim": 64,
                "num_heads": 4,
                "rules_13d_v2": True,
                "backend": "auto",
                "snap_cache": None,
                "actor_bytes": state_dict_bytes(learner.actor),
                "settings": settings,
                "rng_seed": 12345,
                "max_seconds": 300.0,
            }
            ep_res = run_training_episode(job, learner.actor)
            self.assertEqual(len(ep_res["traj"]), 12)
            info = learner.absorb([ep_res], tuple(ec.TLS))
            self.assertTrue(info["actor_updated"])
            self.assertGreater(info["decisions"], 0)
            self.assertTrue(np.isfinite(info["policy_loss"]))
            self.assertTrue(np.isfinite(info["value_loss"]))
            self.assertGreater(info["popart_sigma"], 0.0)


if __name__ == "__main__":
    unittest.main()
