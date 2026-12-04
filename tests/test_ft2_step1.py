"""Comprehensive unit tests for Phase 2 Step 1 (RoadGraph, Phase-Cards, Attention/GNN equivariance, PPO, Compare)."""
from __future__ import annotations

import copy
import gzip
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.features import (  # noqa: E402
    PHASE_DIM,
    build_phase_spec,
    extract_ego_graph,
    extract_phase_cards,
    phase_spec_of,
)
from ft2.graph import EDGE_DIM, MAX_NEIGHBORS, build_road_graph  # noqa: E402
from ft2.models import ARCHS, build_actor_critic, param_count  # noqa: E402
from ft2.ppo import (  # noqa: E402
    DEFAULT_PPO,
    Ft2Learner,
    GreedyPolicy,
    RolloutSampler,
    _run_with_traci_retry,
    build_obs_item,
    end_obs_item,
    episode_spec,
    ft2_runtime_hooks,
    load_checkpoint,
    load_mark,
    save_checkpoint,
    save_mark,
)
from ft2.splits import POC4_TLS, POC4_TRAIN_TLS  # noqa: E402
from ft2.step1_compare import compare_step1  # noqa: E402


class RoadGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = ec._sumo_net()
        cls.lays = ec.layouts()

    def test_poc4_full_is_symmetric_linear_corridor(self):
        g = build_road_graph(self.net, self.lays, active_tls=POC4_TLS)
        self.assertEqual(g.neighbors["cluster_204796_205202"], ("204820",))
        self.assertEqual(set(g.neighbors["204820"]), {"cluster_204796_205202", "204822"})
        self.assertEqual(set(g.neighbors["204822"]), {"204820", "201293"})
        self.assertEqual(g.neighbors["201293"], ("204822",))
        # Every connected corridor link has at least one phase feeding into it and receiving from it
        for u in POC4_TLS:
            k_deg = len(g.neighbors[u])
            p2n = g.phase_to_nbr[u][:, :k_deg, :]
            self.assertGreater(float(p2n[:, :, 0].sum()), 0.0, f"{u} missing outgoing phase incidence")
            self.assertGreater(float(p2n[:, :, 1].sum()), 0.0, f"{u} missing incoming phase incidence")

    def test_poc4_train3_isolates_201293_cleanly(self):
        g = build_road_graph(self.net, self.lays, active_tls=POC4_TRAIN_TLS)
        self.assertEqual(g.neighbors["cluster_204796_205202"], ("204820",))
        self.assertEqual(g.neighbors["204820"], ("cluster_204796_205202",))
        self.assertEqual(g.neighbors["201293"], ())

    def test_all12_max_degree_within_limit(self):
        g = build_road_graph(self.net, self.lays, active_tls=ec.TLS)
        self.assertLessEqual(g.max_degree(), MAX_NEIGHBORS)
        self.assertGreaterEqual(len(g.directed), 30)


class PhaseCardsAndEgoGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = ec._sumo_net()
        cls.lays = ec.layouts()

    def _fake_meter(self, lay: ec.Layout):
        # Populate synthetic vehicles across all 4 legs and downstream occupancy
        now_in = {t: [] for t in self.lays}
        pending = {t: [] for t in self.lays}
        ds_occ = {}
        ds_halt = {}
        for i, leg in enumerate(lay.legs):
            now_in[lay.tls].append((leg, "s", 30.0 + 40.0 * i, True, 25.0 * (i + 1), (0,)))
            now_in[lay.tls].append((leg, "l", 90.0 + 30.0 * i, False, 10.0, (1,)))
            now_in[lay.tls].append((leg, "r", 15.0, True, 5.0, (0, 1, 2, 3)))  # permissive right turn
        pending[lay.tls].append((lay.legs[0], 45.0, (0,)))
        for idx, (_fr, to_e) in enumerate(sorted(lay.pairs)):
            ds_occ[to_e] = min(0.95, 0.1 * (idx % 9))
            ds_halt[to_e] = idx % 7
        return SimpleNamespace(now_in=now_in, pending=pending, ds_occupancy=ds_occ, ds_halting=ds_halt)

    def test_phase_card_exact_permutation_equivariance(self):
        # Test exact swap of g0/g1 <-> g2/g3 (the exact 204822 failure mode of flat MLP!)
        lay = self.lays["204822"]
        meter = self._fake_meter(lay)
        sig = ec.Signal(lay, 1800, None, meter, 28800.0)
        sig.cur = 1
        sig.since = 1810
        sig.served = [1805.0, 1820.0, 1815.0, 1825.0][: len(lay.crosswalks)]
        sig.last_end = [1790.0, 1800.0, 1770.0, 1750.0]
        t = 1840
        allowed = [0, 1, 3]
        cards_orig = extract_phase_cards(lay, meter, sig, t, sig.origin + t, allowed)
        self.assertEqual(cards_orig.shape, (4, PHASE_DIM))
        self.assertTrue(np.isfinite(cards_orig).all())

        # Construct a permuted Layout copy where new_index = perm[old_index]
        perm = [2, 3, 0, 1]  # swap EW <-> NS phase indices!
        inv = [perm.index(i) for i in range(4)]
        lay_p = copy.copy(lay)
        lay_p.greens = [lay.greens[inv[i]] for i in range(4)]
        lay_p.phase_min = [lay.phase_min[inv[i]] for i in range(4)]
        lay_p.crosswalks = [(frozenset(perm[p] for p in ph), mw, legs) for ph, mw, legs in lay.crosswalks]
        lay_p.all_red = {(perm[a], perm[b]): v for (a, b), v in lay.all_red.items()}
        spec_p = build_phase_spec(lay_p, net=self.net)

        # Permute pending greens identically
        meter_p = copy.copy(meter)
        meter_p.pending = {
            lay.tls: [(leg, w, tuple(perm[k] for k in gs)) for leg, w, gs in meter.pending[lay.tls]]
        }
        sig_p = ec.Signal(lay_p, 1800, None, meter_p, 28800.0)
        sig_p.cur = perm[sig.cur]
        sig_p.since = sig.since
        sig_p.served = list(sig.served)
        sig_p.last_end = [sig.last_end[inv[i]] for i in range(4)]
        allowed_p = sorted(perm[a] for a in allowed)

        cards_p = extract_phase_cards(lay_p, meter_p, sig_p, t, sig_p.origin + t, allowed_p, spec=spec_p)
        for old_k in range(4):
            np.testing.assert_allclose(cards_p[perm[old_k]], cards_orig[old_k], atol=1e-6)

    def test_ego_graph_masks_uninitialized_neighbor_safely(self):
        g = build_road_graph(self.net, self.lays, active_tls=POC4_TLS)
        meter = self._fake_meter(self.lays["204820"])
        sigs = {}
        for x in POC4_TLS:
            s = ec.Signal(self.lays[x], 1800, None, meter, 28800.0)
            s.cur = 0
            s.since = 1800
            s.served = [1800.0] * len(self.lays[x].crosswalks)
            s.last_end = [1800.0] * 4
            sigs[x] = s
        # Simulate neighbor 204822 still mid-yellow before takeover (cur=None)
        sigs["204822"].cur = None
        ego = extract_ego_graph("204820", sigs, self.lays, meter, 1830, 30630.0, [0, 1, 2, 3], g)
        self.assertEqual(ego["self_cards"].shape, (4, PHASE_DIM))
        self.assertEqual(ego["nbr_cards"].shape, (MAX_NEIGHBORS, 4, PHASE_DIM))
        # Only 1 of 2 neighbors (cluster) should be active; 204822 masked False
        self.assertEqual(int(ego["nbr_mask"].sum()), 1)


class ModelsMathematicalPropertiesTest(unittest.TestCase):
    def test_attention_exact_equivariance_all_24_permutations_and_variable_phases(self):
        torch.manual_seed(0)
        actor, critic = build_actor_critic("attn")
        actor.eval()
        critic.eval()

        x = torch.randn(2, 4, PHASE_DIM)
        with torch.no_grad():
            logits0, attn_w = actor.forward_with_attn({"self_cards": x})
            val0 = critic({"self_cards": x})
        self.assertEqual(attn_w.shape, (2, 4, 4))
        torch.testing.assert_close(attn_w.sum(dim=-1), torch.ones(2, 4), atol=1e-5, rtol=0)

        for perm in itertools.permutations(range(4)):
            p_idx = torch.tensor(perm, dtype=torch.long)
            xp = x[:, p_idx, :]
            with torch.no_grad():
                lp = actor({"self_cards": xp})
                vp = critic({"self_cards": xp})
            torch.testing.assert_close(lp, logits0[:, p_idx], atol=1e-5, rtol=0)
            torch.testing.assert_close(vp, val0, atol=1e-5, rtol=0)

        # Variable phase counts: 3-phase T-junction & 5-phase intersection work with identical weights
        for p_cnt in (3, 5, 6):
            xv = torch.randn(2, p_cnt, PHASE_DIM)
            with torch.no_grad():
                self.assertEqual(actor({"self_cards": xv}).shape, (2, p_cnt))
                self.assertEqual(critic({"self_cards": xv}).shape, (2,))

    def test_gnn_phase_equivariance_neighbor_invariance_and_zero_neighbors(self):
        torch.manual_seed(1)
        actor, critic = build_actor_critic("gnn")
        actor.eval()
        critic.eval()

        obs = {
            "self_cards": torch.randn(2, 4, PHASE_DIM),
            "nbr_cards": torch.randn(2, MAX_NEIGHBORS, 4, PHASE_DIM),
            "nbr_mask": torch.tensor([[True, True, False, False], [True, False, True, False]]),
            "nbr_edge": torch.randn(2, MAX_NEIGHBORS, EDGE_DIM),
            "phase_to_nbr": (torch.rand(2, 4, MAX_NEIGHBORS, 2) > 0.5).float(),
        }
        with torch.no_grad():
            logits0, self_w, nbr_a = actor.forward_with_attn(obs)
            val0 = critic(obs)
        self.assertEqual(self_w.shape, (2, 4, 4))
        self.assertEqual(nbr_a.shape, (2, MAX_NEIGHBORS))
        torch.testing.assert_close(nbr_a.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=0)

        # 1. Self phase permutation equivariance
        p_idx = torch.tensor([2, 3, 0, 1])
        obs_p = {**obs, "self_cards": obs["self_cards"][:, p_idx, :], "phase_to_nbr": obs["phase_to_nbr"][:, p_idx, :, :]}
        with torch.no_grad():
            torch.testing.assert_close(actor(obs_p), logits0[:, p_idx], atol=1e-5, rtol=0)
            torch.testing.assert_close(critic(obs_p), val0, atol=1e-5, rtol=0)

        # 2. Neighbor slot permutation invariance
        k_idx = torch.tensor([3, 1, 0, 2])
        obs_k = {
            **obs,
            "nbr_cards": obs["nbr_cards"][:, k_idx, :, :],
            "nbr_mask": obs["nbr_mask"][:, k_idx],
            "nbr_edge": obs["nbr_edge"][:, k_idx, :],
            "phase_to_nbr": obs["phase_to_nbr"][:, :, k_idx, :],
        }
        with torch.no_grad():
            torch.testing.assert_close(actor(obs_k), logits0, atol=1e-5, rtol=0)
            torch.testing.assert_close(critic(obs_k), val0, atol=1e-5, rtol=0)

        # 3. Zero-neighbor forward & backward (no NaNs!)
        actor.train()
        critic.train()
        obs_zero = {**obs, "nbr_mask": torch.zeros(2, MAX_NEIGHBORS, dtype=torch.bool)}
        lz = actor(obs_zero)
        vz = critic(obs_zero)
        self.assertTrue(torch.isfinite(lz).all())
        self.assertTrue(torch.isfinite(vz).all())
        (lz.sum() + vz.sum()).backward()
        for p in list(actor.parameters()) + list(critic.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        # 4. Variable phase count (3-phase T-junction)
        obs_3p = {
            "self_cards": torch.randn(2, 3, PHASE_DIM),
            "nbr_cards": torch.randn(2, MAX_NEIGHBORS, 3, PHASE_DIM),
            "nbr_mask": obs["nbr_mask"],
            "nbr_edge": obs["nbr_edge"],
            "phase_to_nbr": (torch.rand(2, 3, MAX_NEIGHBORS, 2) > 0.5).float(),
        }
        with torch.no_grad():
            self.assertEqual(actor(obs_3p).shape, (2, 3))
            self.assertEqual(critic(obs_3p).shape, (2,))


class PpoLearnerAndCompareTest(unittest.TestCase):
    def _synthetic_obs_batch(self, arch: str, n: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        rng = np.random.default_rng(7)
        if arch == "mlp":
            obs = {"obs": rng.normal(size=(n, 68)).astype(np.float32)}
            end = {"obs": rng.normal(size=(68,)).astype(np.float32)}
            return obs, end
        if arch == "attn":
            obs = {"self_cards": rng.normal(size=(n, 4, PHASE_DIM)).astype(np.float32)}
            end = {"self_cards": rng.normal(size=(4, PHASE_DIM)).astype(np.float32)}
            return obs, end
        obs = {
            "self_cards": rng.normal(size=(n, 4, PHASE_DIM)).astype(np.float32),
            "nbr_cards": rng.normal(size=(n, MAX_NEIGHBORS, 4, PHASE_DIM)).astype(np.float32),
            "nbr_mask": rng.random(size=(n, MAX_NEIGHBORS)) > 0.5,
            "nbr_edge": rng.normal(size=(n, MAX_NEIGHBORS, EDGE_DIM)).astype(np.float32),
            "phase_to_nbr": (rng.random(size=(n, 4, MAX_NEIGHBORS, 2)) > 0.5).astype(np.float32),
        }
        end = {k: v[0].copy() for k, v in obs.items()}
        return obs, end

    def test_all_three_archs_ppo_update_and_checkpoint_roundtrip(self):
        settings = {**DEFAULT_PPO, "critic_warmup_updates": 1, "n_epochs": 2, "batch_size": 16}
        for arch in ARCHS:
            learner = Ft2Learner(arch, seed=42, settings=settings)
            self.assertGreater(param_count(learner.actor), 1000)

            obs, end = self._synthetic_obs_batch(arch, 32)
            mask = np.ones((32, 4), dtype=bool)
            mask[:, 3] = False  # verify action masking respected
            act = np.arange(32) % 3
            with torch.no_grad():
                logits = learner.actor({k: torch.from_numpy(v) for k, v in obs.items()}).masked_fill(
                    ~torch.from_numpy(mask), float("-inf")
                )
                logp = torch.log_softmax(logits, dim=1).gather(1, torch.from_numpy(act).view(-1, 1)).squeeze(1).numpy()

            fake_res = [{
                "traj": {
                    "204820": {
                        "obs": obs,
                        "end": end,
                        "mask": mask,
                        "act": act,
                        "logp": logp,
                        "rew": np.full(32, -0.5, dtype=np.float64),
                        "gap": np.full(32, 5.0, dtype=np.float64),
                    }
                }
            }]

            # Update 1: critic warmup only
            info1 = learner.absorb(fake_res, ("204820",))
            self.assertTrue(info1["warmup"])
            self.assertFalse(info1["actor_updated"])
            self.assertIsNotNone(info1["value_loss"])

            # Update 2: actor + critic update
            info2 = learner.absorb(fake_res, ("204820",))
            self.assertFalse(info2["warmup"])
            self.assertTrue(info2["actor_updated"])
            self.assertIsNotNone(info2["policy_loss"])
            self.assertIsNotNone(info2["entropy"])

            # Checkpoint + mark roundtrip
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                ident = {"arch": arch, "seed": 42}
                save_checkpoint(root, learner, {"episodes": 8}, ident)
                restored = load_checkpoint(root, 42, ident, lambda a=arch: Ft2Learner(a, 42, settings))
                self.assertIsNotNone(restored)
                r_learner, r_state = restored
                self.assertEqual(r_state["episodes"], 8)
                self.assertEqual(r_learner.updates, 2)

                save_mark(root / "marks" / "e8", learner.actor, {"arch": arch, "episodes": 8})
                loaded_actor, man = load_mark(root / "marks" / "e8")
                self.assertEqual(man["arch"], arch)
                t_obs = {k: torch.from_numpy(v[:2]) for k, v in obs.items()}
                with torch.no_grad():
                    torch.testing.assert_close(loaded_actor(t_obs), learner.actor(t_obs))

    def test_step1_compare_generates_gate1_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _write_run(folder: Path, d: str, h: int, seed: int, delays: dict[str, float]):
                (folder / "runs").mkdir(parents=True, exist_ok=True)
                obj = {
                    "date": d, "hour": h, "seed": seed,
                    "places": {x: {"total_delay_s": delays[x] * 1000, "vehicles": 1000} for x in POC4_TLS},
                    "place_collisions": {x: 0 for x in POC4_TLS},
                    "signals": {x: {"min_green_violations": 0} for x in POC4_TLS},
                }
                (folder / "runs" / f"{d}_{h:02d}_run_{seed}.json.gz").write_bytes(gzip.compress(json.dumps(obj).encode()))

            base_d = {"cluster_204796_205202": 58.0, "204820": 45.0, "204822": 42.0, "201293": 40.0}
            mlp_z = {"cluster_204796_205202": 46.0, "204820": 35.0, "204822": 72.0, "201293": 24.0}
            attn_z = {"cluster_204796_205202": 45.0, "204820": 34.0, "204822": 33.0, "201293": 23.0}
            for h in (8, 17):
                _write_run(root / "baseline_fixc_poc_screen", "20220820", h, 42, base_d)
                _write_run(root / "mlp_poc4_zero_s42/eval_poc_screen/e200", "20220820", h, 42, mlp_z)
                _write_run(root / "attn_poc4_zero_s42/eval_poc_screen/e200", "20220820", h, 42, attn_z)
            for arch in ("mlp", "attn"):
                (root / f"{arch}_poc4_zero_s42/eval_poc_screen/selection.json").write_text(json.dumps({"best_mark": 200}))

            rep, md = compare_step1(root, split="poc_screen", seed=42)
            self.assertIn("204822", md)
            self.assertLess(rep["poc4_zero"]["attn"]["unseen_204822_s"], rep["poc4_zero"]["mlp"]["unseen_204822_s"])
            self.assertGreater(rep["pairwise"]["poc4_zero_attn_vs_mlp_204822"][0], 30.0)

    def test_runtime_hooks_sampler_and_greedy_integration_all_archs(self):
        lays = ec.layouts()
        net = ec._sumo_net()
        specs = {x: phase_spec_of(x) for x in ec.TLS}
        graph = build_road_graph(net, lays, active_tls=POC4_TLS)
        meter = SimpleNamespace(
            now_in={x: [] for x in ec.TLS},
            pending={x: [] for x in ec.TLS},
            ds_occupancy={},
            ds_halting={},
        )
        orig_meter, orig_signal = ec.Meter, ec.Signal
        sigs_reg: dict[str, ec.Signal] = {}
        hold = set(ec.TLS) - set(POC4_TLS)
        with ft2_runtime_hooks(hold, sigs_reg):
            self.assertIsNot(ec.Meter, orig_meter)
            self.assertIsNot(ec.Signal, orig_signal)
            for x in ec.TLS:
                s = ec.Signal(lays[x], 1800, None, meter, 28800.0)
                s.cur = 0
                s.since = 1800
                s.served = [1800.0] * len(lays[x].crosswalks)
                s.last_end = [1800.0] * 4
                # Verify HeldSignal skips tick for held intersections
                if x in hold:
                    s.tick(None, 1850)  # would crash if not skipped!
        self.assertIs(ec.Meter, orig_meter)
        self.assertIs(ec.Signal, orig_signal)
        self.assertEqual(set(sigs_reg.keys()), set(ec.TLS))

        for arch in ARCHS:
            actor, _ = build_actor_critic(arch)
            actor.eval()
            g = graph if arch == "gnn" else None
            sampler = RolloutSampler(arch, actor, POC4_TLS, sigs_reg, lays, g, specs, rng_seed=42, deadline=1e18)
            greedy = GreedyPolicy(arch, actor, sigs_reg, lays, g, specs)
            for tls in POC4_TLS:
                a_s = sampler.chooser(tls)(sigs_reg[tls], 1840, [0, 2])
                a_g = greedy.chooser(tls)(sigs_reg[tls], 1840, [0, 2])
                self.assertIn(a_s, [0, 2])
                self.assertIn(a_g, [0, 2])
                eo = end_obs_item(arch, tls, sigs_reg, lays, meter, 1850, g, specs)
                self.assertTrue(all(np.isfinite(v).all() for v in eo.values()))
            self.assertEqual(len(sampler.traj["204820"]), 1)

        # Deterministic episode schedule identical across calls
        e1 = episode_spec([("20220811", 8), ("20220814", 17)], seed=42, idx=5)
        e2 = episode_spec([("20220811", 8), ("20220814", 17)], seed=42, idx=5)
        self.assertEqual(e1, e2)

    def test_traci_retry_recovers_transient_port_collision(self):
        class FatalTraCIError(Exception):
            pass

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 2:
                raise FatalTraCIError("Could not connect in 61 tries")
            return "ok"

        self.assertEqual(_run_with_traci_retry(flaky, max_attempts=3, jitter_s=0.0), "ok")
        self.assertEqual(calls["n"], 2)

        def non_transient():
            raise ValueError("real logic bug")

        with self.assertRaises(ValueError):
            _run_with_traci_retry(non_transient, max_attempts=3, jitter_s=0.0)


if __name__ == "__main__":
    unittest.main()
