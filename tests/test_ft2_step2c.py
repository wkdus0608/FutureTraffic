"""Unit tests for Phase 2 Step 2-C (Warm-Start Fine-Tuning, Cosine LR, train_peak, Tail Selection, Comparator)."""
from __future__ import annotations

import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
from ft2.features import PHASE_DIM  # noqa: E402
from ft2.graph import EDGE_DIM, MAX_NEIGHBORS  # noqa: E402
from ft2.ppo import (  # noqa: E402
    DEFAULT_PPO,
    Ft2Learner,
    _planned_update_count,
    load_mark,
    save_mark,
    select_and_confirm_best_mark,
)
from ft2.splits import (  # noqa: E402
    DEV_EVAL_DATES,
    LOCKED_TEST_DATES,
    SCREEN_DATES,
    TRAIN_DATES,
    TRAIN_WEEKDAYS,
    assert_no_test_leakage,
    split_windows,
)
from ft2.step2c_compare import compare_step2c  # noqa: E402


class TrainPeakSplitTest(unittest.TestCase):
    def test_train_peak_unique_leak_free_and_morning_enriched(self):
        wins = split_windows("train_peak")
        self.assertEqual(len(wins), 98)
        self.assertEqual(len(wins), len(set(wins)))  # 0 duplicate (date, hour) pairs
        dates = {d for d, _ in wins}
        self.assertEqual(dates, set(TRAIN_DATES))
        self.assertFalse(dates & set(LOCKED_TEST_DATES))
        self.assertFalse(dates & set(DEV_EVAL_DATES))
        self.assertFalse(dates & set(SCREEN_DATES))
        assert_no_test_leakage(dates)

        wk_morning = [w for w in wins if w[0] in TRAIN_WEEKDAYS and w[1] in (7, 8, 9)]
        self.assertEqual(len(wk_morning), 24)
        self.assertGreater(len(wk_morning) / len(wins), 0.24)


class FineTuneStabilizationTest(unittest.TestCase):
    def _fake_gnn_result(self, n: int = 32) -> dict:
        rng = np.random.default_rng(11)
        obs = {
            "self_cards": rng.normal(size=(n, 4, PHASE_DIM)).astype(np.float32),
            "nbr_cards": rng.normal(size=(n, MAX_NEIGHBORS, 4, PHASE_DIM)).astype(np.float32),
            "nbr_mask": rng.random(size=(n, MAX_NEIGHBORS)) > 0.4,
            "nbr_edge": rng.normal(size=(n, MAX_NEIGHBORS, EDGE_DIM)).astype(np.float32),
            "phase_to_nbr": (rng.random(size=(n, 4, MAX_NEIGHBORS, 2)) > 0.5).astype(np.float32),
        }
        end = {k: v[0].copy() for k, v in obs.items()}
        return {
            "traj": {
                "204820": {
                    "obs": obs,
                    "end": end,
                    "act": rng.integers(0, 4, size=n, dtype=np.int64),
                    "mask": np.ones((n, 4), dtype=bool),
                    "logp": np.full((n,), -math.log(4.0), dtype=np.float64),
                    "rew": rng.normal(loc=-0.5, scale=0.2, size=n).astype(np.float64),
                    "gap": np.full((n,), 5.0, dtype=np.float64),
                }
            }
        }

    def test_warmup_preserves_pretrained_actor_and_cosine_decays_deterministically(self):
        self.assertEqual(_planned_update_count(120, 8, [48, 88, 120]), 15)
        self.assertEqual(_planned_update_count(250, 8, [50, 100, 150, 200, 250]), 35)

        settings = {
            **DEFAULT_PPO,
            "critic_warmup_updates": 2,
            "actor_lr": 1e-4,
            "critic_lr": 3e-4,
            "lr_schedule": "cosine",
            "min_lr_ratio": 0.15,
            "total_updates": 6,  # 2 warmup + 4 actor updates
            "n_epochs": 2,
            "batch_size": 16,
            "target_kl": 0.05,
        }
        learner = Ft2Learner("gnn", seed=42, settings=settings)
        orig_actor = {k: v.clone() for k, v in learner.actor.state_dict().items()}
        res = [self._fake_gnn_result(32)]

        # Updates 0, 1: warmup -> actor weights MUST remain bit-for-bit identical!
        for _ in range(2):
            info = learner.absorb(res, ("204820",))
            self.assertTrue(info["warmup"])
            self.assertFalse(info["actor_updated"])
            self.assertAlmostEqual(info["critic_lr"], 3e-4, places=10)
            for k, v in learner.actor.state_dict().items():
                self.assertTrue(torch.equal(orig_actor[k], v), f"Actor param {k} mutated during critic warmup!")

        # Updates 2..5 (4 actor updates): actor_lr should decay from 1e-4 down to 1.5e-5
        lrs = []
        for _ in range(4):
            info = learner.absorb(res, ("204820",))
            self.assertFalse(info["warmup"])
            self.assertTrue(info["actor_updated"])
            lrs.append(info["actor_lr"])

        self.assertAlmostEqual(lrs[0], 1e-4, places=9)
        self.assertAlmostEqual(lrs[-1], 1e-4 * 0.15, places=9)
        self.assertTrue(all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1)))
        # Actor parameters must have updated after actor steps
        changed = any(not torch.equal(orig_actor[k], v) for k, v in learner.actor.state_dict().items())
        self.assertTrue(changed)

        # Checkpoint payload / restore continuity
        payload = learner.payload()
        learner2 = Ft2Learner("gnn", seed=99, settings=settings)
        learner2.restore(payload)
        self.assertEqual(learner2.updates, learner.updates)
        for k, v in learner.actor.state_dict().items():
            self.assertTrue(torch.equal(v, learner2.actor.state_dict()[k]))

    def test_tail_weighted_mark_selection_avoids_peak_spike(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "run"
            for m in (48, 88, 120):
                learner = Ft2Learner("gnn", seed=42, settings=DEFAULT_PPO)
                save_mark(tdir / "marks" / f"e{m}", learner.actor, {"arch": "gnn", "hidden_dim": 64, "num_heads": 4, "episodes": m})
            actor_loaded, man = load_mark(tdir / "marks" / "e48")
            self.assertEqual(man["arch"], "gnn")
            self.assertIsNotNone(actor_loaded)

            # Mark 88 has slightly better average (73.05) but terrible tail (89.50);
            # Mark 120 has tiny +0.15s average (73.20) but safe tail (82.50).
            fake_scores = {
                "e48": {"network_vw_delay_s": 74.0, "network_worst10pct_s": 84.0, "corridor_vw_delay_s": 35.0, "corridor_worst10pct_s": 42.0, "per_tls_vw_s": {}},
                "e88": {"network_vw_delay_s": 73.05, "network_worst10pct_s": 89.5, "corridor_vw_delay_s": 34.5, "corridor_worst10pct_s": 45.0, "per_tls_vw_s": {}},
                "e120": {"network_vw_delay_s": 73.20, "network_worst10pct_s": 82.5, "corridor_vw_delay_s": 34.6, "corridor_worst10pct_s": 41.0, "per_tls_vw_s": {}},
            }

            def _fake_eval(**kwargs):
                return dict(fake_scores[Path(kwargs["mark_dir"]).name])

            with mock.patch("ft2.ppo.eval_policy", side_effect=_fake_eval):
                dec_zero = select_and_confirm_best_mark(tdir, tuple(ec.TLS), "poc_screen", root / "w0", marks=[48, 88, 120], confirm_seeds=[42], tail_weight=0.0)
                self.assertEqual(dec_zero["best_mark"], 88)
                dec_tail = select_and_confirm_best_mark(tdir, tuple(ec.TLS), "poc_screen", root / "w1", marks=[48, 88, 120], confirm_seeds=[42], tail_weight=0.25)
                self.assertEqual(dec_tail["best_mark"], 120)
                self.assertEqual(dec_tail["tail_weight"], 0.25)


class Step2CCompareTest(unittest.TestCase):
    def test_step2c_compare_full_matrix_and_peak_table(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1, s2a, s2b, s2c = root / "ft2_step1", root / "ft2_step2a", root / "ft2_step2b", root / "ft2_step2c"

            def _mk_runs(folder: Path, offpeak_d: float, peak_d: float, s20_peak: float, p1: int = 10, sh_ext: int = 0):
                rd = folder / "runs"
                rd.mkdir(parents=True, exist_ok=True)
                for date, hour, d_net, s20 in [("20220813", 12, offpeak_d, 30.0), ("20220928", 8, peak_d, s20_peak)]:
                    obj = {
                        "date": date,
                        "hour": hour,
                        "seed": 42,
                        "network": {"mean_delay_s": d_net, "vehicles": 10000},
                        "places": {
                            x: {"total_delay_s": (s20 if x == "204820" else 27.0) * 1000.0, "mean_delay_s": (s20 if x == "204820" else 27.0), "vehicles": 1000}
                            for x in ec.TLS
                        },
                        "place_collisions": {x: 0 for x in ec.TLS},
                        "signals": {
                            x: {"min_green_violations": 0, "ped_infeasible": 0, "shield_ext_s": sh_ext if x == "204920" else 0}
                            for x in ec.TLS
                        },
                        "pet": {
                            x: {"transitions": 100, "blocked": 0, "pet_lt_0": 0, "pet_lt_1": p1 if x == "204920" else 0, "pet_min": 0.6}
                            for x in ec.TLS
                        },
                    }
                    (rd / f"{date}_{hour:02d}_run_42.json.gz").write_bytes(gzip.compress(json.dumps(obj).encode()))

            # 4-TLS zero-shot 3 seeds
            _mk_runs(s2a / "gnn_zero12_dev_eval", 71.0, 90.0, 44.0, p1=20)
            _mk_runs(s2b / "gnn_poc4_all_s43/eval12_dev_eval", 70.5, 92.0, 46.0, p1=18)
            _mk_runs(s2b / "gnn_poc4_all_s44/eval12_dev_eval", 71.2, 90.5, 43.0, p1=19)
            # Raw vs Stabilized 12-TLS scratch (3 seeds + shield)
            _mk_runs(s2b / "gnn_all12_250_s42/eval12_dev_eval", 69.0, 110.0, 110.0, p1=15)
            for s, op, pk in [(42, 67.5, 86.5), (43, 67.8, 87.0), (44, 67.6, 86.8)]:
                _mk_runs(s2c / f"gnn_scratch12_stab_250_s{s}/eval12_dev_eval", op, pk, 43.0, p1=14)
                _mk_runs(s2c / f"gnn_scratch12_stab_250_s{s}/eval12_shield_dev_eval", op + 0.03, pk - 0.1, 43.0, p1=9, sh_ext=25)
            # 3-seed FT12 unshielded & shielded
            for s, op, pk in [(42, 68.8, 88.0), (43, 68.9, 88.5), (44, 69.1, 88.2)]:
                _mk_runs(s2c / f"gnn_ft12_120_s{s}/eval12_dev_eval", op, pk, 41.0, p1=16)
                _mk_runs(s2c / f"gnn_ft12_120_s{s}/eval12_shield_dev_eval", op + 0.05, pk - 0.1, 41.0, p1=10, sh_ext=30)

            rep, md = compare_step2c(s2c, step2b_root=s2b, step2a_root=s2a, step1_root=s1, split="dev_eval")
            self.assertEqual(rep["summaries"]["ft12"]["n_seeds"], 3)
            self.assertEqual(rep["summaries"]["ft12_shield"]["n_seeds"], 3)
            self.assertEqual(rep["summaries"]["scratch12_stab"]["n_seeds"], 3)
            self.assertEqual(rep["summaries"]["scratch12_stab_shield"]["n_seeds"], 3)
            self.assertEqual(rep["summaries"]["ft12_shield"]["ped_infeasible_total"], 0)
            self.assertEqual(rep["summaries"]["scratch12_stab_shield"]["ped_infeasible_total"], 0)
            self.assertLess(rep["summaries"]["scratch12_stab"]["network_vw_mean_s"], rep["summaries"]["ft12"]["network_vw_mean_s"])
            self.assertLess(rep["summaries"]["ft12"]["network_vw_mean_s"], rep["summaries"]["poc4_zero12"]["network_vw_mean_s"])
            self.assertLess(rep["summaries"]["ft12"]["peak_0928_08_mean_s"], rep["scratch12_raw"]["42"]["peak_0928_08"]["mean_s"])
            self.assertLess(rep["summaries"]["scratch12_stab_shield"]["pet_lt_1_mean"], rep["summaries"]["scratch12_stab"]["pet_lt_1_mean"])
            self.assertIn("ft12_s42_vs_scratch12_stab_s42", rep["pairwise"])
            self.assertIn("scratch12_stab_vs_ft12_multiseed", rep["pairwise"])
            self.assertIn("scratch12_stab_shield_vs_unshielded_multiseed", rep["pairwise"])
            self.assertIn("12곳 안정화 GNN 250판 평균", md)
            self.assertIn("12곳 안정화 GNN 250판 + 보행-안전 쉴드 평균", md)


if __name__ == "__main__":
    unittest.main()
