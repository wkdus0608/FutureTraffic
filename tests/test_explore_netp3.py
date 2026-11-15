"""[추가 탐색] NETP3 검사 — SUMO 실행 없음(지도 파일만 읽음)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_netp1 as p1  # noqa: E402
import explore_netp3 as m  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_tune as t  # noqa: E402
import explore_weight as w  # noqa: E402
from focused_data import TARGET_TLS  # noqa: E402

w.configure()
CFG = m.config()
SCALE = {k: CFG["input"][k] for k in ("mean", "std")}


class DualTest(unittest.TestCase):
    def test_sizes_and_bytes_round_trip(self):
        learner = m.DualPPO(42, [16, 16], SCALE, dict(t.PPO))
        self.assertEqual(len(SCALE["mean"]["seok"]), m.SEOK_SIZE)
        self.assertEqual(len(SCALE["mean"]["neigh"]), c2.INPUT_SIZE + 11)
        again = m.dual_from_bytes(t.net_bytes(learner.net), [16, 16])
        xs, xn = torch.randn(3, m.SEOK_SIZE), torch.randn(3, c2.INPUT_SIZE + 11)
        self.assertTrue(torch.allclose(again.seok(xs), learner.seok.actor(xs)))
        self.assertTrue(torch.allclose(again.neigh(xn), learner.neigh.actor(xn)))
        self.assertEqual(tuple(again.seok(xs).shape), (3, 4))
        self.assertEqual(tuple(again.neigh(xn).shape), (3, c2.K))

    def test_absorb_both(self):
        learner = m.DualPPO(42, [16, 16], SCALE, {**t.PPO, "critic_warmup_updates": 0, "n_epochs": 1})
        rng = np.random.default_rng(0)

        def line(size, k, mask, cost):
            return {"choices": [{"step": s, "observation": rng.normal(size=size).astype(np.float32), "mode": 0, "mask": mask, "log_prob": float(np.log(1 / mask.sum()))} for s in (0, 3, 7)],
                    "rewards": [-cost] * 10}
        seok = line(m.SEOK_SIZE, 4, np.array([True, True, False, True]), 0.2)
        neigh = [line(c2.INPUT_SIZE + 11, c2.K, np.array([True, True, True, False, True]), 0.1) for _ in range(2)]
        info = learner.absorb([{"seok": seok, "agents": neigh}, {"seok": {"choices": [], "rewards": []}, "agents": neigh[:1]}])
        self.assertEqual(info["seok"]["decisions"], 3)
        self.assertEqual(info["neigh"]["decisions"], 9)
        p = learner.payload()
        other = m.DualPPO(43, [16, 16], SCALE, dict(t.PPO))
        other.restore(p)
        x = torch.randn(2, m.SEOK_SIZE)
        self.assertTrue(torch.allclose(other.seok.actor(x), learner.seok.actor(x)))


class ConfigTest(unittest.TestCase):
    def test_targets_and_zones(self):
        self.assertEqual(len(CFG["targets"]), 11)
        self.assertNotIn(TARGET_TLS, CFG["targets"])
        self.assertTrue(p1.in_zone(TARGET_TLS) and p1.out_zone(TARGET_TLS))
        self.assertFalse(set(p1.in_zone(TARGET_TLS)) & set(p1.out_zone(TARGET_TLS)))
        self.assertEqual(CFG["training"]["episodes"], 1500)


class NotebookTest(unittest.TestCase):
    def test_notebooks(self):
        import explore_netp3_package as p
        for name in p.NOTEBOOKS:
            nb = p.notebook(name)
            code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            for i, text in enumerate(code):
                compile(text, f"{name}[{i}]", "exec")
            self.assertIn("test_explore_netp3.py", "\n".join(code))


if __name__ == "__main__":
    unittest.main()
