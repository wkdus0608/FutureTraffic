"""[추가 탐색] TUNE2 검사 — SUMO 실행 없음."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_tune as t  # noqa: E402
import explore_tune2 as t2  # noqa: E402
import explore_tune2_package as pkg  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_tune import FakePool, any_situation, bandit_worker  # noqa: E402

w.configure()
CFG = t2.config()
T1 = t.config()
SCALE = {"mean": [0.0] * t.INPUT_SIZE, "std": [1.0] * t.INPUT_SIZE}


class ConfigTest(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(sorted(CFG["cells"]), sorted(["PPO_lr1e-4", "PPO_lr1e-3", "PPO_b256", "PPO_ep4", "PPO_long"]))
        self.assertEqual(CFG["cells"], t2.cells())
        base = T1["cells"]["PPO_64"]
        for name, spec in CFG["cells"].items():
            self.assertEqual(spec["algo"], "PPO")
            self.assertEqual(spec["network"], [64, 64])
            diff = {k for k in spec["settings"] if spec["settings"][k] != base["settings"][k]}
            self.assertEqual(diff, set(t2.CHANGES.get(name, {})), name)
        self.assertEqual(t2.run_training(CFG, "PPO_long")["episodes"], 1800)
        self.assertEqual(t2.run_training(CFG, "PPO_ep4"), T1["training"])

    def test_same_situations_and_scale_as_tune1(self):
        for key in ("situations_screen", "curve_situations", "input", "dates", "n5", "training"):
            self.assertEqual(CFG[key], T1[key], key)

    def test_long_budget_and_marks(self):
        self.assertEqual(t2.LONG_TRAINING["episodes"] % CFG["cells"]["PPO_long"]["settings"]["episodes_per_update"], 0)
        self.assertEqual(t2.LONG_TRAINING["marks"], sorted(t2.LONG_TRAINING["marks"]))
        self.assertTrue(T1["training"]["episodes"] < t2.LONG_TRAINING["marks"][0] and t2.LONG_TRAINING["marks"][-1] < t2.LONG_TRAINING["episodes"])
        self.assertEqual(CFG["cells"]["PPO_long"]["sample_as"], "PPO_64")


class AdoptTest(unittest.TestCase):
    """TUNE1 600판 체크포인트에서 이어 간 학습 = 처음부터 한 번에 간 학습."""

    def small(self, tmp):
        over = {"episodes_per_update": 2, "critic_warmup_updates": 1, "n_epochs": 2}
        t1 = {**T1, "input": {**T1["input"], **SCALE}, "cells": {"PPO_64": {**T1["cells"]["PPO_64"], "settings": {**T1["cells"]["PPO_64"]["settings"], **over}}}, "training": {**T1["training"], "episodes": 4, "marks": []}}
        cfg = {**CFG, "input": t1["input"], "training": t1["training"], "cells": {"PPO_long": {**t1["cells"]["PPO_64"], "training": {"episodes": 8, "marks": [6]}, "sample_as": "PPO_64"}}}
        return t1, cfg

    def test_continuation_equals_one_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t1, cfg = self.small(d)
            run = lambda cfg_, cell, out, training=None: t.train(cell, 42, out, d / "w", cfg_, executor=FakePool(), worker=bandit_worker, training=training, situation_of=any_situation)  # noqa: E731
            run(t1, "PPO_64", d / "tune1" / "PPO_64" / "train")
            seed_dir = d / "tune1" / "PPO_64" / "train" / "seed_42"
            frozen = {"42": {"checkpoint_sha256": w.read(seed_dir / "checkpoint.json")["sha256"]}}
            record = t2.adopt(42, d / "tune1", d / "tune2" / "PPO_long" / "train" / "seed_42", cfg, t1, frozen=frozen)
            self.assertEqual(record["episodes"], 4)
            status = run(cfg, "PPO_long", d / "tune2" / "PPO_long" / "train", cfg["cells"]["PPO_long"]["training"])
            self.assertTrue(status["finished"])
            run(t1, "PPO_64", d / "whole", {"episodes": 8, "marks": []})   # 같은 PPO_64를 처음부터 8판
            a = t.load_net(d / "tune2" / "PPO_long" / "train" / "seed_42" / "final").state_dict()
            b = t.load_net(d / "whole" / "seed_42" / "final").state_dict()
            for x, y in zip(a.values(), b.values()):
                self.assertTrue(torch.equal(x, y))
            self.assertTrue((d / "tune2" / "PPO_long" / "train" / "seed_42" / "marks" / "e6" / "manifest.json").exists())

    def test_refuses_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t1, cfg = self.small(d)
            t.train("PPO_64", 42, d / "tune1" / "PPO_64" / "train", d / "w", t1, executor=FakePool(), worker=bandit_worker, situation_of=any_situation)
            with self.assertRaises(ValueError):
                t2.adopt(42, d / "tune1", d / "x" / "seed_42", cfg, t1, frozen={"42": {"checkpoint_sha256": "0" * 64}})
            seed_dir = d / "tune1" / "PPO_64" / "train" / "seed_42"
            frozen = {"42": {"checkpoint_sha256": w.read(seed_dir / "checkpoint.json")["sha256"]}}
            other = {**t1, "training": {**t1["training"], "episodes": 5}}
            with self.assertRaises(ValueError):
                t2.adopt(42, d / "tune1", d / "y" / "seed_42", cfg, other, frozen=frozen)


class RuleTest(unittest.TestCase):
    def gain(self, s, low):
        return {"gain_s": s, "t95": [low, s + 0.1], "n": 84, "positive": 50}

    def test_better(self):
        rules = CFG["rules"]
        self.assertTrue(t2.better(self.gain(0.3, 0.01), [1, 1, -1], rules))
        self.assertFalse(t2.better(self.gain(0.29, 0.01), [1, 1, 1], rules))
        self.assertFalse(t2.better(self.gain(0.5, -0.1), [1, 1, 1], rules))
        self.assertFalse(t2.better(self.gain(0.5, 0.1), [1, -1, -1], rules))

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            report = t2.collect_report(Path(d), Path(d), Path(d), CFG)
            self.assertEqual(report["status"], "incomplete")
            self.assertIn("아직", t2.render(report))


class CheckRuleTest(unittest.TestCase):
    def test_only_collision_discards_pass(self):
        import explore_tune2_check as c
        train = {"finished": True, "episodes": 4, "decisions": 337, "discarded": 1}
        self.assertTrue(c.relaxed_train_ok(train, ["확인 안 된 충돌"]))
        self.assertFalse(c.relaxed_train_ok(train, ["시간 초과: x"]))
        self.assertFalse(c.relaxed_train_ok(train, []))
        self.assertFalse(c.relaxed_train_ok({**train, "discarded": 4}, ["확인 안 된 충돌"] * 4))
        self.assertFalse(c.relaxed_train_ok({**train, "finished": False}, ["확인 안 된 충돌"]))
        self.assertTrue(c.relaxed_train_ok({**train, "discarded": 0}, []))

    def test_overall_needs_every_other_check(self):
        import explore_tune2_check as c
        good = {"train_ok": True, "eval_ok": True, "same_as_greedy": True, "planner_calls": 0, "n5_error": None, "same_as_mac": True}
        self.assertTrue(c.overall_ok(good))
        for key, bad in (("eval_ok", False), ("same_as_greedy", False), ("planner_calls", 1), ("n5_error", "x"), ("same_as_mac", False)):
            self.assertFalse(c.overall_ok({**good, key: bad}), key)

    def test_check_cell_uses_the_wrapper(self):
        text = "".join("".join(c["source"]) for c in pkg.notebook("PPO_lr1e-4")["cells"])
        self.assertIn("src/explore_tune2_check.py", text)


class PackageTest(unittest.TestCase):
    def test_notebooks(self):
        self.assertEqual(set(pkg.NOTEBOOKS), {*CFG["cells"], "judge"})
        for name in pkg.NOTEBOOKS:
            nb = pkg.notebook(name)
            self.assertEqual(nb["metadata"]["colab"]["machine_shape"], "hm")
            text = "".join("".join(c["source"]) for c in nb["cells"])
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), name, "exec")
            self.assertIn("FutureTraffic_TUNE2.zip", text)
            self.assertIn('"discover"', text)


if __name__ == "__main__":
    unittest.main()
