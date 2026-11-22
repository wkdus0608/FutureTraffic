"""EQ12P2X(방법 2 이어 학습): 체크포인트 넘겨받기(신원만 바뀌고 학습기 상태는 그대로), 이어지는 판 순서, 거르기 목록."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_ppo as pp  # noqa: E402
import eq12_ppo_more as px  # noqa: E402


class Adopt(unittest.TestCase):
    def test_adopt_keeps_learner(self):
        import torch
        p2c = pp.config()
        with tempfile.TemporaryDirectory() as d:
            p2, out = Path(d) / "p2", Path(d) / "p2x"
            src = p2 / "train" / "seed_42"
            src.mkdir(parents=True)
            learner = pp.Learner(42, pp.scale_of(p2c), p2c["ppo"])
            learner.updates = 189
            state = {"episodes": 1500, "decisions": 7, "discarded": [], "history": [{"episode": 0}], "log": [], "saved_marks": [500, 1000, 1500], "seconds": 1.0}
            pp.save_checkpoint(src, learner, state, px.identity_of(p2c, 42, 1500, [500, 1000, 1500]))
            meta = json.loads((src / "checkpoint.json").read_text())
            cfg = {"p2_checkpoints": {"42": {"sha256": meta["sha256"], "episodes": 1500}}}
            got = px.adopt(42, p2, out, cfg)
            self.assertTrue(got["adopted"])
            self.assertEqual(got["updates"], 189)
            self.assertFalse(px.adopt(42, p2, out, cfg)["adopted"])          # 두 번째는 그대로 둔다
            new_identity = px.identity_of(p2c, 42, px.BUDGET, px.MARKS)
            make = lambda: pp.Learner(42, pp.scale_of(p2c), p2c["ppo"])  # noqa: E731
            loaded, st = pp.load_checkpoint(out / "train" / "seed_42", 42, new_identity, make)
            self.assertEqual(st["episodes"], 1500)
            self.assertEqual(loaded.updates, 189)
            for k, v in learner.actor.state_dict().items():
                self.assertTrue(torch.equal(v, loaded.actor.state_dict()[k]), k)
            with self.assertRaises(ValueError):                              # 옛 신원으로는 못 읽는다
                pp.load_checkpoint(out / "train" / "seed_42", 42, px.identity_of(p2c, 42, 1500, [500, 1000, 1500]), make)
            cfg_bad = {"p2_checkpoints": {"42": {"sha256": "0" * 64, "episodes": 1500}}}
            with self.assertRaises(SystemExit):
                px.adopt(42, p2, Path(d) / "other", cfg_bad)


class Plans(unittest.TestCase):
    def test_schedule_continues(self):
        p2c = pp.config()
        wins = {w["sid"] for w in p2c["data"]["windows"]}
        eps = [pp.episode_of(p2c, 43, i) for i in range(px.START, px.BUDGET)]
        for p in range(6, 11):
            self.assertEqual(sorted(e["sid"] for e in eps if e["pass"] == p), sorted(wins))
        self.assertEqual(eps[0], pp.episode_of(p2c, 43, 1500))

    def test_screen_jobs(self):
        jobs = px.screen_jobs(Path("/o"), Path("/w"))
        self.assertEqual(len(jobs), 9 * 46 * 3)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        self.assertTrue(all(len(j["name"].split("_")) == 4 for j in jobs))
        got = [c for s in range(px.SHARDS) for c in px.shard_candidates(s)]
        self.assertEqual(sorted(got), sorted(px.candidates()))
        self.assertEqual(len(got), len(set(got)))
        self.assertTrue(np.all([j["mark"] in px.MARKS for j in jobs]))


if __name__ == "__main__":
    unittest.main()
