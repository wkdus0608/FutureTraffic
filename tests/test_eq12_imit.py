"""EQ12IM: 판 목록(거르기 2일 × 고정·선생님·학생 3), numpy 앞 계산 = torch, 허용 안에서만 고르기·동점 규칙, 학습이 배우는지."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402


class Jobs(unittest.TestCase):
    def test_counts(self):
        cfg = im.config()
        j = im.jobs(cfg, Path("/tmp/o"), Path("/tmp/w"))
        self.assertEqual(len(j), 46 * 5)
        self.assertEqual(len({x["name"] for x in j}), 230)
        self.assertEqual(sum(x["policy"] == "im" for x in j), 138)
        self.assertEqual({x["date"] for x in j}, {"20220820", "20220823"})
        self.assertEqual(len(cfg["data"]["files_sha256"]), 253)


class Forward(unittest.TestCase):
    def test_numpy_equals_torch(self):
        import torch
        import torch.nn as tnn
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, ec.OBS_SIZE)).astype(np.float32)
        y = rng.integers(0, 4, 200)
        mask = np.ones((200, 4), bool)
        st = {**im.TRAINING, "epochs": 1}
        w = im.fit(x, y, mask, 42, st)
        net = tnn.Sequential(tnn.Linear(ec.OBS_SIZE, 64), tnn.ReLU(), tnn.Linear(64, 64), tnn.ReLU(), tnn.Linear(64, 4))
        with torch.no_grad():
            for k, m in enumerate([m for m in net if isinstance(m, tnn.Linear)], 1):
                m.weight.copy_(torch.from_numpy(w[f"w{k}"]))
                m.bias.copy_(torch.from_numpy(w[f"b{k}"]))
            want = net(torch.from_numpy((x - w["mean"]) / w["std"])).numpy()
        np.testing.assert_allclose(im.scores(w, x), want, rtol=1e-5, atol=1e-5)

    def test_pick(self):
        self.assertEqual(im.pick(np.array([5.0, 9.0, 1.0, 2.0]), [0, 2, 3], 2), 0)
        self.assertEqual(im.pick(np.array([1.0, 1.0, 1.0, 0.0]), [0, 1, 2], 1), 1)      # 동점: 지금 녹색
        self.assertEqual(im.pick(np.array([1.0, 1.0, 1.0, 0.0]), [1, 2], 0), 1)         # 동점: 작은 번호
        with self.assertRaises(ValueError):
            im.pick(np.array([np.nan, 0, 0, 0]), [0, 1], 0)

    def test_learns_masked_rule(self):
        """허용 안에서 가장 큰 칸 번호를 고르는 규칙을 배운다(입력에 허용 표시가 있을 때)."""
        rng = np.random.default_rng(1)
        n = 3000
        mask = rng.random((n, 4)) < 0.6
        mask[mask.sum(1) < 2, :2] = True
        x = np.zeros((n, ec.OBS_SIZE), np.float32)
        x[:, 48 + 1::3][:, :4] = mask
        y = np.array([max(np.flatnonzero(m)) for m in mask])
        w = im.fit(x, y, mask, 42, {**im.TRAINING, "epochs": 5})
        self.assertGreater(im.agreement(w, {"x": x, "y": y, "mask": mask}), 0.95)

    def test_cur_cells(self):
        x = np.zeros((4, ec.OBS_SIZE), np.float32)
        for g in range(4):
            x[g, 48 + 3 * g] = 1.0
        np.testing.assert_array_equal(im._cur_of({"x": x}), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
