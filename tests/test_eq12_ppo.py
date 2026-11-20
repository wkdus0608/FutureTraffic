"""EQ12P2(6단계 방법 2 공유 PPO): 보상 장부, 시간 제한 GAE, TUNE PPO와 같은 학습기, 학습 운전 = 신호 판단, 실행 동점 규칙, 판 순서, 거르기 목록."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import eq12_common as ec  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402
from test_eq12_common import FakeConn, FakeMeter  # noqa: E402


def _scale():
    rng = np.random.default_rng(1)
    return {"mean": rng.normal(size=pp.SIZE).astype(np.float32), "std": (0.5 + rng.random(pp.SIZE)).astype(np.float32)}


class Rewards(unittest.TestCase):
    def test_rewards_of(self):
        rng = np.random.default_rng(0)
        base, end = 100, 160
        cum = np.cumsum(rng.random(end - base + 1) * 7)
        times = [100, 107, 121, 150]
        r, gaps = pp.rewards_of(times, cum, base, end, 0.99, 1000.0)
        g1 = 0.99 ** 0.2
        for k, t in enumerate(times):
            nxt = times[k + 1] if k + 1 < len(times) else end
            want = -sum(g1 ** (s - t - 1) * (cum[s - base] - cum[s - 1 - base]) for s in range(t + 1, nxt + 1)) / 1000.0
            self.assertAlmostEqual(r[k], want, places=12)
            self.assertEqual(gaps[k], nxt - t)
        flat, _ = pp.rewards_of(times, cum, base, end, 1.0, 1000.0)
        self.assertAlmostEqual(flat.sum(), -(cum[-1] - cum[0]) / 1000.0, places=12)
        with self.assertRaises(ValueError):
            pp.rewards_of([100, 100], cum, base, end, 0.99, 1.0)
        with self.assertRaises(ValueError):
            pp.rewards_of([99], cum, base, end, 0.99, 1.0)

    def test_gae_time_limit(self):
        """끝 전이도 다음 값(판 끝 상태)으로 잇는다. 브루트 포스 합과 같다."""
        rng = np.random.default_rng(3)
        n = 7
        r, d, c, v, nv = rng.normal(size=n), rng.random(n), rng.random(n), rng.normal(size=n), rng.normal(size=n)
        adv = pp.gae(r, d, c, v, nv)
        delta = r + d * nv - v
        for k in range(n):
            want, f = 0.0, 1.0
            for j in range(k, n):
                want += f * delta[j]
                f *= c[j]
            self.assertAlmostEqual(adv[k], want, places=12)


class SameAsTune(unittest.TestCase):
    def test_learner_equals_tune_ppo(self):
        """같은 난수·눈금이면 행위자·평가자 초기값과 한 번 갱신한 뒤 값이 explore_tune.PPOLearner와 같다."""
        try:
            import explore_tune as t
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"explore_tune을 불러올 수 없음: {e}")
        import torch
        sc = _scale()
        mine = pp.Learner(42, sc, pp.PPO)
        tune = t.PPOLearner(42, pp.NETWORK, sc, pp.PPO)
        for a, b in ((mine.actor, tune.actor), (mine.critic, tune.critic)):
            sa, sb = a.state_dict(), b.state_dict()
            self.assertEqual(list(sa), list(sb))
            for k in sa:
                self.assertTrue(torch.equal(sa[k], sb[k]), k)
        rng = np.random.default_rng(5)
        n = 300
        obs = rng.normal(size=(n, pp.SIZE)).astype(np.float32)
        mask = rng.random((n, 4)) < 0.7
        mask[np.arange(n), rng.integers(0, 4, n)] = True
        mode = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        with torch.no_grad():
            lp = torch.log_softmax(mine.actor(torch.from_numpy(obs)).masked_fill(~torch.from_numpy(mask), float("-inf")), 1).numpy()
        batch = {"obs": obs, "mode": mode.astype(np.int64), "mask": mask, "log_prob": lp[np.arange(n), mode].astype(np.float64),
                 "advantages": rng.normal(size=n), "returns": rng.normal(size=n), "values": rng.normal(size=n)}
        a = mine.update(batch, True)
        b = tune.update(batch, True)
        self.assertEqual({k: a[k] for k in a}, {k: b[k] for k in a})
        for x, y in ((mine.actor, tune.actor), (mine.critic, tune.critic)):
            for k, v in x.state_dict().items():
                self.assertTrue(torch.equal(v, y.state_dict()[k]), k)


class Driving(unittest.TestCase):
    def test_sampler_only_at_choice_points(self):
        """학습 운전: 12곳 × 6,000초. 판단 기록 = 허용 2개 이상인 판단 시각(peek)과 같고, 행동은 허용 안, 로그 확률 = 행위자 값."""
        import torch
        sc = _scale()
        learner = pp.Learner(7, sc, pp.PPO)
        for tls in ec.TLS:
            lay = ec.Layout(tls)
            smp = pp.Sampler(learner.actor, 11, deadline=float("inf"))
            sig = ec.Signal(lay, 0, chooser=smp.chooser(tls), meter=FakeMeter(tls))
            conn = FakeConn(lay.greens[0])
            want = []
            for t in range(6000):
                opts = rd.peek(sig, t)
                if opts is not None and len(opts) >= 2:
                    want.append((t, sorted(opts)))
                sig.tick(conn, t)
            rows = smp.traj[tls]
            self.assertEqual([(r[0], sorted(np.flatnonzero(r[2]).tolist())) for r in rows], want, tls)
            self.assertGreater(len(rows), 50)
            for t, z, mask, a, lp in rows[:20]:
                self.assertTrue(mask[a])
                self.assertEqual(z.shape, (pp.SIZE,))
                self.assertEqual(z[ec.OBS_SIZE + ec.TLS.index(tls)], 1.0)
                with torch.no_grad():
                    s = learner.actor(torch.from_numpy(z).view(1, -1))[0].double().masked_fill(~torch.from_numpy(mask), float("-inf"))
                self.assertAlmostEqual(lp, float(torch.log_softmax(s, 0)[a]), places=9)
            self.assertIs(smp.sigs[tls], sig)
            e = pp.end_obs(sig, 6000)
            self.assertEqual(e.shape, (pp.SIZE,))

    def test_greedy_and_mark_roundtrip(self):
        """저장 판(npz) 왕복, numpy 점수 = 행위자, 실행은 허용 중 최고(같으면 지금 녹색, 그다음 작은 번호)."""
        import torch
        sc = _scale()
        learner = pp.Learner(9, sc, pp.PPO)
        with tempfile.TemporaryDirectory() as d:
            pp.save_mark(Path(d) / "e1", learner.actor, {"x": 1})
            w = pp.load_mark(Path(d) / "e1")
        z = np.random.default_rng(2).normal(size=(40, pp.SIZE)).astype(np.float32)
        with torch.no_grad():
            ref = learner.actor(torch.from_numpy(z)).numpy()
        np.testing.assert_allclose(pp.scores(w, z), ref, rtol=1e-5, atol=1e-6)
        from eq12_imit import pick
        self.assertEqual(pick(np.array([1.0, 3.0, 3.0, 0.0]), [0, 1, 2], 2), 2)
        self.assertEqual(pick(np.array([1.0, 3.0, 3.0, 0.0]), [0, 1, 2], 0), 1)

    def test_absorb_smoke(self):
        """가짜 판 두 개: 첫 갱신은 평가자만, 다음은 행위자도. 값이 유한하다."""
        sc = _scale()
        rng = np.random.default_rng(4)
        learner = pp.Learner(3, sc, {**pp.PPO, "critic_warmup_updates": 1})
        res = []
        for _ in range(2):
            traj = {}
            for x in ec.TLS[:5]:
                n = int(rng.integers(5, 40))
                mask = np.ones((n, 4), bool)
                traj[x] = {"obs": rng.normal(size=(n, pp.SIZE)).astype(np.float32), "mask": mask, "act": rng.integers(0, 4, n), "logp": np.full(n, np.log(0.25)),
                           "rew": -rng.random(n), "gap": rng.integers(5, 30, n).astype(float), "end": rng.normal(size=pp.SIZE).astype(np.float32)}
            res.append({"traj": traj})
        a = learner.absorb(res)
        b = learner.absorb(res)
        self.assertTrue(a["warmup"] and not a["actor_updated"])
        self.assertTrue(b["actor_updated"] and np.isfinite(b["approx_kl"]) and np.isfinite(b["value_loss"]))


class Plans(unittest.TestCase):
    def test_schedule(self):
        cfg = pp.config()
        wins = {w["sid"]: w for w in cfg["data"]["windows"]}
        eps = [pp.episode_of(cfg, 42, i) for i in range(cfg["training"]["episodes"])]
        self.assertEqual(eps, [pp.episode_of(cfg, 42, i) for i in range(cfg["training"]["episodes"])])
        for p in range(5):
            self.assertEqual(sorted(e["sid"] for e in eps if e["pass"] == p), sorted(wins))
        self.assertTrue(all(e["seed"] == wins[e["sid"]]["seed"] for e in eps if e["pass"] == 0))
        self.assertTrue(any(e["seed"] != wins[e["sid"]]["seed"] for e in eps if e["pass"] == 1))
        self.assertNotEqual([e["sid"] for e in eps[:20]], [pp.episode_of(cfg, 43, i)["sid"] for i in range(20)])
        self.assertTrue(set(cfg["screen"]["windows"][0][0:1]).isdisjoint({w["date"] for w in cfg["data"]["windows"]}))

    def test_screen_jobs_and_shards(self):
        cfg = pp.config()
        jobs = pp.screen_jobs(cfg, Path("/o"), Path("/w"))
        self.assertEqual(len(jobs), 9 * 46 * 3)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        self.assertTrue(all(len(j["name"].split("_")) == 4 for j in jobs))
        got = [c for s in range(pp.SHARDS) for c in pp.shard_candidates(cfg, s)]
        self.assertEqual(sorted(got), sorted(pp.candidates(cfg)))
        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(cfg["ppo"], pp.PPO)


if __name__ == "__main__":
    unittest.main()
