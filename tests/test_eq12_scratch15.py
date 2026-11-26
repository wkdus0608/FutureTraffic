"""EQ12S15 검사 — SUMO 실행 없음(설정·판 목록·조각 나눔·판정 말·가짜 판으로 요약)."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_new13 as n13  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_scratch15 as s15  # noqa: E402
import eq12_unseen as un  # noqa: E402

TLS15 = [*ec.TLS, *n13.NEW] if len(ec.TLS) == 12 else list(ec.TLS)


class ConfigTest(unittest.TestCase):
    def test_jobs(self):
        cfg = s15.config()
        uc = un.config()
        for k in ("ppo", "scale", "network", "reward_scale"):
            self.assertEqual(cfg[k], uc[k])
        self.assertEqual(cfg["tls"], n13.NEW)
        self.assertEqual(cfg["judge"]["windows"], n13.config()["judge"]["windows"])
        jobs = s15.eval_jobs(cfg, Path("/tmp"), Path("/tmp"))
        per = 46 * (len(cfg["marks"]) - 1) + 46 * len(cfg["judge"]["seeds"])
        self.assertEqual(len(jobs), 2 * per)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        for j in jobs:
            self.assertEqual(len(j["name"].split("_")), 4)
            extra = j["mark"] == 600 and j["seed"] != 42
            self.assertEqual(j["shard"], s15.SEEDS.index(j["train_seed"]) if extra else 2)
            if extra:
                self.assertEqual(s15.shard_role(j["shard"])[1], j["train_seed"])            # 학습한 조각이 자기 신경망 600판 추가 난수를 돈다
        self.assertEqual(s15.SHARDS, 3)
        self.assertEqual({k: sum(j["shard"] == k for j in jobs) for k in range(3)}, {0: 92, 1: 92, 2: 552})
        self.assertEqual([s15.shard_role(k) for k in range(3)], [("train", 42), ("train", 43), ("eval", None)])
        with self.assertRaises(ValueError):
            s15.shard_role(3)


def g(gain, lo, hi):
    return {"gain_s": gain, "t95": [lo, hi]}


class WordTest(unittest.TestCase):
    def test_sweet_spot(self):
        marks = [100, 200, 300, 400, 500, 600]
        fix = {m: g(5, 1, 9) for m in marks}
        fix[100] = g(-3, -6, 0.0)                                         # 100판은 고정을 못 넘음
        gap = {100: g(8, 5, 11), 200: g(2.0, 0.5, 3.5), 300: g(0.6, -0.3, 1.5), 400: g(0.2, -0.5, 0.9), 500: g(0.1, -0.4, 0.6), 600: None}
        sp = s15.sweet_spot(marks, fix, gap)
        self.assertEqual(sp["mark"], 300)
        self.assertFalse(sp["still_improving"])
        gap[300] = g(1.2, -0.2, 2.6)                                      # 점추정이 1초를 넘으면 600판 수준이 아님
        self.assertEqual(s15.sweet_spot(marks, fix, gap)["mark"], 400)
        gap[500] = g(0.8, 0.1, 1.5)                                       # 600판이 500판보다 짧음 → 아직 좋아지는 중
        sp = s15.sweet_spot(marks, fix, gap)
        self.assertTrue(sp["still_improving"])
        self.assertIsNotNone(sp["note"])
        fix[600] = g(-1, -3, 1)
        self.assertIsNone(s15.sweet_spot(marks, fix, gap)["mark"])
        self.assertEqual(s15.reading(g(2, 0.5, 3.5))["word"], "15곳 지도에서 다시 배우면 고정신호를 넘음")
        self.assertEqual(s15.reading(g(0.5, -0.5, 1.5))["word"], "600판 다시 학습으로는 부족")
        self.assertEqual(s15.vs_fixed(g(-2, -3, -1)), "고정보다 김")


def fake_run(level: float, net: float, rng: random.Random, signals: bool = True, spread: float = 0.2) -> dict:
    places = {}
    for x in TLS15:
        d = level + rng.uniform(-0.2, 0.2)
        places[x] = {"mean_delay_s": d, "total_delay_s": d * 1000, "vehicles": 1000}
    n = net + rng.uniform(-spread, spread)
    sig = {x: {"min_green_violations": 0, "rule_vehicle": 1, "rule_ped": 0} for x in TLS15} if signals else {}
    return {"places": places, "network": {"mean_delay_s": n, "total_delay_s": n * 20000, "vehicles": 20000}, "place_collisions": {x: 0 for x in TLS15},
            "collisions_total": 0, "signals": sig}


class SummaryTest(unittest.TestCase):
    def test_summary(self):
        cfg = s15.config()
        rng = random.Random(1)
        curve = {100: 120.0, 200: 105.0, 300: 98.5, 400: 98.4, 500: 98.4, 600: 98.3}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root, n13r, fixc = tmp / "s15", tmp / "n13", tmp / "fixc"
            for d, h in cfg["judge"]["windows"]:
                w = f"{d}_{int(h):02d}"
                for s in cfg["judge"]["seeds"]:
                    rd._write_run(n13r / "runs" / f"{w}_fixed_{s}.json.gz", fake_run(45.0, 115.0, rng, signals=False))
                    rd._write_run(fixc / "runs" / f"{w}_fixc_{s}.json.gz", fake_run(40.0, 94.0 if int(h) == 11 else 110.0, rng, signals=False))
                    for m in n13.MODELS:
                        rd._write_run(n13r / "runs" / f"{w}_{m}c_{s}.json.gz", fake_run(50.0, 140.0, rng))
                        rd._write_run(n13r / "runs" / f"{w}_{m}h_{s}.json.gz", fake_run(48.0, 128.0, rng))
            for j in s15.eval_jobs(cfg, root, tmp / "work"):
                rd._write_run(root / "runs" / f"{j['name']}.json.gz", fake_run(40.0, curve[j["mark"]], rng, spread=6.0))   # 실제처럼 판마다 흔들림
            rep = s15.summary(root, n13r, fixc, tmp / "out")
            md = (tmp / "out" / "s15_summary.md").read_text()
        self.assertEqual(rep["runs"], rep["expected_runs"])
        self.assertTrue(all(rep["curve"][str(m)] for m in cfg["marks"]))
        self.assertFalse(s15.beats(rep["curve"]["100"]["rows"]["network"]["vs_fixed"]))     # 120 대 115
        self.assertEqual(rep["sweet_spot"]["mark"], 300)                                     # 200판은 600판이 6.7초 짧음, 300판은 구분 안 되고 1초 안
        fin = rep["final"]
        self.assertEqual(fin["reading"]["word"], "15곳 지도에서 다시 배우면 고정신호를 넘음")
        self.assertAlmostEqual(fin["rows"]["network"]["vs_fixed"]["b_s"], 115.0, delta=0.1)
        self.assertAlmostEqual(fin["rows"]["network"]["vs_no_retrain_C"]["b_s"], 140.0, delta=0.1)
        self.assertEqual(fin["gap10"]["jam"]["windows"], 2)                                  # 11시 두 조각만 15곳 고정 − 12곳 고정 = 21초 > 10 → 막힘
        self.assertEqual(fin["safety"]["fixed"]["min_green_violations"], 0)
        self.assertIn("알맞은 판 수: 300판", md)


class RunLoopTest(unittest.TestCase):
    def test_eval_shard_waits_and_batches(self):
        """평가 조각(2): 저장이 생긴 것부터 한꺼번에 평가하고, 없으면 기다리며, 끝나면 done·ok."""
        import json
        cfg = s15.config()
        order = [(m, t) for m in cfg["marks"] for t in cfg["seeds"]]
        calls, batches = {"n": 0}, []
        orig = (s15._try_mark, s15._pool_eval, s15.time.sleep)

        def fake_try(out, work, seed, mark):
            return Path(f"/fake/{seed}_{mark}") if order.index((mark, seed)) < calls["n"] // 3 else None

        def fake_pool(jobs, workers, status, extra, have):
            batches.append(sorted({(j["mark"], j["train_seed"]) for j in jobs}))
            for j in jobs:
                self.assertEqual(j["model"], f"/fake/{j['train_seed']}_{j['mark']}")
                rd._write_run(Path(j["out"]) / "runs" / f"{j['name']}.json.gz", {"name": j["name"]})
            return 0

        def fake_sleep(_):
            calls["n"] += 1
        try:
            s15._try_mark, s15._pool_eval, s15.time.sleep = fake_try, fake_pool, fake_sleep
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "s15"
                (out / "check").mkdir(parents=True)
                (out / "check" / "shard2.json").write_text(json.dumps({"ok": True}))
                code = s15.run(Path(tmp), Path(tmp), out, Path(tmp) / "work", 2, 1, wait_s=0)
                st = json.loads((out / "status" / "shard2.json").read_text())
                n = len(list((out / "runs").glob("*.json.gz")))
        finally:
            s15._try_mark, s15._pool_eval, s15.time.sleep = orig
        self.assertEqual(code, 0)
        self.assertEqual(n, 552)
        self.assertEqual((st["phase"], st["done"], st["ok"], st["finished"]), ("done", True, True, 552))
        flat = [k for b in batches for k in b]
        self.assertEqual(flat, order)                                   # 저장 순서대로, 겹침 없이
        self.assertGreater(calls["n"], 0)                               # 기다림이 있었다


if __name__ == "__main__":
    unittest.main()
