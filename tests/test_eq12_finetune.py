"""EQ12FT 검사 — SUMO 실행 없음(설정·판 목록·판정 말·가짜 판으로 요약)."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_finetune as ft  # noqa: E402
import eq12_round as rd  # noqa: E402
import eq12_unseen as un  # noqa: E402


class ConfigTest(unittest.TestCase):
    def test_jobs(self):
        cfg = ft.config()
        uc = un.config()
        self.assertEqual(cfg["ppo"], uc["ppo"])
        self.assertEqual(cfg["scale"], uc["scale"])
        self.assertEqual(cfg["judge"], uc["judge"])
        jobs = ft.eval_jobs(cfg, Path("/tmp"), Path("/tmp"))
        per = 46 * (len(cfg["marks"]) - 1) + 46 * len(cfg["judge"]["seeds"])
        self.assertEqual(len(jobs), 4 * per)
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        for j in jobs:
            self.assertEqual(len(j["name"].split("_")), 4)
            want = cfg["judge"]["seeds"] if j["mark"] == 400 else [42]
            self.assertIn(j["seed"], want)
        self.assertEqual(ft.HOLDOUT, ["201301", "201329", "204822"])


class WordTest(unittest.TestCase):
    def test_words(self):
        self.assertEqual(ft.vs_seen({"t95": [-0.3, 0.4]}), "본 것과 구분 안 됨")
        self.assertEqual(ft.vs_seen({"t95": [-1.0, -0.1]}), "본 쪽이 짧음")
        self.assertEqual(ft.vs_seen({"t95": [0.1, 1.0]}), "F가 짧음")
        self.assertEqual(ft.vs_scratch({"t95": [0.1, 1.0]}), "출발점 몫 있음")
        self.assertEqual(ft.vs_scratch({"t95": [-1.0, -0.1]}), "처음부터가 짧음")
        ok = {x: {"beats_fixc": True} for x in ft.HOLDOUT}
        self.assertEqual(ft.overall(ok, {"t95": [-0.5, 0.2]})["word"], "짧은 추가 학습으로 따라잡음")
        self.assertEqual(ft.overall(ok, {"t95": [-0.9, -0.2]})["word"], "고정신호는 넘지만 본 것에는 못 미침")
        self.assertEqual(ft.overall({**ok, "204822": {"beats_fixc": False}}, {"t95": [0.0, 1.0]})["word"], "이 길이의 추가 학습으로는 부족")


def fake_run(level: dict, net: float, rng: random.Random, signals: bool = True) -> dict:
    places = {}
    for x in ec.TLS:
        d = level.get(x, 30.0) + rng.uniform(-0.2, 0.2)
        places[x] = {"mean_delay_s": d, "total_delay_s": d * 1000, "vehicles": 1000}
    n = net + rng.uniform(-0.2, 0.2)
    sig = {x: {"min_green_violations": 0, "rule_vehicle": 1, "rule_ped": 0} for x in ec.TLS} if signals else {}   # 고정신호 판은 빈 기록(실제 판과 같음)
    return {"places": places, "network": {"mean_delay_s": n, "total_delay_s": n * 20000, "vehicles": 20000}, "place_collisions": {x: 0 for x in ec.TLS},
            "collisions_total": 0, "signals": sig}


class SummaryTest(unittest.TestCase):
    def test_summary_verdict(self):
        cfg = ft.config()
        rng = random.Random(1)
        hold = {x: None for x in ft.HOLDOUT}
        plan = {  # 정책 → (곳별 지연, 도로망)
            "fixc": ({**{x: 40.0 for x in ec.TLS}}, 90.0),
            "m2": ({}, 70.0),
            "A": ({}, 72.0),
            "B": ({**{x: 50.0 for x in hold}}, 85.0),
            "F": ({**{x: 31.0 for x in hold}}, 73.0),
            "S": ({**{x: 35.0 for x in hold}}, 80.0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root, unr, fixc, final = tmp / "ft", tmp / "un", tmp / "fixc", tmp / "final"
            for d, h in cfg["judge"]["windows"]:
                w = f"{d}_{int(h):02d}"
                for s in cfg["judge"]["seeds"]:
                    rd._write_run(fixc / "runs" / f"{w}_fixc_{s}.json.gz", fake_run(*plan["fixc"], rng, signals=False))
                    rd._write_run(final / "runs" / f"{w}_m2_{s}.json.gz", fake_run(*plan["m2"], rng))
                    for a in ("A", "B"):
                        for t in cfg["seeds"]:
                            rd._write_run(unr / "runs" / f"{w}_{un.model_name(a, t)}_{s}.json.gz", fake_run(*plan[a], rng))
            for j in ft.eval_jobs(cfg, root, tmp / "work"):
                rd._write_run(root / "runs" / f"{j['name']}.json.gz", fake_run(*plan[j["arm"]], rng))
            rep = ft.summary(root, unr, fixc, final, tmp / "out")
        self.assertEqual(rep["runs"], rep["expected_runs"])
        self.assertTrue(all(rep["marks"][str(m)] for m in cfg["marks"]))
        v = rep["verdict"]
        for x in ft.HOLDOUT:
            self.assertTrue(v[x]["beats_fixc"])
            self.assertEqual(v[x]["vs_seen"], "본 쪽이 짧음")                  # F 31 대 A 30
            self.assertEqual(v[x]["vs_scratch"], "출발점 몫 있음")              # F 31 대 S 35
            self.assertEqual(rep["first_beats_fixc"][x], 50)
        self.assertEqual(rep["reading"]["word"], "고정신호는 넘지만 본 것에는 못 미침")   # 도로망 F 73 대 A 72
        self.assertEqual(rep["marks"]["50"]["seeds"], [42])
        self.assertAlmostEqual(rep["marks"]["400"]["rows"]["network"]["fixc_s"], 90.0, delta=0.1)
        safety = rep["marks"]["400"]["safety"]
        self.assertIsNone(safety["fixc"]["rule_cut_holdout"]["201301"])
        self.assertEqual(safety["F@400"]["rule_cut_holdout"]["201301"], 1.0)


if __name__ == "__main__":
    unittest.main()
