"""[추가 탐색] NETR2 검사 — SUMO 실행 없음."""
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import explore_netr1 as r1  # noqa: E402
import explore_netr2 as m  # noqa: E402
import explore_netr2_core as core  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_weight as w  # noqa: E402

w.configure()
CFG = m.config()
B = {"greens": ["G0", "G1", "G2", "G3"], "yellows": ["Y0", "Y1", "Y2", "Y3"], "min": [54.0, 22.0, 45.0, 20.0], "max": [84.0, 31.0, 47.0, 26.0]}


def ahead_of(lengths, r, yellow=4.0, start=1):
    """다음 녹색들 [(녹색, 길이, 지금부터 그 녹색 끝까지)]. start = 다음 녹색 번호."""
    out, until = [], r
    for k, L in enumerate(lengths):
        until += yellow + L
        out.append(((start + k) % 4, float(L), until))
    return out


class BandTest(unittest.TestCase):
    def test_band_lower_is_q05_upper_is_q95_plus_10(self):
        self.assertEqual(core.band(B, 0, 70.0), (54.0, 94.0))
        self.assertEqual(core.band(B, 1, 40.0), (22.0, 41.0))
        self.assertEqual(core.band(B, 1, 45.0), (22.0, 45.0))          # 원래 길이가 위 한도 밖이면 원래 길이까지
        self.assertEqual(core.band(B, 3, 15.0), (15.0, 36.0))          # 아래도 같다

    def test_peak_main_green_has_all_shifts(self):
        # 첨두(주기 200): 주 녹색 84, 다음 28·46·26·84
        opts = core.shift_options(B, 0, 84.0, 12.0, ahead_of([28, 46, 26, 84], 12.0))
        self.assertEqual(opts, {-10: 0, -5: 0, 0: None, 5: 0, 10: 3})  # +10은 1·2·3번 녹색이 못 받아 다음 주기 주 녹색이 받는다

    def test_night_has_no_choice(self):
        # 밤(주기 160): 모든 녹색이 아래 한도라 늘린 몫을 받을 곳이 없고, 주 녹색은 줄일 수 없다
        self.assertEqual(core.shift_options(B, 0, 54.0, 12.0, ahead_of([23, 46, 21, 54], 12.0)), {0: None})

    def test_settle_limit_and_min_absorb(self):
        far = [(1, 28.0, 400.0), (2, 46.0, 450.0)]
        self.assertEqual(core.shift_options(B, 0, 84.0, 12.0, far), {0: None})
        tight = {**B, "min": [54.0, 5.0, 45.0, 20.0]}
        opts = core.shift_options(tight, 0, 84.0, 12.0, ahead_of([12, 46, 26, 84], 12.0))
        self.assertEqual(opts[5], 2)                                     # 1번 녹색은 7초가 돼 못 받고(10초 이상), 2번은 아래 한도, 3번 녹색이 받는다


class SegmentTest(unittest.TestCase):
    def test_shifted_segments_and_table(self):
        durations = [60.0, 4.0, 25.0, 4.0, 46.0]
        states = ["G0", "Y0", "G1", "Y1", "G2"]
        segs = core.shifted_segments(100.0, 112.0, -5, durations, states, 0, 2, 112.0 + 4 + 25)
        self.assertEqual(segs, [(100.0, 107.0, "G0"), (107.0, 111.0, "Y0"), (111.0, 141.0, "G1")])
        tt = ["G0"] * 112 + ["Y0"] * 4 + ["G1"] * 25 + ["Y1"] * 4
        labels = {s: s for s in states}
        changed = core.write_segments(tt, 0.0, segs, labels, core.SEGMENT_INDEX_LAG_S)
        self.assertEqual(tt[:107], ["G0"] * 107)
        self.assertEqual(tt[107:111], ["Y0"] * 4)
        self.assertEqual(tt[111:141], ["G1"] * 30)
        self.assertEqual(sorted(changed), list(range(107, 116)))


class FakeTLS:
    """SUMO처럼: 전환 시각 t의 신호는 (시작, 끝] 초에 보이고, getNextSwitch는 끝 시각, setPhaseDuration(d)는 끝을 지금 + d로."""

    def __init__(self, phases):
        self.phases = phases
        self.t, self.idx, self.start, self.switch = 0.0, 0, 0.0, float(phases[0][0])
        self.trafficlight = self

    def step(self):
        self.t += 1.0
        while self.t > self.switch:
            self.idx += 1
            self.start = self.switch
            self.switch += float(self.phases[self.idx][0])

    def getProgram(self, tls):
        return "p"

    def getAllProgramLogics(self, tls):
        return [SimpleNamespace(programID="p", phases=[SimpleNamespace(duration=d, state=s) for d, s in self.phases])]

    def getPhase(self, tls):
        return self.idx

    def getNextSwitch(self, tls):
        return self.switch

    def getSpentDuration(self, tls):
        return self.t - self.start

    def setPhaseDuration(self, tls, d):
        self.switch = self.t + float(d)

    def getRedYellowGreenState(self, tls):
        return self.phases[self.idx][1]


def fake_control(phases):
    ctl = core.ShiftControl.__new__(core.ShiftControl)
    ctl.b, ctl.origin_s = B, 0.0
    ctl.labels = {s: s for s in ("G0", "G1", "G2", "G3", "Y0", "Y1", "Y2", "Y3")}
    ctl.tt = [s for d, s in phases for _ in range(int(d))]          # 표 칸 p = 하루 초(시각 0부터)
    ctl.durations = ctl.states = ctl.green_of = None
    ctl.decided, ctl.pending, ctl.tt_changes, ctl.log, ctl.applied, ctl.phase_start = set(), None, {}, Counter(), [], {}
    return ctl


def run_fake(phases, choose, seconds=900, every=5):
    """5초 판단마다 tick·apply, 매초 시간표 대조(NN12의 1초 늦춤 칸)."""
    conn = FakeTLS(phases)
    ctl = fake_control(phases)
    record = Counter()
    shifted = []
    for _ in range(seconds):
        conn.step()
        now = conn.t
        second = int(now) - 1
        record["checked"] += 1
        record["mismatch"] += int(conn.getRedYellowGreenState("x") != ctl.tt[second])
        if int(now) % every == 0:
            d = ctl.tick(conn, now)
            if d is not None and len(d.options) >= 2:
                s = choose(d)
                ctl.apply(conn, now, d, s)
                if s:
                    shifted.append((now, d.g, s))
    return ctl, record, shifted


PEAK = [(84, "G0"), (4, "Y0"), (28, "G1"), (4, "Y1"), (46, "G2"), (4, "Y2"), (26, "G3"), (4, "Y3")] * 6


class ControlTest(unittest.TestCase):
    def test_no_shift_matches_table(self):
        ctl, rec, shifted = run_fake(PEAK, lambda d: 0)
        self.assertEqual(rec["mismatch"], 0)
        self.assertEqual(shifted, [])
        self.assertGreater(ctl.log["choices"], 10)
        self.assertEqual(ctl.log["decision_points"], len(ctl.decided))

    def test_every_shift_kind_keeps_table_and_cycle(self):
        for want in (-10, -5, 5, 10):
            ctl, rec, shifted = run_fake(PEAK, lambda d, want=want: want if want in d.options and d.now < 400 else 0)
            self.assertEqual(rec["mismatch"], 0, want)
            self.assertGreaterEqual(len(shifted), 2, want)                # 돌려받기 전에는 새 판단을 하지 않아 +10은 주기마다 한 번쯤이다
            self.assertGreaterEqual(ctl.log["absorbed"], len(shifted) - 1, want)
            # 받기 뒤 신호 시각은 실제 신호와 같다: 끝까지 간 뒤 표와 원래 프로그램이 다시 같다
            base = [s for d, s in PEAK for _ in range(d)]
            self.assertEqual(ctl.tt[700:], base[700:], want)

    def test_one_decision_per_green_even_after_extension(self):
        ctl, rec, shifted = run_fake(PEAK, lambda d: 10 if 10 in d.options else 0, seconds=400)
        greens = [t for t, g, s in shifted]
        self.assertEqual(len(greens), len(set(greens)))
        self.assertEqual(rec["mismatch"], 0)


class CorrectionTest(unittest.TestCase):
    def test_unlabeled_state_gives_no_choice_only_nearby(self):
        # 20220823 18시와 같은 꼴: 1번 녹색 → 이름표에 없는 상태 4초 → 1번 녹색이 길게 다시
        odd = [*PEAK[:8], (84, "G0"), (4, "Y0"), (28, "G1"), (4, "ODD"), (60, "G1"), (4, "Y1"), (46, "G2"), (4, "Y2"), (26, "G3"), (4, "Y3"), *PEAK[:8] * 3]
        ctl, rec, shifted = run_fake(odd, lambda d: max(d.options), seconds=900)
        self.assertEqual(ctl.log["unlabeled_states"], 1)
        self.assertGreater(ctl.log["unlabeled_skipped"], 0)
        self.assertGreater(len(shifted), 2)                              # 그 상태와 먼 판단 지점은 그대로 고른다
        self.assertEqual(rec["mismatch"], 0)
        start = 200 + 84 + 4 + 28
        self.assertEqual(ctl.tt[start:start + 4], ["ODD"] * 4)            # 그 상태의 시간표 칸은 건드리지 않는다
        self.assertFalse(any(start - 4 <= i < start + 8 for i in ctl.tt_changes))

    def test_finished_data_accepts_earlier_code_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "r"
            target.mkdir()
            import explore_platoon1 as pt
            sha = pt.write_points(target, [])
            for code, ok in ((m.EARLIER[0], True), (m.code_fingerprint(), True), ("other", False)):
                w.write(target / "metrics.json", {"points_sha256": sha, "netr2": {"code": code, "identity": "I", "role": "data"}})
                if ok:
                    self.assertIsNotNone(m.finished_data(target, m.code_fingerprint(), "I"))
                else:
                    with self.assertRaises(ValueError):
                        m.finished_data(target, m.code_fingerprint(), "I")

    def test_freeze_record_writes_correction_file(self):
        saved = m.EARLIER
        try:
            with tempfile.TemporaryDirectory() as tmp:
                old = {"experiment": "NETR2_V1", "old": True}
                w.write(Path(tmp) / "experiment.json", old)
                m.EARLIER = (w.digest(old),)
                m.freeze_record(Path(tmp))
                self.assertEqual(w.read(Path(tmp) / "experiment.json"), old)
                self.assertEqual(w.read(Path(tmp) / "experiment_correction1.json")["correction"]["number"], 1)
                m.freeze_record(Path(tmp))                                    # 두 번째도 같은 기록이면 그대로
                m.EARLIER = ("unrelated",)
                with self.assertRaises(ValueError):
                    m.freeze_record(Path(tmp))
        finally:
            m.EARLIER = saved


class StudentTest(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(core.LOCAL, 27)
        self.assertEqual(core.INPUT_SIZE, 147)
        self.assertEqual(core.SHIFTS[core.BASE], 0)

    def test_untrained_student_keeps_zero(self):
        net = core.ShiftGainNet(core.INPUT_SIZE)
        s, best = core.student_shift(net, np.zeros(core.INPUT_SIZE, np.float32), {-5: 0, 0: None, 5: 0}, 0.1)
        self.assertEqual((s, best), (0, 0.0))
        with torch.no_grad():
            net.advantage.bias.copy_(torch.tensor([0.0, 0.3, 0.0, 0.5, 2.0]))
        self.assertEqual(core.student_shift(net, np.zeros(core.INPUT_SIZE, np.float32), {-5: 0, 0: None, 5: 0}, 0.4)[0], 5)   # +10은 허용 밖
        self.assertEqual(core.student_shift(net, np.zeros(core.INPUT_SIZE, np.float32), {-5: 0, 0: None, 5: 0}, 0.6)[0], 0)

    def test_fit_save_load(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(80, core.INPUT_SIZE)).astype(np.float32)
        allowed = np.zeros((80, core.K), bool)
        allowed[:, [1, 2, 3]] = True
        base = np.full(80, core.BASE)
        gains = np.where(allowed, rng.normal(size=(80, core.K)), 0.0)
        gains[:, core.BASE] = 0.0
        st = {**CFG["training"], "epochs_student": 2}
        net = core.fit_shift(x, base, gains, np.zeros_like(gains), allowed, 42, 2, st)
        with tempfile.TemporaryDirectory() as tmp:
            sha = nn.save_model(Path(tmp) / "s", net, {"kind": core.KIND, "input_size": core.INPUT_SIZE, "network": list(st["network"])})
            back, manifest = core.load_shift(Path(tmp) / "s")
            self.assertEqual(manifest["model_sha256"], sha)
            with torch.no_grad():
                a = net(torch.from_numpy(x[:4]), torch.from_numpy(base[:4]))
                b = back(torch.from_numpy(x[:4]), torch.from_numpy(base[:4]))
            self.assertTrue(torch.allclose(a, b))
            self.assertTrue(torch.all(a[:, core.BASE] == 0))


def cell(d, r):
    return {"net": {"delay": d, "residual": r}, "via": {"delay": d / 2, "residual": r}, "thru": {"delay": d / 3, "residual": 0}, "vehicles": 9}


def point(costs, ok=True, collision=None, c822=None, absorbed=True):
    rolls = {}
    for s, (d, r) in costs.items():
        rolls[str(s)] = None if d is None else {"collisions_total": 0, "collisions_in_204820": int(collision == s), "collisions_204822": int(c822 == s), "seconds": 1.0, "z_gap": 0.0, "absorbed": absorbed, "first_green": 0,
                                               "marks": {"60": cell(d / 5, r), "150": cell(d / 2, r), "300": cell(d, r)}}
    return {"state": "S_p000", "t0": 100.0, "g": 0, "options": {str(s): (None if s == 0 else 0) for s in costs}, "executed": 0, "z": [0.0] * core.INPUT_SIZE, "rollouts": rolls,
            "restore_check": {"ok": ok, "by": {"0": ok}}}


class RowTest(unittest.TestCase):
    def test_point_row_costs_and_skips(self):
        row, why = m.point_row(point({0: (5000.0, 10), 5: (4000.0, 8), -5: (6000.0, 10)}), CFG)
        self.assertIsNone(why)
        self.assertEqual(row["allowed"].tolist(), [False, True, True, True, False])
        self.assertAlmostEqual(row["costs"]["net"][core.BASE], (5000 + 25 * 10) / 1000)
        self.assertAlmostEqual(row["costs"]["via"][core.SHIFTS.index(5)], (2000 + 25 * 8) / 1000)
        self.assertTrue(np.isnan(row["costs"]["net"][0]))
        self.assertEqual(m.point_row(point({0: (1, 0), 5: (1, 0)}, ok=False), CFG)[1], "restore_mismatch")
        self.assertEqual(m.point_row(point({0: (1, 0), 5: (None, 0)}), CFG)[1], "rollout_failed")
        self.assertEqual(m.point_row(point({0: (1, 0), 5: (1, 0)}, collision=5), CFG)[1], "collision_all")
        self.assertEqual(m.point_row(point({0: (1, 0), 5: (1, 0)}, c822=0), CFG)[1], "collision_base")
        kept, why = m.point_row(point({0: (1000.0, 0), 5: (900.0, 0), 10: (800.0, 0)}, c822=10), CFG)   # 충돌한 후보만 뺀다
        self.assertIsNone(why)
        self.assertEqual(kept["allowed"].tolist(), [False, False, True, True, False])
        self.assertEqual(kept["removed"], 1)
        self.assertTrue(np.isnan(kept["costs"]["net"][core.SHIFTS.index(10)]))
        self.assertEqual(m.point_row(point({0: (1, 0), 5: (1, 0)}, absorbed=False), CFG)[1], "unabsorbed")
        with self.assertRaises(ValueError):
            m.point_row({**point({0: (1, 0), 5: (1, 0)}), "options": {"5": 0}}, CFG)

    def test_gains_use_zero_shift_as_base(self):
        row, _ = m.point_row(point({0: (5000.0, 0), 5: (4000.0, 0), 10: (5500.0, 0)}), CFG)
        gains, se = r1.gains_of(row["costs"]["net"][None, :], np.array([core.BASE]), row["allowed"][None, :])
        self.assertAlmostEqual(gains[0, core.SHIFTS.index(5)], 1.0)
        self.assertAlmostEqual(gains[0, core.SHIFTS.index(10)], -0.5)
        self.assertEqual(gains[0, 0], 0.0)


class ConfigTest(unittest.TestCase):
    def test_windows_seeds_and_names(self):
        rows = CFG["data_windows"]
        self.assertEqual(len(rows), 253)
        old = {r["sid"]: r for r in r1.data_windows()}
        self.assertTrue(all(r["driver_seed"] == old[r["sid"]]["driver_seed"] for r in rows))
        self.assertGreater(sum(r["eval_seed"] != old[r["sid"]]["eval_seed"] for r in rows), 240)
        self.assertEqual(len(CFG["screen_windows"]), 46)
        self.assertEqual(m.candidates(CFG), ["net_s05", "net_s10", "net_s20", "via_s05", "via_s10", "via_s20"])
        self.assertEqual(m.parse_candidate("via_s20"), ("via", 0.20))
        self.assertEqual(CFG["shift"]["shifts"], [-10, -5, 0, 5, 10])
        self.assertEqual(CFG["rollout"]["fraction"], 1.0)

    def test_finalists_tie_prefers_small_share(self):
        self.assertEqual(m.finalists({"net_s20": 0.5, "net_s05": 0.5, "via_s10": 0.7}, 2), ["via_s10", "net_s05"])

    def test_reading(self):
        self.assertTrue(m.reading_of({"mean": 0.3, "t95": [0.05, 0.5]}, CFG["rules"])["adopted"])
        self.assertEqual(m.reading_of({"mean": 0.1, "t95": [0.02, 0.2]}, CFG["rules"])["word"], "작은 효과(채택 기준 미달)")
        self.assertEqual(m.reading_of({"mean": -0.3, "t95": [-0.5, -0.1]}, CFG["rules"])["word"], "나빠짐")
        self.assertEqual(m.reading_of({"mean": 0.1, "t95": [-0.1, 0.3]}, CFG["rules"])["word"], "구분 안 됨")

    def test_report_before_students(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(m.collect_report(Path(tmp), Path(tmp), Path(tmp), Path(tmp), Path(tmp), CFG)["status"], "before_students")

    def test_shift_students_reads_tau(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (42, 43):
                folder = Path(tmp) / "via" / f"seed_{seed}"
                folder.mkdir(parents=True)
                (folder / "manifest.json").write_text(json.dumps({"training": {"taus": {"0.05": 1.5, "0.10": 1.0, "0.20": 0.5}}}))
            got = m.shift_students(Path(tmp), "via_s20", {42: [], 43: []})
            self.assertEqual(got[42][1], 0.5)
            self.assertTrue(got[43][0].endswith("via/seed_43"))


class PackageTest(unittest.TestCase):
    def test_notebooks_and_drive_folders(self):
        import ast
        import explore_netr2_package as pk
        for name, nb in pk.notebooks().items():
            code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
            ast.parse(code)
            if name.startswith("NETR2_shard"):
                shard = int(name[-1])
                self.assertIn(f"SHARD = {shard}", code)
                self.assertIn("NETR2_V1", code)
        folders = pk.drive_folders(m.candidates(CFG))
        self.assertIn("screen/net_s05/runs", folders)
        self.assertIn("final/via_s20/runs", folders)
        self.assertIn("logs/shard3", folders)
        self.assertNotIn("screen/NR1/runs", folders)


if __name__ == "__main__":
    unittest.main()
