"""[추가 탐색] NETM1B 검사 — SUMO 실행 없음(지도 파일만 읽음)."""
import copy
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

import explore_joint2 as ej  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netm1b as m  # noqa: E402
import explore_netm1b_core as core  # noqa: E402
import explore_netr1 as r1  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_weight as w  # noqa: E402
from test_explore_netr2 import B, PEAK, FakeTLS, fake_control  # noqa: E402

w.configure()
OTHER = [(60, "G0"), (4, "Y0"), (24, "G1"), (4, "Y1"), (46, "G2"), (4, "Y2"), (22, "G3"), (4, "Y3")] * 30
THIRD = [(70, "G0"), (4, "Y0"), (30, "G1"), (4, "Y1"), (45, "G2"), (4, "Y2"), (24, "G3"), (4, "Y3")] * 30
PROGRAMS = dict(zip(core.TARGETS, (PEAK * 5, OTHER, THIRD)))


class MultiFake:
    """신호 여럿을 가진 가짜 SUMO 연결(곳마다 FakeTLS)."""

    def __init__(self, conns: dict):
        self.conns = conns
        self.trafficlight = self

    @property
    def t(self):
        return next(iter(self.conns.values())).t

    def step(self):
        for c in self.conns.values():
            c.step()

    def __getattr__(self, name):
        if name in ("getProgram", "getAllProgramLogics", "getPhase", "getNextSwitch", "getSpentDuration", "setPhaseDuration", "getRedYellowGreenState"):
            return lambda tls, *a: getattr(self.conns[tls], name)(tls, *a)
        raise AttributeError(name)


def restored(conn: MultiFake) -> MultiFake:
    """저장 상태를 읽은 SUMO처럼: 신호·전환 시각은 같고, 지금 현시가 지난 시간만 0으로 보인다(NETR2 맥 점검)."""
    out = {}
    for tls, c in conn.conns.items():
        x = copy.copy(c)
        x.start = c.t
        out[tls] = x
    return MultiFake(out)


class FakeSensor:
    """판단 지점 시간 칸을 그대로 입력으로 쓰는 가짜 27칸(길이가 틀리면 입력이 달라진다)."""

    def __call__(self, conn, now, d):
        x = np.zeros(c2.LOCAL, np.float32)
        x[:6] = [d.length / 100, d.r / 100, (d.length - d.r) / 100, d.g, len(d.options), now / 1000]
        return x


def fake_group(seed: int = 0, rounds: dict | None = None) -> core.Group:
    g = core.Group.__new__(core.Group)
    g.controls = {t: (fake_control(PROGRAMS[t]) if t == core.REFERENCE else h0.TlsShift(t, B)) for t in core.TARGETS}
    g.sensors = {t: FakeSensor() for t in core.TARGETS}
    torch.manual_seed(seed)
    g.ims = {t: m1.ImitNet(core.INPUT_SIZE).eval() for t in core.TARGETS}
    g.rounds = rounds or {}
    g.log, g.trail = Counter(), []
    return g


def drive(group: core.Group, conn: MultiFake, seconds: int, x_of=lambda now: np.zeros(120, np.float32), until=None):
    """5초 판단마다 decide → apply. until(picks)가 참이면 그 시각에 적용하기 전에 멈추고 (시각, 판단)을 돌려준다."""
    for _ in range(seconds):
        conn.step()
        now = conn.t
        if int(now) % 5:
            continue
        picks = group.decide(conn, now, x_of(now))
        if until is not None and until(picks):
            return now, picks
        group.apply(conn, now, picks)
    return None, None


class GroupTest(unittest.TestCase):
    def test_all_then_apply_equals_one_by_one(self):
        """세 곳을 모두 고른 뒤 적용 = 곳마다 고르고 바로 적용(NETM1A Places.act 순서)."""
        a, ca = fake_group(1), MultiFake({t: FakeTLS(PROGRAMS[t]) for t in core.TARGETS})
        drive(a, ca, 2500)
        b, cb = fake_group(1), MultiFake({t: FakeTLS(PROGRAMS[t]) for t in core.TARGETS})
        one = []
        for _ in range(2500):
            cb.step()
            now = cb.t
            if int(now) % 5:
                continue
            for t in core.TARGETS:
                ctl = b.controls[t]
                d = ctl.tick(cb, now)
                m1.drop_short_targets(ctl, d)
                if d is None or len(d.options) < 2:
                    continue
                z = np.concatenate([np.zeros(120, np.float32), b.sensors[t](cb, now, d)])
                s = int(c2.SHIFTS[m1.imit_choice(b.ims[t], z, c2.option_mask(d.options))])
                ctl.apply(cb, now, d, s)
                one.append((round(now, 3), t, int(d.idx), round(float(d.length), 3), s))
        self.assertEqual(a.trail, one)
        self.assertGreater(sum(x[4] != 0 for x in one), 10)
        self.assertEqual({x[1] for x in one}, set(core.TARGETS))

    def test_restore_reproduces_later_decisions(self):
        """적용 전 상태 저장 → 지난 시간이 0으로 보이는 복원 연결에서 이어 가도 그 뒤 판단(현시·길이·조정)이 같다. 현시 시작 시각을 안 쓰면 달라진다."""
        conn = MultiFake({t: FakeTLS(PROGRAMS[t]) for t in core.TARGETS})
        g = fake_group(2)
        t0, picks = drive(g, conn, 3000, until=lambda ps: any(p.tls == "201300" for p in ps) and conn.t > 700)
        self.assertIsNotNone(t0)
        state = g.export_state(conn, t0, {p.tls: p.d.idx for p in picks})
        for fix in (True, False):
            main, cm = copy.deepcopy(g), MultiFake({t: copy.copy(c) for t, c in conn.conns.items()})
            again, cr = fake_group(2), restored(conn)
            again.import_state(cr, copy.deepcopy(state))
            if not fix:
                for ctl in again.controls.values():
                    ctl.phase_start.clear()
            ps = again.decide(cr, t0, np.zeros(120, np.float32))
            self.assertEqual([(p.tls, p.d.idx, sorted(p.d.options), p.im) for p in ps], [(p.tls, p.d.idx, sorted(p.d.options), p.im) for p in picks])
            self.assertTrue(all(np.allclose(p.z, q.z) for p, q in zip(ps, picks)) or not fix)
            main.trail, again.trail = [], []
            main.apply(cm, t0, copy.deepcopy(picks))
            again.apply(cr, t0, ps)
            drive(main, cm, 600)
            drive(again, cr, 600)
            self.assertGreater(len(main.trail), 5)
            if fix:
                self.assertEqual(again.trail, main.trail)
            else:
                self.assertNotEqual(again.trail, main.trail)

    def test_round_student_changes_only_when_confident(self):
        net = c2.ShiftGainNet(core.INPUT_SIZE)
        with torch.no_grad():
            net.advantage.bias.copy_(torch.tensor([0.0, 0.3, 0.0, 2.0, 0.0]))
        mask = np.array([True, True, True, True, False])
        z = np.zeros(core.INPUT_SIZE, np.float32)
        self.assertEqual(core.round_choice(net, z, mask, 2, 1.0), (3, 2.0))      # IM 0초 → +5초(이득 2.0 ≥ 1.0)
        self.assertEqual(core.round_choice(net, z, mask, 2, 2.5)[0], 2)           # 문턱 아래면 IM 그대로
        k, best = core.round_choice(net, z, mask, 3, 0.0)                         # IM이 +5초면 다른 칸 이득은 음수
        self.assertEqual(k, 3)
        self.assertLess(best, 0)
        with self.assertRaises(ValueError):
            core.round_choice(net, z, mask, 4, 0.0)                               # IM 선택이 허용 밖

    def test_round_student_save_load(self):
        net = c2.ShiftGainNet(core.INPUT_SIZE)
        with tempfile.TemporaryDirectory() as tmp:
            sha = nn.save_model(Path(tmp) / "s", net, {"kind": core.KIND, "input_size": core.INPUT_SIZE, "network": [64, 64]})
            again, manifest = core.load_round(Path(tmp) / "s")
            self.assertEqual(manifest["model_sha256"], sha)
            z, b = torch.randn(4, core.INPUT_SIZE), torch.tensor([0, 1, 2, 3])
            self.assertTrue(torch.allclose(again(z, b), net(z, b)))
            nn.save_model(Path(tmp) / "x", net, {"kind": c2.KIND, "input_size": core.INPUT_SIZE, "network": [64, 64]})
            with self.assertRaises(ValueError):
                core.load_round(Path(tmp) / "x")


class LearnTest(unittest.TestCase):
    def test_student_learns_planted_rule_against_im_base(self):
        """기준이 IM 선택(지점마다 다름)일 때: x0 > 0이면 +5초가 IM보다 1천 차량·초 싸다."""
        rng = np.random.default_rng(0)
        n = 1200
        x = rng.normal(size=(n, core.INPUT_SIZE)).astype(np.float32)
        base = rng.choice([0, 1, 2], size=n)
        allowed = np.ones((n, c2.K), bool)
        costs = np.full((n, c2.K), 5.0)
        costs[np.arange(n), 3] = np.where(x[:, 0] > 0, 4.0, 6.0)
        gains, se = r1.gains_of(costs, base, allowed)
        st = {**r1.config()["training"], "epochs_student": 25}
        net = c2.fit_shift(x, base, gains, se, allowed, 42, st["epochs_student"], st)
        picks = [core.round_choice(net, x[i], allowed[i], int(base[i]), 0.5)[0] for i in range(200)]
        want = [3 if x[i, 0] > 0 else int(base[i]) for i in range(200)]
        self.assertGreater(np.mean(np.asarray(picks) == np.asarray(want)), 0.9)


def point(executed=2, rolls=None, ok=True):
    marks = lambda d, r: {"300": {"net": {"delay": d, "residual": r}, "via": {"delay": d / 2, "residual": r}}}  # noqa: E731
    base = {"collisions_in_204820": 0, "collisions_tls": 0, "absorbed": True}
    rolls = rolls or {str(s): {**base, "marks": marks(1000.0 + 10 * s, 2)} for s in (-5, 0, 5)}
    return {"state": "x", "tls": "201300", "z": [0.0] * core.INPUT_SIZE, "options": {k: None for k in rolls}, "executed": c2.SHIFTS[executed], "im": c2.SHIFTS[executed], "g": 0, "rollouts": rolls,
            "restore_check": {"ok": ok}}


CFG = {"labels": ["net", "via"], "label": m.LABEL}


class LabelTest(unittest.TestCase):
    def test_base_is_im_choice(self):
        p = point(executed=3)                                                      # IM이 +5초
        got, why = m.point_row(p, CFG)
        self.assertIsNone(why)
        self.assertEqual(got["base"], 3)
        gains, _ = r1.gains_of(got["costs"]["net"][None], np.array([got["base"]]), got["allowed"][None])
        self.assertAlmostEqual(gains[0, 1], (1050 - 950) / nn.SCALE)              # −5초가 +5초보다 100 차량·초 싸다

    def test_skips(self):
        self.assertEqual(m.point_row(point(ok=False), CFG), (None, "restore_mismatch"))
        p = point()
        p["rollouts"]["5"]["absorbed"] = False
        self.assertEqual(m.point_row(p, CFG)[1], "unabsorbed")
        p = point()
        p["rollouts"]["0"]["collisions_tls"] = 1
        self.assertEqual(m.point_row(p, CFG)[1], "collision_base")
        p = point()
        p["rollouts"]["5"]["collisions_in_204820"] = 1
        got, _ = m.point_row(p, CFG)
        self.assertEqual(got["removed"], 1)
        self.assertFalse(got["allowed"][3])
        p = point()
        p["im"] = 5
        with self.assertRaises(ValueError):
            m.point_row(p, CFG)


class TrailTest(unittest.TestCase):
    def test_trail_check(self):
        col = core.Collector.__new__(core.Collector)
        col.cfg = {"rollout": {"horizon_s": 300}}
        col.group = SimpleNamespace(trail=[(95.0, "a", 1, 40.0, 0), (100.0, "a", 3, 50.0, 5), (200.0, "b", 2, 30.0, 0), (400.0, "a", 5, 50.0, 0)])
        p = {"t0": 100.0}
        self.assertEqual(col.trail_check(p, [(100.0, "a", 3, 50.0, 5), (200.0, "b", 2, 30.0, 0)])["same"], True)
        bad = col.trail_check(p, [(100.0, "a", 3, 50.0, 5), (200.0, "b", 2, 30.0, 5)])
        self.assertEqual((bad["same"], bad["first_differ_s"]), (False, 100.0))
        short = col.trail_check(p, [(100.0, "a", 3, 50.0, 5)])
        self.assertEqual((short["same"], short["first_differ_s"]), (False, 100.0))
        self.assertIsNone(col.trail_check(p, None))


class NamesTest(unittest.TestCase):
    def test_candidates_and_students(self):
        cfg = {"labels": ["net", "via"], "shares": [0.05, 0.10, 0.20]}
        self.assertEqual(m.candidates(cfg), ["net_s05", "net_s10", "net_s20", "via_s05", "via_s10", "via_s20"])
        self.assertEqual(m.parse_candidate("via_s10"), ("via", 0.10))
        self.assertEqual(m.finalists({"net_s05": 0.1, "net_s10": 0.3, "via_s05": 0.3}, 2), ["via_s05", "net_s10"])   # 같으면 비율이 작은 쪽
        with tempfile.TemporaryDirectory() as tmp:
            for t in core.TARGETS:
                folder = Path(tmp) / core.SHORT[t] / "net" / "seed_42"
                folder.mkdir(parents=True)
                w.write(folder / "manifest.json", {"model_sha256": t, "training": {"taus": {"0.10": 1.5}}})
            got = m.round_students(Path(tmp), "net_s10", [42])
            self.assertEqual(got[42]["201300"][1:], ["201300", 1.5])

    def test_gridlock_runs(self):
        rows = {("20220928_08", 45): {"network": {"not_inserted": 432}}, ("20220928_08", 42): {"network": {"not_inserted": 1}}}
        self.assertEqual(m.gridlock_runs(rows, {"gridlock": m.GRIDLOCK}), [["20220928_08", 45, 432]])


class LayoutTest(unittest.TestCase):
    def test_204822_via_pairs_match_netr2(self):
        """via 라벨: 204822를 지나는 차의 정의가 NETR2(joint2 연결 쌍)와 같다."""
        self.assertEqual(set(map(tuple, h0.tls_layout("204822")["edge_pairs"])), set(map(tuple, ej.neighbor_layout()["edge_pairs"])))


class PackageTest(unittest.TestCase):
    def test_notebooks_and_folders(self):
        import explore_netm1b_package as pk
        for name in pk.NOTEBOOKS:
            for i, c in enumerate(pk.notebook(name)["cells"]):
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), f"{name}[{i}]", "exec")
        self.assertEqual(list(pk.CANDIDATES), m.candidates(m.config()))
        folders = pk.drive_folders()
        self.assertTrue({"data/runs", "data/status", "status", "screen/via_s20/runs", "final/net_s05/runs"} <= set(folders))


if __name__ == "__main__":
    unittest.main()
