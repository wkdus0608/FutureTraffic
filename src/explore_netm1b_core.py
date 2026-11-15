"""[추가 탐색] NETM1B 부품 — 방법 1 마지막 단계: 흉내 정책(IM) 위 되돌려 굴리기 라운드 1(사전 등록 results/explore/netm1b_20261115/사전등록.md).

이 파일은 SUMO와 맞닿는 부품만 둔다(실험 순서·판정은 explore_netm1b.py).
- 세 곳 묶음(Group): NETM1A Places와 같은 조정기·입력·흉내 학생(IM). 판단 시각마다 세 곳을 모두 고른 뒤 함께 적용한다.
  곳마다 입력(석천사거리 120칸은 판단 전에 한 번 셈 + 그 곳 27칸)과 판단 지점이 다른 곳의 적용에 기대지 않으므로 NETM1A IM과 같은 행동이다(점검에서 확인).
  라운드 학생이 있으면 IM이 고른 조정 대비 예측 이득이 가장 큰 다른 조정을, 그 이득이 문턱 이상일 때만 고른다.
- 자리(GroupSeat): NN3MAP·NETM1A와 같은 석천사거리 신경망 자리(NR1). 수집기가 있으면 표본 판단 시각에 (적용 전) 상태를 저장한다.
- 굴림(rollout_worker): 저장 상태에서 그 곳은 후보 조정, 같은 시각 다른 곳은 IM, 그 뒤 300초 동안 석천사거리 NR1·세 곳 IM.
NETR1·NETR2·NETH0·NETM1A 부품을 가져다 쓰고, 잠긴 파일·이전 실험 코드는 고치지 않는다. 실행 때 계획기를 부르면 멈춘다.
"""
from __future__ import annotations

import functools
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import arena3_bprime as bp  # noqa: E402
import explore_joint2 as ej  # noqa: E402
import explore_neth0_core as h0  # noqa: E402
import explore_netm1 as m1  # noqa: E402
import explore_netr1_core as c1  # noqa: E402
import explore_netr2_core as c2  # noqa: E402
import explore_nn1 as nn  # noqa: E402
import explore_nn12 as n12  # noqa: E402
import explore_nn3 as n3  # noqa: E402
import explore_platoon1 as pt  # noqa: E402
import explore_rollout as er  # noqa: E402
import explore_weight as w  # noqa: E402

TARGETS, SHORT = m1.TARGETS, m1.SHORT
REFERENCE = h0.REFERENCE                 # "204822": 석천사거리 TM4 시간표를 바꾸는 곳
SHIFTS, K = c2.SHIFTS, c2.K
INPUT_SIZE = c2.INPUT_SIZE               # 석천사거리 120칸 + 그 곳 27칸
KIND = "netm1b-shift-gain-v1"


# ----------------------------------------------------------------------------- 라운드 학생(순수 계산)
def round_choice(net: c2.ShiftGainNet, z: np.ndarray, mask: np.ndarray, base: int, tau: float) -> tuple[int, float]:
    """IM이 고른 칸 base 대비 예측 이득이 가장 큰 다른 허용 칸을, 그 이득이 문턱 이상일 때만 고른다. (칸, 가장 큰 예측 이득)."""
    if not mask[base] or mask.sum() < 2:
        raise ValueError("IM 선택이 허용 밖이거나 고를 조정이 없습니다.")
    with torch.no_grad():
        rel = net(torch.from_numpy(np.asarray(z, np.float32)).view(1, -1), torch.tensor([int(base)]))[0].numpy().astype(np.float64)
    if not np.all(np.isfinite(rel)):
        raise ValueError("라운드 학생 예측이 유한하지 않습니다.")
    rel = np.where(mask, rel, -np.inf)
    rel[base] = -np.inf
    k = int(rel.argmax())
    return (k if rel[k] >= float(tau) else int(base)), float(rel[k])


def load_round(folder: Path) -> tuple[c2.ShiftGainNet, dict]:
    folder = Path(folder)
    manifest = w.read(folder / "manifest.json")
    if manifest.get("kind") != KIND or w.file_hash(folder / "model.pt") != manifest["model_sha256"]:
        raise ValueError(f"NETM1B 학생이 아니거나 파일 해시가 다릅니다: {folder}")
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)["state"]
    net = c2.ShiftGainNet(int(manifest["input_size"]), state["mean"], state["std"], tuple(manifest["network"]))
    net.load_state_dict(state)
    return net.eval(), manifest


@functools.lru_cache(maxsize=16)
def _imit(folder: str, sha: str) -> m1.ImitNet:
    net, manifest = m1.load_imit(Path(folder))
    if manifest["model_sha256"] != sha:
        raise ValueError(f"흉내 학생 해시가 작업과 다릅니다: {folder}")
    return net


@functools.lru_cache(maxsize=32)
def _round(folder: str, sha: str) -> c2.ShiftGainNet:
    net, manifest = load_round(Path(folder))
    if manifest["model_sha256"] != sha:
        raise ValueError(f"라운드 학생 해시가 작업과 다릅니다: {folder}")
    return net


def ims_of(job: dict) -> dict:
    """작업의 흉내 학생 {곳: [폴더, 해시]} → {곳: 신경망}(작업자마다 한 번 읽음)."""
    return {tls: _imit(str(f), str(s)) for tls, (f, s) in job["ims"].items()}


def rounds_of(job: dict) -> dict:
    """작업의 라운드 학생 {곳: [폴더, 해시, 문턱]} → {곳: (신경망, 문턱)}."""
    return {tls: (_round(str(f), str(s)), float(t)) for tls, (f, s, t) in (job.get("rounds") or {}).items()}


# ----------------------------------------------------------------------------- 세 곳 묶음
def tls_view(conn, tls: str) -> dict:
    return {"phase": int(conn.trafficlight.getPhase(tls)), "next": round(float(conn.trafficlight.getNextSwitch(tls)), 6), "state": conn.trafficlight.getRedYellowGreenState(tls)}


class Group:
    """3곳 조정기·입력·IM(+ 라운드 학생). decide가 세 곳 판단을 모두 고르고 apply가 함께 적용한다."""

    def __init__(self, date: str, origin_s: float, labels: dict, ims: dict, rounds: dict | None = None):
        if set(ims) != set(TARGETS):
            raise ValueError(f"흉내 학생이 세 곳 모두에 있어야 합니다: {sorted(ims)}")
        self.date, self.origin_s, self.labels = str(date), float(origin_s), dict(labels)
        self.controls = {t: (c2.ShiftControl(date, origin_s, labels) if t == REFERENCE else h0.TlsShift.for_date(t, date)) for t in TARGETS}
        self.sensors = {t: (c2.LocalSensor(c) if t == REFERENCE else h0.LocalSensorX(t, c, origin_s)) for t, c in self.controls.items()}
        self.ims, self.rounds = dict(ims), dict(rounds or {})
        self.log = Counter()
        self.trail: list[tuple] | None = None              # 켜면 적용한 판단을 (시각, 곳, 현시, 길이, 조정)으로 남긴다(굴림 = 본 판 대조용)

    def attach(self, core) -> None:
        """석천사거리 TM4 시간표를 204822 조정기의 시간표로 바꾼다(값은 처음에 원본과 같다)."""
        self.controls[REFERENCE].attach(core)

    def decide(self, conn, now: float, x: np.ndarray) -> list[SimpleNamespace]:
        picks = []
        for tls in TARGETS:
            ctl = self.controls[tls]
            d = ctl.tick(conn, now)
            m1.drop_short_targets(ctl, d)
            if d is None or len(d.options) < 2:
                continue
            z = np.concatenate([x, self.sensors[tls](conn, now, d)]).astype(np.float32)
            mask = c2.option_mask(d.options)
            ik = m1.imit_choice(self.ims[tls], z, mask)
            k, best = ik, None
            if tls in self.rounds:
                net, tau = self.rounds[tls]
                k, best = round_choice(net, z, mask, ik, tau)
            picks.append(SimpleNamespace(tls=tls, d=d, z=z, im=int(SHIFTS[ik]), s=int(SHIFTS[k]), best=best))
        return picks

    def apply(self, conn, now: float, picks: list) -> bool:
        """적용하고 204822를 바꿨는지 돌려준다(석천사거리는 바뀐 계획으로 다시 본다)."""
        changed = False
        for p in picks:
            self.controls[p.tls].apply(conn, now, p.d, int(p.s))
            changed |= bool(p.s != 0 and p.tls == REFERENCE)
            if self.trail is not None:
                self.trail.append((round(float(now), 3), p.tls, int(p.d.idx), round(float(p.d.length), 3), int(p.s)))
            short = SHORT[p.tls]
            self.log[f"{short}_decisions"] += 1
            self.log[f"{short}_shift_{int(p.s):+d}"] += 1
            self.log[f"{short}_deviated"] += int(p.s != p.im)
            if p.best is not None:
                self.log[f"{short}_best_sum"] += float(p.best)
        self.log["multi_ticks"] += int(len(picks) >= 2)
        return changed

    def export_state(self, conn, now: float, decided_now: dict[str, int]) -> dict:
        """적용 전 세 곳 상태. 이번 시각 판단 지점(decided_now)은 정한 녹색에서 빼 굴림이 같은 판단을 다시 만들게 한다.
        저장 상태를 읽은 SUMO는 지금 현시가 지난 시간을 0으로 보여 주므로(NETR2 맥 점검) 지금 현시 시작 시각을 함께 남긴다."""
        out = {}
        for tls, ctl in self.controls.items():
            st = ctl.export_state()
            if tls in decided_now:
                st["decided"] = [i for i in st["decided"] if i != int(decided_now[tls])]
            out[tls] = {"shift": st, "phase": int(conn.trafficlight.getPhase(tls)), "phase_start": float(now) - float(conn.trafficlight.getSpentDuration(tls)), "view": tls_view(conn, tls)}
        return out

    def import_state(self, conn, state: dict) -> None:
        for tls, ctl in self.controls.items():
            s = state[tls]
            if tls_view(conn, tls) != s["view"]:
                raise ValueError(f"복원 뒤 {tls} 신호 {tls_view(conn, tls)}가 저장 순간 {s['view']}과 다릅니다.")
            ctl.import_state(s["shift"])
            ctl.setup(conn)
            ctl.phase_start[int(s["phase"])] = float(s["phase_start"])

    def summary(self) -> dict:
        return {"per_target": {tls: ctl.summary() for tls, ctl in self.controls.items()}, "log": dict(self.log)}


def features(feature, core, env) -> np.ndarray:
    """석천사거리 입력 120칸(NR1·NETR2 굴림과 같은 셈)."""
    return np.asarray([*feature.sensed(env), *nn.east_cells(core, env)], np.float32)


# ----------------------------------------------------------------------------- 자리(본 판·평가)
class GroupSeat(n12.NetSeat):
    """NN3MAP과 같은 석천사거리 신경망 자리(NR1). 판단마다 ① 204822 시간표 대조 ② 수집기 판단 시각 ③ TM4 관측 ④ 세 곳 판단(고른 뒤 함께 적용)
    ⑤ 석천사거리 선택(204822를 바꿨으면 다시 봄). collector가 있으면 표본 판단 시각에 적용 전 상태를 저장하고, 석천사거리 선택 뒤 굴림을 보낸다."""
    group: Group | None = None
    collector = None

    def _setup(self, env) -> None:
        super()._setup(env)
        self.group.attach(self.policy.core)

    def __call__(self, env, allowed: list[int]) -> int:
        if not self.ready:
            self._setup(env)
        raw = c1.raw_of(env)
        now = float(env.sim_step)
        group = self.group
        group.controls[REFERENCE].compare(raw, now, self.record)
        c = self.collector
        if c is not None:
            c.on_decision(env)
        policy = self.policy
        core = policy.core
        core.observe(env)
        x = policy.features(env, self.feature.sensed(env), core)
        picks = group.decide(raw, now, x)
        sample = c.maybe_snapshot(env, core, group, picks) if c is not None and picks else None
        if group.apply(raw, now, picks):
            x = policy.features(env, self.feature.sensed(env), core)
        allowed = [int(a) for a in allowed]
        if len(allowed) == 1:
            policy.stats["forced"] += 1
            action = allowed[0]
        else:
            action = policy.pick(x, allowed)
        if sample is not None:
            c.submit(sample, allowed, action)
        return action


def execute(job: dict, run_dir: Path, labels: dict) -> dict:
    """평가 한 판: NR1 + 세 곳 IM(+ 라운드 학생). NETM1A run_one과 같은 자리·같은 기록."""
    import network_eval as ne
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record: Counter = Counter()
    policy = c2.driver_policy(job)
    group = Group(job["date"], float(int(job["hour"]) * 3600 - nr_warmup()), labels, ims_of(job), rounds_of(job))
    cls = n12.seat_class(GroupSeat, {**job, "name": "N5"}, labels, record, policy=policy, group=group)
    with n12.seated(cls), nn.planner_free(None):
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "group": group.summary()}


def nr_warmup() -> float:
    import network_rl as nr
    return float(nr.WARMUP_S)


def run_job(job: dict) -> dict:
    """NETM1A job_worker와 같은 틀(작업 폴더 → 끝나면 결과만 대상 폴더, metrics.json이 마지막)."""
    import focused_eval
    started = time.monotonic()
    work, target = Path(job["work"]), Path(job["target"])
    try:
        w.configure()
        torch.set_num_threads(1)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        extra = execute(job, work, job["labels"])
        metrics = w.read(work / "metrics.json")
        metrics["nn12"] = {"name": job["name"], "code": job["code"], "job_seconds": time.monotonic() - started, "model_seed": job["model_seed"], "model_identity": job["model_identity"], "planner_free": True, "stats": extra["stats"]}
        metrics["netm1b"] = {**extra["group"], "rounds": job.get("rounds")}
        target.mkdir(parents=True, exist_ok=True)
        w.write(target / "metrics.json", metrics)
        return {"ok": True, "tag": job["tag"], "seconds": time.monotonic() - started}
    except BaseException as error:
        return {"ok": False, "tag": job["tag"], "seconds": time.monotonic() - started, "error": f"{type(error).__name__}: {error}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        focused_eval.QueueFirst = n12.ORIGINAL_SEAT


# ----------------------------------------------------------------------------- 굴림 작업자
def rollout_worker(job: dict) -> dict:
    """저장 상태에서 실제 미래로 horizon초. 첫 판단: 그 곳(job['tls'])은 후보 조정, 같은 시각 판단한 다른 곳은 IM.
    그 뒤: 석천사거리 NR1(204822를 바꾸면 바뀐 계획을 봄), 세 곳 IM, 나머지 이웃 실제 신호."""
    import network_eval as ne
    started = time.monotonic()
    env = None
    fd, trip_name = tempfile.mkstemp(prefix="nm1b_trip_", suffix=".xml")
    os.close(fd)
    fd, coll_name = tempfile.mkstemp(prefix="nm1b_coll_", suffix=".xml")
    os.close(fd)
    trip, coll = Path(trip_name), Path(coll_name)
    tls = str(job["tls"])
    try:
        w.configure()
        torch.set_num_threads(1)
        horizon = int(job["horizon_s"])
        net, stack = n3._cached_policy(job["policy_spec"])
        ims = ims_of(job)
        origin_s = float(job["origin_s"])
        with nn.planner_free(None):
            env, cons, ts, raw, snap = c1.restore(job, horizon, trip, coll)
            t0 = float(snap["t0"])
            if snap["tls"] != job["tls_204820"]:
                raise ValueError(f"저장 상태의 석천사거리 신호가 작업과 다릅니다: {snap['tls']}")
            traces: dict[str, dict] = {}
            want = {int(h) for h in job.get("trace_at", [])}
            if 0 in want:
                traces["0"] = bp.trace_table(raw)             # 불러온 순간(본 판의 적용 전 표와 견준다)
            desired, movement_of = c1.plan_of(Path(job["run_dir"]))
            greens = [p.state for p in ts.green_phases]
            feature = nn.FeaturePlanner(SimpleNamespace(env=env, movement_of=movement_of, ts=ts), float("inf"))
            core = pt.TM4Core().build(movement_of, greens, job["date"], origin_s, env, movements=feature.p0.movements)
            core.import_state(snap["tm4_state"])
            group = Group(job["date"], origin_s, job["labels"], ims)
            if want:
                group.trail = []
            group.attach(core)
            group.import_state(raw, snap["targets_state"])
            x0 = features(feature, core, env)
            picks = group.decide(raw, t0, x0)
            stored = snap["decisions"]
            if sorted(p.tls for p in picks) != sorted(stored):
                raise ValueError(f"복원 뒤 판단한 곳 {[p.tls for p in picks]}이 저장 순간 {sorted(stored)}과 다릅니다.")
            gap = 0.0
            for p in picks:
                sd = stored[p.tls]
                mine = {str(k): v for k, v in p.d.options.items()}
                if p.d.idx != int(sd["idx"]) or mine != sd["options"]:
                    raise ValueError(f"복원 뒤 {p.tls} 판단 지점·허용 조정이 저장 순간과 다릅니다: 복원 {p.d.idx} {mine}, 저장 {sd['idx']} {sd['options']}")
                gap = max(gap, float(np.max(np.abs(p.z - np.asarray(sd["z"], np.float32)))))
                if p.im != int(sd["im"]):
                    raise ValueError(f"복원 뒤 {p.tls} IM 선택 {p.im}이 저장 순간 {sd['im']}과 다릅니다.")
            if gap > 1e-5:
                raise ValueError(f"복원 뒤 입력 {INPUT_SIZE}칸이 저장 순간과 다릅니다(최대 차이 {gap:.3g}).")
            root = next(p for p in picks if p.tls == tls)
            s = int(job["candidate"])
            if s not in root.d.options:
                raise ValueError(f"{tls} 후보 조정 {s}가 허용 밖입니다: {sorted(root.d.options)}")
            for p in picks:
                p.s = s if p.tls == tls else p.im
            ctl = group.controls[tls]
            absorbed_before = int(ctl.log["absorbed"])
            x = features(feature, core, env) if group.apply(raw, t0, picks) else x0
            allowed = [int(a) for a in cons.allowed(env)]
            if allowed != [int(a) for a in job["allowed"]]:
                raise ValueError(f"복원 뒤 허용 녹색 {allowed}이 저장 순간 {job['allowed']}과 다릅니다.")
            first = allowed[0] if len(allowed) == 1 else n3.choose(net, stack, x, allowed)[0]
            if s == int(job["executed"]) and first != int(job["green_executed"]):
                raise ValueError(f"실행 조정 굴림의 석천사거리 첫 녹색 {first}이 본 판 {job['green_executed']}과 다릅니다.")
            meter = c1.NetMeter(raw, t0, desired, h0.groups_of(Path(job["run_dir"]), movement_of, tls), job["marks"])
            record = Counter()
            reference = group.controls[REFERENCE]

            def follow(e, permitted):
                now = float(e.sim_step)
                h = int(round(now - t0))
                if h in want and str(h) not in traces:
                    traces[str(h)] = bp.trace_table(raw)
                reference.compare(raw, now, record)
                core.observe(e)
                xx = features(feature, core, e)
                ps = group.decide(raw, now, xx)
                if group.apply(raw, now, ps):
                    xx = features(feature, core, e)
                permitted = [int(a) for a in permitted]
                if len(permitted) == 1:
                    return permitted[0]
                return n3.choose(net, stack, xx, permitted)[0]
            _, changed = er.drive(env, cons, follow, int(first), t0, horizon, meter.step)
            if horizon in want and str(horizon) not in traces:
                traces[str(horizon)] = bp.trace_table(raw)
            absorbed = s == 0 or int(ctl.log["absorbed"]) > absorbed_before
        env.close()
        env = None
        meter.finish(trip)
        missing = [h for h in job["marks"] if int(h) not in meter.at]
        if missing:
            raise ValueError(f"표시 지점 값이 없습니다: {missing}")
        col = ne.collision_metrics(coll, since=t0)
        return {"ok": True, "candidate": s, "first_green": int(first), "changed_by_rules": int(changed), "collisions_total": int(col["collisions_total"]), "collisions_in_204820": int(col["collisions_in_204820"]),
                "collisions_tls": ej.junction_collisions(coll, h0.tls_layout(tls)["nodes"], t0) if coll.exists() else 0, "absorbed": bool(absorbed), "collision_events_tls": h0.collision_events(coll, t0, tls),
                "timetable": {"checked": record["timetable_checked"], "mismatch": record["timetable_mismatch"]}, "z_gap": gap, "seconds": time.monotonic() - started,
                "group_log": dict(group.log), "trail": group.trail, "marks": {str(h): meter.at[int(h)] for h in job["marks"]}, "traces": traces}
    except BaseException as error:
        return {"ok": False, "candidate": job.get("candidate"), "error": f"{type(error).__name__}: {error}", "seconds": time.monotonic() - started}
    finally:
        if env is not None:
            env.close()
        trip.unlink(missing_ok=True)
        coll.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- 수집
class Collector(c1.Collector):
    """NETR1·NETR2·NETH0 Collector와 같은 복원 확인·본 판 비용 셈. 표본은 세 곳의 고를 수 있는 판단 지점(해시, 비율 1.0이면 모두),
    상태는 판단 시각마다 한 번(적용 전) 저장하고, 굴림은 표본 지점마다 그 곳의 허용 조정 모두. limit(점검용)는 곳마다 최대 지점 수."""

    def __init__(self, *args, labels: dict, ims: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels, self.ims = dict(labels), {t: list(v) for t, v in ims.items()}
        self.by_tls: dict[str, Counter] = {}
        self.stems: list[Path] = []
        self.group: Group | None = None                      # 본 판 묶음(적용한 판단 기록을 굴림과 대조)

    def maybe_snapshot(self, env, core, group: Group, picks: list) -> dict | None:
        r = self.cfg["rollout"]
        elapsed = float(env.sim_step) - float(self.handover)
        chosen = []
        for p in picks:
            cnt = self.by_tls.setdefault(p.tls, Counter())
            cnt["choices"] += 1
            self.counts["choices"] += 1
            if not c1.sampled(f"{r['salt']}|{p.tls}", self.sid, elapsed, r["fraction"]):
                continue
            cnt["hash_sampled"] += 1
            self.counts["hash_sampled"] += 1
            if elapsed > float(r["last_start_s"]):
                cnt["late_skipped"] += 1
                self.counts["late_skipped"] += 1
                continue
            if self.limit is not None and cnt["points"] >= self.limit:
                continue
            cnt["points"] += 1
            chosen.append(p)
        if not chosen:
            return None
        raw = c1.raw_of(env)
        stem = self.state_dir / f"{self.sid}_s{len(self.stems):04d}"
        self.stems.append(stem)
        now = float(env.sim_step)
        decisions = {p.tls: {"idx": int(p.d.idx), "options": {str(s): v for s, v in p.d.options.items()}, "r": p.d.r, "length": p.d.length, "im": int(p.im), "z": p.z.tolist()} for p in picks}
        snap = c1.snapshot(env, stem, core, {"date": self.window["date"], "hour": int(self.window["hour"]), "sid": self.sid, "decisions": decisions,
                                             "targets_state": group.export_state(raw, now, {p.tls: p.d.idx for p in picks})})
        self.state_bytes_max = max(self.state_bytes_max, stem.with_suffix(".xml").stat().st_size)
        er.types_only_file(Path(self.window["run_dir"]) / c1.ROUTE_NAME)
        self.counts["snapshots"] = self.counts.get("snapshots", 0) + 1
        self.counts["multi_pick_snapshots"] = self.counts.get("multi_pick_snapshots", 0) + int(len(picks) >= 2)
        return {"stem": stem, "snap": snap, "picks": chosen, "trace0": bp.trace_table(raw) if 0 in self.trace_main else None,
                "tl0": {v: float(raw.vehicle.getTimeLoss(v)) for v in raw.vehicle.getIDList()}, "elapsed": elapsed}

    def submit(self, sample: dict, allowed: list[int], action: int) -> None:
        r = self.cfg["rollout"]
        stem, snap = sample["stem"], sample["snap"]
        horizon = int(r["horizon_s"])
        base = {"stem": str(stem), "run_dir": str(self.window["run_dir"]), "eval_seed": int(self.window["eval_seed"]), "allowed": [int(a) for a in allowed], "horizon_s": horizon,
                "marks": [int(m) for m in r["marks"]], "date": str(self.window["date"]), "origin_s": float(self.window["origin_s"]), "policy_spec": self.spec,
                "labels": self.labels, "ims": self.ims, "green_executed": int(action), "tls_204820": snap["tls"]}
        for p in sample["picks"]:
            k = len(self.points)
            options = {str(s): v for s, v in p.d.options.items()}
            self.points.append({"state": f"{self.sid}_p{k:04d}", "stem": stem.name, "tls": p.tls, "t0": float(snap["t0"]), "elapsed_s": sample["elapsed"], "g": int(p.d.g), "r": p.d.r, "length": p.d.length,
                                "options": options, "executed": int(p.s), "im": int(p.im), "green_executed": int(action), "z": p.z.tolist()})
            self.by_tls[p.tls]["points_submitted"] += 1
            if sample["trace0"] is not None:
                self.main_traces[(k, 0)] = sample["trace0"]
            self.main_meter[k] = {"t0": float(snap["t0"]), "tl0": sample["tl0"], "at": None}
            for s in p.d.options:
                trace_at = list(self.trace_main) if int(s) == int(p.s) else []
                self.jobs.append((k, int(s), self.pool.submit(rollout_worker, {**base, "tls": p.tls, "candidate": int(s), "executed": int(p.s), "trace_at": trace_at})))

    def finish(self) -> dict:
        """굴림 결과를 지점에 붙이고 복원 확인(실행 조정 굴림의 표 = 본 판 표). NETH0 Collector.finish와 같되 실행 조정이 IM 선택이다."""
        r = self.cfg["rollout"]
        tol = float(r["restore_check"]["tolerance"])
        cpu, failures, errors = 0.0, [], []
        for p in self.points:
            p["rollouts"] = {s: None for s in p["options"]}
        for k, s, future in self.jobs:
            got = future.result()
            cpu += float(got.get("seconds") or 0.0)
            point = self.points[k]
            if not got["ok"]:
                failures.append(f"{point['state']}({point['tls']}) 조정 {s}: {got['error']}")
                continue
            if got["changed_by_rules"]:
                errors.append(f"{point['state']}({point['tls']}) 조정 {s}: 굴림 중 운영 규칙이 선택을 바꿈")
                continue
            if got["timetable"]["mismatch"]:
                errors.append(f"{point['state']}({point['tls']}) 조정 {s}: 204822 시간표 어긋남 {got['timetable']['mismatch']}")
                continue
            point["rollouts"][str(s)] = {key: got[key] for key in ("collisions_total", "collisions_in_204820", "collisions_tls", "collision_events_tls", "seconds", "marks", "z_gap", "absorbed", "first_green", "group_log")}
            if s == int(point["executed"]):
                by, gaps = {}, {}
                for h in self.trace_main:
                    main = self.main_traces.get((k, h))
                    mine = got["traces"].get(str(h))
                    by[str(h)] = bool(main is not None and mine is not None and bp.same_table(mine, main, tol))
                    if main is not None and mine is not None:
                        gaps[str(h)] = c1.table_gap(mine, main, tol)
                point["restore_check"] = {"by": by, "gaps": gaps, "ok": bool(by.get(str(self.check_mark), False)), "trail": self.trail_check(point, got.get("trail"))}
                main_cost = self.main_cost(k)
                if main_cost is not None:
                    roll = got["marks"][str(self.gap_mark)]
                    point["main_cost"] = main_cost
                    point["restore_check"]["cost_gap"] = {g: {"delay": round(roll[g]["delay"] - main_cost[g]["delay"], 3), "residual": roll[g]["residual"] - main_cost[g]["residual"]} for g in ("net",)}
        checked = mismatched = 0
        mismatched_by = {str(h): 0 for h in self.trace_main}
        for p in self.points:
            if "restore_check" not in p:
                p["restore_check"] = {"by": {}, "ok": False, "error": "실행 조정 굴림이 없음"}
            checked += 1
            mismatched += not p["restore_check"]["ok"]
            for h in mismatched_by:
                mismatched_by[h] += not p["restore_check"]["by"].get(h, False)
        allowed_failures = max(3, int(float(r["max_failed_rollout_fraction"]) * len(self.jobs)))
        if len(failures) > allowed_failures:
            errors.insert(0, f"굴림 실패 {len(failures)}/{len(self.jobs)}개(허용 {allowed_failures}), 첫 번째: {failures[0]}")
        self.cleanup()
        if errors:
            raise RuntimeError(f"수집 판 실패({len(errors)}건): {errors[0]}")
        gaps = [abs(p["restore_check"]["cost_gap"]["net"]["delay"]) for p in self.points if "cost_gap" in p["restore_check"]]
        drift = [p["restore_check"]["gaps"][str(self.gap_mark)]["differ"] for p in self.points if str(self.gap_mark) in p["restore_check"].get("gaps", {})]
        divergence = {"cost_gap_points": len(gaps), "net_delay_gap_abs_mean": float(np.mean(gaps)) if gaps else None, "net_delay_gap_abs_max": float(np.max(gaps)) if gaps else None,
                      "vehicles_differ_mean": float(np.mean(drift)) if drift else None}
        trails = [p["restore_check"]["trail"] for p in self.points if p["restore_check"].get("trail")]
        divergence["trail_points"] = len(trails)
        divergence["trail_same_points"] = sum(t["same"] for t in trails)
        divergence["trail_first_differ_s"] = [t["first_differ_s"] for t in trails if not t["same"]][:20]
        return {"checked": checked, "mismatched": mismatched, "mismatched_by": mismatched_by, "divergence": divergence, "rollout_cpu_seconds": cpu, "rollout_failures": len(failures), "first_failure": failures[0] if failures else None,
                "rollouts": len(self.jobs), "counts": dict(self.counts), "by_tls": {t: dict(c) for t, c in sorted(self.by_tls.items())}, "state_bytes_max": self.state_bytes_max}

    def trail_check(self, point: dict, trail: list | None) -> dict | None:
        """실행 조정 굴림이 [t0, t0 + 굴림 길이)에 적용한 세 곳 판단(시각·곳·현시·길이·조정)이 본 판과 같은가. 다르면 처음 달라진 시각(t0부터 초)."""
        if trail is None or self.group is None or self.group.trail is None:
            return None
        t0, end = float(point["t0"]), float(point["t0"]) + int(self.cfg["rollout"]["horizon_s"])
        main = [tuple(x) for x in self.group.trail if t0 - 1e-6 <= x[0] < end - 1e-6]
        mine = [tuple(x) for x in trail if x[0] < end - 1e-6]
        first = next((i for i, (a, b) in enumerate(zip(main, mine)) if a != b), None)
        if first is None and len(main) != len(mine):
            first = min(len(main), len(mine))
        same = first is None
        differ_s = None if same else round(float((main[first] if first < len(main) else mine[first])[0]) - t0, 3)
        return {"same": bool(same), "main": len(main), "rollout": len(mine), "first_differ_s": differ_s}

    def main_cost(self, k: int) -> dict | None:
        mm = self.main_meter.get(k)
        if mm is None or mm["at"] is None or self.arrivals is None:
            return None
        t0, M = mm["t0"], mm["t0"] + self.gap_mark
        desired, movement_of = c1.plan_of(Path(self.window["run_dir"]))
        arrived = {v: (a[1], a[2]) for v, a in self.arrivals.items() if t0 < a[1] <= M}
        departed = {v: d for v, d in mm["at"]["dep"].items() if d > t0}
        departed.update({v: a[0] for v, a in self.arrivals.items() if t0 < a[1] <= M and a[0] > t0 and v not in mm["tl0"]})
        return c1.mark_costs(t0, M, mm["tl0"], mm["at"]["tl"], mm["at"]["halting"], mm["at"]["pending"], departed, arrived, desired, h0.groups_of(Path(self.window["run_dir"]), movement_of, self.points[k]["tls"]))

    def cleanup(self) -> None:
        for stem in self.stems:
            Path(stem).with_suffix(".xml").unlink(missing_ok=True)
            Path(stem).with_suffix(".pkl").unlink(missing_ok=True)


def collect_window(job: dict, collector: Collector | None, labels: dict, run_dir: Path) -> dict:
    """수집 본 판 하나(12개 지도 평가의 run_window 그대로 + 상태 저장 옵션). 본 판은 IM이 운전한다(라운드 학생 없음)."""
    import contextlib
    import network_eval as ne
    window = {"date": job["date"], "hour": int(job["hour"]), "policy": "greedy", "eval_seed": int(job["eval_seed"]), "run_dir": str(run_dir), "fingerprint": n12.EVALUATION_FP}
    ej.install_metrics()
    record = Counter()
    policy = c2.driver_policy(job)
    group = Group(job["date"], float(int(job["hour"]) * 3600 - nr_warmup()), labels, ims_of(job))
    if collector is not None:
        group.trail = []
        collector.group = group
    cls = n12.seat_class(GroupSeat, {**job, "name": "N5"}, labels, record, policy=policy, group=group, collector=collector)
    states = c1.state_options() if collector is not None else contextlib.nullcontext()
    arrivals = c1.capture_arrivals(collector) if collector is not None else contextlib.nullcontext()
    with n12.seated(cls), nn.planner_free(None), states, arrivals:
        ne.run_window(window)
    return {"stats": {**policy.info(), **record}, "group": group.summary()}
