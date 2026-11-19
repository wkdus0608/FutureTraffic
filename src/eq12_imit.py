"""EQ12IM — 5-1 방법 1 흉내 학생(사전 등록 5절 '5-1 세부'). 12곳마다 신경망 하나가 선생님(EQ12TEACH 자료)의 다음 녹색 선택을 배운다.

- 학생: 입력 68칸(그 곳 자료의 평균·표준편차로 맞춤) → 64 → 64 → 녹색 4칸 점수. 허용 밖 칸을 지우고 교차 엔트로피(NETM1A 흉내와 같은 설정).
- 최종 학생: 자료 253판(11일) 전부, 곳마다 난수 42·43·44 → 36개. 날짜 보류 점검: 마지막 2일을 뺀 9일로 난수 42(보고만).
- 실행: 신경망만(numpy로 계산). 허용 칸 중 점수가 가장 큰 녹색(같으면 지금 녹색, 그다음 작은 번호). 한 판 안 12곳 모두 같은 난수의 학생.
- 평가(거르기 2일 46조각 × SUMO 난수 42): 흉내 학생 3개(138판), 선생님(46판), 고정신호(46판). 검증 2일은 쓰지 않는다(7단계).
  5-2 라운드 채택의 기준 정책 값이다(판정 아님).

사용:
  python src/eq12_imit.py make-config --teach-root <EQ12TEACH 결과 폴더>
  python src/eq12_imit.py train --data <eq12_teach/data> --out <dir> --workers 8
  python src/eq12_imit.py run --data <Drive>/eq12_teach/data --out <Drive>/eq12_im --work /content/eq12i --shard 0 --shards 4 --workers 8
  python src/eq12_imit.py one --name 20220820_08_im42_42 --out <dir> --work <dir>          (맥 점검, 모델은 <dir>/models)
  python src/eq12_imit.py summary --root <Drive>/eq12_im --out <dir> [--partial]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402

CONFIG = PROJECT / "config/eq12_im_v1.json"
EXPERIMENT = "EQ12IM_V1"
KIND = "EQ12IM_STUDENT_V1"
TRAINING = {"seeds": [42, 43, 44], "network": [64, 64], "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001, "epochs": 30, "grad_clip": 10.0}
HOLDOUT = {"dates": ["20220926", "20221030"], "seed": 42}
CODE = ("src/eq12_common.py", "src/eq12_teacher.py", "src/explore_pred.py", "src/eq12_run.py")
INPUTS = {"rules": ec.RULES, "all_red": ec.ALL_RED, "min_green": ec.MIN_GREEN, "vehicle_wait": ec.VEHICLE_WAIT}
POLICIES = ("fixc", "teacher", "im")
N_GREENS = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_config(teach_root: Path) -> dict:
    teach = json.loads((PROJECT / "config/eq12_teach_v1.json").read_text())
    netr1 = json.loads((PROJECT / "config/explore_netr1_v1.json").read_text())
    files = {}
    for w in teach["data"]["windows"]:
        name = f"data_{w['sid']}"
        with gzip.open(Path(teach_root) / "runs" / f"{name}.json.gz", "rt") as f:
            files[name] = json.load(f)["data_sha256"]
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md(v1, 5절 '5-1 세부')",
           "training": TRAINING, "holdout": HOLDOUT, "data": {"source": "eq12_teach/data/<판>.npz(EQ12TEACH_V1 자료)", "files_sha256": files},
           "screen": {"source": "config/explore_netr1_v1.json screen_windows·screen_seed", "windows": netr1["screen_windows"], "seed": int(netr1["screen_seed"])},
           "inputs_sha256": {k: _sha(p) for k, p in INPUTS.items()}, "code_sha256": {c: _sha(PROJECT / c) for c in CODE},
           "teach_config_sha256": _sha(PROJECT / "config/eq12_teach_v1.json")}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12IM 설정이 아닙니다.")
    for k, p in INPUTS.items():
        if _sha(p) != cfg["inputs_sha256"][k]:
            raise SystemExit(f"{p.name}이 설정을 만든 뒤 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    return cfg


# ----------------------------------------------------------------------------- 자료
def load_data(data_dir: Path, cfg: dict, dates: set[str] | None = None, exclude: set[str] | None = None) -> dict[str, dict]:
    """곳 → {x, y, mask, date}. 파일 해시가 설정과 같아야 한다."""
    parts: dict[str, list] = defaultdict(list)
    for name, sha in sorted(cfg["data"]["files_sha256"].items()):
        date = name.removeprefix("data_")[:8]
        if (dates is not None and date not in dates) or (exclude and date in exclude):
            continue
        path = Path(data_dir) / f"{name}.npz"
        if _sha(path) != sha:
            raise SystemExit(f"자료 파일 해시가 다릅니다: {path}")
        z = np.load(path)
        for i, x in enumerate(ec.TLS):
            sel = z["place"] == i
            if sel.any():
                parts[x].append((z["obs"][sel], z["choice"][sel].astype(np.int64), z["allowed"][sel].astype(bool), np.full(int(sel.sum()), date)))
    out = {}
    for x in ec.TLS:
        rows = parts.get(x, [])
        out[x] = {"x": np.concatenate([r[0] for r in rows]) if rows else np.zeros((0, ec.OBS_SIZE), np.float32),
                  "y": np.concatenate([r[1] for r in rows]) if rows else np.zeros(0, np.int64),
                  "mask": np.concatenate([r[2] for r in rows]) if rows else np.zeros((0, N_GREENS), bool),
                  "date": np.concatenate([r[3] for r in rows]) if rows else np.zeros(0, "<U8")}
    return out


# ----------------------------------------------------------------------------- 학생(학습은 torch, 실행은 numpy)
def scale_of(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def fit(x: np.ndarray, y: np.ndarray, mask: np.ndarray, seed: int, st: dict) -> dict:
    """곳 하나·난수 하나. 돌려줌: numpy 가중치(mean, std, w1, b1, w2, b2, w3, b3)."""
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    mean, std = scale_of(x)
    h1, h2 = st["network"]
    net = tnn.Sequential(tnn.Linear(x.shape[1], h1), tnn.ReLU(), tnn.Linear(h1, h2), tnn.ReLU(), tnn.Linear(h2, N_GREENS))
    opt = torch.optim.Adam(net.parameters(), lr=float(st["learning_rate"]), weight_decay=float(st["weight_decay"]))
    rng = np.random.default_rng(int(seed))
    X = torch.from_numpy((np.asarray(x, np.float32) - mean) / std)
    Y, M = torch.from_numpy(np.asarray(y, np.int64)), torch.from_numpy(np.asarray(mask, bool))
    net.train()
    for _ in range(int(st["epochs"])):
        order = rng.permutation(len(X))
        for k in range(0, len(order), int(st["batch_size"])):
            i = torch.from_numpy(order[k:k + int(st["batch_size"])])
            loss = F.cross_entropy(net(X[i]).masked_fill(~M[i], -1e9), Y[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(st["grad_clip"]))
            opt.step()
    net.eval()
    lin = [m for m in net if isinstance(m, tnn.Linear)]
    w = {"mean": mean, "std": std}
    for k, m in enumerate(lin, 1):
        w[f"w{k}"] = m.weight.detach().numpy().astype(np.float32)
        w[f"b{k}"] = m.bias.detach().numpy().astype(np.float32)
    return w


def scores(w: dict, z: np.ndarray) -> np.ndarray:
    """numpy 앞 계산(torch Linear: y = x Wᵀ + b). z: (n, 68) 또는 (68,)."""
    h = (np.asarray(z, np.float32) - w["mean"]) / w["std"]
    h = np.maximum(h @ w["w1"].T + w["b1"], 0.0)
    h = np.maximum(h @ w["w2"].T + w["b2"], 0.0)
    return h @ w["w3"].T + w["b3"]


def pick(score: np.ndarray, allowed, cur: int) -> int:
    """허용 칸 중 점수가 가장 큰 녹색. 같으면 지금 녹색, 그다음 작은 번호(선생님과 같은 동점 규칙)."""
    if not np.all(np.isfinite(score)):
        raise ValueError("학생 점수가 유한하지 않습니다.")
    return max(allowed, key=lambda k: (round(float(score[k]), 9), k == cur, -k))


def agreement(w: dict, d: dict) -> float | None:
    if len(d["y"]) == 0:
        return None
    s = scores(w, d["x"])
    s = np.where(d["mask"], s, -np.inf)
    return float((s.argmax(axis=1) == d["y"]).mean())


def _fit_job(args) -> tuple:
    key, x, y, mask, seed, st = args
    started = time.time()
    w = fit(x, y, mask, seed, st)
    return key, w, time.time() - started


def model_path(models: Path, tls: str, seed: int) -> Path:
    return Path(models) / f"{tls}_s{seed}.npz"


def save_model(path: Path, w: dict, meta: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **w, meta=np.array(json.dumps(meta, ensure_ascii=False)))
    tmp.replace(path)
    return _sha(path)


def load_model(path: Path) -> dict:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    if meta.get("kind") != KIND:
        raise ValueError(f"EQ12IM 학생이 아닙니다: {path}")
    return {k: z[k] for k in z.files if k != "meta"}


def train(data_dir: Path, out: Path, workers: int) -> dict:
    """최종 학생 36개 + 날짜 보류 학생 12개. out/models/<곳>_s<난수>.npz, out/models/holdout/<곳>.npz, out/models/done.json."""
    cfg = config()
    st = cfg["training"]
    models = Path(out) / "models"
    started = time.time()
    full = load_data(data_dir, cfg)
    hold = set(cfg["holdout"]["dates"])
    jobs = []
    for x in ec.TLS:
        d = full[x]
        for s in st["seeds"]:
            jobs.append(((x, s, "final"), d["x"], d["y"], d["mask"], s, st))
        keep = ~np.isin(d["date"], list(hold))
        jobs.append(((x, cfg["holdout"]["seed"], "holdout"), d["x"][keep], d["y"][keep], d["mask"][keep], cfg["holdout"]["seed"], st))
    report = {"experiment": EXPERIMENT, "training": st, "holdout": cfg["holdout"], "places": {x: {"samples": int(len(full[x]["y"]))} for x in ec.TLS}}
    hashes = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(_fit_job, j) for j in jobs]):
            (x, s, role), w, took = f.result()
            d = full[x]
            if role == "final":
                meta = {"kind": KIND, "tls": x, "seed": s, "samples": int(len(d["y"])), "training": st}
                hashes[model_path(models, x, s).name] = save_model(model_path(models, x, s), w, meta)
                report["places"][x][f"train_agreement_s{s}"] = agreement(w, d)
                report["places"][x][f"seconds_s{s}"] = round(took, 1)
            else:
                isin = np.isin(d["date"], list(hold))
                test = {k: v[isin] for k, v in d.items()}
                trainpart = {k: v[~isin] for k, v in d.items()}
                meta = {"kind": KIND, "tls": x, "seed": s, "samples": int((~isin).sum()), "training": st, "holdout_dates": sorted(hold)}
                hashes[f"holdout/{x}.npz"] = save_model(models / "holdout" / f"{x}.npz", w, meta)
                report["places"][x]["holdout_samples"] = int(isin.sum())
                report["places"][x]["holdout_agreement"] = agreement(w, test)
                report["places"][x]["holdout_train_agreement"] = agreement(w, trainpart)
                report["places"][x]["holdout_teacher_keep_share"] = float((test["y"] == _cur_of(test)).mean()) if len(test["y"]) else None
                s_hold = np.where(test["mask"], scores(w, test["x"]), -np.inf).argmax(axis=1) if len(test["y"]) else None
                report["places"][x]["holdout_student_keep_share"] = float((s_hold == _cur_of(test)).mean()) if len(test["y"]) else None
            print(f"학습 끝 {x} 난수 {s} {role} {took:.0f}초", flush=True)
    report["seconds"] = round(time.time() - started, 1)
    (models / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (models / "done.json").write_text(json.dumps({"experiment": EXPERIMENT, "models_sha256": hashes}, ensure_ascii=False, indent=1))
    return report


def _cur_of(d: dict) -> np.ndarray:
    """입력 68칸의 '지금 녹색 표시' 칸(녹색 4개 × 3칸의 첫 칸)에서 지금 녹색 번호."""
    base = 4 * 12
    cur = np.stack([d["x"][:, base + 3 * g] for g in range(N_GREENS)], axis=1)
    return cur.argmax(axis=1)


def check_models(models: Path) -> dict:
    done = json.loads((Path(models) / "done.json").read_text())
    for name, h in done["models_sha256"].items():
        if _sha(Path(models) / name) != h:
            raise SystemExit(f"학생 파일 해시가 다릅니다: {name}")
    return done


class Student:
    """chooser(sig, t, allowed) 자리. 그 곳 학생 하나(numpy)."""

    def __init__(self, w: dict):
        self.w = w
        self.stats = Counter()

    def __call__(self, sig: ec.Signal, t: int, allowed: list[int]) -> int:
        z = sig.obs(t, allowed)
        choice = pick(scores(self.w, z), sorted(allowed), int(sig.cur))
        self.stats["decisions"] += 1
        self.stats["keep"] += choice == sig.cur
        return choice


# ----------------------------------------------------------------------------- 평가 판
def jobs(cfg: dict, out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    rows = []
    s = int(cfg["screen"]["seed"])
    for d, h in cfg["screen"]["windows"]:
        d, h = str(d), int(h)
        ho = er.handover_of(d, h)
        base = {"date": d, "hour": h, "seed": s, "handover": ho, "out": str(out), "work": str(work)}
        rows.append({**base, "name": f"{d}_{h:02d}_fixc_{s}", "policy": "fixc"})
        rows.append({**base, "name": f"{d}_{h:02d}_teacher_{s}", "policy": "teacher"})
        for m in cfg["training"]["seeds"]:
            rows.append({**base, "name": f"{d}_{h:02d}_im{m}_{s}", "policy": "im", "model_seed": int(m)})
    return rows


def run_job(job: dict) -> dict:
    import eq12_run as er
    import eq12_teacher as et
    seats: dict[str, object] = {}
    if job["policy"] == "fixc":
        make = None
    elif job["policy"] == "teacher":
        def make(x):
            seats[x] = et.Teacher()
            return seats[x]
    else:
        models = Path(job["models"])

        def make(x):
            seats[x] = Student(load_model(model_path(models, x, job["model_seed"])))
            return seats[x]
    r = er.run_window(job, make)
    r["model_seed"] = job.get("model_seed")
    r["seat_stats"] = {x: (s.summary() if hasattr(s, "summary") else dict(s.stats)) for x, s in seats.items()}
    dest = Path(job["out"]) / "runs" / f"{job['name']}.json.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(r, f, ensure_ascii=False)
    tmp.replace(dest)
    return {"name": r["name"], "seconds": r["seconds"]}


def _status(path: Path, **kw) -> None:
    path.write_text(json.dumps(kw))


def run(data_dir: Path, out: Path, work: Path, shard: int, shards: int, workers: int) -> int:
    cfg = config()
    status = out / "status" / f"shard{shard}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    if shard == 0 and not (out / "models" / "done.json").exists():
        _status(status, phase="train", jobs=0, finished=0, failed=0, done=False)
        local = Path(work) / "data"
        local.mkdir(parents=True, exist_ok=True)
        names = sorted(cfg["data"]["files_sha256"])
        with ThreadPoolExecutor(16) as pool:                       # Drive 작은 파일은 복사 뒤 읽기
            list(pool.map(lambda n: shutil.copyfile(Path(data_dir) / f"{n}.npz", local / f"{n}.npz"), names))
        rep = train(local, out, workers)
        print("학습 끝", rep["seconds"], "초", flush=True)
    todo = [j for k, j in enumerate(jobs(cfg, out, work)) if k % shards == shard and not (out / "runs" / f"{j['name']}.json.gz").exists()]
    first = [j for j in todo if j["policy"] != "im"]
    later = [j for j in todo if j["policy"] == "im"]
    done = failed = 0
    print(f"조각 {shard}: 남은 판 {len(todo)}(학생 판 {len(later)})", flush=True)

    def go(batch):
        nonlocal done, failed
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_job, j): j for j in batch}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    done += 1
                    print(f"끝 {r['name']} {r['seconds']}초", flush=True)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"실패 {futs[f]['name']}: {e!r}", flush=True)
                _status(status, phase="run", jobs=len(todo), finished=done, failed=failed, done=done + failed == len(todo))
    _status(status, phase="run", jobs=len(todo), finished=0, failed=0, done=not todo)
    go(first)
    if later:
        while not (out / "models" / "done.json").exists():
            print(time.strftime("%H:%M"), "학생 기다리는 중(조각 0이 학습)", flush=True)
            time.sleep(60)
        local = Path(work) / "models"
        if local.exists():
            shutil.rmtree(local)
        shutil.copytree(out / "models", local)
        check_models(local)
        for j in later:
            j["models"] = str(local)
        go(later)
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def _load(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _paired(a: dict, b: dict, get) -> dict:
    """a, b: 조각 → 판 목록. 조각마다 평균 → 짝 비교(양수 = a가 짧음). 차 가중도 함께."""
    import explore_joint2 as ej
    wa = {k: statistics.fmean(get(r)[0] for r in v) for k, v in a.items()}
    wb = {k: statistics.fmean(get(r)[0] for r in v) for k, v in b.items()}
    p = ej._paired(wa, wb)
    tot = lambda runs: (sum(get(r)[1] for v in runs.values() for r in v), sum(get(r)[2] for v in runs.values() for r in v))  # noqa: E731
    (ta, na), (tb, nb) = tot(a), tot(b)
    ma, mb = statistics.fmean(wa.values()), statistics.fmean(wb.values())
    return {"a_s": ma, "b_s": mb, "gain_s": p["mean"], "t95": p["t95"], "windows": p["n"], "a_shorter": p["positive"],
            "a_weighted_s": ta / max(1, na), "b_weighted_s": tb / max(1, nb), "pct": 100 * (ma - mb) / mb, "pct_weighted": 100 * (ta / max(1, na) - tb / max(1, nb)) / (tb / max(1, nb))}


def _place(x):
    return lambda r: (r["places"][x]["mean_delay_s"], r["places"][x]["total_delay_s"], r["places"][x]["vehicles"])


def _net(r):
    return r["network"]["mean_delay_s"], r["network"]["total_delay_s"], r["network"]["vehicles"]


def summary(root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    want = jobs(cfg, root, Path("/tmp"))
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in want}
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(_load, have.values())))
    byname = {j["name"]: j for j in want}
    by = {p: defaultdict(list) for p in POLICIES}
    per_model = defaultdict(lambda: defaultdict(list))
    for n, r in runs.items():
        j = byname[n]
        by[j["policy"]][(j["date"], j["hour"])].append(r)
        if j["policy"] == "im":
            per_model[j["model_seed"]][(j["date"], j["hour"])].append(r)
    common = set(by["fixc"]) & set(by["teacher"]) & set(by["im"])
    sub = {p: {k: v for k, v in by[p].items() if k in common} for p in POLICIES}
    rep: dict = {"experiment": EXPERIMENT, "runs": len(runs), "expected_runs": len(want), "missing": missing[:20], "windows": len(common)}
    tr = Path(root) / "models" / "train_report.json"
    rep["training"] = json.loads(tr.read_text()) if tr.exists() else None
    if common:
        rows = {}
        for x in [*ec.TLS, "network"]:
            get = _net if x == "network" else _place(x)
            rows[x] = {"im_vs_fixc": _paired(sub["im"], sub["fixc"], get), "teacher_vs_fixc": _paired(sub["teacher"], sub["fixc"], get),
                       "im_vs_teacher": _paired(sub["im"], sub["teacher"], get)}
        rep["compare"] = rows
        rep["per_model_network"] = {str(m): _paired({k: v for k, v in pm.items() if k in common}, sub["fixc"], _net) for m, pm in sorted(per_model.items())}
        ims = [r for v in sub["im"].values() for r in v]
        rep["safety"] = {x: {"collisions": sum(r["place_collisions"][x] for r in ims), "min_green_violations": sum(r["signals"][x].get("min_green_violations", 0) for r in ims),
                             "ped_infeasible": sum(r["signals"][x].get("ped_infeasible", 0) for r in ims),
                             "keep_share": sum(r["seat_stats"][x].get("keep", 0) for r in ims) / max(1, sum(r["seat_stats"][x].get("decisions", 0) for r in ims))} for x in ec.TLS}
        rep["collisions_total"] = {p: sum(r.get("collisions_total") or 0 for v in sub[p].values() for r in v) for p in POLICIES}
    out.mkdir(parents=True, exist_ok=True)
    (out / "im_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / "im_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    lines = [f"# {rep['experiment']} 5-1 흉내 학생(판 {rep['runs']}/{rep['expected_runs']}, 거르기 2일 {rep['windows']}조각, 판정 아님)", ""]
    t = rep.get("training")
    if t:
        lines += ["## 학습(곳마다 신경망 64-64, 난수 3개)", "", "| 곳 | 자료 | 학습 일치율(난수 42·43·44) | 날짜 보류 일치율(9일로 배워 0926·1030) |", "|---|---:|---|---:|"]
        for x, v in t["places"].items():
            tr = " · ".join(f"{v.get(f'train_agreement_s{s}', 0):.3f}" for s in t["training"]["seeds"])
            lines.append(f"| {x} | {v['samples']:,} | {tr} | {v.get('holdout_agreement') or 0:.3f} |")
        lines.append("")
    if rep.get("compare"):
        lines += ["## 거르기 2일(SUMO 난수 42): 고정신호·선생님·흉내(학생 3개 평균), 양수 = 앞쪽이 짧음", "",
                  "| 곳 | 고정신호 | 선생님 | 흉내 | 흉내 감소율 | 흉내 − 고정 [t95] | 선생님 감소율 | 흉내 − 선생님 [t95] | 차 가중 흉내 감소율 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for x, v in rep["compare"].items():
            a, b, c = v["im_vs_fixc"], v["teacher_vs_fixc"], v["im_vs_teacher"]
            lines.append(f"| {'도로망' if x == 'network' else x} | {a['b_s']:.2f} | {b['a_s']:.2f} | {a['a_s']:.2f} | {a['pct']:+.1f}% | {a['gain_s']:+.2f} [{a['t95'][0]:+.2f}, {a['t95'][1]:+.2f}] | "
                         f"{b['pct']:+.1f}% | {c['gain_s']:+.2f} [{c['t95'][0]:+.2f}, {c['t95'][1]:+.2f}] | {a['pct_weighted']:+.1f}% |")
        lines += ["", "학생별 도로망(고정신호 대비): " + ", ".join(f"난수 {m} {v['a_s']:.2f}초({v['pct']:+.1f}%)" for m, v in rep["per_model_network"].items()), "",
                  "| 곳 | 교차로 안 충돌 | 최소 녹색 위반 | 보행 불가 | 흉내 유지 비율 |", "|---|---:|---:|---:|---:|"]
        for x, s in rep["safety"].items():
            lines.append(f"| {x} | {s['collisions']} | {s['min_green_violations']} | {s['ped_infeasible']} | {s['keep_share']:.2f} |")
        lines += ["", "도로망 충돌(판 합): " + ", ".join(f"{p} {n}" for p, n in rep["collisions_total"].items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--teach-root", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--workers", type=int, default=1)
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--workers", type=int, default=1)
    o = sub.add_parser("one")
    o.add_argument("--name", required=True)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--work", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        c = make_config(a.teach_root)
        print(json.dumps({"data_files": len(c["data"]["files_sha256"]), "screen": len(c["screen"]["windows"])}))
        return 0
    if a.cmd == "train":
        rep = train(a.data, a.out, a.workers)
        print(json.dumps({x: {k: v[k] for k in v if "agreement" in k} for x, v in rep["places"].items()}, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "run":
        return run(a.data, a.out, a.work, a.shard, a.shards, a.workers)
    if a.cmd == "one":
        job = next(j for j in jobs(config(), a.out, a.work) if j["name"] == a.name)
        if job["policy"] == "im":
            check_models(a.out / "models")
            job["models"] = str(a.out / "models")
        print(json.dumps(run_job(job), ensure_ascii=False))
        return 0
    rep = summary(a.root, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
