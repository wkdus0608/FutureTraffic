"""EQ12P2X(추가 탐색) — 방법 2 공유 PPO 이어 학습(사전 등록 12절, 358절).

EQ12P2의 난수 42·43·44 체크포인트(1,500판)를 새 폴더로 넘겨받아, eq12_ppo.train으로 3,000판까지 그대로 이어 간다.
설정·보상·판 순서·학습기는 6단계와 같다(eq12_ppo를 고치지 않음, EQ12FINAL 설정이 그 지문을 확인함).
저장 2,000·2,500·3,000판 → 후보 9개 → 거르기 46조각 × SUMO 난수 3 → 가장 짧은 후보가 p2s43e1500보다 +0.2초 이상·하한 > 0이면 바꾼다.

Drive 구조: eq12_p2x/{train/seed_<n>, runs, status, check, summary, logs}.

사용:
  .venv/bin/python src/eq12_ppo_more.py make-config --p2 <eq12_p2>
  .venv/bin/python src/eq12_ppo_more.py adopt --seed 42 --p2 <eq12_p2> --out <dir>                (체크포인트 넘겨받기만)
  .venv/bin/python src/eq12_ppo_more.py train --seed 42 --p2 <eq12_p2> --out <dir> --work <dir> --workers 8 [--episodes 1504]
  .venv/bin/python src/eq12_ppo_more.py run --im <eq12_im> --p2 <eq12_p2> --out <Drive>/eq12_p2x --work /content/eq12px --shard 0 --workers 8
  .venv/bin/python src/eq12_ppo_more.py summary --root <eq12_p2x> --p2 <eq12_p2> --im <eq12_im> --r1 <eq12_r1> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_imit as im  # noqa: E402
import eq12_ppo as pp  # noqa: E402
import eq12_round as rd  # noqa: E402

CONFIG = PROJECT / "config/eq12_p2x_v1.json"
EXPERIMENT = "EQ12P2X_V1"
START = 1500
BUDGET = 3000
MARKS = [2000, 2500, 3000]
BASE_CANDIDATE = (43, 1500)
ADOPT = {"min_gain_s": 0.2}
SHARDS = 4
CODE = ("src/eq12_ppo.py", "src/eq12_common.py", "src/eq12_run.py", "src/eq12_round.py", "src/eq12_imit.py", "src/explore_joint2.py", "src/network_eval.py", "src/focused_sumo.py")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- 설정
def make_config(p2_root: Path) -> dict:
    p2c = pp.config()
    p2s = json.loads((Path(p2_root) / "summary" / "p2_summary.json").read_text())
    if p2s["decision"]["method2_final"] != pp.cand_name(*BASE_CANDIDATE):
        raise SystemExit(f"EQ12P2 방법 2 최종이 {pp.cand_name(*BASE_CANDIDATE)}가 아닙니다: {p2s['decision']}")
    ckpt = {}
    for s in p2c["training"]["seeds"]:
        d = Path(p2_root) / "train" / f"seed_{s}"
        meta = json.loads((d / "checkpoint.json").read_text())
        if meta["episodes"] != START or _sha(d / "checkpoint.pt") != meta["sha256"]:
            raise SystemExit(f"EQ12P2 난수 {s} 체크포인트가 {START}판 끝 상태가 아닙니다: {meta}")
        ckpt[str(s)] = {"sha256": meta["sha256"], "episodes": meta["episodes"]}
    cfg = {"experiment": EXPERIMENT, "prereg": "results/explore/eq12_20261118/사전등록.md 12절(추가 탐색, 방법 2 이어 학습)",
           "start": START, "budget": BUDGET, "marks": MARKS, "adopt": ADOPT, "base_candidate": pp.cand_name(*BASE_CANDIDATE),
           "p2_decision": p2s["decision"], "p2_checkpoints": ckpt, "p2_config_sha256": _sha(pp.CONFIG),
           "code_sha256": {c: _sha(PROJECT / c) for c in CODE}}
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG).read_text())
    if cfg.get("experiment") != EXPERIMENT:
        raise SystemExit("EQ12P2X 설정이 아닙니다.")
    if _sha(pp.CONFIG) != cfg["p2_config_sha256"]:
        raise SystemExit("EQ12P2 설정이 바뀌었습니다.")
    for c, h in cfg["code_sha256"].items():
        if _sha(PROJECT / c) != h:
            raise SystemExit(f"{c}가 설정을 만든 뒤 바뀌었습니다.")
    return cfg


def identity_of(p2c: dict, seed: int, budget: int, marks: list[int]) -> dict:
    """eq12_ppo.train이 만드는 체크포인트 신원과 같은 모양(설정은 6단계 그대로, 예산·저장만 바뀜)."""
    return {"experiment": pp.EXPERIMENT, "seed": int(seed), "network": p2c["network"], "settings": dict(p2c["ppo"]), "episodes": int(budget), "marks": [int(m) for m in marks],
            "scale_sha256": p2c["scale"]["obs_sha256"], "until_s": None}


# ----------------------------------------------------------------------------- 체크포인트 넘겨받기
def adopt(seed: int, p2_root: Path, out: Path, cfg: dict, budget: int = BUDGET, marks: list[int] | None = None) -> dict:
    """EQ12P2 체크포인트(1,500판)를 확인하고, 새 예산·저장의 신원으로 out/train/seed_<n>/에 옮긴다. 이미 있으면 그대로 둔다."""
    import torch
    p2c = pp.config()
    marks = list(marks or MARKS)
    dest = Path(out) / "train" / f"seed_{seed}"
    if (dest / "checkpoint.pt").exists():
        return {"seed": seed, "adopted": False, "reason": "이미 넘겨받음"}
    src = Path(p2_root) / "train" / f"seed_{seed}"
    want = cfg["p2_checkpoints"][str(seed)]
    if _sha(src / "checkpoint.pt") != want["sha256"]:
        raise SystemExit(f"EQ12P2 난수 {seed} 체크포인트 해시가 설정과 다릅니다.")
    p = torch.load(src / "checkpoint.pt", map_location="cpu", weights_only=False)
    old_identity = identity_of(p2c, seed, p2c["training"]["episodes"], p2c["training"]["marks"])
    if p.get("kind") != pp.KIND or p.get("identity") != old_identity or p["state"]["episodes"] != START or p["learner"]["updates"] < 1:
        raise SystemExit(f"EQ12P2 난수 {seed} 체크포인트가 예상과 다릅니다(신원·판 수).")
    p["identity"] = identity_of(p2c, seed, budget, marks)
    p["continued_from"] = {"experiment": pp.EXPERIMENT, "checkpoint_sha256": want["sha256"], "episodes": START}
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "checkpoint.pt.tmp"
    torch.save(p, tmp)
    sha = _sha(tmp)
    tmp.replace(dest / "checkpoint.pt")
    pp._write_json(dest / "checkpoint.json", {"sha256": sha, "episodes": START, "updated_unix": time.time(), "continued_from": p["continued_from"]})
    for m in p2c["training"]["marks"]:                       # 앞 저장 판은 참고로 함께 옮긴다(거르기 대상 아님)
        if (src / "marks" / f"e{m}").exists():
            shutil.copytree(src / "marks" / f"e{m}", dest / "marks_p2" / f"e{m}", dirs_exist_ok=True)
    return {"seed": seed, "adopted": True, "updates": p["learner"]["updates"], "episodes": p["state"]["episodes"], "saved_marks": p["state"]["saved_marks"]}


def train(seed: int, p2_root: Path, out: Path, work: Path, workers: int, cfg: dict, episodes: int | None = None) -> dict:
    """넘겨받은 뒤 eq12_ppo.train으로 이어 간다. episodes는 맥 점검용(작게)."""
    budget = int(episodes or BUDGET)
    marks = MARKS if episodes is None else [budget]
    adopt(seed, p2_root, out, cfg, budget, marks)
    return pp.train(seed, out, work, workers, pp.config(), episodes=budget, marks=marks)


# ----------------------------------------------------------------------------- 거르기
def candidates() -> list[tuple[int, int]]:
    return [(s, m) for m in MARKS for s in pp.SEEDS]


def screen_jobs(out: Path, work: Path) -> list[dict]:
    import eq12_run as er
    p2c = pp.config()
    rows = []
    for seed, mark in candidates():
        for d, h in p2c["screen"]["windows"]:
            d, h = str(d), int(h)
            for s in p2c["screen"]["seeds"]:
                rows.append({"name": f"{d}_{h:02d}_{pp.cand_name(seed, mark)}_{s}", "date": d, "hour": h, "seed": int(s), "policy": "p2x", "train_seed": int(seed), "mark": int(mark),
                             "handover": er.handover_of(d, h), "out": str(out), "work": str(work)})
    return rows


def shard_candidates(shard: int) -> list[tuple[int, int]]:
    """조각 0~2 = 그 난수의 3,000판, 조각 3 = 세 난수의 2,000·2,500판(나오는 대로)."""
    if shard < len(pp.SEEDS):
        return [(pp.SEEDS[shard], MARKS[-1])]
    return [(s, m) for m in MARKS[:-1] for s in pp.SEEDS]


def _screen(cands: list[tuple[int, int]], out: Path, work: Path, workers: int, status: Path) -> tuple[int, int]:
    all_jobs = screen_jobs(out, work / "runs")
    done = failed = 0
    total = sum(1 for j in all_jobs if (j["train_seed"], j["mark"]) in cands)
    for seed, mark in cands:
        src = out / "train" / f"seed_{seed}" / "marks" / f"e{mark}"
        while not (src / "manifest.json").exists():
            pp._write_json(status, {"phase": "screen-wait", "waiting": pp.cand_name(seed, mark), "jobs": total, "finished": done, "failed": failed, "done": False, "ok": True})
            print(time.strftime("%H:%M"), f"{pp.cand_name(seed, mark)} 저장을 기다리는 중", flush=True)
            time.sleep(300)
        dest = work / "marks" / pp.cand_name(seed, mark)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest)
        pp.load_mark(dest)
        mine = [j for j in all_jobs if (j["train_seed"], j["mark"]) == (seed, mark)]
        todo = [{**j, "model": str(dest)} for j in mine if not (out / "runs" / f"{j['name']}.json.gz").exists()]
        done += len(mine) - len(todo)
        with rd.pool_of(workers) as pool:
            futs = {pool.submit(pp.screen_job, j): j for j in todo}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    done += 1
                    print(f"거르기 끝 {r['name']} {r['seconds']}초", flush=True)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"거르기 실패 {futs[f]['name']}: {e!r}", flush=True)
                pp._write_json(status, {"phase": "screen", "jobs": total, "finished": done, "failed": failed, "done": False, "ok": failed == 0})
    return done, failed


# ----------------------------------------------------------------------------- Colab 조각 실행
def run(im_root: Path, p2_root: Path, out: Path, work: Path, shard: int, workers: int) -> int:
    cfg = config()
    out, work = Path(out), Path(work)
    status = out / "status" / f"shard{shard}.json"
    chk = out / "check" / f"shard{shard}.json"
    if not chk.exists():
        pp._write_json(status, {"phase": "check", "done": False, "ok": True})
        rep = pp.check(im_root, out / "check" / f"shard{shard}", work / "check", workers)
        for s in pp.SEEDS:                                     # 넘겨받을 체크포인트 해시(조각마다 같이 확인)
            rep[f"p2_checkpoint_{s}_same"] = _sha(Path(p2_root) / "train" / f"seed_{s}" / "checkpoint.pt") == cfg["p2_checkpoints"][str(s)]["sha256"]
        rep["ok"] = bool(rep.get("ok") and all(rep[f"p2_checkpoint_{s}_same"] for s in pp.SEEDS))
        pp._write_json(chk, rep)
        print("점검", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
    rep = json.loads(chk.read_text())
    if not rep.get("ok"):
        pp._write_json(status, {"phase": "check", "done": True, "ok": False, "failed": 1, "check": rep})
        print("점검 실패 — 본 실행을 하지 않습니다", json.dumps(rep, ensure_ascii=False, default=float), flush=True)
        return 1
    if shard < len(pp.SEEDS):
        seed = pp.SEEDS[shard]
        pp._write_json(status, {"phase": "train", "seed": seed, "done": False, "ok": True})
        st = train(seed, p2_root, out, work / "train", workers, cfg)
        if not st["finished"]:
            pp._write_json(status, {"phase": "train", "seed": seed, "done": True, "ok": False, "failed": 1})
            return 1
    done, failed = _screen(shard_candidates(shard), out, work, workers, status)
    pp._write_json(status, {"phase": "done", "jobs": done + failed, "finished": done, "failed": failed, "done": True, "ok": failed == 0})
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------------- 요약
def summary(root: Path, p2_root: Path, im_root: Path, r1_root: Path, out: Path, partial: bool = False) -> dict:
    cfg = config()
    p2c = pp.config()
    root = Path(root)
    base = pp.cand_name(*BASE_CANDIDATE)
    paths = {j["name"]: root / "runs" / f"{j['name']}.json.gz" for j in screen_jobs(root, Path("/tmp"))}
    for d, h in p2c["screen"]["windows"]:
        for s in p2c["screen"]["seeds"]:
            w = f"{d}_{int(h):02d}"
            paths[f"{w}_{base}_{s}"] = Path(p2_root) / "runs" / f"{w}_{base}_{s}.json.gz"
            paths[f"{w}_fixc_{s}"] = (Path(im_root) if s == 42 else Path(r1_root)) / "runs" / f"{w}_fixc_{s}.json.gz"
            paths[f"{w}_R05_{s}"] = Path(r1_root) / "runs" / f"{w}_R05_{s}.json.gz"
    have = {n: p for n, p in paths.items() if p.exists()}
    missing = sorted(set(paths) - set(have))
    if missing and not partial:
        raise SystemExit(f"끝나지 않은 판 {len(missing)}개: {missing[:5]}")
    with ThreadPoolExecutor(16) as pool:
        runs = dict(zip(have, pool.map(rd._load, have.values())))
    names = [pp.cand_name(s, m) for s, m in candidates()]
    pols = ["fixc", "R05", base, *names]
    by = {p: defaultdict(list) for p in pols}
    for n, r in runs.items():
        d, h, p, s = n.split("_")
        by[p][(d, int(h))].append(r)
    ns = len(p2c["screen"]["seeds"])
    full = [w for w in by["fixc"] if all(len(by[p].get(w, [])) == ns for p in pols)]
    sub = {p: {w: by[p][w] for w in full} for p in pols}
    rep: dict = {"experiment": EXPERIMENT, "base": base, "runs": len(runs), "expected_runs": len(paths), "missing": missing[:20], "windows": len(full)}
    if full:
        rows = {c: {"vs_base": im._paired(sub[c], sub[base], im._net), "vs_fixc": im._paired(sub[c], sub["fixc"], im._net), "vs_R05": im._paired(sub[c], sub["R05"], im._net),
                    "keep_share": pp._keep([r for v in sub[c].values() for r in v]),
                    "place_collisions": sum(sum(r["place_collisions"].values()) for v in sub[c].values() for r in v),
                    "collisions_total": sum(r.get("collisions_total") or 0 for v in sub[c].values() for r in v)} for c in names}
        rows[base] = {"vs_fixc": im._paired(sub[base], sub["fixc"], im._net), "vs_R05": im._paired(sub[base], sub["R05"], im._net)}
        rep["compare"] = rows
        best = min(names, key=lambda c: rows[c]["vs_fixc"]["a_s"])
        b = rows[best]["vs_base"]
        complete = len(full) == len(p2c["screen"]["windows"])
        rep["decision"] = {"best": best, "gain_vs_base_s": b["gain_s"], "t95": b["t95"], "network_s": rows[best]["vs_fixc"]["a_s"],
                           "replace": bool(complete and b["gain_s"] >= float(cfg["adopt"]["min_gain_s"]) and b["t95"][0] > 0), "complete": complete}
        rep["decision"]["method2_final"] = best if rep["decision"]["replace"] else base
        rep["places"] = {x: im._paired(sub[best], sub[base], im._place(x)) for x in ec.TLS}
        by_mark = {m: statistics.fmean(rows[pp.cand_name(s, m)]["vs_fixc"]["a_s"] for s in pp.SEEDS) for m in MARKS}
        rep["mark_means"] = by_mark
    rep["training"] = {}
    for s in pp.SEEDS:
        hp = root / "train" / f"seed_{s}" / "history.json"
        if hp.exists():
            h = json.loads(hp.read_text())["history"]
            byp = defaultdict(list)
            for row in h:
                if row.get("network_mean_delay_s") is not None:
                    byp[int(row["pass"])].append(row["network_mean_delay_s"])
            rep["training"][str(s)] = {"by_pass": {str(p): statistics.fmean(v) for p, v in sorted(byp.items())}, "episodes": len(h)}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pp._write_json(out / "p2x_summary.json", rep)
    (out / "p2x_summary.md").write_text(markdown(rep))
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['experiment']} 방법 2 이어 학습(1,500 → 3,000판, 판 {rep['runs']}/{rep['expected_runs']}, 거르기 2일 {rep['windows']}조각 × 난수 3, 추가 탐색)", ""]
    if not rep.get("compare"):
        return "\n".join(L) + "(판이 모자람)\n"
    b = rep["compare"][rep["base"]]
    L += ["| 후보 | 도로망 | 고정신호 대비 | − p2s43e1500 [t95] | − R05 [t95] | 유지 비율 | 충돌(교차로 안·도로망) |", "|---|---:|---:|---:|---:|---:|---|",
          f"| {rep['base']}(지금 최종) | {b['vs_fixc']['a_s']:.2f} | {b['vs_fixc']['pct']:+.1f}% | — | {b['vs_R05']['gain_s']:+.2f} | — | — |"]
    for c, v in rep["compare"].items():
        if c == rep["base"]:
            continue
        f, g, r = v["vs_fixc"], v["vs_base"], v["vs_R05"]
        L.append(f"| {c} | {f['a_s']:.2f} | {f['pct']:+.1f}% | {g['gain_s']:+.2f} [{g['t95'][0]:+.2f}, {g['t95'][1]:+.2f}] | {r['gain_s']:+.2f} [{r['t95'][0]:+.2f}, {r['t95'][1]:+.2f}] | "
                 f"{(v['keep_share'] or 0):.2f} | {v['place_collisions']}·{v['collisions_total']} |")
    d = rep["decision"]
    L += ["", f"고르기: **{d['best']}**(− p2s43e1500 {d['gain_vs_base_s']:+.2f} [{d['t95'][0]:+.2f}, {d['t95'][1]:+.2f}]) → {'바꿈' if d['replace'] else '그대로'}, 방법 2(이어 학습) = {d['method2_final']}",
          "저장별 평균 도로망: " + ", ".join(f"{m}판 {v:.2f}" for m, v in rep["mark_means"].items()),
          "곳마다(고른 후보 − p2s43e1500): " + ", ".join(f"{x} {v['gain_s']:+.2f}" for x, v in rep["places"].items())]
    for s, t in rep["training"].items():
        L.append(f"학습 난수 {s}(바퀴별 학습 판 도로망): " + ", ".join(f"{p} {v:.1f}" for p, v in t["by_pass"].items()))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- 명령
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--p2", type=Path, required=True)
    a_ = sub.add_parser("adopt")
    a_.add_argument("--seed", type=int, required=True)
    a_.add_argument("--p2", type=Path, required=True)
    a_.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--p2", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--episodes", type=int, help="맥 점검: 1,500판 뒤 이 판까지만")
    r = sub.add_parser("run")
    r.add_argument("--im", type=Path, required=True)
    r.add_argument("--p2", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--p2", type=Path, required=True)
    s.add_argument("--im", type=Path, required=True)
    s.add_argument("--r1", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-config":
        cfg = make_config(a.p2)
        print(json.dumps({k: cfg[k] for k in ("start", "budget", "marks", "base_candidate")}, ensure_ascii=False))
        return 0
    if a.cmd == "adopt":
        print(json.dumps(adopt(a.seed, a.p2, a.out, config()), ensure_ascii=False))
        return 0
    if a.cmd == "train":
        st = train(a.seed, a.p2, a.out, a.work, a.workers, config(), a.episodes)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
        return 0
    if a.cmd == "run":
        return run(a.im, a.p2, a.out, a.work, a.shard, a.workers)
    rep = summary(a.root, a.p2, a.im, a.r1, a.out, a.partial)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
