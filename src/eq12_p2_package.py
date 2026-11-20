"""EQ12P2(6단계 방법 2 공유 PPO) Colab 묶음(FutureTraffic_EQ12P2.zip)과 노트북 4개를 만든다.
조각 0·1·2 = 점검 → 난수 42·43·44 학습(1,500판) → 그 난수의 마지막 저장 거르기. 조각 3 = 점검 → 세 난수의 500·1,000판 저장을 나오는 대로 거르기 → 요약.
비교용 고정신호·IM·R05 판은 Drive eq12_im·eq12_r1(345~350절). 이전 묶음·노트북·결과는 건드리지 않는다.
  .venv/bin/python src/eq12_p2_package.py
  .venv/bin/python src/eq12_p2_package.py --verify <zip>
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import eq12_r1_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12P2.zip"
SHARDS = 4
SEEDS = (42, 43, 44)
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12P2_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12P2_V1"
PREREG = prev.PREREG
EXTRA_FILES = prev.EXTRA_FILES
REQUIRED_FILES = ("src/eq12_ppo.py", "src/eq12_p2_package.py", "config/eq12_p2_v1.json", "tests/test_eq12_ppo.py",
                  *(f for f in prev.REQUIRED_FILES if not f.startswith("notebooks/EQ12R1_")), *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_EQ12R1.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"EQ12R1_V1", "EQ12R1 전용 ZIP이 아닙니다"', '"EQ12P2_V1", "EQ12P2 전용 ZIP이 아닙니다"').replace("eq12r1_verified_package", "eq12p2_verified_package")
assert '"EQ12P2_V1"' in ZIP_CELL and "EQ12R1" not in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12P2 — 6단계 방법 2: 12곳이 신경망 하나를 함께 쓰는 PPO(빈 신경망에서), 조각 {shard} (네 조각을 런타임 하나씩)

방법 2입니다. 12곳이 같은 신경망 하나(입력 = 그 곳 68칸 + 곳 구분 12칸, 64-64)로 다음 녹색을 고르고, 곳마다 '그 곳 지연'을 줄이는 쪽으로 PPO가 배웁니다.
선생님·흉내 자료는 쓰지 않습니다. 학습 판은 방법 1과 같은 253조각, 거르기는 방법 1과 같은 46조각 × SUMO 난수 3개입니다.

**이 노트북(조각 {shard})이 하는 일:** {role}

방법은 `results/explore/eq12_20261118/사전등록.md`(v1) 5절 '6단계 방법 2 세부'에 적었습니다.

- 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작하세요.
- 처음 약 3분은 점검입니다(밤 조각을 다시 돌려 Drive `eq12_im` 저장 판과 같은지, 짧은 학습 판 하나의 장부가 맞는지). 다르면 멈춥니다.
- 끊기면(Colab 24시간 상한 포함) 그 노트북만 다시 **모두 실행**하세요. 학습은 마지막 갱신부터, 거르기는 끝난 판을 건너뛰고 이어 갑니다.
- **요약 노트북은 따로 없습니다.** {last}
"""
ROLE_TRAIN = "난수 {seed}로 1,500판을 학습합니다(어림 15~19시간, 8판씩 함께 돌고 한 번 갱신). 끝나면 이 난수의 마지막 저장(1,500판)을 거르기 138판으로 잽니다(약 1.5시간)."
ROLE_SCREEN = "세 난수(42·43·44)의 500판·1,000판 저장이 나오는 대로 거르기 138판씩(모두 828판) 잽니다. 처음 몇 시간은 저장을 기다립니다."
LAST_3 = "이 조각(3)은 자기 일이 끝나면 다른 세 조각을 기다렸다가 요약까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_p2/summary/`."
LAST_N = "이 조각이 끝나도 따로 할 일은 없습니다. 요약은 조각 3 노트북이 만듭니다."

SETUP = prev.SETUP.replace("FutureTraffic_EQ12R1", "FutureTraffic_EQ12P2").replace('OUT = DRIVE / "eq12_r1"', 'OUT = DRIVE / "eq12_p2"')
assert "FutureTraffic_EQ12P2" in SETUP and 'OUT = DRIVE / "eq12_p2"' in SETUP and "EQ12R1" not in SETUP

RUN_CELL = '''# 점검 → (조각 0~2) 학습 → 거르기. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
IM_ROOT, R1_ROOT = DRIVE / "eq12_im", DRIVE / "eq12_r1"
assert (IM_ROOT / "models" / "done.json").exists() and (IM_ROOT / "runs").exists(), "Drive eq12_im(5-1 결과)이 없습니다."
assert (R1_ROOT / "runs").exists() and (R1_ROOT / "summary" / "r1_summary.md").exists(), "Drive eq12_r1(5-2 결과)이 없습니다."
LOGS = OUT / "logs" / f"shard{SHARD}"
SEEDS = (42, 43, 44)

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    if s.get("phase") == "train":
        t = colab.read_json(OUT / "train" / f"seed_{SEEDS[SHARD]}" / "status.json") or {}
        last = t.get("last") or {}
        return (f"[학습 난수 {SEEDS[SHARD]}] {t.get('episodes', 0)}/{t.get('budget', '?')}판, 최근 학습 판 도로망 {t.get('recent_network_s')}, "
                f"버림 {t.get('discarded', 0)}, {t.get('hours', 0):.1f}시간, 한 바퀴 {last.get('round_seconds')}초")
    return f"[{s.get('phase', '?')}] {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 기다림 {s.get('waiting', '-')}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12p2_shard{SHARD}": ["src/eq12_ppo.py", "run", "--im", str(IM_ROOT), "--out", str(OUT), "--work", "/content/eq12p", "--shard", str(SHARD), "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 일은 건너뜁니다)."
print("이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 3만) 네 조각이 모두 끝날 때까지 5분마다 확인한 뒤 요약(SUMO 없음). 고정신호·IM·R05 판은 Drive eq12_im·eq12_r1/runs.
def statuses():
    return [colab.read_json(OUT / "status" / f"shard{s}.json") or {} for s in range(4)]

while True:
    ss = statuses()
    if any(s.get("ok") is False or (s.get("done") and s.get("failed", 0)) for s in ss):
        raise AssertionError(f"멈춘 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
    if all(s.get("phase") == "done" and s.get("done") for s in ss):
        break
    print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('phase', '?')} {s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
    time.sleep(300)
code = colab.run_live(["src/eq12_ppo.py", "summary", "--root", str(OUT), "--im", str(DRIVE / "eq12_im"), "--r1", str(DRIVE / "eq12_r1"), "--out", str(OUT / "summary")], WORKSPACE, check=False)
if (OUT / "summary" / "p2_summary.md").exists():
    display(Markdown((OUT / "summary" / "p2_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == SHARDS - 1 else [])
    role = ROLE_TRAIN.format(seed=SEEDS[shard]) if shard < len(SEEDS) else ROLE_SCREEN
    intro = RUN_INTRO.format(shard=shard, role=role, last=LAST_3 if shard == SHARDS - 1 else LAST_N)
    return _wrap([prev.prev._cell("markdown", intro)] + [prev.prev._cell("code", c) for c in steps])


def write_notebooks() -> dict[str, str]:
    out = {}
    for name, path in NOTEBOOKS.items():
        nb = notebook(name)
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"{path.name}[{i}]", "exec")
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        path.write_text(text)
        out[path.name] = hashlib.sha256(text.encode()).hexdigest()
    return out


def drive_folders() -> list[str]:
    """여러 런타임이 동시에 쓰는 Drive 폴더(미리 만들어 둔다, 272절)."""
    return ["runs", "status", "summary", "check", "train", *(f"train/seed_{s}" for s in SEEDS), *(f"train/seed_{s}/marks" for s in SEEDS),
            *(f"check/shard{s}" for s in range(SHARDS)), *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12P2 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12P2 묶음에 필요한 파일이 없습니다: {name}")
    return manifest


def build_package(out: Path = OUT) -> dict:
    import focused_package as original

    out = Path(out).resolve()
    if out.name in PROTECTED_NAMES:
        raise ValueError("이전 실험 묶음을 덮어쓸 수 없습니다.")
    original.check_before_packing(False)
    notebook_sha = write_notebooks()
    paths = set(original.files())
    paths.update(PROJECT / name for name in (*EXTRA_FILES, *REQUIRED_FILES))
    for name in (*REQUIRED_FILES, *EXTRA_FILES):
        if not (PROJECT / name).is_file():
            raise FileNotFoundError(f"EQ12P2 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"), "eq12_im_config_sha256": sha("config/eq12_im_v1.json"),
                "eq12_r1_config_sha256": sha("config/eq12_r1_v1.json"), "eq12_p2_config_sha256": sha("config/eq12_p2_v1.json"),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12p2_package_", suffix=".zip", dir=out.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path in sorted(paths):
                relative = path.relative_to(PROJECT).as_posix()
                _safe_name(relative)
                data = path.read_bytes()
                manifest["files"][relative] = hashlib.sha256(data).hexdigest()
                z.writestr(relative, data)
            z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
        validate_package(Path(temporary))
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"path": str(out), "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "md5": hashlib.md5(out.read_bytes()).hexdigest(), "file_count": len(manifest["files"]),
            "experiment": EXPERIMENT, "notebook_sha256": notebook_sha, "plan_sha256": manifest["plan_sha256"], "git_commit": manifest["git_commit"], "git_uncommitted_changes": manifest["git_uncommitted_changes"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", type=Path, help="이미 만든 묶음만 검사")
    args = parser.parse_args()
    if args.verify:
        manifest = validate_package(args.verify)
        print(json.dumps({"verified": str(args.verify), "file_count": len(manifest["files"])}, ensure_ascii=False))
    else:
        print(json.dumps(build_package(args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
