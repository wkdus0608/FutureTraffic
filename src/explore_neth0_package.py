"""NETH0 Colab 묶음(FutureTraffic_NETH0.zip)과 노트북 5개(자료 조각 4개 + 판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(NR1 모델은 Drive의 NN3·NETR1 결과를 해시로 대조해 쓴다).
  .venv/bin/python src/explore_neth0_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_neth0_package.py --verify <zip>
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import explore_netr2_package as prev
from explore_nn12_package import NET12_CELL
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETH0.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/NETH0_shard{s}.ipynb" for s in range(SHARDS)}, "judge": PROJECT / "notebooks/NETH0_judge.ipynb"}
EXPERIMENT = "NETH0_V1"
PREREG = "results/explore/neth0_20261112/사전등록.md"
EXTRA_FILES = (PREREG, "results/explore/neth0_20261112/calibrate_fraction.py", "results/explore/neth0_20261112/calibrate_fraction.json", "results/explore/neth0_20261112/count_points.py",
               "results/explore/neth0_20261112/count_points.json", *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_neth0.py", "src/explore_neth0_core.py", "src/explore_neth0_package.py", "config/explore_neth0_v1.json", "tests/test_explore_neth0.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETR2.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"NETR2_V1", "NETR2 전용 ZIP이 아닙니다"', '"NETH0_V1", "NETH0 전용 ZIP이 아닙니다"').replace("netr2_verified_package", "neth0_verified_package")
assert '"NETH0_V1"' in ZIP_CELL and "plan_sha256" in ZIP_CELL, "ZIP 칸 바꾸기 실패"

ROUND_INTRO = """# NETH0 — 이웃 10곳의 여지 재기(0단계), 조각 {shard} (네 조각을 런타임 하나씩)

12개 지도에서 NR1(석천사거리)이 운전하고 이웃 11곳이 모두 실제 신호로 도는 동안, **이웃 10곳 각각**의 녹색 판단 지점 4분의 1에서 'NETR2와 같은 −10·−5·0·+5·+10초 조정'을 모두 300초씩 굴려, 그 곳의 녹색 길이를 바꾸면 도로망 지연이 얼마나 줄 수 있는지 잽니다. 204822는 NETR2 자료를 같은 규칙으로 씁니다. 여지가 큰 3곳을 방법 1·2를 견줄 곳으로 고릅니다(학습·판정 없음).
방법과 읽는 법은 `results/explore/neth0_20261112/사전등록.md`에 고정했습니다.

`NETH0_shard0`~`shard3`을 **각각 런타임 하나씩** 씁니다. **동시에 시작해도 됩니다.** 조각 0이 실행 전 점검(약 30분)을 끝내면 나머지가 이어서 돕니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다: 점검 → 자료 약 63판(약 20시간, 어림). 이 노트북은 자료만 모읍니다.
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
4. 네 조각이 모두 끝나면 `NETH0_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_neth0/`.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETH0.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETH0")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NETR1 = DRIVE / "explore_netr1"                        # NETR1 학생·판정(읽기만)
NETR2 = DRIVE / "explore_netr2"                        # 204822 자료·본 판 대조(읽기만)
OUT = DRIVE / "explore_neth0"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", NETR1 / "students" / "net" / "seed_42" / "model.pt", NETR2 / "data" / "runs" / "20220811_08" / "metrics.json",
             OUT / "status", OUT / "data" / "runs", OUT / "data" / "status", OUT / "check"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다(크기가 너무 작음). 몇 분 뒤 런타임을 지우고 다시 모두 실행하세요."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

TESTS_CELL = prev.TESTS_CELL.replace("test_explore_netr2.py", "test_explore_neth0.py")
assert "test_explore_neth0.py" in TESTS_CELL

CHECK_CELL = '''# 실행 전 점검: 조각 0이 돌리고(약 30분), 다른 조각은 결과를 기다립니다. 통과해야 본 실행으로 갑니다.
# 조정 없는 새 자리 = 기존 경로, 10곳 무작위 조정 판의 받기·204822 시간표 어긋남 0, 자료 2판(지점 12개씩) 복원·입력 대조·굴림 실패 0, 점수 계산 한 번, 자료 본 판 = NETR2 자료 판.
CHECK = OUT / "check"
result = CHECK / "check.json"
if SHARD == 0 and not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_neth0.py", "check", "--n3", str(N3), "--netr1", str(NETR1), "--netr2", str(NETR2), "--out", str(CHECK), "--work", "/content/nh0c", "--stored", "--workers", str(CPUS)], WORKSPACE, check=False)
while not result.exists():
    print("조각 0의 점검을 기다립니다."); time.sleep(60)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 조정 없음 = 기존 경로:", r["same_path"]["zero_equals_nm"], "| 무작위 조정 시간표 어긋남:", r["same_path"]["random_timetable"]["timetable_mismatch"],
      "| 불러온 순간 불일치:", r["restore"]["mismatched"], "/", r["restore"]["checked"], "| 굴림 1회 평균 초:", round(r["rollout_seconds_mean"], 1),
      "| 본 판 = NETR2 자료 판:", {k: v["same"] for k, v in r.get("main_vs_netr2", {}).items()}, "(기록만)")'''

RUN_CELL = '''# 자료 모으기. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "data" / "status" / f"data_shard{SHARD}.json") or {}
    return f"자료 {s.get('done', 0)}/{s.get('total', 63)}판, 실패 {len(s.get('failed', []))}, 불러온 순간 불일치 {s.get('restore_mismatched', 0)}/{s.get('restore_checked', 0)}, 진행 중 {s.get('inflight', [])}"

pids = colab.launch({f"neth0_shard{SHARD}": ["src/explore_neth0.py", "collect", "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT), "--work", "/content/nh0", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 NETH0_judge를 실행하세요.")'''

JUDGE_INTRO = """# NETH0 판정(여지 점수 → 3곳 고르기)

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않습니다. 곳마다 작은 학생을 날짜 보류로 33번 학습하므로 **CPU + 높은 RAM(CPU 8개)** 런타임을 권합니다(약 30~60분, 작은 파일을 많이 읽는 시간 포함).
읽는 법은 `results/explore/neth0_20261112/사전등록.md`에 고정했습니다.
"""

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETH0.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETH0")
NETR2 = DRIVE / "explore_netr2"
OUT = DRIVE / "explore_neth0"
CPUS = os.cpu_count() or 1
assert ARCHIVE.exists() and ARCHIVE.stat().st_size > 10_000_000 and (OUT / "data" / "runs").exists(), "필요한 파일이 없습니다(묶음이 덜 올라갔거나 자료가 없습니다)."
print("CPU 개수:", CPUS)'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 부분을 알려 줍니다.
code = colab.run_live(["src/explore_neth0.py", "judge", "--root", str(OUT), "--netr2", str(NETR2), "--out", str(OUT / "judge"), "--workers", str(CPUS)], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev.prev.prev.prev._wrap
    if name == "judge":
        return wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, RUN_CELL)
    return wrap([_cell("markdown", ROUND_INTRO.format(shard=shard))] + [_cell("code", c) for c in steps])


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
    """여러 런타임이 동시에 쓰는 Drive 폴더(미리 만들어 둔다. 동시에 만들면 'runs (1)'이 생긴다, 272절)."""
    return ["status", "data/runs", "data/status", "check", "judge", *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETH0 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETH0 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETH0 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netr2_config_sha256": sha("config/explore_netr2_v1.json"), "neth0_config_sha256": sha("config/explore_neth0_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".neth0_package_", suffix=".zip", dir=out.parent)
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
    return {"path": str(out), "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "file_count": len(manifest["files"]), "experiment": EXPERIMENT, "notebook_sha256": notebook_sha, "plan_sha256": manifest["plan_sha256"],
            "git_commit": manifest["git_commit"], "git_uncommitted_changes": manifest["git_uncommitted_changes"]}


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
    main()
