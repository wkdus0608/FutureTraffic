"""NETR1 Colab 묶음(FutureTraffic_NETR1.zip)과 노트북 5개(라운드 조각 4개 + 판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(R3W 모델은 Drive의 NN3 결과를 해시로 대조해 쓴다).
  .venv/bin/python src/explore_netr1_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_netr1_package.py --verify <zip>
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

import explore_net12b_package as prev
import explore_nn3r3_package as nn3r3pkg
from explore_nn12_package import NET12_CELL
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETR1.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/NETR1_shard{s}.ipynb" for s in range(SHARDS)}, "judge": PROJECT / "notebooks/NETR1_judge.ipynb"}
EXPERIMENT = "NETR1_V1"
PREREG = "results/explore/netr1_20261110/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_netr1.py", "src/explore_netr1_core.py", "src/explore_netr1_package.py", "config/explore_netr1_v1.json", "tests/test_explore_netr1.py", "src/explore_nn3r4.py", "config/explore_nn3r4_v1.json",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NET12B.zip"}

ZIP_CELL = nn3r3pkg.prev.ZIP_CELL.replace('"NN3R2_V1", "NN3R2 전용 ZIP이 아닙니다"', '"NETR1_V1", "NETR1 전용 ZIP이 아닙니다"').replace("nn3r2_verified_package", "netr1_verified_package")
assert '"NETR1_V1"' in ZIP_CELL and "plan_sha256" in ZIP_CELL, "ZIP 칸 바꾸기 실패"

ROUND_INTRO = """# NETR1 — 12개 지도 석천사거리 라운드, 조각 {shard} (네 조각을 런타임 하나씩)

12개 지도에서 R3W(석천사거리 라운드 3 정책)가 운전하는 동안, 고를 수 있는 판단의 35%에서 상태를 저장하고 허용 녹색을 모두 300초씩 굴려 **판단 하나가 도로망 전체 지연에 주는 효과**를 잽니다. 그 라벨로 학생을 배워 R3W 위에 쌓습니다. 이웃 11곳은 언제나 실제 신호입니다.
방법과 읽는 법은 `results/explore/netr1_20261110/사전등록.md`에 고정했습니다.

`NETR1_shard0`~`shard3`을 **각각 런타임 하나씩** 씁니다. **동시에 시작해도 됩니다.** 조각 0이 실행 전 점검(약 15분)을 끝내면 나머지가 이어서 돕니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다: 점검 → 자료 약 63판(약 10시간, 어림) → 다른 조각 기다림 → 학생 학습 → 거르기 322판 → 확인 460판(합쳐 약 2시간, 네 런타임이 나눔).
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다. 다른 조각은 기다립니다.
4. 네 조각이 모두 끝나면 `NETR1_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_netr1/`.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETR1.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETR1")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NET12A = DRIVE / "explore_net12"                       # R3W 기준 결과(읽기만)
NN12, JOINT2 = DRIVE / "explore_nn12", DRIVE / "explore_joint2"   # 참고 결과(읽기만)
OUT = DRIVE / "explore_netr1"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", N3 / "r3" / "students" / "recent" / "seed_42" / "model.pt", NET12A / "R3W" / "runs", NN12 / "N5" / "runs", JOINT2,
             OUT / "status", OUT / "data" / "runs", OUT / "data" / "status", OUT / "screen" / "R3W" / "runs", OUT / "final" / "net_s05" / "runs"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

TESTS_CELL = '''os.chdir(WORKSPACE)
sys.path.insert(0, str(WORKSPACE / "src"))
import arena3_colab as colab
from IPython.display import display, Markdown

colab.run_live(["-m", "unittest", "discover", "-s", "tests", "-p", "test_explore_netr1.py"], WORKSPACE)
print("실행 전 검사(SUMO 없이) 통과")'''

CHECK_CELL = '''# 실행 전 점검: 조각 0이 돌리고(약 15분), 다른 조각은 결과를 기다립니다. 통과해야 본 실행으로 갑니다.
# 자료 2판(지점 6개씩): 불러온 순간 = 저장한 순간, 입력 대조, 굴림 실패 0 → 작은 학생 → 후보 1판 → R3W 한 판이 NET12A 저장 값과 같은지.
CHECK = OUT / "check"
result = CHECK / "check.json"
if SHARD == 0 and not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_netr1.py", "check", "--n3", str(N3), "--net12", str(NET12A), "--out", str(CHECK), "--work", "/content/nr1c", "--workers", str(CPUS)], WORKSPACE, check=False)
while not result.exists():
    print("조각 0의 점검을 기다립니다."); time.sleep(60)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 불러온 순간 불일치:", r["restore"]["mismatched"], "/", r["restore"]["checked"], "| 300초 갈라짐:", r["restore"]["mismatched_by"]["300"],
      "| 굴림 1회 평균 초:", round(r["rollout_seconds_mean"], 1), "| R3W 다시 돌림 = 저장 값:", r["recheck"]["same"])'''

ROUND_RUN_CELL = '''# 자료 → 학생 → 거르기 → 확인. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "data" / "status" / f"data_shard{SHARD}.json") or {}
    stages = [x for x in ("data", "screen", "final") if (OUT / "status" / f"{x}_shard{SHARD}.json").exists()]
    return f"자료 {s.get('done', 0)}/{s.get('total', 63)}판, 실패 {len(s.get('failed', []))}, 불러온 순간 불일치 {s.get('restore_mismatched', 0)}/{s.get('restore_checked', 0)}, 끝난 단계 {stages}"

pids = colab.launch({f"netr1_shard{SHARD}": ["src/explore_netr1.py", "round", "--n3", str(N3), "--out", str(OUT), "--work", "/content/nr1", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 NETR1_judge를 실행하세요.")'''

JUDGE_INTRO = """# NETR1 판정

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않으며 CPU 수는 상관없습니다. 작은 파일을 많이 읽어 10~30분쯤 걸릴 수 있습니다.
읽는 법은 `results/explore/netr1_20261110/사전등록.md`에 고정했습니다.
"""

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETR1.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETR1")
NET12A, NN12, JOINT2 = DRIVE / "explore_net12", DRIVE / "explore_nn12", DRIVE / "explore_joint2"
OUT = DRIVE / "explore_netr1"
assert ARCHIVE.exists() and (OUT / "students" / "done.json").exists(), "필요한 파일이 없습니다(학생 학습이 아직 안 끝났습니다)."'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 부분을 알려 줍니다.
code = colab.run_live(["src/explore_netr1.py", "judge", "--root", str(OUT), "--net12", str(NET12A), "--nn12", str(NN12), "--joint2", str(JOINT2), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev.prev._wrap
    if name == "judge":
        return wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, ROUND_RUN_CELL)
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


def drive_folders(names: list[str]) -> list[str]:
    """여러 런타임이 동시에 쓰는 Drive 폴더(미리 만들어 둔다. 동시에 만들면 'runs (1)'이 생긴다, 272절)."""
    out = ["status", "data/runs", "data/status", "students", "check", "judge", *(f"logs/shard{s}" for s in range(SHARDS))]
    out += [f"screen/{n}/runs" for n in ("R3W", *names)] + [f"final/{n}/runs" for n in names]
    return out


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETR1 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETR1 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETR1 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netr1_config_sha256": sha("config/explore_netr1_v1.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".netr1_package_", suffix=".zip", dir=out.parent)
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
