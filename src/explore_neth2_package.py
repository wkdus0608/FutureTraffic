"""NETH2 Colab 묶음(FutureTraffic_NETH2.zip)과 노트북 5개(확인 조각 4개 + 판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(NR1은 Drive의 NN3·NETR1, 대조 판은 NETR1·NETH1 저장 판을 읽는다).
  .venv/bin/python src/explore_neth2_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_neth2_package.py --verify <zip>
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

import explore_neth1_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETH2.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/NETH2_shard{s}.ipynb" for s in range(SHARDS)}, "judge": PROJECT / "notebooks/NETH2_judge.ipynb"}
EXPERIMENT = "NETH2_V1"
PREREG = "results/explore/neth2_20261117/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_neth2.py", "src/explore_neth2_package.py", "config/explore_neth2_v1.json", "tests/test_explore_neth2.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETH1.zip"}
NAMES = ("ZERO", "ALL10", "D10", "C10", "C20", "CF20")

ZIP_CELL = prev.ZIP_CELL.replace('"NETH1_V1", "NETH1 전용 ZIP이 아닙니다"', '"NETH2_V1", "NETH2 전용 ZIP이 아닙니다"').replace("neth1_verified_package", "neth2_verified_package")
assert '"NETH2_V1"' in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL.replace("test_explore_neth1.py", "test_explore_neth2.py")
assert "test_explore_neth2.py" in TESTS_CELL

RUN_INTRO = """# NETH2 — 축 선생님(이웃끼리 정보를 주고받는 예측 제어)의 여지 재기, 조각 {shard} (네 조각을 런타임 하나씩)

석천사거리는 NR1 그대로 두고, 이웃 11곳에 선생님을 붙입니다. 이번에는 12곳이 서로의 줄·계획을 나눕니다. 학습은 없습니다.
변형 6개: **ZERO**(선생님 없음), **ALL10**(서로 모르는 선생님, NETH1과 같음), **D10**(하류 정보), **C10**(하류 + 상류), **C20**(C10에 ±20초), **CF20**(±20초 돌려받기 없음). 검증 2일 230판씩, 모두 1,380판을 네 조각이 나눕니다. 곳별 멈춘 차도 함께 잽니다.
방법과 읽는 법은 `results/explore/neth2_20261117/사전등록.md`에 고정했습니다.

`NETH2_shard0`~`shard3`을 **각각 런타임 하나씩** 씁니다. **동시에 시작해도 됩니다.** 조각 0이 실행 전 점검(약 20~40분)을 끝내면 나머지가 이어서 돕니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다: 점검 → 확인 약 345판({hours}, 어림).
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
4. 네 조각이 모두 끝나면 `NETH2_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_neth2/`.
"""
HOURS = "조각마다 약 3~6시간"            # NETH1 ALL10이 Colab에서 판당 231초, 축 선생님은 12곳을 세고 이웃 줄을 굴려 더 걸림

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETH2.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETH2")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NETR1 = DRIVE / "explore_netr1"                        # NR1 학생·판정·저장 판(읽기만)
NETH1 = DRIVE / "explore_neth1"                        # NETH1 ALL10 저장 판(읽기만, 점검 대조)
OUT = DRIVE / "explore_neth2"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", NETR1 / "students" / "net" / "seed_42" / "model.pt", NETR1 / "final" / "net_s10" / "runs",
             NETH1 / "final" / "ALL10" / "runs", OUT / "status", OUT / "check", *(OUT / "final" / n / "runs" for n in {names})):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다(크기가 너무 작음). 몇 분 뒤 런타임을 지우고 다시 모두 실행하세요."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

CHECK_CELL = '''# 실행 전 점검: 조각 0이 돌리고(약 20~40분), 다른 조각은 결과를 기다립니다. 통과해야 본 실행으로 갑니다.
# ZERO = 기존 경로 = 저장 NR1, ALL10 = NETH1 코드 = 저장 NETH1 ALL10, 하류 무게 0 = ALL10, 축 변형 4개 한 판씩(시간표 어긋남 0, 규칙 변경 0, 하류·상류 정보 씀).
CHECK = OUT / "check"
result = CHECK / "check.json"
if SHARD == 0 and not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_neth2.py", "check", "--n3", str(N3), "--netr1", str(NETR1), "--neth1", str(NETH1), "--out", str(CHECK), "--work", "/content/nh2c", "--stored", "--workers", str(CPUS)], WORKSPACE, check=False)
while not result.exists():
    print("조각 0의 점검을 기다립니다."); time.sleep(60)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | ZERO = 저장 NR1:", r.get("zero_equals_stored"), "| ALL10 = 저장 NETH1:", r.get("all10_equals_stored"), "| 하류 무게 0 = ALL10:", r["w0_equals_all10"],
      "| 도로망:", {k: round(v, 2) for k, v in r["network"].items()})'''

RUN_CELL = '''# 확인 판. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "status" / f"final_shard{SHARD}.json") or {}
    return f"확인 {s.get('finished', 0)}/{s.get('jobs', 345)}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"neth2_shard{SHARD}": ["src/explore_neth2.py", "run", "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT), "--work", "/content/nh2", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 NETH2_judge를 실행하세요.")'''

JUDGE_INTRO = """# NETH2 판정

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않으며 CPU 수는 상관없습니다. 작은 파일을 많이 읽어 10~30분쯤 걸릴 수 있습니다.
읽는 법은 `results/explore/neth2_20261117/사전등록.md`에 고정했습니다(정보 몫 = 변형 − ALL10, 같은 판 짝 비교).
"""

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETH2.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETH2")
NETR1, NETH1 = DRIVE / "explore_netr1", DRIVE / "explore_neth1"
OUT = DRIVE / "explore_neth2"
assert ARCHIVE.exists() and ARCHIVE.stat().st_size > 10_000_000 and (OUT / "final").exists(), "필요한 파일이 없습니다(묶음이 덜 올라갔거나 결과가 없습니다)."'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 판 수를 알려 줍니다.
code = colab.run_live(["src/explore_neth2.py", "judge", "--root", str(OUT), "--netr1", str(NETR1), "--neth1", str(NETH1), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    if name == "judge":
        return _wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard, names=repr(NAMES)), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, RUN_CELL)
    return _wrap([_cell("markdown", RUN_INTRO.format(shard=shard, hours=HOURS))] + [_cell("code", c) for c in steps])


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
    return ["status", "check", "judge", *(f"logs/shard{s}" for s in range(SHARDS)), *(f"final/{n}/runs" for n in NAMES)]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETH2 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETH2 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETH2 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netm1_config_sha256": sha("config/explore_netm1_v1.json"), "neth1_config_sha256": sha("config/explore_neth1_v1.json"), "neth2_config_sha256": sha("config/explore_neth2_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".neth2_package_", suffix=".zip", dir=out.parent)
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
    main()
