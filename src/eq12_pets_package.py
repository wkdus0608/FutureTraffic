"""EQ12PETS(석천 포함 12곳) 전환 PET 재기 Colab 묶음(FutureTraffic_EQ12PETS.zip)과 노트북 5개(조각 4개 + 요약)를 만든다(337절).
이웃만 잰 EQ12PET(eq12_pet_package.py)와 같은 코드·날짜·조각·난수이고, 석천사거리도 같은 cycle 제어기로 돈다(config/eq12_pets_v1.json).
12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다. 이전 묶음·노트북·결과는 건드리지 않는다. SUMO는 돌리지 않는다.
  .venv/bin/python src/eq12_pets_package.py
  .venv/bin/python src/eq12_pets_package.py --verify <zip>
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

import eq12_pet_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12PETS.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/EQ12PETS_shard{s}.ipynb" for s in range(SHARDS)}, "summary": PROJECT / "notebooks/EQ12PETS_summary.ipynb"}
EXPERIMENT = "EQ12PETS_V1"
PREREG = "results/explore/eq12_20261118/사전등록.md"
EXTRA_FILES = tuple(dict.fromkeys((PREREG, "results/explore/eq12_20261118/pet/all_red.json", *prev.EXTRA_FILES)))
REQUIRED_FILES = ("src/eq12_pets_package.py", "config/eq12_pets_v1.json",
                  *(f for f in prev.REQUIRED_FILES if not f.startswith("notebooks/EQ12PET_")), *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_EQ12PET.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"EQ12PET_V1", "EQ12PET 전용 ZIP이 아닙니다"', '"EQ12PETS_V1", "EQ12PETS 전용 ZIP이 아닙니다"').replace("eq12pet_verified_package", "eq12pets_verified_package")
assert '"EQ12PETS_V1"' in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12PETS — 석천사거리 포함 12곳 신호 전환의 안전 간격(PET) 재기, 조각 {shard} (네 조각을 런타임 하나씩)

이웃 11곳은 지난 EQ12PET로 쟀습니다. 이번에는 **석천사거리도 이웃과 같은 방법**(실제 녹색 길이 근처에서 순서를 섞어 가며 돌기, 전적색 0초)으로 돌려, 12곳 모두 같은 측정으로 전적색을 정합니다.
전환마다 앞 녹색 마지막 차와 다음 녹색 첫 차 사이 간격을 잽니다. 학습은 없습니다.
15일 × 23시간 × 난수 2 = 690판을 네 조각이 나눕니다. 방법은 `results/explore/eq12_20261118/사전등록.md`에 적었습니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작해도 됩니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다(조각마다 약 1~1.5시간, 어림).
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
4. 네 조각이 모두 끝나면 `EQ12PETS_summary`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_pet_seok/`.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_EQ12PETS.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_EQ12PETS")
OUT = DRIVE / "eq12_pet_seok"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, OUT / "runs", OUT / "status", OUT / "logs" / f"shard{{SHARD}}"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다(크기가 너무 작음). 몇 분 뒤 런타임을 지우고 다시 모두 실행하세요."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

RUN_CELL = '''# 측정 판. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    return f"측정 {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12pets_shard{SHARD}": ["src/eq12_pet.py", "run", "--config", "config/eq12_pets_v1.json", "--out", str(OUT), "--work", "/content/eq12w", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 EQ12PETS_summary를 실행하세요.")'''

SUMMARY_INTRO = """# EQ12PETS 요약(석천 포함 12곳)

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않으며 CPU 수는 상관없습니다(작은 파일 690개를 읽어 몇 분).
곳마다 전환 12종의 가장 작은 PET과, 석천과 같은 규칙(전적색 = ceil(1초 − 가장 작은 PET))으로 낸 전적색을 보여 줍니다.
"""

SUMMARY_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_EQ12PETS.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_EQ12PETS")
OUT = DRIVE / "eq12_pet_seok"
assert ARCHIVE.exists() and ARCHIVE.stat().st_size > 10_000_000 and (OUT / "runs").exists(), "필요한 파일이 없습니다(묶음이 덜 올라갔거나 결과가 없습니다)."'''

SUMMARY_CELL = '''# 요약(SUMO 없음). 판이 덜 끝났으면 몇 판인지 함께 보여 줍니다.
code = colab.run_live(["src/eq12_pet.py", "summary", "--config", "config/eq12_pets_v1.json", "--root", str(OUT), "--out", str(OUT / "summary")], WORKSPACE, check=False)
if (OUT / "summary" / "pet_summary.md").exists():
    display(Markdown((OUT / "summary" / "pet_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    if name == "summary":
        return _wrap([_cell("markdown", SUMMARY_INTRO)] + [_cell("code", c) for c in (SUMMARY_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, SUMMARY_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL)
    return _wrap([_cell("markdown", RUN_INTRO.format(shard=shard))] + [_cell("code", c) for c in steps])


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
    return ["runs", "status", "summary", *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12PETS 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12PETS 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"EQ12PETS 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "eq12_pet_config_sha256": sha("config/eq12_pet_v1.json"), "eq12_pets_config_sha256": sha("config/eq12_pets_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    import re
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")    # 11/18 Colab KeyError 'platoon0_config_sha256'(335절)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12pets_package_", suffix=".zip", dir=out.parent)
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
