"""RELAX1 Colab 묶음(FutureTraffic_RELAX1.zip)과 노트북 4개(규칙 A·B·C + 판정)를 만든다. 지금 규칙의 값은 라운드 4 결과를 읽는다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(모델은 Drive의 NN3 결과를 해시로 대조해 쓴다).
  .venv/bin/python src/explore_relax1_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_relax1_package.py --verify <zip>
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

import explore_nn3r3_package as prev
import explore_nn3r4_package as r4pkg
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_RELAX1.zip"
CELLS = {"A": "좌회전 최소 녹색 15 → 10초", "B": "보행 최대 대기 155·120 → 200·155초", "C": "A + B"}
NOTEBOOKS = {**{c: PROJECT / f"notebooks/RELAX1_{c}.ipynb" for c in CELLS}, "judge": PROJECT / "notebooks/RELAX1_judge.ipynb"}
EXPERIMENT = "RELAX1_V1"
PREREG = "results/explore/relax1_20261108/사전등록.md"
EXTRA_FILES = (PREREG, "results/explore/rule_relax_20261101/측정계획.md", *r4pkg.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_relax1.py", "src/explore_relax1_package.py", "src/explore_relax0.py", "config/explore_relax1_v1.json", "tests/test_explore_relax1.py", *r4pkg.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NN3R3.zip", "FutureTraffic_TUNE1.zip", "FutureTraffic_R3GRID.zip", "FutureTraffic_NN3R4.zip", "FutureTraffic_TUNE2.zip", "FutureTraffic_RELAX0.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"NN3R3_V1", "NN3R3 전용 ZIP이 아닙니다"', '"RELAX1_V1", "RELAX1 전용 ZIP이 아닙니다"').replace("nn3r3_verified_package", "relax1_verified_package")
assert '"RELAX1_V1"' in ZIP_CELL and "plan_sha256" in ZIP_CELL, "ZIP 칸 바꾸기 실패"

CELL_INTRO = """# RELAX1 규칙 {cell} — {what} (학습 없음)

지금 규칙에서 배운 신경망 정책 셋(N5, 라운드 3 정책, 라운드 4 후보)을 규칙만 푼 환경에서 84상황 × 모델 3개로 잽니다(756판). 방법과 읽는 법은 `results/explore/relax1_20261108/사전등록.md`에 고정했습니다.

규칙 A·B·C 노트북은 **노트북 하나에 런타임 하나**입니다. 동시에 돌려도 됩니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 점검(약 5분) → 본 실행(약 2~3시간, 어림).
3. 끊기면 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
4. 세 노트북이 끝나면 `RELAX1_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_tune/relax1/`.
"""

JUDGE_INTRO = """# RELAX1 판정

규칙 A·B·C 노트북이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않습니다. 작은 파일을 많이 읽어 10~30분쯤 걸릴 수 있습니다.
읽는 법은 `results/explore/relax1_20261108/사전등록.md`에 고정했습니다. 지금 규칙의 값은 라운드 4의 같은 상황 결과입니다.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_RELAX1.zip"
WORKSPACE = Path("/content/FutureTraffic_RELAX1")
N3 = DRIVE / "explore_nn3"                             # 모델·라운드 4 결과(읽기만, 해시 대조)
OUT = DRIVE / "explore_tune" / "relax1"
RULE = "{cell}"
MIN_CPUS = 8
for path in (ARCHIVE, N3 / "r4" / "students" / "all" / "seed_42" / "model.pt", N3 / "r4" / "eval" / "runs" / "BASE_m0", OUT / RULE / "eval" / "runs"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 규칙:", RULE, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

TESTS_CELL = '''os.chdir(WORKSPACE)
sys.path.insert(0, str(WORKSPACE / "src"))
import arena3_colab as colab
from IPython.display import display, Markdown

colab.run_live(["-m", "unittest", "discover", "-s", "tests", "-p", "test_explore_relax1.py"], WORKSPACE)
print("실행 전 검사(SUMO 없이) 통과")'''

CHECK_CELL = '''# 실행 전 점검(약 5분): 지금 규칙의 한 판이 라운드 4 저장 결과와 같은지, 규칙이 실제로 바뀌는지 봅니다.
CHECK = OUT / RULE / "check"
result = CHECK / "check.json"
if not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_relax1.py", "check", "--n3", str(N3), "--out", str(CHECK), "--work", "/content/x1c"], WORKSPACE, check=False)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 저장 결과와 같음:", r["base_same_as_stored"], "| 규칙 B 값:", r["rule_b_values"]["ped_wait"])'''

RUN_CELL = '''# 본 실행(756판). 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끝난 판은 건너뜁니다.
LOGS = OUT / RULE / "logs"
def describe(name, folder=OUT / RULE / "eval" / "runs"):
    return f"끝난 판 {len(list(folder.glob('*/*/metrics.json')))}/756"

pids = colab.launch({f"relax1_{RULE}": ["src/explore_relax1.py", "run", "--rule", RULE, "--n3", str(N3), "--out", str(OUT), "--work", "/content/x1", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("규칙", RULE, "끝. 세 규칙이 끝나면 RELAX1_judge를 실행하세요.")'''

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_RELAX1.zip"
N3 = DRIVE / "explore_nn3"
OUT = DRIVE / "explore_tune" / "relax1"
WORKSPACE = Path("/content/FutureTraffic_RELAX1")
assert ARCHIVE.exists() and OUT.exists(), "필요한 파일이 없습니다."'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 부분을 알려 줍니다.
code = colab.run_live(["src/explore_relax1.py", "judge", "--n3", str(N3), "--root", str(OUT), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 RELAX1이 끝났습니다)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev._wrap
    if name == "judge":
        return wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    return wrap([_cell("markdown", CELL_INTRO.format(cell=name, what=CELLS[name]))] + [_cell("code", c) for c in (SETUP.format(cell=name), ZIP_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, RUN_CELL)])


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


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("RELAX1 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"RELAX1 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"RELAX1 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "relax1_config_sha256": sha("config/explore_relax1_v1.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".relax1_package_", suffix=".zip", dir=out.parent)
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
