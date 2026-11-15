"""NETM1A Colab 묶음(FutureTraffic_NETM1A.zip)과 노트북 1개(점검 → 선생님 거르기 → 흉내 자료 → 학생 → 흉내 거르기 → 확인 → 판정)를 만든다.

12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다. 이전 묶음·노트북·결과는 건드리지 않는다.
  .venv/bin/python src/explore_netm1_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_netm1_package.py --verify <zip>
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

import explore_netp1_package as prev
from explore_nn12_package import NET12_CELL
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETM1A.zip"
NOTEBOOKS = {"run": PROJECT / "notebooks/NETM1A_run.ipynb"}
EXPERIMENT = "NETM1A_V1"
PREREG = "results/explore/netm1_20261113/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_netm1.py", "src/explore_netm1_package.py", "config/explore_netm1_v1.json", "tests/test_explore_netm1.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETP1.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"NETP1_V1", "NETP1 전용 ZIP이 아닙니다"', '"NETM1A_V1", "NETM1A 전용 ZIP이 아닙니다"').replace("netp1_verified_package", "netm1a_verified_package")
assert '"NETM1A_V1"' in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL.replace("test_explore_netp1.py", "test_explore_netm1.py")
assert "test_explore_netm1.py" in TESTS_CELL

INTRO = """# NETM1A — 방법 1 앞부분: 3곳마다 선생님(±10초 예측 제어) → 흉내 학습

석천사거리는 NR1 그대로, NETH0이 고른 3곳(204822, cluster_204796_205202, 201300)에 **선생님**(녹색을 −10~+10초 바꾸는 경우마다 앞으로 240초 대기 줄을 계산해 가장 짧은 쪽)을 붙여 재고, 선생님이 운전한 253판으로 곳마다 **흉내 신경망**을 배워 다시 잽니다. 강화학습 덧대기(NETM1B)는 이 결과를 보고 따로 준비합니다.
방법과 읽는 법은 `results/explore/netm1_20261113/사전등록.md`에 고정했습니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. NETP1 학습 3개와 함께 네 번째 런타임으로 돌리면 됩니다.
2. 이 노트북 하나가 끝까지 돕니다: 점검(약 20분) → 선생님 거르기 184판 → 흉내 자료 253판 → 학생 → 흉내 거르기 46판 → 확인 460판 → 판정(어림 7~9시간).
3. 끊기면 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다. 끝나면 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_netm1/`.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETM1A.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETM1A")
N3, NETR1 = DRIVE / "explore_nn3", DRIVE / "explore_netr1"
OUT = DRIVE / "explore_netm1"
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", NETR1 / "screen" / "net_s10" / "runs", NETR1 / "final" / "net_s10" / "runs",
             OUT / "status", OUT / "screen", OUT / "final", OUT / "data" / "runs", OUT / "check"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {path}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, f"CPU가 {CPUS}개입니다. CPU + 높은 RAM 런타임을 고르세요."'''

CHECK_CELL = '''# 실행 전 점검(약 20분): 세 곳 모두 0초 = 기존 경로(NETR1 저장 NR1과 같은 값), 선생님 한 판(받기·204822 시간표·규칙), 흉내 자료 한 판 → 작은 학생 → 흉내 한 판.
result = OUT / "check" / "check.json"
if not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_netm1.py", "check", "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT / "check"), "--work", "/content/nm1c", "--stored", "--workers", str(CPUS)], WORKSPACE, check=False)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 0초 = 기존 경로:", r["same_path"]["zero_equals_nm"], "| 저장 NR1과 같음:", r["same_path"].get("nm_equals_stored"),
      "| 선생님 판 도로망:", round(r["same_path"]["network"].get("TEACH", float("nan")), 2), "| 흉내 판:", r["im_run"]["ok"])'''

RUN_CELL = '''# 본 실행(백그라운드). 셀을 멈춰도 계속 돕니다.
LOGS = OUT / "logs" / "run"

def describe(name):
    done = {s: (OUT / "status" / f"{s}_shard0.json").exists() for s in ("teacher_screen", "data", "im_screen", "final")}
    runs = len(list((OUT / "data" / "runs").glob("*/metrics.json")))
    return f"끝난 단계 {[k for k, v in done.items() if v]}, 흉내 자료 {runs}/253판, 학생 {(OUT / 'students' / 'done.json').exists()}"

pids = colab.launch({"netm1a": ["src/explore_netm1.py", "run", "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT), "--work", "/content/nm1", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."'''

JUDGE_CELL = '''# 판정(SUMO 없음).
code = colab.run_live(["src/explore_netm1.py", "judge", "--root", str(OUT), "--netr1", str(NETR1), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev.prev.prev.prev.prev.prev._wrap
    return wrap([_cell("markdown", INTRO)] + [_cell("code", c) for c in (SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, RUN_CELL, JUDGE_CELL)])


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
    return ["status", "screen", "final", "data/runs", "students", "check", "judge", "logs/run"]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETM1A 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETM1A 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETM1A 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netm1_config_sha256": sha("config/explore_netm1_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".netm1a_package_", suffix=".zip", dir=out.parent)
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
    return {"path": str(out), "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "file_count": len(manifest["files"]), "experiment": EXPERIMENT, "notebook_sha256": notebook_sha}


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
