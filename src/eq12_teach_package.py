"""EQ12TEACH(4단계 12곳 선생님 + 자료) Colab 묶음(FutureTraffic_EQ12TEACH.zip)과 노트북 4개(조각 4개, 조각 0이 마지막에 요약)를 만든다.
12개 지도 자료는 Drive의 FutureTraffic_network12.zip을, 고정신호 기준은 Drive eq12_fixc/runs(341절)를 그대로 쓴다.
이전 묶음·노트북·결과는 건드리지 않는다. SUMO는 돌리지 않는다. 요약 노트북은 따로 두지 않는다(조각 0이 요약까지).
  .venv/bin/python src/eq12_teach_package.py
  .venv/bin/python src/eq12_teach_package.py --verify <zip>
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

import eq12_fixc_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12TEACH.zip"
SHARDS = 4
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12TEACH_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12TEACH_V1"
PREREG = "results/explore/eq12_20261118/사전등록.md"
EXTRA_FILES = prev.EXTRA_FILES
REQUIRED_FILES = ("src/eq12_teacher.py", "src/eq12_teach.py", "src/eq12_teach_package.py", "src/eq12_min_green.py", "src/explore_pred.py",
                  "config/eq12_teach_v1.json", "config/eq12_min_green_v1.json", "config/eq12_vehicle_wait_v1.json", "config/explore_netr1_v1.json",
                  "tests/test_eq12_teacher.py", "tests/test_eq12_teach.py",
                  *(f for f in prev.REQUIRED_FILES if not f.startswith("notebooks/EQ12FIXC_")), *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_EQ12FIXC.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"EQ12FIXC_V1", "EQ12FIXC 전용 ZIP이 아닙니다"', '"EQ12TEACH_V1", "EQ12TEACH 전용 ZIP이 아닙니다"').replace("eq12fixc_verified_package", "eq12teach_verified_package")
assert '"EQ12TEACH_V1"' in ZIP_CELL and "EQ12FIXC" not in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12TEACH — 12곳 선생님이 운전하며 흉내 자료 모으기, 조각 {shard} (네 조각을 런타임 하나씩)

12곳(석천 포함) 모두 **선생님**(석천 P0와 같은 예측 제어, 자기 구간 정보만)이 '다음 신호 고르기'로 운전합니다.
- 방법 1 흉내 학생이 배울 **자료**: 학습 11일 × 23시 = 253판(판단마다 입력 68칸·허용·선생님 선택)
- **선생님 참고**: 검증 2일 × 23시 × 난수 5 = 230판, 곳마다 고정신호(EQ12FIXC 같은 판)와 비교(판정 아님)

모두 483판을 네 조각이 나눕니다. 방법은 `results/explore/eq12_20261118/사전등록.md`(v1) 5절에 적었습니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작하세요.
2. 이 노트북 하나가 끝까지 알아서 돕니다(조각마다 약 2시간, 어림).
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
4. **요약 노트북은 따로 없습니다.** {last}
"""
LAST_0 = "이 조각(0)은 자기 판이 끝나면 다른 세 조각을 기다렸다가 요약까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_teach/summary/`."
LAST_N = "이 조각이 끝나도 따로 할 일은 없습니다. 요약은 조각 0 노트북이 만듭니다."

SETUP = prev.SETUP.replace("FutureTraffic_EQ12FIXC", "FutureTraffic_EQ12TEACH").replace('DRIVE / "eq12_fixc"', 'DRIVE / "eq12_teach"')
assert "FutureTraffic_EQ12TEACH" in SETUP and '"eq12_teach"' in SETUP and "EQ12FIXC" not in SETUP

RUN_CELL = '''# 측정 판. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    return f"선생님 {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12teach_shard{SHARD}": ["src/eq12_teach.py", "run", "--out", str(OUT), "--work", "/content/eq12t", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 0만) 다른 조각이 모두 끝날 때까지 5분마다 확인한 뒤 요약(SUMO 없음). 고정신호는 Drive eq12_fixc/runs(같은 판)와 비교합니다.
def statuses():
    return [colab.read_json(OUT / "status" / f"shard{s}.json") or {} for s in range(4)]

while True:
    ss = statuses()
    if any(s.get("done") and s.get("failed", 0) for s in ss):
        raise AssertionError(f"실패한 판이 있는 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
    if all(s.get("done") for s in ss):
        break
    print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
    time.sleep(300)
code = colab.run_live(["src/eq12_teach.py", "summary", "--root", str(OUT), "--fixc", str(DRIVE / "eq12_fixc"), "--out", str(OUT / "summary")], WORKSPACE, check=False)
if (OUT / "summary" / "teach_summary.md").exists():
    display(Markdown((OUT / "summary" / "teach_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == 0 else [])
    intro = RUN_INTRO.format(shard=shard, last=LAST_0 if shard == 0 else LAST_N)
    return _wrap([_cell("markdown", intro)] + [_cell("code", c) for c in steps])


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
    return ["runs", "data", "status", "summary", *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12TEACH 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12TEACH 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"EQ12TEACH 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")    # 11/18 Colab KeyError 'platoon0_config_sha256'(335절)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12teach_package_", suffix=".zip", dir=out.parent)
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
