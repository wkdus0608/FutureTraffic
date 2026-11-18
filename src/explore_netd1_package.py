"""NETD1 Colab 묶음(FutureTraffic_NETD1.zip)과 노트북 5개(조각 4개 + 판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(NR1은 Drive의 NN3·NETR1, 대조 판은 NETR1·NETH1·NETH2 저장 판을 읽는다).
  .venv/bin/python src/explore_netd1_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_netd1_package.py --verify <zip>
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

import explore_neth2_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETD1.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/NETD1_shard{s}.ipynb" for s in range(SHARDS)}, "judge": PROJECT / "notebooks/NETD1_judge.ipynb"}
EXPERIMENT = "NETD1_V1"
PREREG = "results/explore/netd1_20261118/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_netd1.py", "src/explore_netd1_package.py", "config/explore_netd1_v1.json", "tests/test_explore_netd1.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETH2.zip"}
CANDIDATES = tuple(f"S{k}_{loss}" for k in range(4) for loss in ("CE", "CW"))
STAGES = ("s0", "s1", "s2", "s3", "s4", "final")

ZIP_CELL = prev.ZIP_CELL.replace('"NETH2_V1", "NETH2 전용 ZIP이 아닙니다"', '"NETD1_V1", "NETD1 전용 ZIP이 아닙니다"').replace("neth2_verified_package", "netd1_verified_package")
assert '"NETD1_V1"' in ZIP_CELL and "netd1_verified_package" in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL.replace("test_explore_neth2.py", "test_explore_netd1.py")
assert "test_explore_netd1.py" in TESTS_CELL

RUN_INTRO = """# NETD1 — 이웃 11곳이 함께 쓰는 학생 신경망 + DAgger식 흉내(선생님 ALL10), 조각 {shard} (네 조각을 런타임 하나씩)

석천사거리는 NR1 그대로 두고, 이웃 11곳을 **신경망 하나**가 함께 운전하도록 배웁니다. 선생님은 NETH1의 ALL10(±10초 예측 제어)이고, 이름표에만 씁니다.
순서: D0(선생님 운전 자료 253판) → 학생 S0 → D1(S0이 운전, 선생님은 이름표) → S1 → D2 → S2 → D3 → S3 → 후보 8개 거르기 → 고른 학생 확인 230판.
방법과 읽는 법은 `results/explore/netd1_20261118/사전등록.md`에 고정했습니다.

`NETD1_shard0`~`shard3`을 **각각 런타임 하나씩** 씁니다. **동시에 시작해도 됩니다.** 조각 0이 실행 전 점검(약 20~40분)과 학생 학습을 맡고, 나머지는 그동안 기다립니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다: 점검 → 자료·학습 네 번 → 거르기 → 확인({hours}, 어림). 네 런타임이 끝까지 함께 돕니다.
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판과 끝난 학습은 건너뜁니다.
4. 네 조각이 모두 끝나면 `NETD1_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_netd1/`.
"""
HOURS = "약 4~6시간"            # 자료 판은 NETH1 ALL10과 같은 판당 약 230초(Colab), 학생만 판은 약 160초, 학습은 조각 0에서 단계마다 약 5~15분

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETD1.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETD1")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NETR1 = DRIVE / "explore_netr1"                        # NR1 학생·판정·저장 판(읽기만)
NETH1 = DRIVE / "explore_neth1"                        # NETH1 ALL10 저장 판(읽기만, 점검·판정 대조)
OUT = DRIVE / "explore_netd1"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", NETR1 / "students" / "net" / "seed_42" / "model.pt", NETR1 / "final" / "net_s10" / "runs", NETR1 / "screen" / "net_s10" / "runs",
             NETH1 / "final" / "ALL10" / "runs", OUT / "status", OUT / "check", OUT / "students", *(OUT / "data" / f"D{{k}}" / "runs" for k in range(4)), *(OUT / "screen" / n / "runs" for n in ("ALL10", *{cands})), *(OUT / "final" / n / "runs" for n in {cands})):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다(크기가 너무 작음). 몇 분 뒤 런타임을 지우고 다시 모두 실행하세요."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

CHECK_CELL = '''# 실행 전 점검: 조각 0이 돌리고(약 20~40분), 다른 조각은 결과를 기다립니다. 통과해야 본 실행으로 갑니다.
# 선생님 운전 판 = NETH1 코드 ALL10 = 저장 NETH1 ALL10, 선생님 없음 = 기존 경로 = 저장 NR1, 비용 = 두 항, 작은 학생: 이름표 판 = 학생만 판.
CHECK = OUT / "check"
result = CHECK / "check.json"
if SHARD == 0 and not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_netd1.py", "check", "--n3", str(N3), "--netr1", str(NETR1), "--neth1", str(NETH1), "--out", str(CHECK), "--work", "/content/nd1c", "--stored", "--workers", str(CPUS)], WORKSPACE, check=False)
while not result.exists():
    print("조각 0의 점검을 기다립니다."); time.sleep(60)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 선생님 = 저장 ALL10:", r.get("teacher_equals_stored"), "| 선생님 없음 = 저장 NR1:", r.get("zero_equals_stored"), "| 이름표 판 = 학생만 판:", r["student"].get("label_equals_student"),
      "| 도로망:", {k: round(v, 2) for k, v in r["network"].items()})'''

RUN_CELL = '''# 본 실행. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{{SHARD}}"

def describe(name):
    parts = []
    for st in {stages}:
        s = colab.read_json(OUT / "status" / f"{{st}}_shard{{SHARD}}.json")
        if s:
            parts.append(f"{{st}} {{s.get('finished', 0)}}/{{s.get('jobs', '?')}}" + (" 끝" if s.get("done") else ""))
    learned = [k for k in range(4) if (OUT / "students" / f"S{{k}}_done.json").exists()]
    return ", ".join(parts) + f" | 학습 끝 S{{learned}}" if parts else "시작 전"

pids = colab.launch({{f"netd1_shard{{SHARD}}": ["src/explore_netd1.py", "run", "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT), "--work", "/content/nd1", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판·학습은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 NETD1_judge를 실행하세요.")'''

JUDGE_INTRO = """# NETD1 판정

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않으며 CPU 수는 상관없습니다. 작은 파일을 많이 읽어 10~30분쯤 걸릴 수 있습니다.
읽는 법은 `results/explore/netd1_20261118/사전등록.md`에 고정했습니다(고른 학생 − NR1, 같은 판 짝 비교).
"""

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETD1.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETD1")
NETR1, NETH1, NETH2 = DRIVE / "explore_netr1", DRIVE / "explore_neth1", DRIVE / "explore_neth2"
OUT = DRIVE / "explore_netd1"
assert ARCHIVE.exists() and ARCHIVE.stat().st_size > 10_000_000 and (OUT / "select.json").exists(), "필요한 파일이 없습니다(묶음이 덜 올라갔거나 거르기가 끝나지 않았습니다)."'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 판 수를 알려 줍니다.
code = colab.run_live(["src/explore_netd1.py", "judge", "--root", str(OUT), "--netr1", str(NETR1), "--neth1", str(NETH1), "--neth2", str(NETH2), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    if name == "judge":
        return _wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard, cands=repr(CANDIDATES)), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, RUN_CELL.format(stages=repr(STAGES)))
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
    return ["status", "check", "judge", "students", *(f"logs/shard{s}" for s in range(SHARDS)), *(f"data/D{k}/runs" for k in range(4)), *(f"screen/{n}/runs" for n in ("ALL10", *CANDIDATES)), *(f"final/{n}/runs" for n in CANDIDATES)]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETD1 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETD1 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETD1 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netm1_config_sha256": sha("config/explore_netm1_v1.json"), "neth1_config_sha256": sha("config/explore_neth1_v1.json"), "neth2_config_sha256": sha("config/explore_neth2_v1.json"), "netd1_config_sha256": sha("config/explore_netd1_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".netd1_package_", suffix=".zip", dir=out.parent)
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
