"""NETM1B Colab 묶음(FutureTraffic_NETM1B.zip)과 노트북 5개(라운드 조각 4개 + 판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(NR1·IM 모델은 Drive의 NN3·NETR1·NETM1A 결과를 해시로 대조해 쓴다).
  .venv/bin/python src/explore_netm1b_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_netm1b_package.py --verify <zip>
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

import explore_netm1_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETM1B.zip"
SHARDS = 4
NOTEBOOKS = {**{f"shard{s}": PROJECT / f"notebooks/NETM1B_shard{s}.ipynb" for s in range(SHARDS)}, "judge": PROJECT / "notebooks/NETM1B_judge.ipynb"}
EXPERIMENT = "NETM1B_V1"
PREREG = "results/explore/netm1b_20261115/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_netm1b.py", "src/explore_netm1b_core.py", "src/explore_netm1b_package.py", "config/explore_netm1b_v1.json", "tests/test_explore_netm1b.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETM1A.zip", "FutureTraffic_NETM1A_정정1.zip", "FutureTraffic_NETM1A_정정전.zip"}
CANDIDATES = ("net_s05", "net_s10", "net_s20", "via_s05", "via_s10", "via_s20")

ZIP_CELL = prev.ZIP_CELL.replace('"NETM1A_V1", "NETM1A 전용 ZIP이 아닙니다"', '"NETM1B_V1", "NETM1B 전용 ZIP이 아닙니다"').replace("netm1a_verified_package", "netm1b_verified_package")
assert '"NETM1B_V1"' in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL.replace("test_explore_netm1.py", "test_explore_netm1b.py")
assert "test_explore_netm1b.py" in TESTS_CELL

ROUND_INTRO = """# NETM1B — 방법 1 마지막 단계: 흉내 정책(IM) 위 되돌려 굴리기 라운드 1, 조각 {shard} (네 조각을 런타임 하나씩)

NETM1A 흉내 정책 **IM**(석천사거리 NR1 + 3곳 흉내 학생)이 운전하는 동안, 3곳(204822, cluster_204796_205202, 201300) 녹색마다 '−10·−5·0·+5·+10초 바꾸기'를 모두 300초씩 굴립니다(굴림 중에도 IM이 계속 운전). 그 라벨로 곳마다 'IM 선택보다 나은 조정' 학생을 배워, **확실할 때만 IM과 다르게** 고릅니다.
방법과 읽는 법은 `results/explore/netm1b_20261115/사전등록.md`에 고정했습니다.

`NETM1B_shard0`~`shard3`을 **각각 런타임 하나씩** 씁니다. **따로 시작해도 됩니다**(예: 빈 런타임 둘로 조각 0·1을 먼저, NETP3 학습이 끝나면 조각 2·3). 조각 0이 실행 전 점검(약 30분)을 끝내면 나머지가 이어서 돕니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북 하나가 끝까지 알아서 돕니다: 점검 → 자료 약 63판(약 18~20시간, 어림) → 다른 조각 기다림 → 학생 학습 → 거르기 276판 → 확인 460판(합쳐 약 1시간, 네 런타임이 나눔).
3. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다. 다른 조각은 기다립니다.
4. 네 조각이 모두 끝나면 `NETM1B_judge`를 실행하고 "끝났어"라고 알려 주세요. 결과: Drive `FutureTraffic/explore_netm1b/`.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETM1B.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETM1B")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NETR1 = DRIVE / "explore_netr1"                        # NR1 학생·판정·저장 판(읽기만)
NETM1 = DRIVE / "explore_netm1"                        # NETM1A 흉내 학생·IM 저장 판(읽기만)
OUT = DRIVE / "explore_netm1b"
SHARD = {shard}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", NETR1 / "students" / "net" / "seed_42" / "model.pt", NETR1 / "final" / "net_s10" / "runs",
             NETM1 / "judge" / "judge.json", NETM1 / "students" / "done.json", NETM1 / "screen" / "IM" / "runs", NETM1 / "final" / "IM" / "runs",
             OUT / "status", OUT / "data" / "runs", OUT / "data" / "status", OUT / "screen" / "net_s05" / "runs", OUT / "final" / "net_s05" / "runs"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다(크기가 너무 작음). 몇 분 뒤 런타임을 지우고 다시 모두 실행하세요."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 조각:", SHARD, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")'''

CHECK_CELL = '''# 실행 전 점검: 조각 0이 돌리고(약 30분), 다른 조각은 결과를 기다립니다. 통과해야 본 실행으로 갑니다.
# 새 자리 IM = NETM1A IM 경로(같은 값, NETM1A 저장 판과도 같음), 자료 2판(곳마다 지점 3개) 복원·입력·IM 선택 대조·굴림 실패 0 → 작은 학생 → 후보 1판.
CHECK = OUT / "check"
result = CHECK / "check.json"
if SHARD == 0 and not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_netm1b.py", "check", "--n3", str(N3), "--netr1", str(NETR1), "--netm1", str(NETM1), "--out", str(CHECK), "--work", "/content/nm1bc", "--stored", "--workers", str(CPUS)], WORKSPACE, check=False)
while not result.exists():
    print("조각 0의 점검을 기다립니다."); time.sleep(60)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 새 자리 IM = NETM1A 경로:", r["same_path"]["new_equals_netm1a"], "| = 저장 판:", r["same_path"].get("new_equals_stored"),
      "| 불러온 순간 불일치:", r["restore"]["mismatched"], "/", r["restore"]["checked"], "| 300초 판단 같음:", r["trail"]["same"], "/", r["trail"]["points"], "| 굴림 1회 평균 초:", round(r["rollout_seconds_mean"], 1))'''

ROUND_RUN_CELL = '''# 자료 → 학생 → 거르기 → 확인. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "data" / "status" / f"data_shard{SHARD}.json") or {}
    stages = [x for x in ("data", "screen", "final") if (OUT / "status" / f"{x}_shard{SHARD}.json").exists()]
    return f"자료 {s.get('done', 0)}/{s.get('total', 63)}판, 실패 {len(s.get('failed', []))}, 불러온 순간 불일치 {s.get('restore_mismatched', 0)}/{s.get('restore_checked', 0)}, 끝난 단계 {stages}"

pids = colab.launch({f"netm1b_shard{SHARD}": ["src/explore_netm1b.py", "round", "--n3", str(N3), "--netr1", str(NETR1), "--netm1", str(NETM1), "--out", str(OUT), "--work", "/content/nm1b", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝. 네 조각이 모두 끝나면 NETM1B_judge를 실행하세요.")'''

JUDGE_INTRO = """# NETM1B 판정

네 조각이 끝난 뒤 **모두 실행**하세요. SUMO는 돌리지 않으며 CPU 수는 상관없습니다. 작은 파일을 많이 읽어 10~30분쯤 걸릴 수 있습니다.
읽는 법은 `results/explore/netm1b_20261115/사전등록.md`에 고정했습니다(라운드 판정은 IM과 짝 비교, 방법 비교는 NR1·TEACH·NETP1과 따로 적음).
"""

JUDGE_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETM1B.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETM1B")
NETR1, NETM1, NETP1 = DRIVE / "explore_netr1", DRIVE / "explore_netm1", DRIVE / "explore_netp1"
OUT = DRIVE / "explore_netm1b"
assert ARCHIVE.exists() and ARCHIVE.stat().st_size > 10_000_000 and (OUT / "students" / "done.json").exists(), "필요한 파일이 없습니다(묶음이 덜 올라갔거나 학생 학습이 아직 안 끝났습니다)."'''

JUDGE_CELL = '''# 판정(SUMO 없음). 아직 안 끝났으면 남은 부분을 알려 줍니다.
code = colab.run_live(["src/explore_netm1b.py", "judge", "--root", str(OUT), "--netr1", str(NETR1), "--netm1", str(NETM1), "--netp1", str(NETP1), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    if name == "judge":
        return _wrap([_cell("markdown", JUDGE_INTRO)] + [_cell("code", c) for c in (JUDGE_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, JUDGE_CELL)])
    shard = int(name.removeprefix("shard"))
    steps = (SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, CHECK_CELL, ROUND_RUN_CELL)
    return _wrap([_cell("markdown", ROUND_INTRO.format(shard=shard))] + [_cell("code", c) for c in steps])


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
    out = ["status", "data/runs", "data/status", "students", "check", "judge", *(f"logs/shard{s}" for s in range(SHARDS))]
    out += [f"screen/{n}/runs" for n in CANDIDATES] + [f"final/{n}/runs" for n in CANDIDATES]       # IM·TEACH는 NETM1A, NR1은 NETR1 저장 판을 읽는다
    return out


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETM1B 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETM1B 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NETM1B 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netm1_config_sha256": sha("config/explore_netm1_v1.json"), "netm1b_config_sha256": sha("config/explore_netm1b_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".netm1b_package_", suffix=".zip", dir=out.parent)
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
