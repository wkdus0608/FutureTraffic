"""NET12B Colab 묶음(FutureTraffic_NET12B.zip)과 노트북 4개(학습 난수 3개 + 평가·판정)를 만든다. R3W는 NET12A 결과를 읽는다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

이전 묶음·노트북·결과는 건드리지 않는다. 묶기만 하고 SUMO는 돌리지 않는다. 실험 모델·결과는 넣지 않는다(모델은 Drive의 NN3 결과를 해시로 대조해 쓴다).
  .venv/bin/python src/explore_net12b_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_net12b_package.py --verify <zip>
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
import explore_tune_package as t1pkg
from explore_nn12_package import NET12_CELL
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NET12B.zip"
CELLS = {"train42": 42, "train43": 43, "train44": 44}
NOTEBOOKS = {**{c: PROJECT / f"notebooks/NET12B_{c}.ipynb" for c in CELLS}, "eval": PROJECT / "notebooks/NET12B_eval.ipynb"}
EXPERIMENT = "NET12B_V1"
PREREG = "results/explore/net12b_20261109/사전등록.md"
EXTRA_FILES = (PREREG, "results/explore/net12_20261108/사전등록.md", "docs/12개교차로_동시제어_설계안_20261108.md", *t1pkg.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_net12b.py", "src/explore_net12b_package.py", "config/explore_net12b_v1.json", "tests/test_explore_net12b.py", "src/explore_net12.py", "src/explore_net12_package.py", "config/explore_net12_v1.json", "config/explore_nn12_v1.json", "tests/test_explore_net12.py", *t1pkg.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NN3R3.zip", "FutureTraffic_TUNE1.zip", "FutureTraffic_R3GRID.zip", "FutureTraffic_NN3R4.zip", "FutureTraffic_TUNE2.zip", "FutureTraffic_RELAX0.zip", "FutureTraffic_RELAX1.zip", "FutureTraffic_NET12A.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"NN3R3_V1", "NN3R3 전용 ZIP이 아닙니다"', '"NET12B_V1", "NET12B 전용 ZIP이 아닙니다"').replace("nn3r3_verified_package", "net12b_verified_package")
assert '"NET12B_V1"' in ZIP_CELL and "plan_sha256" in ZIP_CELL, "ZIP 칸 바꾸기 실패"

TRAIN_INTRO = """# NET12B 학습 — 난수 {seed} (이웃 11곳이 실제 신호에서 출발해 확실할 때만 바꿈)

12개 지도에서 석천사거리는 라운드 3 정책을 그대로 두고, 이웃 11곳은 실제 신호표를 기준으로 삼아 학습 점수가 충분히 클 때만 벗어나게 배웁니다(학습 전에는 실제 신호 그대로). 방법과 읽는 법은 `results/explore/net12b_20261109/사전등록.md`에 고정했습니다.

학습 노트북 3개(`NET12B_train42`·`43`·`44`)는 **노트북 하나에 런타임 하나**이고 동시에 돌려도 됩니다. 세 학습이 모두 끝나면 `NET12B_eval`을 실행합니다.

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다.
2. 이 노트북이 끝까지 돕니다: 묶음·12개 지도 자료 → 시험 → 점검(약 15분) → 학습 400판(약 5~10시간, 어림).
3. 끊기면 다시 **모두 실행**하세요. 학습은 마지막 체크포인트부터 이어 갑니다.
4. 결과: Drive `FutureTraffic/explore_net12b/`.
"""

EVAL_INTRO = """# NET12B 평가·판정

세 학습 노트북이 끝난 뒤 실행하세요. 학습한 이웃(NET12B)과 실제 신호표만 따라가는 이웃(ANCHOR)을 46조각 × seed 5개씩, 학습 곡선 조각 9판과 함께 잰 뒤 판정까지 냅니다(R3W는 NET12A 결과를 읽음). 약 4~5시간(어림).

1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요.
2. 끊기면 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다. 끝나면 "끝났어"라고 알려 주세요.
"""

SETUP = """from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NET12B.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NET12B")
N3 = DRIVE / "explore_nn3"                             # 라운드 3 정책(읽기만, 해시 대조)
NN12, JOINT2 = DRIVE / "explore_nn12", DRIVE / "explore_joint2"   # 기준 결과(읽기만)
NET12A = DRIVE / "explore_net12"                       # R3W(읽기만)
OUT = DRIVE / "explore_net12b"
SEED = {seed}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", N3 / "r3" / "students" / "recent" / "seed_42" / "model.pt", NN12 / "N5" / "runs", JOINT2, NET12A / "R3W" / "runs", OUT / "train"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, (f"CPU가 {{CPUS}}개입니다. 런타임 → 런타임 유형 변경에서 CPU와 '높은 RAM'을 고른 뒤 다시 실행하세요.")"""

TESTS_CELL = """os.chdir(WORKSPACE)
sys.path.insert(0, str(WORKSPACE / "src"))
import arena3_colab as colab
from IPython.display import display, Markdown

colab.run_live(["-m", "unittest", "discover", "-s", "tests", "-p", "test_explore_net12b.py"], WORKSPACE)
print("실행 전 검사(SUMO 없이) 통과")"""

CHECK_CELL = """# 실행 전 점검(약 15분): 실제 신호 판 + 기준만 따른 판 + 작은 학습 2판. 통과해야 본 학습으로 갑니다.
CHECK = OUT / f"check_seed{SEED}"
result = CHECK / "check.json"
if not (colab.read_json(result) or {}).get("ok"):
    colab.run_live(["src/explore_net12b.py", "check", "--n3", str(N3), "--out", str(CHECK), "--work", "/content/nbc"], WORKSPACE, check=False)
r = colab.read_json(result)
assert r and r.get("ok"), f"점검 실패 — 본 실행을 하지 않습니다. 이 칸의 출력을 저에게 보내 주세요: {r}"
print("점검 통과 | 기준만 따른 판:", {k: r["runs"]["anchor"][k] for k in ("takeovers", "decisions", "off_anchor", "out_of_bounds", "timetable_mismatch", "seconds")}, "| 시각 대조 어긋남:", r["table_mismatch_share"], "| 작은 학습:", r["train"])"""

TRAIN_CELL = """# 본 학습 400판. 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
LOGS = OUT / "logs" / f"train{SEED}"
def describe(name):
    s = colab.read_json(OUT / "train" / f"seed_{SEED}" / "status.json") or {}
    return f"{s.get('episodes', 0)}/{s.get('budget', 400)}판, 결정 {s.get('decisions', 0)}, 최근 도로망 지연 {s.get('recent_delay_s')}, 작업시간 {s.get('cpu_hours', 0):.1f}h"

pids = colab.launch({f"net12b_train{SEED}": ["src/explore_net12b.py", "train", "--seed", str(SEED), "--n3", str(N3), "--out", str(OUT), "--work", f"/content/nbt{SEED}"]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 체크포인트부터 이어 갑니다)."
print("학습 끝. 세 학습이 끝나면 NET12B_eval을 실행하세요.")"""

EVAL_CELL = """# 평가 469판 → 판정. 세 학습이 끝나야 돕니다.
missing = [s for s in (42, 43, 44) if not (OUT / "train" / f"seed_{s}" / "final" / "manifest.json").exists()]
assert not missing, f"학습이 아직 안 끝난 난수: {missing}"
LOGS = OUT / "logs" / "eval"
def describe(name):
    done = sum(len(list((OUT / n / "runs").glob('*/metrics.json'))) for n in ("NET12B", "ANCHOR"))
    return f"끝난 판 {done}/460"

pids = colab.launch({"net12b_eval": ["src/explore_net12b.py", "evaluate", "--n3", str(N3), "--out", str(OUT), "--work", "/content/nbe", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "평가에서 오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
code = colab.run_live(["src/explore_net12b.py", "judge", "--root", str(OUT), "--net12a", str(NET12A), "--nn12", str(NN12), "--joint2", str(JOINT2), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")"""


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev._wrap
    common = lambda seed: [SETUP.format(seed=seed), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL]  # noqa: E731
    if name == "eval":
        return wrap([_cell("markdown", EVAL_INTRO)] + [_cell("code", c) for c in (*common(42), EVAL_CELL)])
    seed = CELLS[name]
    return wrap([_cell("markdown", TRAIN_INTRO.format(seed=seed))] + [_cell("code", c) for c in (*common(seed), CHECK_CELL, TRAIN_CELL)])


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
        raise ValueError("NET12B 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NET12B 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"NET12B 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "net12b_config_sha256": sha("config/explore_net12b_v1.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".net12b_package_", suffix=".zip", dir=out.parent)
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
