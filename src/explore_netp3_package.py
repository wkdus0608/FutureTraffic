"""NETP3 Colab 묶음(FutureTraffic_NETP3.zip)과 노트북 4개(학습 난수 3개 + 평가·판정)를 만든다. 12개 지도 자료는 Drive의 FutureTraffic_network12.zip을 그대로 쓴다.

`explore_netp3.py make-config`로 설정을 만든 뒤에 묶는다(방법 3, 12곳 모두 PPO). 이전 묶음·노트북·결과는 건드리지 않는다.
  .venv/bin/python src/explore_netp3_package.py            # 노트북을 만들고 묶는다
  .venv/bin/python src/explore_netp3_package.py --verify <zip>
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
from explore_nn12_package import NET12_CELL
from explore_nn12_package import PACKAGES_CELL
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_NETP3.zip"
SEEDS = (42, 43, 44)
NOTEBOOKS = {**{f"train{s}": PROJECT / f"notebooks/NETP3_train{s}.ipynb" for s in SEEDS}, "eval": PROJECT / "notebooks/NETP3_eval.ipynb"}
EXPERIMENT = "NETP3_V1"
PREREG = "results/explore/netp3_20261113/사전등록.md"
EXTRA_FILES = (PREREG, *prev.EXTRA_FILES)
REQUIRED_FILES = ("src/explore_netp3.py", "src/explore_netp3_package.py", "config/explore_netp3_v1.json", "tests/test_explore_netp3.py",
                  *prev.REQUIRED_FILES, *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_NETM1A.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"NETM1A_V1", "NETM1A 전용 ZIP이 아닙니다"', '"NETP3_V1", "NETP3 전용 ZIP이 아닙니다"').replace("netm1a_verified_package", "netp3_verified_package")
assert '"NETP3_V1"' in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL.replace("test_explore_netm1.py", "test_explore_netp3.py")
assert "test_explore_netp3.py" in TESTS_CELL

TRAIN_INTRO = """# NETP3 — 방법 3(12곳 모두 처음부터 PPO) 학습, 난수 {seed}

석천사거리와 이웃 11곳 모두 **빈 신경망 PPO**가 제어합니다(석천사거리: 허용 녹색 고르기, 이웃: 녹색 길이 −10~+10초). 곳마다 자기 보상 −(내 앞 멈춘 차 + 내가 보내는 쪽 멈춘 차)를 받습니다.
방법과 읽는 법은 `results/explore/netp3_20261113/사전등록.md`에 고정했습니다.

남는 런타임이 생길 때마다 `NETP3_train42` → `train43` → `train44`를 하나씩 돌리면 됩니다(동시에 돌려도 됩니다). 난수 하나에 1,500판(어림 6~8시간).
1. 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요.
2. 끊기면 다시 **모두 실행**하세요. 체크포인트에서 이어 갑니다.
3. 세 난수가 끝나면 `NETP3_eval`을 실행하세요.
"""

SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETP3.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETP3")
N3, NETR1 = DRIVE / "explore_nn3", DRIVE / "explore_netr1"
OUT = DRIVE / "explore_netp3"
SEED = {seed}
MIN_CPUS = 8
for path in (ARCHIVE, NET12_ZIP, N3 / "r3" / "judge" / "judge.json", NETR1 / "judge" / "judge.json", OUT / "train"):
    assert path.exists(), f"필요한 파일·폴더가 없습니다: {{path}}"
assert ARCHIVE.stat().st_size > 10_000_000, "Drive에 묶음이 아직 다 올라가지 않았습니다."
CPUS = os.cpu_count() or 1
print("CPU 개수:", CPUS, "| 난수:", SEED, "| 결과 폴더:", OUT)
assert CPUS >= MIN_CPUS, f"CPU가 {{CPUS}}개입니다. CPU + 높은 RAM 런타임을 고르세요."'''

TRAIN_CELL = '''# 학습(백그라운드). 셀을 멈춰도 계속 돕니다.
LOGS = OUT / "logs" / f"train{SEED}"

def describe(name):
    s = colab.read_json(OUT / "train" / "train" / f"seed_{SEED}" / "status.json") or {}
    return f"{s.get('episodes', 0)}/{s.get('budget', 1500)}판, 최근 도로망 지연 {s.get('recent_delay_s')}, 버림 {s.get('discarded', 0)}, {s.get('cpu_hours', 0):.1f} CPU-시간"

pids = colab.launch({f"netp3_train{SEED}": ["src/explore_netp3.py", "train", "--seed", str(SEED), "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT / "train"), "--work", "/content/np3"]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 체크포인트에서 이어 갑니다)."
print("학습 끝. 세 난수가 모두 끝나면 NETP3_eval을 실행하세요.")'''

EVAL_INTRO = """# NETP3 평가·판정

세 난수 학습이 끝난 뒤 **CPU + 높은 RAM(CPU 8개)** 런타임에서 **모두 실행**하세요. 거르기 138판 → 확인 230판 → 판정(어림 2~3시간). 끊기면 다시 실행하면 끝난 판은 건너뜁니다.
"""

EVAL_SETUP = '''from google.colab import drive
from pathlib import Path
import os, sys, json, time, zipfile, hashlib

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/FutureTraffic")
ARCHIVE = DRIVE / "FutureTraffic_NETP3.zip"
NET12_ZIP = DRIVE / "FutureTraffic_network12.zip"
WORKSPACE = Path("/content/FutureTraffic_NETP3")
N3, NETR1 = DRIVE / "explore_nn3", DRIVE / "explore_netr1"
OUT = DRIVE / "explore_netp3"
CPUS = os.cpu_count() or 1
for seed in (42, 43, 44):
    assert (OUT / "train" / "train" / f"seed_{seed}" / "final" / "manifest.json").exists(), f"난수 {seed} 학습이 아직 끝나지 않았습니다."
print("CPU 개수:", CPUS)'''

EVAL_CELL = '''# 거르기 → 확인 → 판정(SUMO는 거르기·확인에서만).
for stage in ("screen", "final"):
    code = colab.run_live(["src/explore_netp3.py", "evaluate", "--stage", stage, "--n3", str(N3), "--netr1", str(NETR1), "--out", str(OUT / "train"), "--work", "/content/np3e", "--workers", str(CPUS)], WORKSPACE, check=False)
    assert code == 0, f"{stage} 단계 오류입니다. 출력을 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
code = colab.run_live(["src/explore_netp3.py", "judge", "--root", str(OUT / "train"), "--netr1", str(NETR1), "--out", str(OUT / "judge")], WORKSPACE, check=False)
if (OUT / "judge" / "summary.md").exists():
    display(Markdown((OUT / "judge" / "summary.md").read_text()))
print("판정 코드:", code, "(0이면 끝)")'''


def _cell(kind: str, text: str) -> dict:
    return prev._cell(kind, text)


def notebook(name: str) -> dict:
    wrap = prev.prev.prev.prev.prev.prev.prev.prev._wrap
    if name == "eval":
        return wrap([_cell("markdown", EVAL_INTRO)] + [_cell("code", c) for c in (EVAL_SETUP, ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, EVAL_CELL)])
    seed = int(name.removeprefix("train"))
    return wrap([_cell("markdown", TRAIN_INTRO.format(seed=seed))] + [_cell("code", c) for c in (SETUP.format(seed=seed), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, TRAIN_CELL)])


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
    return ["train/train", "train/screen", "train/final", "train/status", "judge", *(f"logs/train{s}" for s in SEEDS)]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("NETP3 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"NETP3 묶음에 필요한 파일이 없습니다: {name}")
    return manifest


def build_package(out: Path = OUT) -> dict:
    import focused_package as original

    out = Path(out).resolve()
    if out.name in PROTECTED_NAMES:
        raise ValueError("이전 실험 묶음을 덮어쓸 수 없습니다.")
    original.check_before_packing(False)
    cfg = json.loads((PROJECT / "config/explore_netp3_v1.json").read_text())
    if len(cfg.get("targets", [])) != 11 or str(cfg["input"]["source"]["neigh"]).startswith("점검용"):
        raise ValueError("이웃 11곳·입력 눈금이 들어간 설정이 아닙니다.")
    notebook_sha = write_notebooks()
    paths = set(original.files())
    paths.update(PROJECT / name for name in (*EXTRA_FILES, *REQUIRED_FILES))
    for name in (*REQUIRED_FILES, *EXTRA_FILES):
        if not (PROJECT / name).is_file():
            raise FileNotFoundError(f"NETP3 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False, "lock_sha256": sha("config/arena3_v1.json"),
                "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG), "netp3_config_sha256": sha("config/explore_netp3_v1.json"),
                "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".netp3_package_", suffix=".zip", dir=out.parent)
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
