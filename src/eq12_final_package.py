"""EQ12FINAL(7단계 최종 확인) Colab 묶음(FutureTraffic_EQ12FINAL.zip)과 노트북 4개를 만든다.
조각마다 점검(밤 조각에서 기록기를 켠 방법 1·2 판 = 저장 판) → 검증 2일 460판(방법 1·2 × 230판, PET 기록)의 1/4 → (조각 0) 요약.
모델은 Drive eq12_im·eq12_r1·eq12_p2, 고정신호·선생님 판은 eq12_fixc·eq12_teach. 이전 묶음·노트북·결과는 건드리지 않는다.
  .venv/bin/python src/eq12_final_package.py
  .venv/bin/python src/eq12_final_package.py --verify <zip>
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

import eq12_im_package as base
import eq12_p2_package as prev
from explore_nn12_package import NET12_CELL, PACKAGES_CELL, _wrap
from explore_weight_package import KIND, _safe_name, validate_archive

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/colab/FutureTraffic_EQ12FINAL.zip"
SHARDS = 4
NOTEBOOKS = {f"shard{s}": PROJECT / f"notebooks/EQ12FINAL_shard{s}.ipynb" for s in range(SHARDS)}
EXPERIMENT = "EQ12FINAL_V1"
PREREG = prev.PREREG
EXTRA_FILES = prev.EXTRA_FILES
REQUIRED_FILES = ("src/eq12_final.py", "src/eq12_final_package.py", "config/eq12_final_v1.json", "tests/test_eq12_final.py", "src/eq12_pet.py", "src/focused_conflicts.py",
                  *(f for f in prev.REQUIRED_FILES if not f.startswith("notebooks/EQ12P2_")), *(p.relative_to(PROJECT).as_posix() for p in NOTEBOOKS.values()))
PROTECTED_NAMES = {*prev.PROTECTED_NAMES, "FutureTraffic_EQ12P2.zip"}

ZIP_CELL = prev.ZIP_CELL.replace('"EQ12P2_V1", "EQ12P2 전용 ZIP이 아닙니다"', '"EQ12FINAL_V1", "EQ12FINAL 전용 ZIP이 아닙니다"').replace("eq12p2_verified_package", "eq12final_verified_package")
assert '"EQ12FINAL_V1"' in ZIP_CELL and "EQ12P2" not in ZIP_CELL, "ZIP 칸 바꾸기 실패"
TESTS_CELL = prev.TESTS_CELL
assert "test_eq12_*.py" in TESTS_CELL

RUN_INTRO = """# EQ12FINAL — 7단계 최종 확인: 검증 2일에서 방법 1·2 최종을 재기, 조각 {shard} (네 조각을 런타임 하나씩)

EQ12의 마지막 단계입니다. 방법 1 최종(흉내 학생 + 라운드 학생 R05)과 방법 2 최종(공유 PPO p2s43e1500)을
검증 2일(0813·0928) × 23시 × SUMO 난수 5개 = 230판씩 돌리고, 같은 판의 고정신호(EQ12FIXC)·선생님(EQ12TEACH)과 견줍니다.
두 방법 판에서는 신호가 바뀔 때마다 전환 PET(교차로 안 상충 여유)도 함께 잽니다.

방법은 `results/explore/eq12_20261118/사전등록.md`(v1) 7절 '7단계 세부'에 적었습니다.

- 런타임 유형 **CPU + 높은 RAM(CPU 8개)** 을 고르고 **런타임 → 모두 실행**을 누르세요. GPU는 필요 없습니다. 네 조각을 **동시에** 시작하세요.
- 처음 약 2분은 점검입니다(밤 조각을 다시 돌려 Drive `eq12_r1`·`eq12_p2` 저장 판과 같은지). 다르면 멈춥니다.
- 조각마다 115판, 어림 1~2시간입니다. 끊기면 그 노트북만 다시 **모두 실행**하세요. 끝난 판은 건너뜁니다.
- **요약 노트북은 따로 없습니다.** {last}
"""
LAST_0 = "이 조각(0)은 자기 판이 끝나면 다른 세 조각을 기다렸다가 요약(12행 표·안전)까지 만듭니다. 맨 아래 칸에 표가 나오면 \"끝났어\"라고 알려 주세요. 결과: Drive `FutureTraffic/eq12_final/summary/`."
LAST_N = "이 조각이 끝나도 따로 할 일은 없습니다. 요약은 조각 0 노트북이 만듭니다."

SETUP = prev.SETUP.replace("FutureTraffic_EQ12P2", "FutureTraffic_EQ12FINAL").replace('OUT = DRIVE / "eq12_p2"', 'OUT = DRIVE / "eq12_final"')
assert "FutureTraffic_EQ12FINAL" in SETUP and 'OUT = DRIVE / "eq12_final"' in SETUP and "EQ12P2" not in SETUP

RUN_CELL = '''# 점검 → 검증 판(이 조각 몫). 백그라운드로 돌아 셀을 멈춰도 계속 돕니다. 끊기면 처음부터 다시 모두 실행하세요.
IM_ROOT, R1_ROOT, P2_ROOT = DRIVE / "eq12_im", DRIVE / "eq12_r1", DRIVE / "eq12_p2"
for need in (IM_ROOT / "models" / "done.json", R1_ROOT / "models" / "done.json", P2_ROOT / "summary" / "p2_summary.json", DRIVE / "eq12_fixc" / "runs", DRIVE / "eq12_teach" / "runs"):
    assert need.exists(), f"필요한 Drive 결과가 없습니다: {need}"
LOGS = OUT / "logs" / f"shard{SHARD}"

def describe(name):
    s = colab.read_json(OUT / "status" / f"shard{SHARD}.json") or {}
    return f"[{s.get('phase', '?')}] {s.get('finished', 0)}/{s.get('jobs', '?')}판, 실패 {s.get('failed', 0)}, 끝 {s.get('done', False)}"

pids = colab.launch({f"eq12final_shard{SHARD}": ["src/eq12_final.py", "run", "--im", str(IM_ROOT), "--r1", str(R1_ROOT), "--p2", str(P2_ROOT), "--out", str(OUT), "--work", "/content/eq12f", "--shard", str(SHARD), "--shards", "4", "--workers", str(CPUS)]}, WORKSPACE, LOGS)
code = colab.watch(pids, LOGS, 300, describe)
assert code == 0, "오류가 났습니다. 위 로그를 저에게 보내 주세요(다시 실행하면 끝난 판은 건너뜁니다)."
print("이 조각 끝.")'''

SUMMARY_CELL = '''# (조각 0만) 네 조각이 모두 끝날 때까지 5분마다 확인한 뒤 요약(SUMO 없음). 고정신호·선생님 판은 Drive eq12_fixc·eq12_teach/runs.
def statuses():
    return [colab.read_json(OUT / "status" / f"shard{s}.json") or {} for s in range(4)]

while True:
    ss = statuses()
    if any(s.get("ok") is False or (s.get("done") and s.get("failed", 0)) for s in ss):
        raise AssertionError(f"멈춘 조각이 있습니다: {ss}. 그 조각 노트북을 다시 모두 실행한 뒤 이 노트북을 다시 실행하세요.")
    if all(s.get("phase") == "done" and s.get("done") for s in ss):
        break
    print(time.strftime("%H:%M"), "다른 조각 기다리는 중:", [f"{s.get('phase', '?')} {s.get('finished', 0)}/{s.get('jobs', '?')}" for s in ss], flush=True)
    time.sleep(300)
code = colab.run_live(["src/eq12_final.py", "summary", "--root", str(OUT), "--fixc", str(DRIVE / "eq12_fixc"), "--teach", str(DRIVE / "eq12_teach"), "--out", str(OUT / "summary")], WORKSPACE, check=False)
if (OUT / "summary" / "final_summary.md").exists():
    display(Markdown((OUT / "summary" / "final_summary.md").read_text()))
print("요약 코드:", code, "(0이면 끝)")'''


def notebook(name: str) -> dict:
    shard = int(name.removeprefix("shard"))
    steps = [SETUP.format(shard=shard), ZIP_CELL, NET12_CELL, PACKAGES_CELL, TESTS_CELL, RUN_CELL] + ([SUMMARY_CELL] if shard == 0 else [])
    intro = RUN_INTRO.format(shard=shard, last=LAST_0 if shard == 0 else LAST_N)
    return _wrap([base._cell("markdown", intro)] + [base._cell("code", c) for c in steps])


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
    return ["runs", "status", "summary", "check", *(f"check/shard{s}" for s in range(SHARDS)), *(f"check/shard{s}/runs" for s in range(SHARDS)), *(f"logs/shard{s}" for s in range(SHARDS))]


def validate_package(archive: Path) -> dict:
    manifest = validate_archive(archive)
    if manifest.get("experiment") != EXPERIMENT or manifest.get("source_models_included") is not False:
        raise ValueError("EQ12FINAL 묶음이 아니거나 모델·결과가 들어 있습니다.")
    for name in REQUIRED_FILES + EXTRA_FILES:
        if name not in manifest["files"]:
            raise ValueError(f"EQ12FINAL 묶음에 필요한 파일이 없습니다: {name}")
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
            raise FileNotFoundError(f"EQ12FINAL 묶음 입력이 없습니다: {name}")
    sha = lambda p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()  # noqa: E731
    lock = json.loads((PROJECT / "config/arena3_v1.json").read_text())
    manifest = {"kind": KIND, "experiment": EXPERIMENT, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **original.git_state(), "files": {}, "source_models_included": False,
                "lock_sha256": sha("config/arena3_v1.json"), "platoon0_config_sha256": sha("config/explore_platoon0_v1.json"), "plan_sha256": sha(PREREG),
                "eq12_fixc_config_sha256": sha("config/eq12_fixc_v1.json"), "eq12_teach_config_sha256": sha("config/eq12_teach_v1.json"), "eq12_im_config_sha256": sha("config/eq12_im_v1.json"),
                "eq12_r1_config_sha256": sha("config/eq12_r1_v1.json"), "eq12_p2_config_sha256": sha("config/eq12_p2_v1.json"), "eq12_final_config_sha256": sha("config/eq12_final_v1.json"),
                "min_green_sha256": sha("config/eq12_min_green_v1.json"), "vehicle_wait_sha256": sha("config/eq12_vehicle_wait_v1.json"),
                "rules_sha256": sha("results/explore/eq12_20261118/safety/rules.json"),
                "all_red_sha256": sha("results/explore/eq12_20261118/pet/all_red.json"), "environment_fingerprint": lock["environment"]["fingerprint"], "notebook_sha256": notebook_sha}
    missing = sorted(k for k in set(re.findall(r"package_manifest\['([a-z0-9_]+)'\]", ZIP_CELL)) if k not in manifest)
    if missing:
        raise ValueError(f"노트북 ZIP 칸이 읽는 묶음 정보가 없습니다: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".eq12final_package_", suffix=".zip", dir=out.parent)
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
    raise SystemExit(main())
